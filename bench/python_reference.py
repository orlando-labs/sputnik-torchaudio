#!/usr/bin/env python3
"""Optional external benchmark reference; never a package/build/test dependency."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
import torchaudio
from torchaudio import functional as F, transforms as T
from torchaudio.compliance import kaldi as K


def expanded_work(s, x):
    op, rate, dtype = s["op"], s["rate"], getattr(torch, s["dtype"])
    if op.startswith("extra_wavernn_"):
        frames = 128 if x.numel() > 480 else 16
        model = torchaudio.models.WaveRNN([2,2],8,4,n_res_block=1,n_freq=3,n_hidden=8,
            n_output=8,kernel_size=3,n_rnn=16,n_fc=16).eval()
        with torch.no_grad():
            for value in model.parameters(): value.fill_(.01)
        spectrogram=x.flatten()[:frames*3].reshape(1,3,frames)
        waveform=x.flatten()[:(frames-2)*4].reshape(1,1,(frames-2)*4)
        torch.manual_seed(912)
        if op=="extra_wavernn_infer": return lambda: model.infer(spectrogram)[0]
        return lambda: model(waveform,spectrogram.unsqueeze(1))
    b = torch.tensor([.2,.1,-.01], dtype=dtype)
    a = torch.tensor([1.,-.2,.04], dtype=dtype)
    impulse = torch.tensor([.1,.3,.4,.3,.1], dtype=dtype).reshape(1,5)
    if op == "extra_convolve": return lambda: F.convolve(x, impulse, mode="same")
    if op == "extra_fftconvolve": return lambda: F.fftconvolve(x, impulse, mode="same")
    if op == "extra_lfilter": return lambda: F.lfilter(x,a,b,clamp=False)
    if op == "extra_filtfilt": return lambda: F.filtfilt(x,a,b,clamp=False)
    if op == "extra_biquad": return lambda: F.lowpass_biquad(x,rate,1000)
    if op == "extra_deemphasis": return lambda: F.deemphasis(x)
    if op == "extra_fade":
        transform=T.Fade(fade_in_len=80,fade_out_len=160)
        return lambda: transform(x)
    if op == "extra_loudness": return lambda: F.loudness(x,rate)
    if op == "extra_pitch": return lambda: F.detect_pitch_frequency(x,rate,win_length=5)
    if op == "extra_pitch_shift": return lambda: F.pitch_shift(x,rate,2,n_fft=400,hop_length=100)
    if op == "extra_vad": return lambda: F.vad(x,rate)
    if op.startswith("extra_kaldi_"):
        length = 5. if x.shape[-1] < rate * .025 else 25.
        shift = 2. if length == 5. else 10.
        operation = getattr(K, op[len("extra_kaldi_"):])
        return lambda: operation(x,sample_frequency=rate,frame_length=length,frame_shift=shift)
    if op == "extra_rnnt":
        time,units = (20,10) if x.shape[-1]>480 else (8,5)
        logits=x.flatten()[:time*units*8].reshape(1,time,units,8)
        targets=torch.tensor([[i%7+1 for i in range(units-1)]],dtype=torch.int32)
        lengths=torch.tensor([time],dtype=torch.int32)
        target_lengths=torch.tensor([units-1],dtype=torch.int32)
        return lambda: F.rnnt_loss(logits,targets,lengths,target_lengths)
    spectrum=T.Spectrogram(n_fft=400,hop_length=160,power=None).to(dtype)(x)
    power=spectrum.abs().square()
    if op == "extra_phase_vocoder":
        advance=(torch.arange(201,dtype=dtype)*(torch.pi*160/200)).unsqueeze(-1)
        return lambda: F.phase_vocoder(spectrum,1.2,advance)
    if op == "extra_cmn":
        frames=power.transpose(-1,-2)
        return lambda: F.sliding_window_cmn(frames,cmn_window=6,min_cmn_window=3)
    if op == "extra_griffinlim":
        transform=T.GriffinLim(n_fft=400,hop_length=160,n_iter=8,rand_init=False).to(dtype)
        return lambda: transform(power)
    if op == "extra_frequency_mask":
        transform=T.FrequencyMasking(40)
        torch.manual_seed(345)
        return lambda: transform(power)
    if op == "extra_specaugment":
        transform=T.SpecAugment(2,1,3,20)
        torch.manual_seed(345)
        return lambda: transform(power)
    if op == "extra_lfcc":
        transform=T.LFCC(sample_rate=rate,n_lfcc=20,speckwargs=dict(n_fft=400,hop_length=160)).to(dtype)
        return lambda: transform(x)
    if op == "extra_inverse_mel":
        mel=T.MelScale(n_mels=16,sample_rate=rate).to(dtype)(power)
        transform=T.InverseMelScale(201,n_mels=16,sample_rate=rate).to(dtype)
        return lambda: transform(mel)
    if op == "extra_psd": return lambda: F.psd(spectrum)
    if op == "extra_mvdr":
        mask=power.mean(-3).sigmoid()
        transform=T.MVDR()
        return lambda: transform(spectrum,mask)
    raise ValueError(f"unsupported expanded benchmark {op}")


def metadata():
    library = Path(torch.__file__).parent / "lib" / ("libtorch_cpu.dylib" if sys.platform == "darwin" else "libtorch_cpu.so")
    omp=library.parent/"libomp.dylib"
    return dict(torch_version=torch.__version__, torchaudio_version=torchaudio.__version__,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(), device="cpu",
                decoder="TorchCodec/FFmpeg", libtorch_prefix=str(Path(torch.__file__).parent),
                libtorch_cpu_path=str(library.resolve()),
                openmp_path=str(omp.resolve()) if omp.is_file() else None,
                python=sys.version, torch_config=torch.__config__.show())


class Workload:
    def __init__(self, spec):
        self.s = spec
        self.op = op = spec["op"]
        self.transform = self.prepared = self.decoder = self.x = None
        dtype = getattr(torch, spec["dtype"])
        rate, fft, hop = spec["rate"], spec["fft"], spec["hop"]
        if op == "decode_reused":
            from torchcodec.decoders import AudioDecoder
            self.decoder = AudioDecoder(spec["path"])
        elif not op.startswith("decode") and op != "end_to_end":
            self.x = torchaudio.load(spec["input"])[0].to(dtype).contiguous().reshape(spec["shape"])
        self.window = torch.hann_window(fft).to(dtype)
        if op in ("spectrogram", "spectrogram_complex", "spectrogram_backward"):
            self.transform = T.Spectrogram(n_fft=fft, hop_length=hop, power=None if op == "spectrogram_complex" else 2.0,
                                          normalized=spec["normalized"])
        elif op == "inverse_spectrogram":
            self.prepared = T.Spectrogram(n_fft=fft, hop_length=hop, power=None).to(dtype)(self.x)
            self.transform = T.InverseSpectrogram(n_fft=fft, hop_length=hop)
        elif op in ("resample_cached", "resample_backward"):
            self.transform = T.Resample(rate, spec["target_rate"], resampling_method=spec["method"],
                                        dtype=dtype if dtype == torch.float64 else None)
        elif op == "mel_scale":
            self.prepared = T.Spectrogram(n_fft=fft, hop_length=hop).to(dtype)(self.x)
            self.transform = T.MelScale(sample_rate=rate, n_stft=fft // 2 + 1, n_mels=80,
                                        mel_scale=spec["mel_scale"], norm=spec["norm"])
        elif op in ("mel", "mel_backward"):
            self.transform = T.MelSpectrogram(sample_rate=rate, n_fft=fft, hop_length=hop, n_mels=80,
                                              mel_scale=spec["mel_scale"], norm=spec["norm"])
        elif op == "mfcc":
            self.transform = T.MFCC(sample_rate=rate, n_mfcc=40, log_mels=spec["log_mels"],
                                    melkwargs=dict(n_fft=fft, hop_length=hop, n_mels=80))
        elif op in ("amplitude_db", "deltas"):
            self.prepared = T.Spectrogram(n_fft=fft, hop_length=hop).to(dtype)(self.x)
            self.transform = T.AmplitudeToDB(top_db=80.0) if op == "amplitude_db" else T.ComputeDeltas()
        elif op == "mu_law_encode":
            self.transform = T.MuLawEncoding()
        elif op == "mu_law_decode":
            self.prepared = T.MuLawEncoding()(self.x)
            self.transform = T.MuLawDecoding()
        elif op == "preemphasis":
            self.transform = T.Preemphasis()
        elif op == "vol":
            self.transform = T.Vol(3.0, gain_type="db")
        elif op == "db_to_amplitude":
            self.prepared = T.AmplitudeToDB()(T.Spectrogram(n_fft=fft, hop_length=hop).to(dtype)(self.x))
        elif op in ("pipeline", "feature_plan", "end_to_end"):
            self.sampler = T.Resample(rate, 16000, dtype=dtype).to(dtype)
            self.mel = T.MelSpectrogram(sample_rate=16000, n_fft=fft, hop_length=hop, n_mels=80).to(dtype)
            self.db = T.AmplitudeToDB(top_db=80.0)
        if self.transform is not None:
            self.transform.to(dtype)
        if op.endswith("_backward"):
            self.x.requires_grad_(True)
        self.noise = None if self.x is None else self.x * 0.3 + 0.01
        self.snr = None if self.x is None else torch.ones(self.x.shape[:-1], dtype=dtype) * 10
        self.expanded = expanded_work(spec,self.x) if op.startswith("extra_") else None

    def close(self):
        self.decoder = None

    def bind(self):
        if self.expanded is not None: return self.expanded
        s, op, x = self.s, self.op, self.x
        prepared, transform = self.prepared, self.transform
        rate, fft, hop = s["rate"], s["fft"], s["hop"]
        dtype = getattr(torch, s["dtype"])
        noise, snr, window = self.noise, self.snr, self.window
        target_rate, method, normalized = s["target_rate"], s["method"], s["normalized"]
        norm, mel_scale, length = s["norm"], s["mel_scale"], s["shape"][-1]
        if op == "noop":
            return lambda: x
        if op == "gain":
            return lambda: F.gain(x, gain_db=3.0)
        if op == "add_noise":
            return lambda: F.add_noise(x, noise, snr)
        if op == "db_to_amplitude":
            return lambda: F.DB_to_amplitude(prepared, 1.0, 1.0)
        if op == "resample_functional":
            return lambda: F.resample(x, rate, target_rate, resampling_method=method)
        if op == "spectrogram_functional":
            return lambda: F.spectrogram(x, 0, window, fft, hop, fft, 2.0, normalized)
        if op == "spectral_centroid":
            return lambda: F.spectral_centroid(x, rate, 0, window, fft, hop, fft)
        if op == "setup_resample":
            return lambda: T.Resample(rate, target_rate, resampling_method=method,
                                     dtype=dtype if dtype == torch.float64 else None).kernel
        if op == "setup_window":
            return lambda: torch.hann_window(fft)
        if op == "setup_dct":
            return lambda: F.create_dct(40, 80, "ortho")
        if op == "setup_mel":
            return lambda: F.melscale_fbanks(fft // 2 + 1, 0.0, rate // 2, 80, rate,
                                             norm=norm, mel_scale=mel_scale)
        if op == "setup_linear":
            return lambda: F.linear_fbanks(fft // 2 + 1, 0.0, rate // 2, 80, rate)
        if op == "inverse_spectrogram":
            return lambda: transform(prepared, length=length)
        if op in ("pipeline", "feature_plan"):
            db, mel, sampler = self.db, self.mel, self.sampler
            return lambda: db(mel(sampler(x.to(dtype).mean(-2, keepdim=True))))
        if op.endswith("_backward"):
            def backward():
                with torch.enable_grad():
                    x.grad = None
                    transform(x).square().mean().backward()
                    return x.grad
            return backward
        if op.startswith("decode") or op == "end_to_end":
            return self.__call__
        value = x if prepared is None else prepared
        return lambda: transform(value)

    def __call__(self):
        if self.expanded is not None: return self.expanded()
        s, op, x = self.s, self.op, self.x
        if op == "noop":
            return x
        if op in ("decode_full", "decode_range"):
            return torchaudio.load(s["path"], frame_offset=s["offset"], num_frames=s["frames"],
                                   channels_first=s["channels_first"])[0]
        if op == "decode_reused":
            # Match torchaudio.load's exact sample-index semantics. TorchCodec's
            # time-based range API can return a different MP3 priming origin.
            value = self.decoder.get_all_samples().data[:, s["offset"]:]
            if s["frames"] >= 0:
                value = value[:, :s["frames"]]
            return value if s["channels_first"] else value.transpose(0, 1)
        if op in ("pipeline", "feature_plan", "end_to_end"):
            if op == "end_to_end":
                x = torchaudio.load(s["path"])[0]
            return self.db(self.mel(self.sampler(x.to(getattr(torch, s["dtype"])).mean(-2, keepdim=True))))
        if op.endswith("_backward"):
            with torch.enable_grad():
                x.grad = None
                self.transform(x).square().mean().backward()
                return x.grad
        if op == "resample_functional":
            return F.resample(x, s["rate"], s["target_rate"], resampling_method=s["method"])
        if op == "spectrogram_functional":
            return F.spectrogram(x, 0, self.window, s["fft"], s["hop"], s["fft"], 2.0, s["normalized"])
        if op == "spectral_centroid":
            return F.spectral_centroid(x, s["rate"], 0, self.window, s["fft"], s["hop"], s["fft"])
        if op == "gain":
            return F.gain(x, gain_db=3.0)
        if op == "add_noise":
            return F.add_noise(x, self.noise, self.snr)
        if op == "db_to_amplitude":
            return F.DB_to_amplitude(self.prepared, 1.0, 1.0)
        if op == "setup_resample":
            return T.Resample(s["rate"], s["target_rate"], resampling_method=s["method"],
                              dtype=torch.float64 if s["dtype"] == "float64" else None).kernel
        if op == "setup_window":
            return torch.hann_window(s["fft"])
        if op == "setup_mel":
            return F.melscale_fbanks(s["fft"] // 2 + 1, 0.0, s["rate"] // 2, 80, s["rate"],
                                     norm=s["norm"], mel_scale=s["mel_scale"])
        if op == "setup_linear":
            return F.linear_fbanks(s["fft"] // 2 + 1, 0.0, s["rate"] // 2, 80, s["rate"])
        if op == "setup_dct":
            return F.create_dct(40, 80, "ortho")
        if op == "inverse_spectrogram":
            return self.transform(self.prepared, length=s["shape"][-1])
        return self.transform(self.x if self.prepared is None else self.prepared)


def measure(s, args):
    start = time.perf_counter()
    work = Workload(s)
    setup = time.perf_counter() - start
    operation = work.bind() if args.dispatch == "prepared" else work.__call__
    try:
        start = time.perf_counter()
        value = operation()
        first = time.perf_counter() - start
        for _ in range(args.warmup):
            value = operation()
        seconds = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            for _ in range(s["iterations"]):
                value = operation()
            seconds.append((time.perf_counter() - start) / s["iterations"])
        artifact = str(Path(args.artifacts) / (s["id"] + ".f64")) if args.artifacts else None
        if artifact:
            data = value.detach().cpu().resolve_conj()
            if data.is_complex():
                data = torch.view_as_real(data)
            data.to(torch.float64).contiguous().numpy().astype("<f8", copy=False).tofile(artifact)
        print("AUDIO_BENCH " + json.dumps(dict(id=s["id"], seconds=seconds, iterations=s["iterations"],
              setup_seconds=setup, first_seconds=first, shape=list(value.shape),
              dtype=str(value.dtype).split(".")[-1], elements=value.numel(), artifact=artifact)), flush=True)
    finally:
        work.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--artifacts", default="")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dispatch", choices=("routed", "prepared"), default="routed")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_num_interop_threads(1)
    print("AUDIO_META " + json.dumps(metadata()), flush=True)
    if args.probe:
        import tempfile
        import wave
        from torchcodec.decoders import AudioDecoder
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "probe.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(bytes(320))
            assert AudioDecoder(str(path)).get_all_samples().data.shape == (1, 160)
        print("AUDIO_CODEC " + json.dumps(dict(available=True)), flush=True)
        return
    start = time.perf_counter()
    with torch.no_grad():
        for spec in json.loads(Path(args.config).read_text())["cases"]:
            measure(spec, args)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print("AUDIO_DONE " + json.dumps(dict(worker_seconds=time.perf_counter() - start, peak_rss_bytes=rss,
          user_seconds=usage.ru_utime, system_seconds=usage.ru_stime)), flush=True)


if __name__ == "__main__":
    main()
