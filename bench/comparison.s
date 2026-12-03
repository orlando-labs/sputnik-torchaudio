package torchaudio.comparison

from torch.tensor.factories import tensor, zeros, ones
from torch.autograd.context import no_grad, with_grad
from torch.backends import num_threads, num_interop_threads, version
from torchaudio import load, Decoder, Audio, FeaturePlan
from torchaudio.transforms import Spectrogram, InverseSpectrogram, Resample, MelScale, MelSpectrogram
from torchaudio.transforms import MFCC, AmplitudeToDB, ComputeDeltas, MuLawEncoding, MuLawDecoding, Preemphasis, Vol
from torchaudio.transforms import Fade, LFCC, InverseMelScale, GriffinLim, FrequencyMasking, SpecAugment
from torchaudio.transforms import PSD, MVDR
from torchaudio.models.wavernn import WaveRNN
from torch.tensor.factories import arange
import torchaudio.compliance.kaldi as K
from torchaudio.extended import kernel as extra
import torchaudio.functional as F

export main

native def dump_tensor(core, path as Str) from "sta_bench_dump" blocking
native def resources() from "sta_bench_resources"
native def set_threads(count as Int) from "sta_bench_threads"
native def library_path() from "sta_bench_library"
native def parallel_backend() from "sta_bench_parallel"
native def parallel_library_path() from "sta_bench_parallel_library"

def elapsed(start): (Time.monotonic - start).total_nanoseconds.float / 1e9

class Workload:
  def init(spec):
    @spec = spec
    @op = spec["op"]
    @transform = null
    @decoder = null
    @x = null
    @prepared = null
    @window = null
    @plan = null
    @audio = null
    @expanded = null
    if @op.starts_with?("decode") or @op == "end_to_end":
      @decoder = Decoder(spec["path"]) if @op == "decode_reused"
    else:
      (data, rate) = load(spec["input"])
      @x = data.to(device: "cpu", dtype: spec["dtype"]).contiguous.reshape(spec["shape"])
    dtype = spec["dtype"]
    rate = spec["rate"]
    fft = spec["fft"]
    hop = spec["hop"]
    @window = F.hann_window(fft).to(device: "cpu", dtype:) unless @x == null
    if @op in ["spectrogram", "spectrogram_complex", "spectrogram_backward"]:
      @transform = Spectrogram(n_fft: fft, hop_length: hop,
        power: if @op == "spectrogram_complex" then null else 2.0, normalized: spec["normalized"])
    elif @op == "inverse_spectrogram":
      @prepared = Spectrogram(n_fft: fft, hop_length: hop, power: null).to!(dtype:)(@x)
      @transform = InverseSpectrogram(n_fft: fft, hop_length: hop)
    elif @op in ["resample_cached", "resample_backward"]:
      @transform = Resample(orig_freq: rate, new_freq: spec["target_rate"],
        resampling_method: spec["method"], dtype: if dtype == "float64" then dtype else null)
    elif @op == "mel_scale":
      @prepared = Spectrogram(n_fft: fft, hop_length: hop).to!(dtype:)(@x)
      @transform = MelScale(sample_rate: rate, n_stft: fft // 2 + 1, n_mels: 80,
        mel_scale: spec["mel_scale"], norm: spec["norm"])
    elif @op in ["mel", "mel_backward"]:
      @transform = MelSpectrogram(sample_rate: rate, n_fft: fft, hop_length: hop, n_mels: 80,
        mel_scale: spec["mel_scale"], norm: spec["norm"])
    elif @op == "mfcc":
      @transform = MFCC(sample_rate: rate, n_mfcc: 40, log_mels: spec["log_mels"],
        melkwargs: {"n_fft": fft, "hop_length": hop, "n_mels": 80})
    elif @op == "amplitude_db":
      @prepared = Spectrogram(n_fft: fft, hop_length: hop).to!(dtype:)(@x)
      @transform = AmplitudeToDB(top_db: 80.0)
    elif @op == "deltas":
      @prepared = Spectrogram(n_fft: fft, hop_length: hop).to!(dtype:)(@x)
      @transform = ComputeDeltas()
    elif @op == "mu_law_encode":
      @transform = MuLawEncoding()
    elif @op == "mu_law_decode":
      @prepared = MuLawEncoding()(@x)
      @transform = MuLawDecoding()
    elif @op == "preemphasis":
      @transform = Preemphasis()
    elif @op == "vol":
      @transform = Vol(3.0, gain_type: "db")
    elif @op == "db_to_amplitude":
      @prepared = AmplitudeToDB()(Spectrogram(n_fft: fft, hop_length: hop).to!(dtype:)(@x))
    elif @op in ["pipeline", "feature_plan", "end_to_end"]:
      @plan = FeaturePlan(source_rate: rate, sample_rate: 16000, n_fft: fft,
        hop_length: hop, n_mels: 80, dtype:)
      unless @op == "end_to_end":
        @audio = Audio(@x, rate)
      @resampler = Resample(orig_freq: rate, new_freq: 16000, dtype:)
      @mel = MelSpectrogram(sample_rate: 16000, n_fft: fft, hop_length: hop, n_mels: 80).to!(dtype:)
      @db = AmplitudeToDB(top_db: 80.0)
    @transform.to!(dtype:) unless @transform == null
    if @op.ends_with?("_backward"):
      @x.requires_grad!(true)
    @noise = if @x == null then null else @x * 0.3 + 0.01
    @snr = null
    unless @x == null:
      snr_shape = Array.of(@x.rank - 1): @x.shape[$it]
      @snr = ones(snr_shape, dtype:) * 10
    @expanded = expanded_work(spec, @x) if @op.starts_with?("extra_")

  def close!(): @decoder.close! unless @decoder == null

  # Resolve the benchmark's selector outside the timer. Each closure still
  # calls the public API, including Module.call and its stateful guard.
  def bind():
    return @expanded unless @expanded == null
    op = @op
    spec = @spec
    x = @x
    prepared = @prepared
    window = @window
    transform = @transform
    rate = spec["rate"]
    fft = spec["fft"]
    hop = spec["hop"]
    dtype = spec["dtype"]
    target_rate = spec["target_rate"]
    method = spec["method"]
    normalized = spec["normalized"]
    noise = @noise
    snr = @snr
    if op == "noop":
      return ||: x
    elif op == "gain":
      return ||: F.gain(x, gain_db: 3.0)
    elif op == "add_noise":
      return ||: F.add_noise(x, noise, snr)
    elif op == "db_to_amplitude":
      return ||: F.DB_to_amplitude(prepared, 1.0, 1.0)
    elif op == "resample_functional":
      return ||: F.resample(x, rate, target_rate, resampling_method: method)
    elif op == "spectrogram_functional":
      return ||: F.spectrogram(x, 0, window, fft, hop, fft, 2.0, normalized)
    elif op == "spectral_centroid":
      return ||: F.spectral_centroid(x, rate, 0, window, fft, hop, fft)
    elif op == "setup_resample":
      precision = if dtype == "float64" then dtype else null
      return ||: Resample(orig_freq: rate, new_freq: target_rate, resampling_method: method, dtype: precision).named_buffers["kernel"]
    elif op == "setup_window":
      return ||: F.hann_window(fft)
    elif op == "setup_dct":
      return ||: F.create_dct(40, 80, "ortho")
    elif op == "setup_mel":
      norm = spec["norm"]
      scale = spec["mel_scale"]
      return ||: F.melscale_fbanks(fft // 2 + 1, 0.0, rate // 2, 80, rate, norm:, mel_scale: scale)
    elif op == "setup_linear":
      return ||: F.linear_fbanks(fft // 2 + 1, 0.0, rate // 2, 80, rate)
    elif op == "inverse_spectrogram":
      length = spec["shape"][-1]
      return ||: transform(prepared, length:)
    elif op == "feature_plan":
      plan = @plan
      audio = @audio
      return ||: plan(audio)
    elif op == "pipeline":
      sampler = @resampler
      mel = @mel
      db = @db
      return ||: db(mel(sampler(x.to(device: "cpu", dtype:).mean(dim: -2, keepdim: true))))
    elif op.ends_with?("_backward"):
      return ||:
        with_grad:
          x.zero_grad!
          transform(x).square.mean.backward!
          x.grad
    elif op.starts_with?("decode") or op == "end_to_end":
      # I/O retains the same paths and sample-index slicing as routed calls.
      return ||: call()
    input = if prepared == null then x else prepared
    ||: transform(input)

  def call():
    return @expanded() unless @expanded == null
    op = @op
    spec = @spec
    if op == "noop":
      return @x
    elif op == "decode_full" or op == "decode_range":
      (data, rate) = load(spec["path"], frame_offset: spec["offset"], num_frames: spec["frames"], channels_first: spec["channels_first"])
      return data
    elif op == "decode_reused":
      @decoder.seek!(spec["offset"])
      return @decoder.read!(frames: spec["frames"], channels_first: spec["channels_first"])
    elif op == "end_to_end":
      (data, rate) = load(spec["path"])
      return @plan(Audio(data, rate))
    elif op == "feature_plan":
      return @plan(@audio)
    elif op == "pipeline":
      x = @x.to(device: "cpu", dtype: spec["dtype"]).mean(dim: -2, keepdim: true)
      return @db(@mel(@resampler(x)))
    elif op.ends_with?("_backward"):
      return with_grad:
        @x.zero_grad!
        @transform(@x).square.mean.backward!
        @x.grad
    elif op == "resample_functional":
      return F.resample(@x, spec["rate"], spec["target_rate"], resampling_method: spec["method"])
    elif op == "spectrogram_functional":
      return F.spectrogram(@x, 0, @window, spec["fft"], spec["hop"], spec["fft"], 2.0, spec["normalized"])
    elif op == "spectral_centroid":
      return F.spectral_centroid(@x, spec["rate"], 0, @window, spec["fft"], spec["hop"], spec["fft"])
    elif op == "gain":
      return F.gain(@x, gain_db: 3.0)
    elif op == "add_noise":
      return F.add_noise(@x, @noise, @snr)
    elif op == "db_to_amplitude":
      return F.DB_to_amplitude(@prepared, 1.0, 1.0)
    elif op == "setup_resample":
      return Resample(orig_freq: spec["rate"], new_freq: spec["target_rate"],
        resampling_method: spec["method"], dtype: if spec["dtype"] == "float64" then "float64" else null).named_buffers["kernel"]
    elif op == "setup_window":
      return F.hann_window(spec["fft"])
    elif op == "setup_mel":
      return F.melscale_fbanks(spec["fft"] // 2 + 1, 0.0, spec["rate"] // 2,
        80, spec["rate"], norm: spec["norm"], mel_scale: spec["mel_scale"])
    elif op == "setup_linear":
      return F.linear_fbanks(spec["fft"] // 2 + 1, 0.0, spec["rate"] // 2, 80, spec["rate"])
    elif op == "setup_dct":
      return F.create_dct(40, 80, "ortho")
    elif op == "inverse_spectrogram":
      return @transform(@prepared, length: spec["shape"][-1])
    if @prepared == null then @transform(@x) else @transform(@prepared)

def expanded_work(spec, x):
  op = spec["op"]
  rate = spec["rate"]
  dtype = spec["dtype"]
  if op.starts_with?("extra_wavernn_"):
    frames = if x.numel > 480 then 128 else 16
    model = WaveRNN([2, 2], 8, 4, n_res_block: 1, n_freq: 3, n_hidden: 8,
      n_output: 8, kernel_size: 3, n_rnn: 16, n_fc: 16).eval!
    model.named_parameters.each |name, value|: value.fill!(0.01)
    spectrogram = x.flatten.narrow(0, 0, frames * 3).reshape([1, 3, frames])
    waveform = x.flatten.narrow(0, 0, (frames - 2) * 4).reshape([1, 1, (frames - 2) * 4])
    extra("seed", [x], [912])
    return (||: model.infer(spectrogram)[0]) if op == "extra_wavernn_infer"
    return ||: model(waveform, spectrogram.unsqueeze(1))
  coefficients = tensor([0.2, 0.1, -0.01], dtype:)
  denominator = tensor([1.0, -0.2, 0.04], dtype:)
  impulse = tensor([0.1, 0.3, 0.4, 0.3, 0.1], dtype:).reshape([1, 5])
  if op == "extra_convolve":
    return ||: F.convolve(x, impulse, mode: "same")
  elif op == "extra_fftconvolve":
    return ||: F.fftconvolve(x, impulse, mode: "same")
  elif op == "extra_lfilter":
    return ||: F.lfilter(x, denominator, coefficients, clamp: false)
  elif op == "extra_filtfilt":
    return ||: F.filtfilt(x, denominator, coefficients, clamp: false)
  elif op == "extra_biquad":
    return ||: F.lowpass_biquad(x, rate, 1000)
  elif op == "extra_deemphasis":
    return ||: F.deemphasis(x)
  elif op == "extra_fade":
    transform = Fade(fade_in_len: 80, fade_out_len: 160)
    return ||: transform(x)
  elif op == "extra_loudness":
    return ||: F.loudness(x, rate)
  elif op == "extra_pitch":
    return ||: F.detect_pitch_frequency(x, rate, win_length: 5)
  elif op == "extra_pitch_shift":
    return ||: F.pitch_shift(x, rate, 2, n_fft: 400, hop_length: 100)
  elif op == "extra_vad":
    return ||: F.vad(x, rate)
  elif op.starts_with?("extra_kaldi_"):
    length = if x.shape[-1] < rate * 0.025 then 5.0 else 25.0
    shift = if length == 5.0 then 2.0 else 10.0
    if op == "extra_kaldi_spectrogram":
      return ||: K.spectrogram(x, sample_frequency: rate, frame_length: length, frame_shift: shift)
    elif op == "extra_kaldi_fbank":
      return ||: K.fbank(x, sample_frequency: rate, frame_length: length, frame_shift: shift)
    return ||: K.mfcc(x, sample_frequency: rate, frame_length: length, frame_shift: shift)
  elif op == "extra_rnnt":
    longer = x.shape[-1] > 480
    time = if longer then 20 else 8
    units = if longer then 10 else 5
    logits = x.flatten.narrow(0, 0, time * units * 8).reshape([1, time, units, 8])
    labels = Array.of(units - 1): $it % 7 + 1
    targets = tensor(labels, dtype: "int32").reshape([1, units - 1])
    lengths = tensor([time], dtype: "int32")
    target_lengths = tensor([units - 1], dtype: "int32")
    return ||: F.rnnt_loss(logits, targets, lengths, target_lengths)
  spectrum = Spectrogram(n_fft: 400, hop_length: 160, power: null).to!(dtype:)(x)
  power = spectrum.abs.square
  if op == "extra_phase_vocoder":
    advance = arange(201, dtype:) * (Math.PI * 160 / 200)
    advance = advance.unsqueeze(-1)
    return ||: F.phase_vocoder(spectrum, 1.2, advance)
  elif op == "extra_cmn":
    frames = power.transpose(-1, -2)
    return ||: F.sliding_window_cmn(frames, cmn_window: 6, min_cmn_window: 3)
  elif op == "extra_griffinlim":
    transform = GriffinLim(n_fft: 400, hop_length: 160, n_iter: 8, rand_init: false).to!(dtype:)
    return ||: transform(power)
  elif op == "extra_frequency_mask":
    transform = FrequencyMasking(40)
    extra("seed", [x], [345])
    return ||: transform(power)
  elif op == "extra_specaugment":
    transform = SpecAugment(2, 1, 3, 20)
    extra("seed", [x], [345])
    return ||: transform(power)
  elif op == "extra_lfcc":
    transform = LFCC(sample_rate: rate, n_lfcc: 20, speckwargs: {"n_fft": 400, "hop_length": 160}).to!(dtype:)
    return ||: transform(x)
  elif op == "extra_inverse_mel":
    mel = MelScale(n_mels: 16, sample_rate: rate).to!(dtype:)(power)
    transform = InverseMelScale(201, n_mels: 16, sample_rate: rate).to!(dtype:)
    return ||: transform(mel)
  elif op == "extra_psd":
    return ||: F.psd(spectrum)
  elif op == "extra_mvdr":
    mask = power.mean(dim: -3).sigmoid
    transform = MVDR()
    return ||: transform(spectrum, mask)
  raise ValueError("unsupported expanded benchmark #{op}")

def measure(spec, repeats, warmup, artifacts, dispatch):
  started = Time.monotonic
  work = Workload(spec)
  setup_seconds = elapsed(started)
  operation = if dispatch == "prepared" then work.bind else (||: work.call)
  try:
    started = Time.monotonic
    value = operation()
    first_seconds = elapsed(started)
    warmup.times:
      value = operation()
    count = spec["iterations"]
    seconds = Array.of(repeats):
      started = Time.monotonic
      count.times:
        value = operation()
      elapsed(started) / count
    artifact = if artifacts == "" then null else "#{artifacts}/#{spec["id"]}.f64"
    dump_tensor(value._core, artifact) unless artifact == null
    print "AUDIO_BENCH #{Json.generate({id: spec["id"], seconds:, iterations: count, setup_seconds:,
      first_seconds:, shape: value.shape, dtype: value.dtype.to_str, elements: value.numel, artifact:})}"
  ensure:
    work.close!

def main():
  parser = ArgParser(name: "TorchAudio three-lane comparison")
  parser.arg("--config", default: "build/bench/comparison-config.json")
  parser.arg("--artifacts", default: "")
  parser.arg("--repeats", type: Int, default: 7)
  parser.arg("--warmup", type: Int, default: 3)
  parser.arg("--dispatch", choices: ["routed", "prepared"], default: "routed")
  args = parser.parse_or_raise
  config = Json.parse(fs.read_bytes(args["config"], limit: 16 * 1024 * 1024).to_str)
  set_threads(config["threads"])
  print "AUDIO_META #{Json.generate({torch_version: version(), threads: num_threads(), interop_threads: num_interop_threads(), device: "cpu", decoder: "CoreAudio/PCM-WAV", libtorch_cpu_path: library_path(), extension_parallel_backend: parallel_backend(), extension_openmp_path: parallel_library_path()})}"
  start = Time.monotonic
  no_grad:
    config["cases"].each |spec|: measure(spec, args["repeats"], args["warmup"], args["artifacts"], args["dispatch"])
  usage = resources()
  print "AUDIO_DONE #{Json.generate({worker_seconds: elapsed(start), peak_rss_bytes: usage[0], user_seconds: usage[1], system_seconds: usage[2]})}"
  0
