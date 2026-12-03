package torchaudio.benchmark

from torch.tensor.factories import arange
from torch.autograd.context import no_grad
from torch.backends import num_threads, version
from torchaudio import read, save, Decoder, Audio, FeaturePlan
from torchaudio.functional import resample
from torchaudio.transforms import Resample, MelSpectrogram, Spectrogram, MFCC, AmplitudeToDB

export main

def measure(name, seconds, &block):
  3.times: block()
  samples = Array.of(9):
    start = Time.monotonic
    value = block()
    elapsed = (Time.monotonic - start).total_nanoseconds.float / 1e9
    [elapsed, value.square.sum.item]
  times = samples.map: $it[0]
  times.sort!
  median = times[4]
  print "#{name}: median_ms=#{median * 1000}, audio_seconds_per_second=#{seconds / median}, checksum=#{samples[0][1]}"

def main():
  print "LibTorch=#{version()}, CPU_threads=#{num_threads()}"
  no_grad:
    samples = (arange(480000, dtype: "float32") * 0.012).sin.reshape([1, -1])
    audio = Audio(samples, 48000)
    save("build/benchmark.wav", samples, 48000, encoding: "PCM_S", bits_per_sample: 16)
    measure("wav_open_decode", 10.0): read("build/benchmark.wav").samples
    decoder = Decoder("build/benchmark.wav")
    try:
      measure("wav_reused_decoder", 10.0):
        decoder.seek!(0)
        decoder.read!
    ensure:
      decoder.close!
    sampler = Resample(orig_freq: 48000, new_freq: 16000)
    measure("resample_functional", 10.0): resample(samples, 48000, 16000)
    measure("resample_cached", 10.0): sampler(samples)
    short = samples.narrow(-1, 0, 480)
    measure("resample_functional_10ms", 0.01): resample(short, 48000, 16000)
    measure("resample_cached_10ms", 0.01): sampler(short)
    spec = Spectrogram(n_fft: 400, hop_length: 160)
    mel = MelSpectrogram(sample_rate: 48000, n_fft: 400, hop_length: 160, n_mels: 80)
    mfcc = MFCC(sample_rate: 48000, melkwargs: {"n_mels": 80})
    measure("spectrogram_cached", 10.0): spec(samples)
    measure("mel_cached", 10.0): mel(samples)
    measure("mfcc_cached", 10.0): mfcc(samples)
    plan = FeaturePlan(sample_rate: 16000, source_rate: 48000)
    plan_sampler = Resample(orig_freq: 48000, new_freq: 16000, dtype: "float32")
    plan_mel = MelSpectrogram(sample_rate: 16000, n_fft: 400, hop_length: 160, n_mels: 80)
    plan_db = AmplitudeToDB(top_db: 80.0)
    measure("pipeline_modules", 10.0):
      input = audio.samples.to(device: "cpu", dtype: "float32").mean(dim: -2, keepdim: true)
      plan_db(plan_mel(plan_sampler(input)))
    measure("feature_plan", 10.0): plan(audio)
  0
