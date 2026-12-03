package torchaudio.core_test

from torch.tensor.factories import tensor, arange, ones, zeros
from torch.autograd.context import no_grad
from torchaudio import load, save, info, read, stream, Decoder, Audio, FeaturePlan
from torchaudio.transforms import Spectrogram, InverseSpectrogram, MelScale, MelSpectrogram
from torchaudio.transforms import Resample, AmplitudeToDB, MFCC, MuLawEncoding, MuLawDecoding
from torchaudio.functional import hann_window, spectrogram, resample, compute_deltas, preemphasis

export main

def check(value, message): raise ValueError(message) unless value

def near(actual, expected, tolerance, message):
  error = (actual - expected).abs.sum.item
  check(error <= tolerance, "#{message}: error=#{error}")

def main():
  x = tensor([[0.0, 0.25, -0.5, 0.75, -1.0, 0.0, 0.5, 0.0]], requires_grad: true)
  print "CHECK stft"
  window = hann_window(4)
  spec = Spectrogram(n_fft: 4, hop_length: 2, power: null)
  values = spec(x)
  check(values.shape == [1, 3, 5], "complex spectrogram shape")
  restored = InverseSpectrogram(n_fft: 4, hop_length: 2)(values, length: 8)
  near(restored, x, 1e-6, "STFT round trip")
  values.abs.square.sum.backward!
  check(x.grad != null, "spectrogram autograd")
  near(Spectrogram(n_fft: 4, hop_length: 2, normalized: true)(x), values.abs.square / window.square.sum, 1e-5, "window normalization")
  print "CHECK resample"
  identity = Resample(orig_freq: 8, new_freq: 8)(x)
  near(identity, x, 0, "identity sample rate")
  resampled = Resample(orig_freq: 8, new_freq: 5)(x)
  check(resampled.shape == [1, 5], "resample ceil length")
  near(resampled, resample(x, 8, 5), 1e-6, "cached versus functional resample")
  resampled.square.sum.backward!
  check(x.grad != null, "resample autograd")
  print "CHECK features"
  check(MelSpectrogram(sample_rate: 16, n_fft: 4, n_mels: 2)(x).shape == [1, 2, 5], "mel shape")
  check(MFCC(sample_rate: 16, n_mfcc: 2, melkwargs: {"n_fft": 4, "n_mels": 2})(x).shape == [1, 2, 5], "MFCC shape")
  db = AmplitudeToDB(top_db: 20.0)(tensor([[1.0, 0.01, 0.00001]]))
  near(db, tensor([[0.0, -20.0, -20.0]]), 1e-5, "decibel clipping")
  near(compute_deltas(tensor([[0.0, 1.0, 2.0, 3.0, 4.0]]), win_length: 3), tensor([[0.5, 1.0, 1.0, 1.0, 0.5]]), 1e-6, "delta edges")
  near(preemphasis(tensor([[1.0, 2.0, 3.0]]), coeff: 0.5), tensor([[1.0, 1.5, 2.0]]), 0, "preemphasis")
  codes = MuLawEncoding()(tensor([-1.0, 0.0, 1.0]))
  check(codes.to_a == [0, 128, 255], "mu law codes")
  near(MuLawDecoding()(codes), tensor([-1.0, 0.00008621, 1.0]), 1e-5, "mu law decode")
  print "CHECK io"
  no_grad:
    save("build/roundtrip.wav", x, 16000, encoding: "PCM_S", bits_per_sample: 16)
    metadata = info("build/roundtrip.wav")
    check(metadata.sample_rate == 16000 and metadata.num_frames == 8 and metadata.num_channels == 1, "WAV metadata")
    (loaded, rate) = load("build/roundtrip.wav", normalize: false)
    check(rate == 16000 and loaded.dtype.to_str == "float32", "load >=2.9 always float32")
    near(loaded, x, 1e-5, "WAV PCM16 round trip")
    (partial, rate) = load("build/roundtrip.wav", frame_offset: 2, num_frames: 3, channels_first: false)
    near(partial, x.narrow(-1, 2, 3).transpose(0, 1), 1e-5, "partial read with channels last")
    raw = Decoder("build/roundtrip.wav")
    check(raw.read!(normalize: false).dtype.to_str == "int16", "extended integer decode")
    raw.close!
    total = 0
    stream("build/roundtrip.wav", frames: 3) |audio|: total += audio.frames
    check(total == 8, "bounded stream includes tail")
    audio = read("build/roundtrip.wav")
    check(audio.frames == 8 and audio.sample_rate == 16000, "Audio metadata")
    plan = FeaturePlan(sample_rate: 16000, n_fft: 4, hop_length: 2, n_mels: 2)
    check(plan(audio).shape == [1, 2, 5], "feature plan")
  print "PASS torchaudio core"
  0
