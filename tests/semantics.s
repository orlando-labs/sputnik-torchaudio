package torchaudio.semantics_test

from torch.tensor.factories import tensor, zeros, ones, arange
from torchaudio.functional import hann_window, spectrogram, resample, melscale_fbanks, create_dct
from torchaudio.functional import amplitude_to_DB, compute_deltas, preemphasis, add_noise, gain
from torchaudio.transforms import Spectrogram, InverseSpectrogram, Resample, MelSpectrogram
from torch.autograd.context import no_grad, inference_mode
from torchaudio import Decoder, Audio, FeaturePlan, load, save, info, stream
import torchaudio.legacy as legacy

export main, check, near

def check(value, message): raise ValueError(message) unless value

def near(actual, expected, tolerance, message):
  check(actual.shape == expected.shape, "#{message}: shape")
  error = (actual - expected).abs.sum.item
  check(error <= tolerance, "#{message}: error=#{error}")

# Independent O(N^2) DFT oracle: no FFT/STFT kernel or transform composition.
def dft_power(samples):
  n = samples.count
  powers = Array.of(n // 2 + 1) |bin|:
    (real, imaginary) = (0.0, 0.0)
    n.times |i|:
      phase = 2 * 3.141592653589793 * bin * i / n
      real += samples[i] * Math.cos(phase)
      imaginary -= samples[i] * Math.sin(phase)
    real * real + imaginary * imaginary
  tensor(powers)

# Independent scalar sinc evaluator, including zero-padded boundaries.
def sinc_reference(values, source, target):
  base = Math.min(source, target) * 0.99
  width = Math.ceil(6 * source / base).int
  count = (values.count * target + source - 1) // source
  values_out = Array.of(count) |j|:
    phase = j % target
    offset = j // target * source
    total = 0.0
    (2 * width + source).times |index|:
      source_index = offset + index - width
      if source_index >= 0 and source_index < values.count:
        t = ((index - width) / source.float - phase / target.float) * base
        t = Math.max(-6.0, Math.min(6.0, t))
        window = Math.cos(t * 3.141592653589793 / 12) ** 2
        angle = t * 3.141592653589793
        sinc = if angle == 0 then 1.0 else Math.sin(angle) / angle
        total += values[source_index] * sinc * window * base / source
    total
  tensor(values_out)

def main():
  data = [1.0, -0.5, 0.25, 0.0]
  spec = spectrogram(tensor(data), 0, ones([4]), 4, 4, 4, 2.0, false, center: false)
  near(spec.squeeze(dim: -1), dft_power(data), 1e-5, "DFT oracle")
  signal = [0.0, 0.25, -0.5, 0.75, -1.0, 0.0, 0.5, 0.0]
  near(resample(tensor(signal), 8, 5), sinc_reference(signal, 8, 5), 2e-6, "scalar sinc oracle")
  near(resample(tensor(signal), 8, 16), sinc_reference(signal, 1, 2), 2e-6, "upsampling sinc oracle")
  empty = Resample(orig_freq: 8, new_freq: 5)(zeros([2, 0]))
  check(empty.shape == [2, 0], "empty resample")
  batch = ones([2, 3, 32], requires_grad: true)
  check(Spectrogram(n_fft: 8)(batch).shape == [2, 3, 5, 9], "STFT preserves leading dimensions")
  check(Resample(orig_freq: 32, new_freq: 17)(batch).shape == [2, 3, 17], "resample preserves leading dimensions")
  noncontiguous = (arange(192, dtype: "float64").reshape([2, 3, 32]) / 192).transpose(0, 1)
  for normalization in [false, true, "frame_length"]:
    analysis = Spectrogram(n_fft: 8, hop_length: 2, pad: 3, power: null, normalized: normalization)
    synthesis = InverseSpectrogram(n_fft: 8, hop_length: 2, pad: 3, normalized: normalization)
    analysis.to!(dtype: "float64")
    synthesis.to!(dtype: "float64")
    near(synthesis(analysis(noncontiguous), length: 32), noncontiguous, 1e-12, "batched noncontiguous normalized inverse")
  near(preemphasis(noncontiguous), preemphasis(noncontiguous.copy), 0, "noncontiguous preemphasis")
  empty_readonly = zeros([2, 0]).snapshot
  check(Resample(orig_freq: 8, new_freq: 5)(empty_readonly).readonly?, "empty resample preserves protected alias")
  check(not preemphasis(empty_readonly).readonly?, "empty preemphasis owns copy")
  no_grad:
    check(not Spectrogram(n_fft: 8)(batch).requires_grad?, "DSP no_grad")
  inference_mode:
    check(not Resample(orig_freq: 32, new_freq: 17)(batch).requires_grad?, "DSP inference mode")
  check(Spectrogram(n_fft: 8)(batch).requires_grad?, "DSP restores autograd mode")
  cached = Spectrogram(n_fft: 8, center: false)
  cached.load_state_dict!({"window": ones([8])})
  near(cached(tensor(data + data)), spectrogram(tensor(data + data), 0, ones([8]), 8, 4, 8, 2.0, false, center: false),
    0, "cached options retain live registered window")
  high = Resample(orig_freq: 8, new_freq: 5, dtype: "float64")
  double = tensor(signal, dtype: "float64", requires_grad: true)
  near(high(double), resample(double, 8, 5), 1e-12, "float64 kernel precision")
  high(double).square.sum.backward!
  check(double.grad != null, "float64 backward")
  kaiser = Resample(orig_freq: 8, new_freq: 5, resampling_method: "sinc_interp_kaiser")
  near(kaiser(tensor(signal)), resample(tensor(signal), 8, 5, resampling_method: "sinc_interp_kaiser"), 1e-6, "Kaiser cached semantics")
  mel = MelSpectrogram(sample_rate: 16000, n_fft: 8, n_mels: 3)
  mel.to!(dtype: "float64")
  check(mel(double.reshape([1, 8])).dtype.to_str == "float64", "recursive module placement")
  check(mel.state_dict.count == 2, "window and mel registered as buffers")
  # The first three axes are a channel/frequency/time clip. Separate batch maxima.
  values = tensor([[[[1.0, 0.000001]]], [[[0.01, 0.000001]]]])
  db = amplitude_to_DB(values, 10.0, 1e-10, 0.0, top_db: 20.0)
  near(db, tensor([[[[0.0, -20.0]]], [[[-20.0, -40.0]]]]), 1e-5, "per-batch decibel floor")
  boundary = tensor([[0.01, 0.125, 1.0]], dtype: "float64", requires_grad: true)
  amplitude_to_DB(boundary, 10.0, 0.125, 0.0).sum.backward!
  # Installed Python/LibTorch reference uses a zero clamp gradient at equality.
  near(boundary.grad, tensor([[0.0, 0.0, 10 / Math.log(10.0)]], dtype: "float64"),
    1e-12, "decibel clamp gradient at threshold")
  near(create_dct(2, 2, "ortho"), tensor([[0.70710678, 0.70710678], [0.70710678, -0.70710678]]), 1e-6, "orthonormal DCT")
  filters = melscale_fbanks(5, 0.0, 8000.0, 3, 16000, norm: "slaney", mel_scale: "slaney")
  check(filters.shape == [5, 3] and filters.lt(0).sum.item == 0, "Slaney mel filters")
  near(add_noise(ones([1, 8]), ones([1, 8]), tensor([20.0])), ones([1, 8]) * 1.1, 1e-6, "noise SNR")
  noise_signal = tensor([[1.0, 1.0, 2.0, 2.0]], requires_grad: true)
  # Prefix energy uses lengths, but the scaled noise is added to the whole clip.
  noisy = add_noise(noise_signal, ones([1, 4]), tensor([20.0]), lengths: tensor([2]))
  near(noisy, tensor([[1.1, 1.1, 2.1, 2.1]]), 1e-6, "noise lengths prefix energy")
  noisy.sum.backward!
  near(noise_signal.grad, tensor([[1.2, 1.2, 1.0, 1.0]]), 1e-6, "noise lengths autograd")
  (integer_pcm, rate) = legacy.load("build/roundtrip.wav", normalize: false)
  check(integer_pcm.dtype.to_str == "int16", "legacy integer load")
  save("build/modern.wav", tensor([0.0, 0.5]), 16000, encoding: "PCM_F", bits_per_sample: 64)
  check(info("build/modern.wav").bits_per_sample == 16, "modern save ignores encoding precision and accepts 1D")
  legacy.save("build/legacy.wav", tensor([[0.0, 0.5]]), 16000, encoding: "PCM_F", bits_per_sample: 64)
  check(info("build/legacy.wav").bits_per_sample == 64, "legacy save honors precision")
  decoder = Decoder("build/roundtrip.wav")
  check(decoder.close!, "close decoder")
  check(not decoder.close!, "idempotent close")
  refused = false
  try:
    decoder.read!
  rescue LifetimeError:
    refused = true
  check(refused, "read after close")
  blocks = 0
  stream("build/roundtrip.wav", frames: 2) |chunk|:
    blocks += 1
    break
  check(blocks == 1, "stream early exit")
  refused = false
  try:
    FeaturePlan(source_rate: 48000)(Audio(ones([1, 1000]), 16000))
  rescue ValueError:
    refused = true
  check(refused, "FeaturePlan sample-rate mismatch")
  print "PASS torchaudio semantics + independent DFT/sinc oracles"
  0
