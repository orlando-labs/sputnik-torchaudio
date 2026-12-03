package torchaudio.compliance.kaldi

from torch.tensor.factories import tensor, zeros, ones, empty, arange
from torch.nn.functional import cat
from torch.fft import rfft
from torchaudio.core import kernel, pad, where, hann_window, hamming_window
from torchaudio.extended import kernel as extra
from torchaudio.functional import create_dct
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export get_mel_banks, inverse_mel_scale, inverse_mel_scale_scalar, mel_scale, mel_scale_scalar
export spectrogram, fbank, mfcc, vtln_warp_freq, vtln_warp_mel_freq

HAMMING = "hamming"
HANNING = "hanning"
POVEY = "povey"
RECTANGULAR = "rectangular"
BLACKMAN = "blackman"
WINDOWS = [HAMMING, HANNING, POVEY, RECTANGULAR, BLACKMAN]
EPSILON = tensor(1.1920928955078125e-7)
MILLISECONDS_TO_SECONDS = 0.001

native def _window_kernel(core, options, mode as Int) from "sta_audio_kaldi_window"

def _constant(value, like): tensor(value, dtype: like._core.dtype, device: like._core.device)

def _maximum(x, y): kernel("maximum", [x, y])

def _minimum(x, y): kernel("minimum", [x, y])

def _epsilon(like): _constant(1.1920928955078125e-7, like)

def _next_power_of_two(size):
  result = 1
  while result < size:
    result = result * 2
  result

def _properties(waveform, channel, sample_frequency, frame_shift, frame_length,
    round_to_power_of_two, preemphasis_coefficient):
  channel = Math.max(channel, 0)
  raise ValueError("Invalid channel for waveform") unless channel < waveform.shape[0]
  waveform = waveform.select(0, channel)
  shift = Math.floor(sample_frequency * frame_shift * 0.001).int
  size = Math.floor(sample_frequency * frame_length * 0.001).int
  padded = if round_to_power_of_two then _next_power_of_two(size) else size
  raise ValueError("choose a window size within [2, waveform length]") unless size >= 2 and size <= waveform.numel
  raise ValueError("window_shift must be greater than zero") unless shift > 0
  raise ValueError("padded window size must be divisible by two") unless padded % 2 == 0
  raise ValueError("preemphasis_coefficient must be between 0 and 1") unless preemphasis_coefficient >= 0 and preemphasis_coefficient <= 1
  raise ValueError("sample_frequency must be greater than zero") unless sample_frequency > 0
  (waveform, shift, size, padded)

def _frames(waveform, size, shift, snip_edges):
  count = waveform.numel
  return waveform.unfold(0, size, shift) if snip_edges
  reversed = extra("reverse", [waveform])
  frames = (count + shift // 2) // shift
  padding = size // 2 - shift // 2
  reflected = null
  if padding > 0:
    left = reversed.narrow(0, Math.max(0, count - padding), Math.min(padding, count))
    reflected = cat([left, waveform, reversed])
  else:
    reflected = cat([waveform.narrow(0, -padding, count + padding), reversed])
  reflected.unfold(0, size, shift).narrow(0, 0, frames)

def _window_function(kind, size, blackman_coeff, waveform):
  dtype = waveform._core.dtype
  device = waveform._core.device
  return hann_window(size, periodic: false, dtype:, device:) if kind == HANNING
  return hamming_window(size, periodic: false, dtype:, device:) if kind == HAMMING
  return hann_window(size, periodic: false, dtype:, device:).pow(0.85) if kind == POVEY
  return ones([size], dtype:, device:) if kind == RECTANGULAR
  if kind == BLACKMAN:
    phase = arange(size, dtype:, device:) * (2 * Math.PI / (size - 1))
    return phase.cos * -0.5 + blackman_coeff + (phase * 2).cos * (0.5 - blackman_coeff)
  raise ValueError("Invalid window type #{kind}")

def _log_energy(frames, energy_floor):
  result = _maximum(frames.square.sum(dim: 1), _epsilon(frames)).log
  return result if energy_floor == 0.0
  _maximum(result, _constant(Math.log(energy_floor), frames))

def _window(waveform, padded, size, shift, kind, blackman_coeff, snip_edges,
    raw_energy, energy_floor, dither, remove_dc_offset, preemphasis_coefficient):
  pair = _window_kernel(waveform._core, [padded, size, shift, kind, blackman_coeff,
    snip_edges, raw_energy, energy_floor, dither, remove_dc_offset, preemphasis_coefficient], execution_mode())
  (Tensor(pair[0]), Tensor(pair[1]))

def _subtract_mean(features, subtract_mean):
  if subtract_mean then features - features.mean(dim: 0, keepdim: true) else features

def inverse_mel_scale_scalar(mel_freq): 700.0 * (Math.exp(mel_freq / 1127.0) - 1.0)

def inverse_mel_scale(mel_freq): ((mel_freq / 1127.0).exp - 1.0) * 700.0

def mel_scale_scalar(freq): 1127.0 * Math.log(1.0 + freq / 700.0)

def mel_scale(freq): (freq / 700.0 + 1.0).log * 1127.0

def vtln_warp_freq(vtln_low_cutoff, vtln_high_cutoff, low_freq, high_freq, vtln_warp_factor, freq):
  raise ValueError("vtln_low must be higher than low_freq") unless vtln_low_cutoff > low_freq
  raise ValueError("vtln_high must be lower than high_freq") unless vtln_high_cutoff < high_freq
  low = vtln_low_cutoff * Math.max(1.0, vtln_warp_factor)
  high = vtln_high_cutoff * Math.min(1.0, vtln_warp_factor)
  scale = 1.0 / vtln_warp_factor
  raise ValueError("invalid VTLN inflection points") unless low > low_freq and high < high_freq
  left = (scale * low - low_freq) / (low - low_freq)
  right = (high_freq - scale * high) / (high_freq - high)
  result = where(freq.lt(high), freq * scale, (freq - high_freq) * right + high_freq)
  result = where(freq.lt(low), (freq - low_freq) * left + low_freq, result)
  result = where(freq.lt(low_freq), freq, result)
  where(freq.gt(high_freq), freq, result)

def vtln_warp_mel_freq(vtln_low_cutoff, vtln_high_cutoff, low_freq, high_freq, vtln_warp_factor, mel_freq):
  mel_scale(vtln_warp_freq(vtln_low_cutoff, vtln_high_cutoff, low_freq, high_freq,
    vtln_warp_factor, inverse_mel_scale(mel_freq)))

def get_mel_banks(num_bins, window_length_padded, sample_freq, low_freq, high_freq,
    vtln_low, vtln_high, vtln_warp_factor):
  raise ValueError("Must have at least 3 mel bins") unless num_bins > 3
  raise ValueError("FFT size must be even") unless window_length_padded % 2 == 0
  nyquist = sample_freq * 0.5
  high_freq = high_freq + nyquist if high_freq <= 0.0
  raise ValueError("Bad mel frequency range") unless low_freq >= 0 and low_freq < nyquist and high_freq > low_freq and high_freq <= nyquist
  vtln_high = vtln_high + nyquist if vtln_high < 0.0
  if vtln_warp_factor != 1.0:
    raise ValueError("Bad VTLN frequency range") unless vtln_low > low_freq and vtln_low < high_freq and vtln_high > 0 and vtln_high < high_freq and vtln_low < vtln_high
  low_mel = mel_scale_scalar(low_freq)
  delta = (mel_scale_scalar(high_freq) - low_mel) / (num_bins + 1)
  bins = arange(num_bins).unsqueeze(1)
  left = bins * delta + low_mel
  center = (bins + 1.0) * delta + low_mel
  right = (bins + 2.0) * delta + low_mel
  if vtln_warp_factor != 1.0:
    left = vtln_warp_mel_freq(vtln_low, vtln_high, low_freq, high_freq, vtln_warp_factor, left)
    center = vtln_warp_mel_freq(vtln_low, vtln_high, low_freq, high_freq, vtln_warp_factor, center)
    right = vtln_warp_mel_freq(vtln_low, vtln_high, low_freq, high_freq, vtln_warp_factor, right)
  frequencies = mel_scale(arange(window_length_padded // 2) * (sample_freq.float / window_length_padded)).unsqueeze(0)
  up = (frequencies - left) / (center - left)
  down = (right - frequencies) / (right - center)
  weights = null
  if vtln_warp_factor == 1.0:
    weights = _maximum(zeros([1]), _minimum(up, down))
  else:
    zero = zeros(up.shape)
    weights = where(frequencies.lt(right), down, zero)
    weights = where(frequencies.gt(center), weights, zero)
    rising = where(frequencies.le(center), up, weights)
    weights = where(frequencies.gt(left), rising, weights)
  (weights, inverse_mel_scale(center))

def spectrogram(waveform, blackman_coeff: 0.42, channel: -1, dither: 0.0,
    energy_floor: 1.0, frame_length: 25.0, frame_shift: 10.0, min_duration: 0.0,
    preemphasis_coefficient: 0.97, raw_energy: true, remove_dc_offset: true,
    round_to_power_of_two: true, sample_frequency: 16000.0, snip_edges: true,
    subtract_mean: false, window_type: POVEY):
  (waveform, shift, size, padded) = _properties(waveform, channel, sample_frequency,
    frame_shift, frame_length, round_to_power_of_two, preemphasis_coefficient)
  # Upstream spectrogram returns a default CPU float32 empty tensor here;
  # fbank deliberately retains the input placement in its corresponding path.
  return empty([0]) if waveform.numel < min_duration * sample_frequency
  (frames, energy) = _window(waveform, padded, size, shift, window_type, blackman_coeff,
    snip_edges, raw_energy, energy_floor, dither, remove_dc_offset, preemphasis_coefficient)
  powers = _maximum(rfft(frames).abs.pow(2.0), _epsilon(frames)).log
  features = cat([energy.unsqueeze(1), powers.narrow(1, 1, powers.shape[1] - 1)], dim: 1)
  _subtract_mean(features, subtract_mean)

def fbank(waveform, blackman_coeff: 0.42, channel: -1, dither: 0.0,
    energy_floor: 1.0, frame_length: 25.0, frame_shift: 10.0, high_freq: 0.0,
    htk_compat: false, low_freq: 20.0, min_duration: 0.0, num_mel_bins: 23,
    preemphasis_coefficient: 0.97, raw_energy: true, remove_dc_offset: true,
    round_to_power_of_two: true, sample_frequency: 16000.0, snip_edges: true,
    subtract_mean: false, use_energy: false, use_log_fbank: true, use_power: true,
    vtln_high: -500.0, vtln_low: 100.0, vtln_warp: 1.0, window_type: POVEY):
  (waveform, shift, size, padded) = _properties(waveform, channel, sample_frequency,
    frame_shift, frame_length, round_to_power_of_two, preemphasis_coefficient)
  return empty([0], dtype: waveform._core.dtype, device: waveform._core.device) if waveform.numel < min_duration * sample_frequency
  (frames, energy) = _window(waveform, padded, size, shift, window_type, blackman_coeff,
    snip_edges, raw_energy, energy_floor, dither, remove_dc_offset, preemphasis_coefficient)
  spectrum = rfft(frames).abs
  spectrum = spectrum.pow(2.0) if use_power
  (weights, centers) = get_mel_banks(num_mel_bins, padded, sample_frequency, low_freq,
    high_freq, vtln_low, vtln_high, vtln_warp)
  weights = pad(weights.to(device: waveform._core.device, dtype: waveform._core.dtype), [0, 1])
  features = spectrum.matmul(weights.transpose(0, 1))
  features = _maximum(features, _epsilon(features)).log if use_log_fbank
  if use_energy:
    parts = if htk_compat then [features, energy.unsqueeze(1)] else [energy.unsqueeze(1), features]
    features = cat(parts, dim: 1)
  _subtract_mean(features, subtract_mean)

def mfcc(waveform, blackman_coeff: 0.42, cepstral_lifter: 22.0, channel: -1,
    dither: 0.0, energy_floor: 1.0, frame_length: 25.0, frame_shift: 10.0,
    high_freq: 0.0, htk_compat: false, low_freq: 20.0, num_ceps: 13,
    min_duration: 0.0, num_mel_bins: 23, preemphasis_coefficient: 0.97,
    raw_energy: true, remove_dc_offset: true, round_to_power_of_two: true,
    sample_frequency: 16000.0, snip_edges: true, subtract_mean: false,
    use_energy: false, vtln_high: -500.0, vtln_low: 100.0, vtln_warp: 1.0,
    window_type: POVEY):
  raise ValueError("num_ceps cannot be larger than num_mel_bins") unless num_ceps <= num_mel_bins
  features = fbank(waveform, blackman_coeff:, channel:, dither:, energy_floor:,
    frame_length:, frame_shift:, high_freq:, htk_compat:, low_freq:, min_duration:,
    num_mel_bins:, preemphasis_coefficient:, raw_energy:, remove_dc_offset:,
    round_to_power_of_two:, sample_frequency:, snip_edges:, use_energy:,
    vtln_high:, vtln_low:, vtln_warp:, window_type:)
  energy = null
  if use_energy:
    energy_index = if htk_compat then num_mel_bins else 0
    energy = features.select(1, energy_index).unsqueeze(1)
    features = features.narrow(1, if htk_compat then 0 else 1, num_mel_bins)
  matrix = create_dct(num_mel_bins, num_mel_bins, "ortho").narrow(1, 0, num_ceps)
  matrix.narrow(1, 0, 1).fill!(Math.sqrt(1.0 / num_mel_bins))
  features = features.matmul(matrix.to(device: waveform._core.device, dtype: waveform._core.dtype))
  if cepstral_lifter != 0.0:
    lifter = (arange(num_ceps) * Math.PI / cepstral_lifter).sin * (0.5 * cepstral_lifter) + 1.0
    features = features * lifter.to(device: waveform._core.device, dtype: waveform._core.dtype).unsqueeze(0)
  features = cat([energy, features.narrow(1, 1, num_ceps - 1)], dim: 1) if use_energy
  if htk_compat:
    first = features.narrow(1, 0, 1)
    first = first * Math.sqrt(2.0) unless use_energy
    features = cat([features.narrow(1, 1, num_ceps - 1), first], dim: 1)
  _subtract_mean(features, subtract_mean)
