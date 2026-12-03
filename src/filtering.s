package torchaudio.filtering

from torch.tensor.value import Tensor
from torch.tensor.factories import tensor
from torch.nn.functional import cat
from torch.autograd.context import execution_mode
from torchaudio.extended import kernel

export lfilter, filtfilt, biquad, deemphasis, contrast
export lowpass_biquad, highpass_biquad, allpass_biquad, bandpass_biquad, bandreject_biquad
export band_biquad, bass_biquad, treble_biquad, equalizer_biquad, deemph_biquad, riaa_biquad

PI = 3.141592653589793

native def _lfilter(x, a, b, clamp as Bool, batching as Bool, mode as Int) from "sta_audio_lfilter"

def lfilter(waveform, a_coeffs, b_coeffs, clamp: true, batching: true):
  Tensor(_lfilter(waveform._core, a_coeffs._core, b_coeffs._core, clamp, batching, execution_mode()))

def filtfilt(waveform, a_coeffs, b_coeffs, clamp: true):
  forward = lfilter(waveform, a_coeffs, b_coeffs, clamp: false)
  kernel("reverse", [lfilter(kernel("reverse", [forward]), a_coeffs, b_coeffs, clamp:)])

def _coefficient(value, like):
  dtype = like._core.dtype
  device = like._core.device
  if Tensor === value:
    return value if value._core.dtype == dtype and value._core.device == device
    value.to(dtype:, device:)
  else:
    tensor(value, dtype:, device:)

def biquad(waveform, b0, b1, b2, a0, a1, a2):
  denominator = [a0, a1, a2].map: _coefficient($it, waveform).reshape([1])
  numerator = [b0, b1, b2].map: _coefficient($it, waveform).reshape([1])
  lfilter(waveform, cat(denominator), cat(numerator))

def deemphasis(waveform, coeff: 0.97):
  a = tensor([1.0, -coeff], dtype: waveform._core.dtype, device: waveform._core.device)
  b = tensor([1.0, 0.0], dtype: waveform._core.dtype, device: waveform._core.device)
  lfilter(waveform, a, b)

def _frequency(waveform, sample_rate, frequency, quality):
  f = _coefficient(frequency, waveform)
  q = _coefficient(quality, waveform)
  omega = f * (2 * PI) / sample_rate
  (omega, omega.sin / 2 / q)

def lowpass_biquad(waveform, sample_rate, cutoff_freq, Q: 0.707):
  (omega, alpha) = _frequency(waveform, sample_rate, cutoff_freq, Q)
  one = _coefficient(1.0, waveform)
  b0 = (one - omega.cos) / 2
  biquad(waveform, b0, one - omega.cos, b0, alpha + 1, omega.cos * -2, one - alpha)

def highpass_biquad(waveform, sample_rate, cutoff_freq, Q: 0.707):
  (omega, alpha) = _frequency(waveform, sample_rate, cutoff_freq, Q)
  one = _coefficient(1.0, waveform)
  b0 = (omega.cos + 1) / 2
  biquad(waveform, b0, one.neg - omega.cos, b0, alpha + 1, omega.cos * -2, one - alpha)

def allpass_biquad(waveform, sample_rate, central_freq, Q: 0.707):
  (omega, alpha) = _frequency(waveform, sample_rate, central_freq, Q)
  one = _coefficient(1.0, waveform)
  b1 = omega.cos * -2
  biquad(waveform, one - alpha, b1, alpha + 1, alpha + 1, b1, one - alpha)

def bandpass_biquad(waveform, sample_rate, central_freq, Q: 0.707, const_skirt_gain: false):
  (omega, alpha) = _frequency(waveform, sample_rate, central_freq, Q)
  b0 = if const_skirt_gain then omega.sin / 2 else alpha
  biquad(waveform, b0, 0.0, b0.neg, alpha + 1, omega.cos * -2, _coefficient(1.0, waveform) - alpha)

def bandreject_biquad(waveform, sample_rate, central_freq, Q: 0.707):
  (omega, alpha) = _frequency(waveform, sample_rate, central_freq, Q)
  b1 = omega.cos * -2
  biquad(waveform, 1.0, b1, 1.0, alpha + 1, b1, _coefficient(1.0, waveform) - alpha)

def band_biquad(waveform, sample_rate, central_freq, Q: 0.707, noise: false):
  frequency = _coefficient(central_freq, waveform)
  quality = _coefficient(Q, waveform)
  omega = frequency * (2 * PI) / sample_rate
  a2 = ((frequency / quality) * (-2 * PI) / sample_rate).exp
  one = _coefficient(1.0, waveform)
  a1 = a2 * -4 / (a2 + 1) * omega.cos
  b0 = (one - a1 * a1 / (a2 * 4)).sqrt * (one - a2)
  if noise:
    scale = (((a2 + 1) * (a2 + 1) - a1 * a1) * (one - a2) / (a2 + 1)).sqrt / b0
    b0 = scale * b0
  biquad(waveform, b0, 0.0, 0.0, 1.0, a1, a2)

def equalizer_biquad(waveform, sample_rate, center_freq, gain, Q: 0.707):
  (omega, alpha) = _frequency(waveform, sample_rate, center_freq, Q)
  amplitude = (_coefficient(gain, waveform) / 40.0 * Math.log(10.0)).exp
  one = _coefficient(1.0, waveform)
  b1 = omega.cos * -2
  biquad(waveform, alpha * amplitude + 1, b1, one - alpha * amplitude,
    alpha / amplitude + 1, b1, one - alpha / amplitude)

def _shelf(waveform, sample_rate, gain, central_freq, quality, treble):
  (omega, alpha) = _frequency(waveform, sample_rate, central_freq, quality)
  amplitude = (_coefficient(gain, waveform) / 40 * Math.log(10.0)).exp
  one = amplitude.sqrt * 2 * alpha
  two = (amplitude - 1) * omega.cos
  three = (amplitude + 1) * omega.cos
  if treble:
    biquad(waveform, amplitude * (amplitude + 1 + two + one),
      amplitude * -2 * (amplitude - 1 + three), amplitude * (amplitude + 1 + two - one),
      amplitude + 1 - two + one, (amplitude - 1 - three) * 2, amplitude + 1 - two - one)
  else:
    b0 = amplitude * (amplitude + 1 - two + one)
    b1 = amplitude * 2 * (amplitude - 1 - three)
    b2 = amplitude * (amplitude + 1 - two - one)
    a0 = amplitude + 1 + two + one
    a1 = (amplitude - 1 + three) * -2
    a2 = amplitude + 1 + two - one
    biquad(waveform, b0 / a0, b1 / a0, b2 / a0, a0 / a0, a1 / a0, a2 / a0)

def bass_biquad(waveform, sample_rate, gain, central_freq: 100, Q: 0.707):
  _shelf(waveform, sample_rate, gain, central_freq, Q, false)

def treble_biquad(waveform, sample_rate, gain, central_freq: 3000, Q: 0.707):
  _shelf(waveform, sample_rate, gain, central_freq, Q, true)

def deemph_biquad(waveform, sample_rate):
  raise ValueError("sample rate must be 44100 or 48000") unless sample_rate in [44100, 48000]
  (frequency, slope, gain) = if sample_rate == 44100 then (5283, 0.4845, -9.477) else (5356, 0.479, -9.62)
  omega = 2 * PI * frequency / sample_rate
  amplitude = Math.exp(gain / 40.0 * Math.log(10.0))
  alpha = Math.sin(omega) / 2 * Math.sqrt((amplitude + 1 / amplitude) * (1 / slope - 1) + 2)
  one = 2 * Math.sqrt(amplitude) * alpha
  two = (amplitude - 1) * Math.cos(omega)
  three = (amplitude + 1) * Math.cos(omega)
  biquad(waveform, amplitude * (amplitude + 1 + two + one), -2 * amplitude * (amplitude - 1 + three),
    amplitude * (amplitude + 1 + two - one), amplitude + 1 - two + one,
    2 * (amplitude - 1 - three), amplitude + 1 - two - one)

def riaa_biquad(waveform, sample_rate):
  choices = {44100: [-0.2014898, 0.923382, 0.7083149, 0.9924091],
    48000: [-0.1766069, 0.932159, 0.7396325, 0.993133],
    88200: [-0.1168735, 0.9648312, 0.8590646, 0.9964002],
    96000: [-0.1141486, 0.9676817, 0.8699137, 0.9966946]}
  raise ValueError("sample rate must be 44100, 48000, 88200 or 96000") unless choices.has_key?(sample_rate)
  values = choices[sample_rate]
  b1 = -(values[0] + values[1])
  b2 = values[0] * values[1]
  a1 = -(values[2] + values[3])
  a2 = values[2] * values[3]
  omega = 2 * PI * 1000 / sample_rate
  real_b = 1 + b1 * Math.cos(-omega) + b2 * Math.cos(-2 * omega)
  real_a = 1 + a1 * Math.cos(-omega) + a2 * Math.cos(-2 * omega)
  imag_b = b1 * Math.sin(-omega) + b2 * Math.sin(-2 * omega)
  imag_a = a1 * Math.sin(-omega) + a2 * Math.sin(-2 * omega)
  gain = 1 / Math.sqrt((real_b ** 2 + imag_b ** 2) / (real_a ** 2 + imag_a ** 2))
  biquad(waveform, gain, b1 * gain, b2 * gain, 1.0, a1, a2)

def contrast(waveform, enhancement_amount: 75.0):
  raise ValueError("enhancement_amount must be in [0,100]") unless enhancement_amount >= 0 and enhancement_amount <= 100
  phase = waveform * (PI / 2)
  (phase + (phase * 4).sin * (enhancement_amount / 750.0)).sin
