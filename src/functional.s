package torchaudio.functional

from torch.tensor.factories import linspace
from torchaudio.core import where
import torchaudio.dsp as dsp
from torchaudio.core import kernel, hann_window, hamming_window, floating!, positive_rate!
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export spectrogram, inverse_spectrogram, resample, amplitude_to_DB, DB_to_amplitude
export melscale_fbanks, linear_fbanks, create_dct, compute_deltas, mu_law_encoding, mu_law_decoding
export preemphasis, gain, add_noise, spectral_centroid
export hann_window, hamming_window
export sinc_kernel, apply_sinc, hz_to_mel, mel_to_hz

native def _gain(x, db, mode as Int) from "sta_audio_gain"

def spectrogram(waveform, pad, window, n_fft, hop_length, win_length, power, normalized,
    center: true, pad_mode: "reflect", onesided: true, return_complex: null):
  dsp.spectrum(waveform, window, [n_fft, hop_length, win_length, pad, power,
    normalized, center, pad_mode.str, onesided])

def inverse_spectrogram(spec, length, pad, window, n_fft, hop_length, win_length, normalized,
    center: true, pad_mode: "reflect", onesided: true):
  dsp.inverse_spectrum(spec, window,
    [n_fft, hop_length, win_length, pad, normalized, center, onesided], length)

def _gcd(a, b):
  while b != 0:
    remainder = a % b
    a = b
    b = remainder
  a

def sinc_kernel(orig_freq, new_freq, lowpass_filter_width: 6, rolloff: 0.99,
    resampling_method: "sinc_interp_hann", beta: null, dtype: "float64", device: "cpu"):
  positive_rate!(orig_freq)
  positive_rate!(new_freq)
  raise ValueError("lowpass_filter_width must be positive") unless Int === lowpass_filter_width and lowpass_filter_width > 0
  raise ValueError("rolloff must be in (0, 1]") unless rolloff > 0 and rolloff <= 1
  raise ValueError("unsupported resampling_method") unless resampling_method in ["sinc_interp_hann", "sinc_interp_kaiser"]
  divisor = _gcd(orig_freq, new_freq)
  (source, target) = (orig_freq // divisor, new_freq // divisor)
  base = Math.min(source, target) * rolloff
  width = Math.ceil(lowpass_filter_width * source / base).int
  weights = dsp.sinc_weights([source, target, base, width, lowpass_filter_width,
    beta, resampling_method == "sinc_interp_kaiser", dtype.to_str, device.to_str])
  [weights, width, source, target]

def apply_sinc(waveform, weights, width, source, target):
  dsp.sinc(waveform, weights, width, source, target)

def resample(waveform, orig_freq, new_freq, lowpass_filter_width: 6, rolloff: 0.99,
    resampling_method: "sinc_interp_hann", beta: null):
  positive_rate!(orig_freq)
  positive_rate!(new_freq)
  return waveform if orig_freq == new_freq
  floating!(waveform)
  parameters = sinc_kernel(orig_freq, new_freq, lowpass_filter_width:, rolloff:,
    resampling_method:, beta:, dtype: waveform._core.dtype, device: waveform._core.device)
  apply_sinc(waveform, parameters[0], parameters[1], parameters[2], parameters[3])

def amplitude_to_DB(x, multiplier, amin, db_multiplier, top_db: null):
  dsp.decibels(x, multiplier, amin, db_multiplier, top_db)

def DB_to_amplitude(x, ref, power): dsp.amplitudes(x, ref, power)

def hz_to_mel(freq, mel_scale):
  return 2595.0 * Math.log(1 + freq / 700.0) / Math.log(10.0) if mel_scale == "htk"
  raise ValueError("mel_scale must be htk or slaney") unless mel_scale == "slaney"
  if freq < 1000 then freq / (200.0 / 3) else 15 + Math.log(freq / 1000.0) / (Math.log(6.4) / 27)

def mel_to_hz(mels, mel_scale):
  return (kernel("pow_base", [mels / 2595.0], [10.0]) - 1) * 700 if mel_scale == "htk"
  raise ValueError("mel_scale must be htk or slaney") unless mel_scale == "slaney"
  where(mels.ge(15), ((mels - 15) * (Math.log(6.4) / 27)).exp * 1000, mels * (200.0 / 3))

def _triangles(n_freqs, points, count, sample_rate):
  dsp.triangles(points, n_freqs, count, sample_rate)

def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm: null, mel_scale: "htk"):
  positive_rate!(sample_rate)
  raise ValueError("invalid mel filter dimensions or frequency range") unless n_freqs > 0 and n_mels > 0 and f_min >= 0 and f_max > f_min
  raise ValueError("norm must be null or slaney") unless norm == null or norm == "slaney"
  points = mel_to_hz(linspace(hz_to_mel(f_min, mel_scale), hz_to_mel(f_max, mel_scale), steps: n_mels + 2), mel_scale)
  filters = _triangles(n_freqs, points, n_mels, sample_rate)
  if norm == "slaney":
    filters = filters * ((points.narrow(0, 2, n_mels) - points.narrow(0, 0, n_mels)).pow(-1) * 2).unsqueeze(0)
  filters

def linear_fbanks(n_freqs, f_min, f_max, n_filter, sample_rate):
  raise ValueError("invalid linear filter dimensions") unless n_freqs > 0 and n_filter > 0 and f_max > f_min
  _triangles(n_freqs, linspace(f_min, f_max, steps: n_filter + 2), n_filter, sample_rate)

def create_dct(n_mfcc, n_mels, norm): dsp.dct(n_mfcc, n_mels, norm)

def compute_deltas(specgram, win_length: 5, mode: "replicate"):
  dsp.deltas(specgram, win_length, mode.str)

def mu_law_encoding(x, quantization_channels): dsp.mulaw(x, quantization_channels, false)

def mu_law_decoding(x, quantization_channels): dsp.mulaw(x, quantization_channels, true)

def preemphasis(waveform, coeff: 0.97): dsp.emphasis(waveform, coeff)

def gain(waveform, gain_db: 1.0):
  return waveform if gain_db == 0
  Tensor(_gain(waveform._core, gain_db, execution_mode()))

def add_noise(waveform, noise, snr, lengths: null):
  dsp.noise(waveform, noise, snr, lengths)

def spectral_centroid(waveform, sample_rate, pad, window, n_fft, hop_length, win_length):
  spec = spectrogram(waveform, pad, window, n_fft, hop_length, win_length, 1.0, false)
  dsp.centroid(spec, sample_rate)

# Append to torchaudio.functional; no dependency cycle with torchaudio.extended.
from torchaudio.extended import convolve, fftconvolve, phase_vocoder, sliding_window_cmn
from torchaudio.extended import mask_along_axis, mask_along_axis_iid
import torchaudio.extended as extra

export convolve, fftconvolve, phase_vocoder, sliding_window_cmn
export mask_along_axis, mask_along_axis_iid, speed, griffinlim

from torchaudio.filtering import lfilter, filtfilt, biquad, deemphasis, contrast
from torchaudio.filtering import lowpass_biquad, highpass_biquad, allpass_biquad, bandpass_biquad, bandreject_biquad
from torchaudio.filtering import band_biquad, bass_biquad, treble_biquad, equalizer_biquad, deemph_biquad, riaa_biquad
export lfilter, filtfilt, biquad, deemphasis, contrast
export lowpass_biquad, highpass_biquad, allpass_biquad, bandpass_biquad, bandreject_biquad
export band_biquad, bass_biquad, treble_biquad, equalizer_biquad, deemph_biquad, riaa_biquad

def speed(waveform, orig_freq, factor, lengths: null):
  positive_rate!(orig_freq)
  raise ValueError("speed factor must be positive") unless factor > 0
  source = Math.floor(factor * orig_freq).int
  positive_rate!(source)
  divisor = _gcd(source, orig_freq)
  source = source // divisor
  target = orig_freq // divisor
  out_lengths = if lengths == null then null else extra.kernel("speed_lengths", [lengths], [target, source])
  (resample(waveform, source, target), out_lengths)

def griffinlim(specgram, window, n_fft, hop_length, win_length, power, n_iter, momentum,
    length, rand_init):
  raise ValueError("momentum must be in [0,1)") unless momentum >= 0 and momentum < 1
  coefficient = momentum / (1 + momentum)
  magnitudes = specgram ** (1.0 / power)
  angles = extra.kernel("phase_init", [magnitudes], [rand_init])
  previous = 0.0
  n_iter.times:
    waveform = inverse_spectrogram(magnitudes * angles, length, 0, window,
      n_fft, hop_length, win_length, false)
    rebuilt = spectrogram(waveform, 0, window, n_fft, hop_length, win_length, null, false)
    angles = rebuilt
    angles = angles - previous * coefficient if momentum != 0
    angles = angles / (angles.abs + 1e-16)
    previous = rebuilt
  inverse_spectrogram(magnitudes * angles, length, 0, window, n_fft, hop_length, win_length, false)

from torchaudio.beamforming import psd, rtf_evd, rtf_power, mvdr_weights_souden, mvdr_weights_rtf, apply_beamforming
export psd, rtf_evd, rtf_power, mvdr_weights_souden, mvdr_weights_rtf, apply_beamforming

from torchaudio.analysis import loudness, detect_pitch_frequency, frechet_distance
from torchaudio.analysis import kernel as analysis_kernel
from torchaudio.alignment import edit_distance, merge_tokens, TokenSpan
from torchaudio.effects import dcshift, dither, overdrive, phaser, flanger
export loudness, detect_pitch_frequency, frechet_distance, pitch_shift
export edit_distance, merge_tokens, TokenSpan, dcshift, dither, overdrive, phaser, flanger

from torchaudio.sequence import rnnt_loss, forced_align
export rnnt_loss, forced_align

from torchaudio.vad import vad
export vad

def pitch_shift(waveform, sample_rate, n_steps, bins_per_octave: 12, n_fft: 512,
    win_length: null, hop_length: null, window: null):
  win = if win_length == null then n_fft else win_length
  hop = if hop_length == null then n_fft // 4 else hop_length
  device = waveform._core.device
  window = hann_window(win, device:) if window == null
  rate = 2.0 ** (-n_steps.float / bins_per_octave)
  shape = waveform.shape
  input = waveform.reshape([-1, shape[-1]])
  spectrum = spectrogram(input, 0, window, n_fft, hop, win, null, false)
  phase_advance = linspace(0, 3.141592653589793 * hop, steps: spectrum.shape[-2], device:).unsqueeze(-1)
  stretched = phase_vocoder(spectrum, rate, phase_advance)
  exact_length = shape[-1] / rate
  length = Math.floor(exact_length).int
  fraction = exact_length - length
  length += 1 if fraction > 0.5 or (fraction == 0.5 and length % 2 == 1)
  signal = inverse_spectrogram(stretched, length, 0, window, n_fft, hop, win, false)
  shifted = resample(signal, Math.floor(sample_rate / rate).int, sample_rate)
  analysis_kernel("fix_length", [shifted], [shape[-1]]).reshape(shape)
