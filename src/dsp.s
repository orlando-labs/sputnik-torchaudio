package torchaudio.dsp

from torch.autograd.context import execution_mode
from torch.tensor.value import Tensor

export spectrum, inverse_spectrum, sinc, project, decibels, deltas, mulaw, emphasis, scale_clip, dct
export sinc_weights, triangles, noise, centroid, amplitudes
export gain, cepstra

native def _spectrum(x, window, options, mode as Int) from "sta_spectrogram"
native def _inverse(x, window, options, length, mode as Int) from "sta_inverse_spectrogram"
native def _sinc(x, weights, width as Int, source as Int, target as Int, mode as Int) from "sta_sinc_apply"
native def _project(x, matrix, mode as Int) from "sta_audio_project"
native def _decibels(x, multiplier, amin, reference, top_db, mode as Int) from "sta_decibels"
native def _deltas(x, win as Int, padding as Str, mode as Int) from "sta_audio_deltas"
native def _mulaw(x, channels, decode as Bool, mode as Int) from "sta_audio_mulaw"
native def _emphasis(x, coeff, mode as Int) from "sta_audio_preemphasis"
native def _clip(x, scale, mode as Int) from "sta_audio_scale_clip"
native def _dct(count as Int, bands as Int, norm, mode as Int) from "sta_audio_dct"
native def _weights(options, mode as Int) from "sta_sinc_weights"
native def _triangles(points, frequencies as Int, count as Int, rate as Int, mode as Int) from "sta_audio_triangles"
native def _noise(x, noise, snr, lengths, mode as Int) from "sta_audio_noise"
native def _centroid(spec, rate as Int, mode as Int) from "sta_audio_centroid"
native def _amplitudes(x, ref, power, mode as Int) from "sta_audio_amplitudes"
native def _gain(x, db, mode as Int) from "sta_audio_gain"
native def _cepstra(mel, matrix, log_mels as Bool, mode as Int) from "sta_audio_cepstra"

def spectrum(x, window, options): Tensor(_spectrum(x._core, window._core, options, execution_mode()))

def inverse_spectrum(x, window, options, length):
  Tensor(_inverse(x._core, window._core, options, length, execution_mode()))

def sinc(x, weights, width, source, target):
  Tensor(_sinc(x._core, weights._core, width, source, target, execution_mode()))

def project(x, matrix): Tensor(_project(x._core, matrix._core, execution_mode()))

def decibels(x, multiplier, amin, reference, top_db):
  Tensor(_decibels(x._core, multiplier, amin, reference, top_db, execution_mode()))

def deltas(x, win, padding): Tensor(_deltas(x._core, win, padding, execution_mode()))

def mulaw(x, channels, decode): Tensor(_mulaw(x._core, channels, decode, execution_mode()))

def emphasis(x, coeff): Tensor(_emphasis(x._core, coeff, execution_mode()))

def scale_clip(x, scale): Tensor(_clip(x._core, scale, execution_mode()))

def dct(count, bands, norm): Tensor(_dct(count, bands, norm, execution_mode()))

def sinc_weights(options): Tensor(_weights(options, execution_mode()))

def triangles(points, frequencies, count, rate):
  Tensor(_triangles(points._core, frequencies, count, rate, execution_mode()))

def noise(x, background, snr, lengths):
  raw_lengths = if lengths == null then null else lengths._core
  Tensor(_noise(x._core, background._core, snr._core, raw_lengths, execution_mode()))

def centroid(spec, rate): Tensor(_centroid(spec._core, rate, execution_mode()))

def amplitudes(x, ref, power): Tensor(_amplitudes(x._core, ref, power, execution_mode()))

def gain(x, db): Tensor(_gain(x._core, db, execution_mode()))

def cepstra(mel, matrix, log_mels): Tensor(_cepstra(mel._core, matrix._core, log_mels, execution_mode()))
