package torchaudio.extended

from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export kernel, convolve, fftconvolve, phase_vocoder, sliding_window_cmn
export mask_along_axis, mask_along_axis_iid

native def _extended(op as Str, inputs, options, mode as Int) from "sta_audio_extended"

def kernel(op, inputs, options = []):
  handles = inputs.map: $it._core
  Tensor(_extended(op, handles, options, execution_mode()))

def convolve(x, y, mode: "full"): kernel("convolve", [x, y], [mode])

def fftconvolve(x, y, mode: "full"): kernel("fftconvolve", [x, y], [mode])

def phase_vocoder(complex_specgrams, rate, phase_advance):
  return complex_specgrams if rate == 1.0
  kernel("phase_vocoder", [complex_specgrams, phase_advance], [rate])

def sliding_window_cmn(specgram, cmn_window: 600, min_cmn_window: 100, center: false, norm_vars: false):
  kernel("cmn", [specgram], [cmn_window, min_cmn_window, center, norm_vars])

def mask_along_axis(specgram, mask_param, mask_value, axis, p: 1.0):
  _mask(specgram, mask_param, mask_value, axis, p, false)

def mask_along_axis_iid(specgrams, mask_param, mask_value, axis, p: 1.0):
  _mask(specgrams, mask_param, mask_value, axis, p, true)

def _mask(specgram, mask_param, mask_value, axis, p, iid):
  is_tensor = Tensor === mask_value
  inputs = if is_tensor then [specgram, mask_value] else [specgram]
  value = if is_tensor then 0.0 else mask_value
  kernel("mask", inputs, [mask_param, value, axis, p, iid, is_tensor])
