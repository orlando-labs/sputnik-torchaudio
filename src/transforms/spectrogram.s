package torchaudio.transforms.spectrogram

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.core import hann_window
from torchaudio.dsp import spectrum

export Spectrogram

class Spectrogram < AudioModule:
  attr n_fft
  attr win_length
  attr hop_length
  attr window

  def init(*args, **kwargs):
    (n_fft, win_length, hop_length, pad, window_fn, power, normalized, wkwargs, center, pad_mode, onesided, return_complex) = bind(args, kwargs,
      ["n_fft", "win_length", "hop_length", "pad", "window_fn", "power", "normalized", "wkwargs",
        "center", "pad_mode", "onesided", "return_complex"],
      {"n_fft": 400, "win_length": null, "hop_length": null, "pad": 0, "window_fn": null, "power":
        2.0, "normalized": false, "wkwargs": null, "center": true, "pad_mode": "reflect",
        "onesided": true, "return_complex": null})
    _initialize_registry!
    @n_fft = n_fft
    @win_length = if win_length == null then n_fft else win_length
    @hop_length = if hop_length == null then @win_length // 2 else hop_length
    @pad = pad
    @power = power
    @normalized = normalized
    @center = center
    @pad_mode = pad_mode
    @onesided = onesided
    @options = [@n_fft, @hop_length, @win_length, pad, power, normalized, center, pad_mode.str, onesided]
    options = if wkwargs == null then {} else wkwargs
    @window = if (&window_fn) == null then hann_window(@win_length, **options) else window_fn(@win_length, **options)
    register_buffer!("window", @window)

  def forward(waveform):
    spectrum(waveform, @window, @options)

  def _place!(device, dtype):
    @window = @window.to(device:, dtype:)
    @buffers["window"] = @window
