package torchaudio.transforms.inverse_spectrogram

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.core import hann_window
from torchaudio.dsp import inverse_spectrum

export InverseSpectrogram

class InverseSpectrogram < AudioModule:
  def init(*args, **kwargs):
    (n_fft, win_length, hop_length, pad, window_fn, normalized, wkwargs, center, pad_mode, onesided) = bind(args, kwargs,
      ["n_fft", "win_length", "hop_length", "pad", "window_fn", "normalized", "wkwargs", "center",
        "pad_mode", "onesided"],
      {"n_fft": 400, "win_length": null, "hop_length": null, "pad": 0, "window_fn": null,
        "normalized": false, "wkwargs": null, "center": true, "pad_mode": "reflect", "onesided":
        true})
    _initialize_registry!
    @n_fft = n_fft
    @win_length = if win_length == null then n_fft else win_length
    @hop_length = if hop_length == null then @win_length // 2 else hop_length
    @pad = pad
    @normalized = normalized
    @center = center
    @pad_mode = pad_mode
    @onesided = onesided
    @options = [@n_fft, @hop_length, @win_length, pad, normalized, center, onesided]
    options = if wkwargs == null then {} else wkwargs
    @window = if (&window_fn) == null then hann_window(@win_length, **options) else window_fn(@win_length, **options)
    register_buffer!("window", @window)

  def forward(spec, length: null):
    inverse_spectrum(spec, @window, @options, length)

  def _place!(device, dtype):
    @window = @window.to(device:, dtype:)
    @buffers["window"] = @window
