package torchaudio.transforms.spectral_centroid

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import hann_window, spectral_centroid

export SpectralCentroid

class SpectralCentroid < AudioModule:
  attr window

  def init(*args, **kwargs):
    (sample_rate, n_fft, win_length, hop_length, pad, window_fn, wkwargs) = bind(args, kwargs,
      ["sample_rate", "n_fft", "win_length", "hop_length", "pad", "window_fn", "wkwargs"],
      {"n_fft": 400, "win_length": null, "hop_length": null, "pad": 0, "window_fn": null, "wkwargs":
        null})
    _initialize_registry!
    @sample_rate = sample_rate
    @n_fft = n_fft
    @win_length = if win_length == null then n_fft else win_length
    @hop_length = if hop_length == null then @win_length // 2 else hop_length
    @pad = pad
    options = if wkwargs == null then {} else wkwargs
    @window = if (&window_fn) == null then hann_window(@win_length, **options) else window_fn(@win_length, **options)
    register_buffer!("window", @window)

  def forward(waveform):
    spectral_centroid(waveform, @sample_rate, @pad, @window, @n_fft, @hop_length, @win_length)

  def _place!(device, dtype):
    @window = @window.to(device:, dtype:)
    @buffers["window"] = @window
