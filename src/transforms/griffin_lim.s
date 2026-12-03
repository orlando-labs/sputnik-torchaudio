package torchaudio.transforms.griffin_lim

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import griffinlim, hann_window

export GriffinLim

class GriffinLim < AudioModule:
  attr window

  def init(*args, **kwargs):
    (n_fft, n_iter, win_length, hop_length, window_fn, power, wkwargs, momentum, length, rand_init) = bind(args, kwargs,
      ["n_fft", "n_iter", "win_length", "hop_length", "window_fn", "power", "wkwargs", "momentum",
        "length", "rand_init"],
      {"n_fft": 400, "n_iter": 32, "win_length": null, "hop_length": null, "window_fn": null,
        "power": 2.0, "wkwargs": null, "momentum": 0.99, "length": null, "rand_init": true})
    _initialize_registry!
    raise ValueError("momentum must be in [0,1)") unless momentum >= 0 and momentum < 1
    @n_fft = n_fft
    @n_iter = n_iter
    @win_length = if win_length == null then n_fft else win_length
    @hop_length = if hop_length == null then @win_length // 2 else hop_length
    @power = power
    @momentum = momentum
    @length = length
    @rand_init = rand_init
    options = if wkwargs == null then {} else wkwargs
    @window = if (&window_fn) == null then hann_window(@win_length, **options) else window_fn(@win_length, **options)
    register_buffer!("window", @window)

  def forward(specgram):
    griffinlim(specgram, @window, @n_fft, @hop_length, @win_length, @power,
      @n_iter, @momentum, @length, @rand_init)

  def _place!(device, dtype):
    @window = @window.to(device:, dtype:)
    @buffers["window"] = @window
