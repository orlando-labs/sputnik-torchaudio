package torchaudio.transforms.fft_convolve

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import fftconvolve

export FFTConvolve

class FFTConvolve < AudioModule:
  def init(*args, **kwargs):
    (mode,) = bind(args, kwargs,
      ["mode"],
      {"mode": "full"})
    _initialize_registry!
    @mode = mode

  def forward(x, y): fftconvolve(x, y, mode: @mode)
