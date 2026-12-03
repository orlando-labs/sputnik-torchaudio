package torchaudio.transforms.convolve

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import convolve

export Convolve

class Convolve < AudioModule:
  def init(*args, **kwargs):
    (mode,) = bind(args, kwargs,
      ["mode"],
      {"mode": "full"})
    _initialize_registry!
    @mode = mode

  def forward(x, y): convolve(x, y, mode: @mode)
