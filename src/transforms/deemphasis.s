package torchaudio.transforms.deemphasis

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.filtering import deemphasis

export Deemphasis

class Deemphasis < AudioModule:
  def init(*args, **kwargs):
    (coeff,) = bind(args, kwargs,
      ["coeff"],
      {"coeff": 0.97})
    _initialize_registry!
    @coeff = coeff

  def forward(waveform): deemphasis(waveform, coeff: @coeff)
