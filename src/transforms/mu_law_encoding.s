package torchaudio.transforms.mu_law_encoding

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import mu_law_encoding

export MuLawEncoding

class MuLawEncoding < AudioModule:
  def init(*args, **kwargs):
    (quantization_channels,) = bind(args, kwargs,
      ["quantization_channels"],
      {"quantization_channels": 256})
    _initialize_registry!
    @channels = quantization_channels

  def forward(x): mu_law_encoding(x, @channels)
