package torchaudio.transforms.mu_law_decoding

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import mu_law_decoding

export MuLawDecoding

class MuLawDecoding < AudioModule:
  def init(*args, **kwargs):
    (quantization_channels,) = bind(args, kwargs,
      ["quantization_channels"],
      {"quantization_channels": 256})
    _initialize_registry!
    @channels = quantization_channels

  def forward(x): mu_law_decoding(x, @channels)
