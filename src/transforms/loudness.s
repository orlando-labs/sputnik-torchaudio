package torchaudio.transforms.loudness

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.analysis import loudness

export Loudness

class Loudness < AudioModule:
  def init(*args, **kwargs):
    (sample_rate,) = bind(args, kwargs,
      ["sample_rate"],
      {})
    _initialize_registry!
    @sample_rate = sample_rate

  def forward(waveform): loudness(waveform, @sample_rate)
