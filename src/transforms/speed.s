package torchaudio.transforms.speed

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.transforms.resample import Resample
from torchaudio.extended import kernel
from torchaudio.core import positive_rate!

export Speed

class Speed < AudioModule:
  attr orig_freq
  attr factor
  attr resampler

  def init(*args, **kwargs):
    (orig_freq, factor) = bind(args, kwargs,
      ["orig_freq", "factor"],
      {})
    _initialize_registry!
    positive_rate!(orig_freq)
    raise ValueError("speed factor must be positive") unless factor > 0
    @orig_freq = orig_freq
    @factor = factor
    @source = Math.floor(orig_freq * factor).int
    @target = orig_freq
    positive_rate!(@source)
    (a, b) = (@source, @target)
    while b != 0:
      remainder = a % b
      a = b
      b = remainder
    @source = @source // a
    @target = @target // a
    @resampler = Resample(orig_freq: @source, new_freq: @target)

  def forward(waveform, lengths: null):
    out_lengths = if lengths == null then null else kernel("speed_lengths", [lengths], [@target, @source])
    (@resampler(waveform), out_lengths)
