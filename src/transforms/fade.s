package torchaudio.transforms.fade

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import kernel

export Fade

class Fade < AudioModule:
  def init(*args, **kwargs):
    (fade_in_len, fade_out_len, fade_shape) = bind(args, kwargs,
      ["fade_in_len", "fade_out_len", "fade_shape"],
      {"fade_in_len": 0, "fade_out_len": 0, "fade_shape": "linear"})
    _initialize_registry!
    @options = [fade_in_len, fade_out_len, fade_shape]

  def forward(waveform): kernel("fade", [waveform], @options)
