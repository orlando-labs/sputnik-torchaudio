package torchaudio.transforms.compute_deltas

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import compute_deltas

export ComputeDeltas

class ComputeDeltas < AudioModule:
  def init(*args, **kwargs):
    (win_length, mode) = bind(args, kwargs,
      ["win_length", "mode"],
      {"win_length": 5, "mode": "replicate"})
    _initialize_registry!
    @win_length = win_length
    @mode = mode

  def forward(x): compute_deltas(x, win_length: @win_length, mode: @mode)
