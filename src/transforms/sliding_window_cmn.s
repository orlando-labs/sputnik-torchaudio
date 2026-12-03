package torchaudio.transforms.sliding_window_cmn

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import kernel

export SlidingWindowCmn

class SlidingWindowCmn < AudioModule:
  def init(*args, **kwargs):
    (cmn_window, min_cmn_window, center, norm_vars) = bind(args, kwargs,
      ["cmn_window", "min_cmn_window", "center", "norm_vars"],
      {"cmn_window": 600, "min_cmn_window": 100, "center": false, "norm_vars": false})
    _initialize_registry!
    @options = [cmn_window, min_cmn_window, center, norm_vars]

  def forward(specgram): kernel("cmn", [specgram], @options)
