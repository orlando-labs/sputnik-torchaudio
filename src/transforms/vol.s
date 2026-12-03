package torchaudio.transforms.vol

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export Vol

native def _clip(x, scale, mode as Int) from "sta_audio_scale_clip"

class Vol < AudioModule:
  def init(*args, **kwargs):
    (gain, gain_type) = bind(args, kwargs,
      ["gain", "gain_type"],
      {"gain_type": "amplitude"})
    _initialize_registry!
    raise ValueError("invalid gain_type") unless gain_type in ["amplitude", "power", "db"]
    raise ValueError("gain must be nonnegative") if gain_type != "db" and gain < 0
    @scale = if gain_type == "db" then 10.0 ** (gain / 20.0) else (if gain_type == "power" then Math.sqrt(gain) else gain)

  def forward(x): Tensor(_clip(x._core, @scale, execution_mode()))
