package torchaudio.models.wavernn_stretch

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export Stretch2d

native def _stretch(core, frequency as Int, time as Int, mode as Int) from "sta_model_stretch"

class Stretch2d < AudioModel:
  attr freq_scale
  attr time_scale

  def init(*args, **kwargs):
    (time_scale, freq_scale) = bind(args, kwargs,
      ["time_scale", "freq_scale"],
      {})
    _initialize_registry!
    @freq_scale = freq_scale
    @time_scale = time_scale

  def forward(specgram):
    Tensor(_stretch(specgram._core, @freq_scale, @time_scale, execution_mode()))
