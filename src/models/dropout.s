package torchaudio.models.dropout

from torch.nn.module import Module
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export AudioDropout

native def _dropout(core, probability, training as Bool, mode as Int) from "sta_model_dropout"

class AudioDropout < Module:
  def init(probability):
    _initialize_registry!
    raise ValueError("dropout probability must be between 0 and 1") unless probability >= 0 and probability <= 1
    @probability = probability

  def stateful?(): training? and @probability > 0 and @probability < 1

  def forward(x):
    raise ValueError("training dropout consumes RNG; use call! or eval!") if stateful?
    Tensor(_dropout(x._core, @probability, training?, execution_mode()))

  def forward!(x): Tensor(_dropout(x._core, @probability, training?, execution_mode()))
