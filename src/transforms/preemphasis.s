package torchaudio.transforms.preemphasis

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export Preemphasis

native def _emphasis(x, coeff, mode as Int) from "sta_audio_preemphasis"

class Preemphasis < AudioModule:
  def init(*args, **kwargs):
    (coeff,) = bind(args, kwargs,
      ["coeff"],
      {"coeff": 0.97})
    _initialize_registry!
    @coeff = coeff

  def forward(x): Tensor(_emphasis(x._core, @coeff, execution_mode()))
