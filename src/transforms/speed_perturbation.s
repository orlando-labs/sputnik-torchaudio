package torchaudio.transforms.speed_perturbation

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.transforms.speed import Speed
from torch.nn.module_list import ModuleList
from torch.tensor.factories import zeros
from torchaudio.extended import kernel

export SpeedPerturbation

class SpeedPerturbation < AudioModule:
  def init(*args, **kwargs):
    (orig_freq, factors) = bind(args, kwargs,
      ["orig_freq", "factors"],
      {})
    _initialize_registry!
    @speeders = ModuleList(factors.map: Speed(orig_freq, $it))
    @count = factors.count
    @random_input = zeros([])

  def forward(waveform, lengths: null):
    index = kernel("speed_index", [@random_input], [@count]).item.int
    @speeders[index](waveform, lengths:)
