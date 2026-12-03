package torchaudio.models.wavernn_resblock

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, invoke
from torchaudio.models.conv_tasnet_block import initialized_conv
from torch.nn.batch_norm1d import BatchNorm1d
from torch.nn.relu import ReLU
from torch.nn.sequential import Sequential

export ResBlock

class ResBlock < AudioModel:
  attr resblock_model

  def init(*args, **kwargs):
    (n_freq,) = bind(args, kwargs,
      ["n_freq"],
      {"n_freq": 128})
    _initialize_registry!
    @resblock_model = Sequential([initialized_conv(n_freq, n_freq, 1, bias: false),
      BatchNorm1d(n_freq), ReLU(), initialized_conv(n_freq, n_freq, 1, bias: false), BatchNorm1d(n_freq)])

  def forward(specgram): @resblock_model(specgram) + specgram

  def forward!(specgram): @resblock_model.call!(specgram) + specgram
