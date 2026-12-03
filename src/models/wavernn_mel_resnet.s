package torchaudio.models.wavernn_mel_resnet

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel
from torchaudio.models.conv_tasnet_block import initialized_conv
from torchaudio.models.wavernn_resblock import ResBlock
from torch.nn.batch_norm1d import BatchNorm1d
from torch.nn.relu import ReLU
from torch.nn.sequential import Sequential

export MelResNet

class MelResNet < AudioModel:
  attr melresnet_model

  def init(*args, **kwargs):
    (n_res_block, n_freq, n_hidden, n_output, kernel_size) = bind(args, kwargs,
      ["n_res_block", "n_freq", "n_hidden", "n_output", "kernel_size"],
      {"n_res_block": 10, "n_freq": 128, "n_hidden": 128, "n_output": 128, "kernel_size": 5})
    _initialize_registry!
    blocks = Array.of(n_res_block): ResBlock(n_freq: n_hidden)
    @melresnet_model = Sequential([initialized_conv(n_freq, n_hidden, kernel_size, bias: false),
      BatchNorm1d(n_hidden), ReLU(), *blocks, initialized_conv(n_hidden, n_output, 1)])

  def forward(specgram): @melresnet_model(specgram)

  def forward!(specgram): @melresnet_model.call!(specgram)
