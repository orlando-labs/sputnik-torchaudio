package torchaudio.models.conv_tasnet_block

from torchaudio.models.module import AudioModel, uniform_parameter!
from torch.nn.conv1d import Conv1d
from torch.nn.prelu import PReLU
from torch.nn.group_norm import GroupNorm
from torch.nn.sequential import Sequential

export ConvBlock, initialized_conv

def initialized_conv(input, output, size, stride: 1, padding: 0, dilation: 1, groups: 1, bias: true):
  layer = Conv1d(input, output, size, stride:, padding:, dilation:, groups:, bias:)
  bound = 1.0 / Math.sqrt((input // groups) * size)
  uniform_parameter!(layer.weight, bound)
  uniform_parameter!(layer.bias, bound) if bias
  layer

class ConvBlock < AudioModel:
  attr conv_layers
  attr res_out
  attr skip_out

  def init(io_channels, hidden_channels, kernel_size, padding, dilation: 1, no_residual: false):
    _initialize_registry!
    @conv_layers = Sequential([
      initialized_conv(io_channels, hidden_channels, 1), PReLU(),
      GroupNorm(1, hidden_channels, eps: 1e-8),
      initialized_conv(hidden_channels, hidden_channels, kernel_size, padding:, dilation:, groups: hidden_channels),
      PReLU(), GroupNorm(1, hidden_channels, eps: 1e-8)])
    @res_out = if no_residual then null else initialized_conv(hidden_channels, io_channels, 1)
    @skip_out = initialized_conv(hidden_channels, io_channels, 1)

  def forward(input):
    feature = @conv_layers(input)
    residual = if @res_out == null then null else @res_out(feature)
    (residual, @skip_out(feature))
