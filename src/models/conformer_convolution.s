package torchaudio.models.conformer_convolution

from torchaudio.models.module import AudioModel, uniform_parameter!, invoke
from torchaudio.models.dropout import AudioDropout
from torch.nn.layer_norm import LayerNorm
from torch.nn.conv1d import Conv1d
from torch.nn.group_norm import GroupNorm
from torch.nn.batch_norm1d import BatchNorm1d
from torch.nn.glu import GLU
from torch.nn.silu import SiLU
from torch.nn.sequential import Sequential

export ConvolutionModule

def _conv(input, output, size, padding: 0, groups: 1, bias: true):
  layer = Conv1d(input, output, size, padding:, groups:, bias:)
  bound = 1.0 / Math.sqrt((input // groups) * size)
  uniform_parameter!(layer.weight, bound)
  uniform_parameter!(layer.bias, bound) if bias
  layer

class ConvolutionModule < AudioModel:
  attr layer_norm
  attr sequential

  def init(input_dim, num_channels, depthwise_kernel_size, dropout: 0.0, bias: false, use_group_norm: false):
    _initialize_registry!
    raise ValueError("depthwise_kernel_size must be odd") unless (depthwise_kernel_size - 1) % 2 == 0
    @layer_norm = LayerNorm(input_dim)
    first = _conv(input_dim, 2 * num_channels, 1, bias:)
    depthwise = _conv(num_channels, num_channels, depthwise_kernel_size,
      padding: (depthwise_kernel_size - 1) // 2, groups: num_channels, bias:)
    normalization = if use_group_norm then GroupNorm(1, num_channels) else BatchNorm1d(num_channels)
    @sequential = Sequential([first, GLU(dim: 1), depthwise, normalization, SiLU(),
      _conv(num_channels, input_dim, 1, bias:), AudioDropout(dropout)])

  def _process(x, mutate):
    x = @layer_norm(x).transpose(1, 2)
    invoke(@sequential, x, mutate).transpose(1, 2)

  def forward(x): _process(x, false)

  def forward!(x): _process(x, true)
