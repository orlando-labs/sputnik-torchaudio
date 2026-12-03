package torchaudio.models.conformer

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel
from torchaudio.models.conformer_layer import ConformerLayer
from torch.nn.module_list import ModuleList
from torch.tensor.factories import arange
from torchaudio.core import kernel

export Conformer, ConformerLayer

class Conformer < AudioModel:
  attr conformer_layers

  def init(*args, **kwargs):
    (input_dim, num_heads, ffn_dim, num_layers, depthwise_conv_kernel_size, dropout, use_group_norm, convolution_first) = bind(args, kwargs,
      ["input_dim", "num_heads", "ffn_dim", "num_layers", "depthwise_conv_kernel_size", "dropout", "use_group_norm", "convolution_first"],
      {"dropout": 0.0, "use_group_norm": false, "convolution_first": false})
    _initialize_registry!
    layers = Array.of(num_layers): ConformerLayer(input_dim, ffn_dim, num_heads,
      depthwise_conv_kernel_size, dropout:, use_group_norm:, convolution_first:)
    @conformer_layers = ModuleList(layers)

  def _process(input, lengths, mutate):
    maximum = kernel("amax", [lengths], [[0], false]).item.int
    mask = arange(maximum, dtype: lengths._core.dtype, device: lengths._core.device).unsqueeze(0).ge(lengths.unsqueeze(1))
    x = input.transpose(0, 1)
    @conformer_layers.each |layer|:
      x = if mutate then layer.call!(x, mask) else layer(x, mask)
    (x.transpose(0, 1), lengths)

  def forward(input, lengths): _process(input, lengths, false)

  def forward!(input, lengths): _process(input, lengths, true)
