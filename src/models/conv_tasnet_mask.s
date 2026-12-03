package torchaudio.models.conv_tasnet_mask

from torchaudio.models.module import AudioModel
from torchaudio.models.conv_tasnet_block import ConvBlock, initialized_conv
from torch.nn.group_norm import GroupNorm
from torch.nn.module_list import ModuleList
from torch.nn.prelu import PReLU
from torch.nn.sigmoid import Sigmoid
from torch.nn.relu import ReLU

export MaskGenerator

class MaskGenerator < AudioModel:
  attr input_dim
  attr num_sources
  attr input_norm
  attr input_conv
  attr conv_layers
  attr output_prelu
  attr output_conv
  attr mask_activate
  attr receptive_field

  def init(input_dim, num_sources, kernel_size, num_feats, num_hidden, num_layers, num_stacks, msk_activate):
    _initialize_registry!
    @input_dim = input_dim
    @num_sources = num_sources
    @input_norm = GroupNorm(1, input_dim, eps: 1e-8)
    @input_conv = initialized_conv(input_dim, num_feats, 1)
    @receptive_field = 0
    layers = []
    num_stacks.times |stack|:
      num_layers.times |layer|:
        dilation = 2 ** layer
        last = layer == num_layers - 1 and stack == num_stacks - 1
        layers.push!(ConvBlock(num_feats, num_hidden, kernel_size, dilation, dilation:, no_residual: last))
        @receptive_field += if stack == 0 and layer == 0 then kernel_size else (kernel_size - 1) * dilation
    @conv_layers = ModuleList(layers)
    @output_prelu = PReLU()
    @output_conv = initialized_conv(num_feats, input_dim * num_sources, 1)
    @mask_activate = if msk_activate == "sigmoid":
      Sigmoid()
    elif msk_activate == "relu":
      ReLU()
    else:
      raise ValueError("unsupported mask activation #{msk_activate}")
    register_module!("input_norm", @input_norm)
    register_module!("input_conv", @input_conv)
    register_module!("conv_layers", @conv_layers)
    register_module!("output_prelu", @output_prelu)
    register_module!("output_conv", @output_conv)
    register_module!("mask_activate", @mask_activate)

  def forward(input):
    features = @input_conv(@input_norm(input))
    output = null
    @conv_layers.each |layer|:
      (residual, skip) = layer(features)
      features = features + residual unless residual == null
      output = if output == null then skip + 0.0 else output + skip
    output = @mask_activate(@output_conv(@output_prelu(output)))
    output.reshape([input.shape[0], @num_sources, @input_dim, -1])
