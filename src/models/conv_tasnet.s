package torchaudio.models.conv_tasnet

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, uniform_parameter!
from torchaudio.models.conv_tasnet_block import ConvBlock, initialized_conv
from torchaudio.models.conv_tasnet_mask import MaskGenerator
from torch.nn.conv_transpose1d import ConvTranspose1d
from torchaudio.core import pad

export ConvTasNet, conv_tasnet_base, ConvBlock, MaskGenerator

class ConvTasNet < AudioModel:
  attr num_sources
  attr enc_num_feats
  attr enc_kernel_size
  attr enc_stride
  attr encoder
  attr mask_generator
  attr decoder

  def init(*args, **kwargs):
    (num_sources, enc_kernel_size, enc_num_feats, msk_kernel_size, msk_num_feats, msk_num_hidden_feats, msk_num_layers, msk_num_stacks, msk_activate) = bind(args, kwargs,
      ["num_sources", "enc_kernel_size", "enc_num_feats", "msk_kernel_size", "msk_num_feats", "msk_num_hidden_feats", "msk_num_layers", "msk_num_stacks", "msk_activate"],
      {"num_sources": 2, "enc_kernel_size": 16, "enc_num_feats": 512, "msk_kernel_size": 3, "msk_num_feats": 128, "msk_num_hidden_feats": 512, "msk_num_layers": 8, "msk_num_stacks": 3, "msk_activate": "sigmoid"})
    _initialize_registry!
    @num_sources = num_sources
    @enc_num_feats = enc_num_feats
    @enc_kernel_size = enc_kernel_size
    @enc_stride = enc_kernel_size // 2
    @encoder = initialized_conv(1, enc_num_feats, enc_kernel_size, stride: @enc_stride, padding: @enc_stride, bias: false)
    @mask_generator = MaskGenerator(enc_num_feats, num_sources, msk_kernel_size, msk_num_feats,
      msk_num_hidden_feats, msk_num_layers, msk_num_stacks, msk_activate)
    @decoder = ConvTranspose1d(enc_num_feats, 1, enc_kernel_size, stride: @enc_stride, padding: @enc_stride, bias: false)
    uniform_parameter!(@decoder.weight, 1.0 / Math.sqrt(enc_kernel_size))
    register_module!("encoder", @encoder)
    register_module!("mask_generator", @mask_generator)
    register_module!("decoder", @decoder)

  def _align_num_frames_with_strides(input):
    odd = @enc_kernel_size % 2
    strides = (input.shape[2] - odd) // @enc_stride
    remaining = input.shape[2] - (odd + strides * @enc_stride)
    return (input, 0) if remaining == 0
    count = @enc_stride - remaining
    (pad(input, [0, count]), count)

  def forward(input):
    raise ValueError("expected [batch, 1, frames] input") unless input.rank == 3 and input.shape[1] == 1
    (padded, count) = _align_num_frames_with_strides(input)
    features = @encoder(padded)
    masked = @mask_generator(features) * features.unsqueeze(1)
    masked = masked.reshape([input.shape[0] * @num_sources, @enc_num_feats, -1])
    decoded = @decoder(masked).reshape([input.shape[0], @num_sources, padded.shape[2]])
    if count == 0 then decoded else decoded.narrow(-1, 0, input.shape[2])

def conv_tasnet_base(num_sources: 2): ConvTasNet(num_sources:, msk_activate: "relu")
