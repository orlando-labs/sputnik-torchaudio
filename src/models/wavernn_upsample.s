package torchaudio.models.wavernn_upsample

from torchaudio.arguments import bind
from torchaudio.models.module import AudioModel, uniform_parameter!, invoke
from torchaudio.models.wavernn_mel_resnet import MelResNet
from torchaudio.models.wavernn_stretch import Stretch2d
from torch.nn.conv2d import Conv2d
from torch.nn.sequential import Sequential
from torch.autograd.context import no_grad

export UpsampleNetwork

class UpsampleNetwork < AudioModel:
  attr total_scale
  attr indent
  attr resnet
  attr resnet_stretch
  attr upsample_layers

  def init(*args, **kwargs):
    (upsample_scales, n_res_block, n_freq, n_hidden, n_output, kernel_size) = bind(args, kwargs,
      ["upsample_scales", "n_res_block", "n_freq", "n_hidden", "n_output", "kernel_size"],
      {"n_res_block": 10, "n_freq": 128, "n_hidden": 128, "n_output": 128, "kernel_size": 5})
    _initialize_registry!
    @total_scale = upsample_scales.product
    @indent = (kernel_size - 1) // 2 * @total_scale
    @resnet = MelResNet(n_res_block:, n_freq:, n_hidden:, n_output:, kernel_size:)
    @resnet_stretch = Stretch2d(@total_scale, 1)
    layers = []
    upsample_scales.each |scale|:
      stretch = Stretch2d(scale, 1)
      conv = Conv2d(1, 1, [1, scale * 2 + 1], padding: [0, scale], bias: false)
      uniform_parameter!(conv.weight, 1.0 / Math.sqrt(scale * 2 + 1))
      no_grad: conv.weight.fill!(1.0 / (scale * 2 + 1))
      layers.push!(stretch)
      layers.push!(conv)
    @upsample_layers = Sequential(layers)

  def _process(specgram, mutate):
    residual = @resnet_stretch(invoke(@resnet, specgram, mutate).unsqueeze(1)).squeeze(dim: 1)
    output = @upsample_layers(specgram.unsqueeze(1)).squeeze(dim: 1)
    # Python's [indent:-indent] is empty when indent == 0.
    count = if @indent == 0 then 0 else Math.max(0, output.shape[-1] - 2 * @indent)
    output = output.narrow(-1, @indent, count)
    (output, residual)

  def forward(specgram): _process(specgram, false)

  def forward!(specgram): _process(specgram, true)
