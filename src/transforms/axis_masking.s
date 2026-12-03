package torchaudio.transforms.axis_masking

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import mask_along_axis, mask_along_axis_iid
from torch.tensor.value import Tensor

export AxisMasking

class AxisMasking < AudioModule:
  def init(*args, **kwargs):
    (mask_param, axis, iid_masks, p) = bind(args, kwargs,
      ["mask_param", "axis", "iid_masks", "p"],
      {"p": 1.0})
    _initialize_registry!
    @mask_param = mask_param
    @axis = axis
    @iid_masks = iid_masks
    @p = p

  def forward(specgram, mask_value: 0.0):
    axis = @axis + specgram.rank - 3
    if @iid_masks:
      mask_along_axis_iid(specgram, @mask_param, mask_value, axis, p: @p)
    else:
      value = if Tensor === mask_value then mask_value.item else mask_value
      mask_along_axis(specgram, @mask_param, value, axis, p: @p)
