package torchaudio.transforms.time_masking

from torchaudio.arguments import bind
from torchaudio.transforms.axis_masking import AxisMasking

export TimeMasking

class TimeMasking < AxisMasking:
  def init(*args, **kwargs):
    (time_mask_param, iid_masks, p) = bind(args, kwargs,
      ["time_mask_param", "iid_masks", "p"],
      {"iid_masks": false, "p": 1.0})
    raise ValueError("p must be in [0,1]") unless p >= 0 and p <= 1
    super(time_mask_param, 2, iid_masks, p:)
