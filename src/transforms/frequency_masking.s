package torchaudio.transforms.frequency_masking

from torchaudio.arguments import bind
from torchaudio.transforms.axis_masking import AxisMasking

export FrequencyMasking

class FrequencyMasking < AxisMasking:
  def init(*args, **kwargs):
    (freq_mask_param, iid_masks) = bind(args, kwargs,
      ["freq_mask_param", "iid_masks"],
      {"iid_masks": false})
    super(freq_mask_param, 1, iid_masks)
