package torchaudio.transforms.spec_augment

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.extended import mask_along_axis, mask_along_axis_iid

export SpecAugment

class SpecAugment < AudioModule:
  def init(*args, **kwargs):
    (n_time_masks, time_mask_param, n_freq_masks, freq_mask_param, iid_masks, p, zero_masking) = bind(args, kwargs,
      ["n_time_masks", "time_mask_param", "n_freq_masks", "freq_mask_param", "iid_masks", "p",
        "zero_masking"],
      {"iid_masks": true, "p": 1.0, "zero_masking": false})
    _initialize_registry!
    @n_time_masks = n_time_masks
    @n_freq_masks = n_freq_masks
    @time_mask_param = time_mask_param
    @freq_mask_param = freq_mask_param
    @iid_masks = iid_masks
    @p = p
    @zero_masking = zero_masking

  def forward(specgram):
    value = if @zero_masking then 0.0 else specgram.mean
    time_axis = specgram.rank - 1
    frequency_axis = time_axis - 1
    output = specgram
    if @iid_masks and specgram.rank > 2:
      @n_time_masks.times:
        output = mask_along_axis_iid(output, @time_mask_param, value, time_axis, p: @p)
      @n_freq_masks.times:
        output = mask_along_axis_iid(output, @freq_mask_param, value, frequency_axis, p: @p)
    else:
      value = value.item unless @zero_masking
      @n_time_masks.times:
        output = mask_along_axis(output, @time_mask_param, value, time_axis, p: @p)
      @n_freq_masks.times:
        output = mask_along_axis(output, @freq_mask_param, value, frequency_axis, p: @p)
    output
