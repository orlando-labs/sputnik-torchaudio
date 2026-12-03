package torchaudio.transforms.psd

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.beamforming import psd

export PSD

class PSD < AudioModule:
  def init(*args, **kwargs):
    (multi_mask, normalize, eps) = bind(args, kwargs,
      ["multi_mask", "normalize", "eps"],
      {"multi_mask": false, "normalize": true, "eps": 1e-15})
    _initialize_registry!
    @multi_mask = multi_mask
    @normalize = normalize
    @eps = eps

  def forward(specgram, mask: null):
    mask = mask.mean(dim: -3) if @multi_mask and mask != null
    psd(specgram, mask:, normalize: @normalize, eps: @eps)
