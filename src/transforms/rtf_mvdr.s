package torchaudio.transforms.rtf_mvdr

from torchaudio.transforms.module import AudioModule
from torchaudio.beamforming import mvdr_weights_rtf, apply_beamforming

export RTFMVDR

class RTFMVDR < AudioModule:
  def init(): _initialize_registry!

  def forward(specgram, rtf, psd_n, reference_channel, diagonal_loading: true, diag_eps: 1e-7, eps: 1e-8):
    weights = mvdr_weights_rtf(rtf, psd_n, reference_channel:, diagonal_loading:, diag_eps:, eps:)
    apply_beamforming(weights, specgram)
