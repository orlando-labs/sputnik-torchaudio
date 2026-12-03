package torchaudio.transforms.souden_mvdr

from torchaudio.transforms.module import AudioModule
from torchaudio.beamforming import mvdr_weights_souden, apply_beamforming

export SoudenMVDR

class SoudenMVDR < AudioModule:
  def init(): _initialize_registry!

  def forward(specgram, psd_s, psd_n, reference_channel, diagonal_loading: true, diag_eps: 1e-7, eps: 1e-8):
    weights = mvdr_weights_souden(psd_s, psd_n, reference_channel, diagonal_loading:, diag_eps:, eps:)
    apply_beamforming(weights, specgram)
