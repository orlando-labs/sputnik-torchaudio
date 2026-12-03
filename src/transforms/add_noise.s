package torchaudio.transforms.add_noise

from torchaudio.transforms.module import AudioModule
from torchaudio.functional import add_noise

export AddNoise

class AddNoise < AudioModule:
  def init(): _initialize_registry!

  def forward(waveform, noise, snr, lengths: null): add_noise(waveform, noise, snr, lengths:)
