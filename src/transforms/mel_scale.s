package torchaudio.transforms.mel_scale

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import melscale_fbanks
from torchaudio.dsp import project

export MelScale

class MelScale < AudioModule:
  attr fb

  def init(*args, **kwargs):
    (n_mels, sample_rate, f_min, f_max, n_stft, norm, mel_scale) = bind(args, kwargs,
      ["n_mels", "sample_rate", "f_min", "f_max", "n_stft", "norm", "mel_scale"],
      {"n_mels": 128, "sample_rate": 16000, "f_min": 0.0, "f_max": null, "n_stft": 201, "norm":
        null, "mel_scale": "htk"})
    _initialize_registry!
    high = if f_max == null then sample_rate // 2 else f_max
    @fb = melscale_fbanks(n_stft, f_min, high, n_mels, sample_rate, norm:, mel_scale:)
    register_buffer!("fb", @fb)

  def forward(specgram): project(specgram, @fb)

  def _place!(device, dtype):
    @fb = @fb.to(device:, dtype:)
    @buffers["fb"] = @fb
