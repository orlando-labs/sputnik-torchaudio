package torchaudio.transforms.inverse_mel_scale

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.functional import melscale_fbanks
from torchaudio.extended import kernel

export InverseMelScale

class InverseMelScale < AudioModule:
  attr fb

  def init(*args, **kwargs):
    (n_stft, n_mels, sample_rate, f_min, f_max, norm, mel_scale, driver) = bind(args, kwargs,
      ["n_stft", "n_mels", "sample_rate", "f_min", "f_max", "norm", "mel_scale", "driver"],
      {"n_mels": 128, "sample_rate": 16000, "f_min": 0.0, "f_max": null, "norm": null, "mel_scale":
        "htk", "driver": "gels"})
    _initialize_registry!
    raise ValueError("unsupported least-squares driver") unless driver in ["gels", "gelsy", "gelsd", "gelss"]
    @driver = driver
    high = if f_max == null or f_max == 0 then sample_rate // 2 else f_max
    @fb = melscale_fbanks(n_stft, f_min, high, n_mels, sample_rate, norm:, mel_scale:)
    register_buffer!("fb", @fb)

  def forward(melspec): kernel("inverse_mel", [melspec, @fb], [@driver])

  def _place!(device, dtype):
    @fb = @fb.to(device:, dtype:)
    @buffers["fb"] = @fb
