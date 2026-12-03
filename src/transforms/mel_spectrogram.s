package torchaudio.transforms.mel_spectrogram

from torchaudio.arguments import bind
from torchaudio.transforms.module import AudioModule
from torchaudio.transforms.spectrogram import Spectrogram
from torchaudio.transforms.mel_scale import MelScale

export MelSpectrogram

class MelSpectrogram < AudioModule:
  attr spectrogram
  attr mel_scale

  def init(*args, **kwargs):
    (sample_rate, n_fft, win_length, hop_length, f_min, f_max, pad, n_mels, window_fn, power, normalized, wkwargs, center, pad_mode, onesided, norm, mel_scale) = bind(args, kwargs,
      ["sample_rate", "n_fft", "win_length", "hop_length", "f_min", "f_max", "pad", "n_mels",
        "window_fn", "power", "normalized", "wkwargs", "center", "pad_mode", "onesided", "norm", "mel_scale"],
      {"sample_rate": 16000, "n_fft": 400, "win_length": null, "hop_length": null, "f_min": 0.0,
        "f_max": null, "pad": 0, "n_mels": 128, "window_fn": null, "power": 2.0, "normalized":
        false, "wkwargs": null, "center": true, "pad_mode": "reflect", "onesided": null, "norm": null, "mel_scale":
        "htk"})
    _initialize_registry!
    @spectrogram = Spectrogram(n_fft:, win_length:, hop_length:, pad:, window_fn: (&window_fn),
      power:, normalized:, wkwargs:, center:, pad_mode:)
    @mel_scale = MelScale(n_mels:, sample_rate:, f_min:, f_max:, n_stft: n_fft // 2 + 1, norm:, mel_scale:)

  def forward(waveform): @mel_scale(@spectrogram(waveform))
