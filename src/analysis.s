package torchaudio.analysis

from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode
from torchaudio.filtering import treble_biquad, highpass_biquad

export kernel, loudness, detect_pitch_frequency, frechet_distance

native def _analysis(op as Str, inputs, options, mode as Int) from "sta_audio_analysis"

def kernel(op, inputs, options = []):
  handles = inputs.map: $it._core
  Tensor(_analysis(op, handles, options, execution_mode()))

def loudness(waveform, sample_rate):
  filtered = treble_biquad(waveform, sample_rate, 4.0, central_freq: 1500.0, Q: 1 / Math.sqrt(2.0))
  filtered = highpass_biquad(filtered, sample_rate, 38.0, Q: 0.5)
  kernel("loudness_gate", [filtered], [sample_rate])

def detect_pitch_frequency(waveform, sample_rate, frame_time: 0.01, win_length: 30, freq_low: 85, freq_high: 3400):
  kernel("pitch", [waveform], [sample_rate, frame_time, win_length, freq_low, freq_high])

def frechet_distance(mu_x, sigma_x, mu_y, sigma_y): kernel("frechet", [mu_x, sigma_x, mu_y, sigma_y])
