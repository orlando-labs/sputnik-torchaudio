package torchaudio.features_example

from torchaudio import read, FeaturePlan
from torchaudio.transforms import Resample, MelSpectrogram
from torchaudio.io import load

export main

def main():
  # Python-compatible API.
  (waveform, sample_rate) = load("build/benchmark.wav")
  waveform = Resample(orig_freq: sample_rate, new_freq: 16000)(waveform)
  mel = MelSpectrogram(sample_rate: 16000, n_mels: 80)(waveform)
  print mel.shape

  # Sputnik API: the rate travels with the audio; kernels are reused.
  audio = read("build/benchmark.wav")
  plan = FeaturePlan(source_rate: audio.sample_rate, sample_rate: 16000)
  print plan(audio).shape
  print audio.mono.resampled(16000).duration
  0
