package torchaudio.effects

from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode

export dcshift, dither, overdrive, phaser, flanger

native def _effect(op as Str, inputs, options, mode as Int) from "sta_audio_effect"

def _kernel(op, waveform, options): Tensor(_effect(op, [waveform._core], options, execution_mode()))

def dcshift(waveform, shift, limiter_gain: null): _kernel("dcshift", waveform, [shift, limiter_gain])

def dither(waveform, density_function: "TPDF", noise_shaping: false): _kernel("dither", waveform, [density_function, noise_shaping])

def overdrive(waveform, gain: 20, colour: 20): _kernel("overdrive", waveform, [gain, colour])

def phaser(waveform, sample_rate, gain_in: 0.4, gain_out: 0.74, delay_ms: 3.0,
    decay: 0.4, mod_speed: 0.5, sinusoidal: true):
  _kernel("phaser", waveform, [sample_rate, gain_in, gain_out, delay_ms, decay, mod_speed, sinusoidal])

def flanger(waveform, sample_rate, delay: 0.0, depth: 2.0, regen: 0.0,
    width: 71.0, speed: 0.5, phase: 25.0, modulation: "sinusoidal", interpolation: "linear"):
  _kernel("flanger", waveform, [sample_rate, delay, depth, regen, width, speed, phase, modulation, interpolation])
