package torchaudio.parallel_test

from torch.tensor.factories import arange
from torch.backends import num_threads
from torchaudio.dsp import gain, emphasis, scale_clip

export main

def same(actual, expected, label):
  raise ValueError("#{label}: shape") unless actual.shape == expected.shape
  raise ValueError("#{label}: values") unless (actual - expected).abs.sum.item == 0

def main():
  raise ValueError("OpenMP acceptance requires multiple threads") unless num_threads() > 1
  ["float32", "float64"].each |dtype|:
    x = (arange(64 * 4096, dtype:) * 0.001).sin.reshape([64, 4096])
    coefficient = 0.99123
    expected = x.copy
    expected.narrow(1, 1, 4095).copy_from!(x.narrow(1, 1, 4095) - x.narrow(1, 0, 4095) * coefficient)
    same(emphasis(x, coefficient), expected, "parallel preemphasis #{dtype}")
    factor = Math.pow(10.0, 6.0 / 20.0)
    same(gain(x, 6.0), x * factor, "parallel gain #{dtype}")
    same(scale_clip(x, 1.7), (x * 1.7).clamp(min: -1.0, max: 1.0), "parallel clipping #{dtype}")
  print "PASS multithreaded audio kernels exactly match ATen float32/float64 composition"
  0
