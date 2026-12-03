package torchaudio.core

from torch.autograd.context import execution_mode
from torch.tensor.value import Tensor

export kernel, hann_window, hamming_window, floating!, positive_rate!, leading
export pad, conv1d, where, i0

native def _kernel(op as Str, inputs, options, mode as Int) from "sta_kernel"

def kernel(op, inputs, options = []):
  handles = inputs.map: $it._core
  Tensor(_kernel(op, handles, options, execution_mode()))

def pad(x, padding, mode: "constant", value: 0.0): kernel("pad", [x], [padding, mode, value])

def conv1d(x, weights, stride: 1, groups: 1): kernel("conv1d", [x, weights], [stride, groups])

def where(condition, yes, no): kernel("where", [condition, yes, no])

def i0(x): kernel("i0", [x])

def hann_window(length, periodic: true, dtype: "float32", device: "cpu"):
  kernel("window", [], [length, periodic, dtype.to_str, device.to_str, "hann"])

def hamming_window(length, periodic: true, dtype: "float32", device: "cpu"):
  kernel("window", [], [length, periodic, dtype.to_str, device.to_str, "hamming"])

def floating!(x):
  raise TypeError("expected a floating point waveform") unless x._core.dtype in ["float16", "bfloat16", "float32", "float64"]
  raise ValueError("waveform requires a time dimension") if x.rank < 1

def positive_rate!(rate):
  raise ValueError("sample rate must be a positive integer") unless Int === rate and rate > 0

def leading(shape, count): Array.of(shape.count - count): shape[$it]
