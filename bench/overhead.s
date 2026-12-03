package torchaudio.overhead

from torch.tensor.factories import ones
from torch.tensor.value import Tensor
from torch.autograd.context import execution_mode, no_grad
from torchaudio.transforms import MFCC, MelScale, Preemphasis, Vol
import torchaudio.functional as F

export main

native def set_threads(count as Int) from "sta_bench_threads"
native def raw_emphasis(core, coeff, mode as Int) from "sta_audio_preemphasis"
native def raw_clip(core, scale, mode as Int) from "sta_audio_scale_clip"
native def raw_project(core, matrix, mode as Int) from "sta_audio_project"

CONFIG = {"only": ""}

def measure(name, count, &operation):
  return unless CONFIG["only"] == "" or CONFIG["only"] == name
  value = null
  10.times:
    value = operation()
  times = Array.of(7):
    start = Time.monotonic
    count.times:
      value = operation()
    (Time.monotonic - start).total_nanoseconds.float / count
  print "OVERHEAD #{name} #{times}"

def main():
  parser = ArgParser(name: "Audio VM overhead decomposition")
  parser.arg("--only", default: "")
  parser.arg("--iterations", type: Int, default: 20000)
  args = parser.parse_or_raise
  CONFIG["only"] = args["only"]
  set_threads(1)
  x = ones([1, 480])
  core = x._core
  pre = Preemphasis()
  vol = Vol(3.0, gain_type: "db")
  mfcc = MFCC(melkwargs: {"n_mels": 80})
  mel = MelScale(n_mels: 80)
  spectrum = ones([1, 201, 4])
  n = args["iterations"]
  no_grad:
    measure("loop", n): x
    measure("mode", n): execution_mode()
    measure("wrap", n): Tensor(core)
    measure("gain", n): F.gain(x, gain_db: 3.0)
    measure("pre_core", n): raw_emphasis(core, 0.97, 1)
    measure("pre_forward", n): pre.forward(x)
    measure("pre_module", n): pre(x)
    measure("vol_core", n): raw_clip(core, 1.4125375446227544, 1)
    measure("vol_forward", n): vol.forward(x)
    measure("vol_module", n): vol(x)
    measure("project_core", n): raw_project(spectrum._core, mel.fb._core, 1)
    measure("mel_forward", n): mel.forward(spectrum)
    measure("mel_module", n): mel(spectrum)
    measure("mfcc_forward", 5000): mfcc.forward(x)
    measure("mfcc_module", 5000): mfcc(x)
  0
