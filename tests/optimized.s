package torchaudio.optimized_test

from torch.tensor.factories import tensor, randn, ones
from torch.autograd.context import no_grad
from torch.nn.module import Module
from torchaudio.transforms import Preemphasis, Vol, MFCC, MelScale
from torchaudio.functional import gain, preemphasis, amplitude_to_DB
from torchaudio.dsp import project
from torchaudio.semantics_test import check, near
from torch.materialization_test import main as materialization
from torch.idioms_test import main as idioms

export main

class Stateful < Module:
  def stateful?(): training?

def main():
  for dtype in ["float32", "float64"]:
    x = randn([2, 3, 480], seed: 891, dtype:, requires_grad: true)
    pre = Preemphasis(coeff: 0.99123)
    vol = Vol(3.0, gain_type: "db")
    tracked_pre = pre(x)
    tracked_vol = vol(x)
    tracked_gain = gain(x, gain_db: 3.0)
    no_grad:
      near(pre(x), tracked_pre, 0, "preemphasis optimized value and dtype")
      near(vol(x), tracked_vol, 0, "Vol optimized value and dtype")
      near(gain(x, gain_db: 3.0), tracked_gain, 0, "gain optimized value and dtype")
      transposed = x.transpose(0, 1)
      near(pre(transposed), pre(transposed.contiguous), 0, "noncontiguous fallback")
      near(gain(x.snapshot, gain_db: 3.0), tracked_gain, 0, "protected inputs")
    check(gain(x, gain_db: 0)._identity == x._identity, "zero gain preserves reference identity")
    (tracked_pre.sum + tracked_vol.sum + tracked_gain.sum).backward!
    check(x.grad != null, "cheap operators retain autograd")
    mfcc = MFCC(sample_rate: 16000, n_mfcc: 4, melkwargs: {"n_fft": 16, "n_mels": 8})
    mfcc.to!(dtype:)
    mel_transform = mfcc.MelSpectrogram
    mel = mel_transform(x)
    expected = project(amplitude_to_DB(mel, 10.0, 1e-10, 0.0, top_db: 80.0), mfcc.named_buffers["dct_mat"])
    near(mfcc(x), expected, 0, "MFCC fused cepstra preserves composition")
    mfcc(x).sum.backward!
    mfcc.register_module!("stateful", Stateful())
    rejected = false
    try:
      mfcc(x)
    rescue ValueError:
      rejected = true
    check(rejected, "MFCC retains dynamic child stateful guard")
    mfcc.eval!
    check(mfcc(x).shape == expected.shape, "eval allows stateful child")
    scale = MelScale(n_mels: 80)
    scale.to!(dtype:)
    short = randn([1, 201, 4], seed: 171, dtype:).abs
    no_grad:
      reference = project(short, scale.fb)
      result = scale(short)
      near(result, reference, 0, "small mel preserves ATen projection")
      check(result._core.strides == reference._core.strides, "mel projection preserves strides")
      nan_input = short.copy
      nan_row = short.narrow(-2, 0, 1) / 0.0 - short.narrow(-2, 0, 1) / 0.0
      nan_input.narrow(-2, 0, 1).copy_from!(nan_row)
      actual_nan = scale(nan_input)
      expected_nan = project(nan_input, scale.fb)
      check(actual_nan.ne(actual_nan).eq(expected_nan.ne(expected_nan)).sum.item == actual_nan.numel, "mel nonfinite propagation")
      scale.fb.zero!
      near(scale(short), project(short, scale.fb), 0, "mel projection detects zeroed buffer")
      scale.fb.fill!(1.0)
      near(scale(short), project(short, scale.fb), 0, "dense mutated buffer")
    short.requires_grad!(true)
    scale(short).sum.backward!
    check(short.grad != null, "small mel retains autograd")
  materialization()
  idioms()
  print "PASS optimized audio kernels + Tensor construction + task-local modes"
  0
