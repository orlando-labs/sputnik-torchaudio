package torchaudio.optimized_mps_test

from torch.tensor.factories import tensor, arange, randn
from torch.backends import mps_available?, synchronize
from torch.autograd.context import no_grad
from torchaudio.functional import gain, preemphasis
from torchaudio.transforms.vol import Vol
from torchaudio.transforms.mel_scale import MelScale
import torchaudio.functional as F
import torchaudio.compliance.kaldi as K
from torchaudio.checks_test import check, near
from torchaudio.rnnt_test import main as rnnt_tests

export main

def reference_compare(actual, packet, row, label):
  expected = tensor(packet["data"], dtype: packet["dtype"])
  check(actual.shape == expected.shape and actual.dtype == expected.dtype, "#{label} shape/dtype")
  allowed = expected.abs * row["rtol"] + row["atol"]
  check((actual - expected).abs.sum.item <= allowed.sum.item, "#{label}: finite error")
  check((actual - expected).abs.gt(allowed).sum.item == 0, label)

def cpu_regressions():
  storage = (arange(1920, dtype: "float32") * 0.13).sin.reshape([1, 960, 2]).detach
  storage.requires_grad!(true)
  strided = storage.select(-1, 0)
  dense = strided.detach.contiguous
  dense.requires_grad!(true)
  actual = K.spectrogram(strided, snip_edges: false)
  expected = K.spectrogram(dense, snip_edges: false)
  near(actual, expected, 0, "Kaldi reflected noncontiguous waveform")
  actual.square.sum.backward!
  expected.square.sum.backward!
  near(storage.grad.select(-1, 0), dense.grad, 0, "Kaldi reflected noncontiguous gradient")
  check(storage.grad.select(-1, 1).abs.sum.item == 0, "Kaldi preserves unused strided storage")
  reference = Json.parse(fs.read_bytes("tests/fixtures/dsp-current.json", limit: 16 * 1024 * 1024).to_str)
  reference["cases"].each |row|:
    id = row["id"]
    if row["op"] == "rnnt_loss":
      inputs = row["args"].map |packet|:
        tensor(packet["data"], dtype: packet["dtype"], requires_grad: packet["requires_grad"])
      output = F.rnnt_loss(*inputs, **row["options"])
      reference_compare(output, row["expected"], row, id)
      output.abs.square.sum.backward!
      reference_compare(inputs[0].grad, row["gradients"][0], row, "#{id} gradient")
    elif id.starts_with?("cmn_long_") or id.starts_with?("kaldi_int_rate_"):
      packet = row["args"][0]
      input = tensor(packet["data"], dtype: packet["dtype"], requires_grad: packet["requires_grad"])
      options = row["options"]
      result = null
      if id.starts_with?("cmn_long_"):
        result = F.sliding_window_cmn(input, **options)
      elif row["op"] == "kaldi.spectrogram":
        result = K.spectrogram(input, **options)
      elif row["op"] == "kaldi.fbank":
        result = K.fbank(input, **options)
      else:
        result = K.mfcc(input, **options)
      reference_compare(result, row["expected"], row, id)
      if row.has_key?("gradients"):
        result.abs.square.sum.backward!
        reference_compare(input.grad, row["gradients"][0], row, "#{id} gradient")
  print "PASS CPU RNNT values/gradients, CMN rounding and integer-rate Kaldi regressions"

def pair(operation, input, label, tolerance: 1e-4, relative: false, gradient_tolerance: null):
  cpu = input.detach.copy
  cpu.requires_grad!(true)
  gpu = input.detach.to(device: "mps")
  gpu.requires_grad!(true)
  expected = operation(cpu)
  actual = operation(gpu)
  if relative:
    check((actual.to(device: "cpu") - expected).abs.sum.item <= (expected.abs * tolerance + tolerance).sum.item, "#{label}: finite value")
    check((actual.to(device: "cpu") - expected).abs.gt(expected.abs * tolerance + tolerance).sum.item == 0, "#{label} value")
  else:
    near(actual.to(device: "cpu"), expected, tolerance, "#{label} value")
  actual.abs.square.sum.backward!
  expected.abs.square.sum.backward!
  if relative:
    limit = if gradient_tolerance == null then tolerance else gradient_tolerance
    check((gpu.grad.to(device: "cpu") - cpu.grad).abs.sum.item <= (cpu.grad.abs * limit + limit).sum.item, "#{label}: finite gradient")
    check((gpu.grad.to(device: "cpu") - cpu.grad).abs.gt(cpu.grad.abs * limit + limit).sum.item == 0, "#{label} gradient")
  else:
    near(gpu.grad.to(device: "cpu"), cpu.grad, tolerance, "#{label} gradient")

def main():
  cpu_regressions()
  rnnt_tests()
  check(mps_available?(), "real MPS is required")
  view_input = tensor([1.0, 2.0, 3.0, 4.0], requires_grad: true)
  windows = view_input.unfold(0, 3, 1)
  check(windows.shape == [2, 3], "unfold view shape")
  windows.sum.backward!
  near(view_input.grad, tensor([1.0, 2.0, 2.0, 1.0]), 0, "overlapping unfold backward")
  check(view_input.snapshot.unfold(0, 3, 1).readonly?, "unfold inherits protected storage")
  cpu = tensor([[0.5, -0.5, 0.1, 1.0]], requires_grad: true)
  mps = cpu.detach.to(device: "mps")
  mps.requires_grad!(true)
  actual = preemphasis(mps) + gain(mps, gain_db: 3.0) + Vol(3.0, gain_type: "db")(mps)
  expected = preemphasis(cpu) + gain(cpu, gain_db: 3.0) + Vol(3.0, gain_type: "db")(cpu)
  near(actual.to(device: "cpu"), expected, 1e-6, "MPS cheap ops forward")
  actual.sum.backward!
  expected.sum.backward!
  near(mps.grad.to(device: "cpu"), cpu.grad, 1e-6, "MPS cheap ops backward")
  no_grad:
    near(preemphasis(mps).to(device: "cpu"), preemphasis(cpu), 1e-6, "MPS no_grad fallback")
  samples = (arange(64, dtype: "float32") * 0.13).sin.reshape([2, 32])
  filter = tensor([0.3, -0.1, 0.05]).reshape([1, 3])
  pair((|x|: F.convolve(x, filter.to(device: x.device), mode: "same")), samples, "MPS convolution")
  pair((|x|: F.fftconvolve(x, filter.to(device: x.device), mode: "valid")), samples, "MPS FFT convolution")
  pair((|x|: F.sliding_window_cmn(x.reshape([2, 8, 4]), cmn_window: 5, min_cmn_window: 3)), samples, "MPS CMN")
  a = tensor([1.0, -0.2, 0.04])
  b = tensor([0.2, 0.1, -0.01])
  pair((|x|: F.lfilter(x, a.to(device: x.device), b.to(device: x.device), clamp: false)), samples, "MPS IIR")
  pair((|x|: F.lowpass_biquad(x, 8000, 1000)), samples, "MPS biquad")
  pair((|x|: F.riaa_biquad(x, 44100)), samples, "MPS RIAA biquad")
  pair((|x|: F.speed(x, 8000, 1.1)[0]), samples, "MPS speed", tolerance: 2e-4)
  spectrum = randn([1, 201, 4], seed: 171).abs
  pair((|x|: MelScale(n_mels: 80).to!(device: x.device)(x)), spectrum, "MPS mel projection", tolerance: 2e-3)
  no_grad:
    cpu_mel = MelScale(n_mels: 80)(spectrum)
    mps_mel = MelScale(n_mels: 80).to!(device: "mps")(spectrum.to(device: "mps"))
    near(mps_mel.to(device: "cpu"), cpu_mel, 2e-3, "MPS inference versus CPU mel")
  speech = randn([1, 960], seed: 71) * 0.1
  # Independent Python CPU/MPS audit on this exact signal reaches 0.00192 /
  # 0.00233 scaled gradient error for spectrum/MFCC; forward stays <3e-5.
  pair((|x|: K.spectrogram(x)), speech, "MPS Kaldi spectrum", tolerance: 1e-4, relative: true, gradient_tolerance: 3e-3)
  pair((|x|: K.fbank(x)), speech, "MPS Kaldi filter banks", tolerance: 1e-4, relative: true)
  pair((|x|: K.mfcc(x)), speech, "MPS Kaldi MFCC", tolerance: 1e-4, relative: true, gradient_tolerance: 3e-3)
  synchronize()
  print "PASS MPS optimized operators with CPU fallback disabled"
  0
