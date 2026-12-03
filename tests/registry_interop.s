package torchaudio.registry_interop_test

from torch.tensor.factories import tensor
from torch.nn.module import Module
from torch.onnx import export_model
from torch.autograd import grad_enabled?
from torchaudio.functional import gain

export main

class GainOnly < Module:
  def init(): _initialize_registry!

  def forward(x): gain(x, gain_db: 6.0)

def main():
  model = GainOnly()
  model.eval!
  x = tensor([[1.0, -2.0, 0.5]])
  program = export_model(model, x, input_names: ["audio"], output_names: ["scaled"])
  raise ValueError("audio kernel disappeared from ONNX trace") unless program.node_count > 0 and program.byte_count > 0
  raise ValueError("trace leaked grad mode") unless grad_enabled?()
  x.requires_grad!(true)
  gain(x, gain_db: 6.0).sum.backward!
  expected = 3 * Math.pow(10.0, 6.0 / 20.0)
  raise ValueError("shared autograd state failed") unless Math.abs(x.grad.sum.item - expected) < 1e-5
  print "PASS registry audio kernel shares Torch ONNX sessions and autograd state"
  0
