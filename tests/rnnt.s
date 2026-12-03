package torchaudio.rnnt_test

from torchaudio.sequence import rnnt_loss
from torch.tensor.factories import tensor
from torchaudio.checks_test import check

export main

def compare(actual, packet, label):
  expected = tensor(packet["data"], dtype: packet["dtype"])
  check(actual.shape == expected.shape and actual.dtype == expected.dtype, "#{label}: shape/dtype")
  error = (actual - expected).abs
  allowed = expected.abs * 2e-6 + 1e-6
  check(error.sum.item <= allowed.sum.item and error.gt(allowed).sum.item == 0, "#{label}: numerical difference")

def main():
  reference = Json.parse(fs.read_bytes("tests/fixtures/rnnt-current.json", limit: 16 * 1024 * 1024).to_str)
  reference["cases"].each |row|:
    print "CHECK RNNT #{row["id"]}"
    inputs = row["inputs"].map |packet|: tensor(packet["data"], dtype: packet["dtype"])
    inputs[0].requires_grad!(true)
    loss = rnnt_loss(*inputs, **row["options"])
    compare(loss, row["expected"], "#{row["id"]} loss")
    loss.square.sum.backward!
    compare(inputs[0].grad, row["gradient"], "#{row["id"]} gradient")
  print "PASS #{reference["cases"].count} RNNT variable-length value/gradient cases"
  0
