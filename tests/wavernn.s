package torchaudio.wavernn_test

from torchaudio.models.wavernn import WaveRNN, ResBlock, MelResNet, Stretch2d, UpsampleNetwork
from torch.tensor.factories import tensor, zeros
from torch.random.generator import Generator
from torch.autograd.context import no_grad
from torch.nn.functional import stack
from torchaudio.extended import kernel as extra
from torchaudio.checks_test import check
from torchaudio.core import kernel

export main, verify, unpack, compare

def unpack(packet, device: "cpu", grad: false):
  tensor(packet["data"], dtype: packet["dtype"], device:).reshape(packet["shape"]).detach.requires_grad!(grad)

def compare(actual, packet, label, exact: false):
  check(actual.shape == packet["shape"] and actual._core.dtype == packet["dtype"], "#{label}: shape/dtype")
  gpu = actual._core.device != "cpu"
  actual = actual.to(device: "cpu")
  expected = unpack(packet)
  error = (actual - expected).abs
  allowed = if exact then expected.abs * 0.0 else (if gpu then expected.abs * 2e-4 + 2e-5 else expected.abs * 2e-5 + 2e-6)
  if error.numel > 0 and error.gt(allowed).sum.item != 0:
    print "DIFF #{label}: max=#{kernel("amax", [error.flatten], [[0], false]).item}, bad=#{error.gt(allowed).sum.item}"
  check(error.sum.item <= allowed.sum.item and error.gt(allowed).sum.item == 0, label)

def sample(value):
  flat = value.flatten
  stack([flat[0], flat[flat.numel // 2], flat[flat.numel - 1]])

def verify(device: "cpu"):
  reference = Json.parse(fs.read_bytes("tests/fixtures/wavernn-current.json", limit: 16 * 1024 * 1024).to_str)
  reference["cases"].each |row|:
    next if device != "cpu" and (row["dtype"] == "float64" or row["method"] == "infer")
    label = "#{device} #{row["id"]}"
    print "CHECK #{label}"
    factories = {"WaveRNN": WaveRNN, "ResBlock": ResBlock, "MelResNet": MelResNet,
      "Stretch2d": Stretch2d, "UpsampleNetwork": UpsampleNetwork}
    factory = factories[row["name"]]
    extra("seed", [zeros([])], [19])
    model = factory(*row["args"], **row["options"])
    parameters = model.named_parameters
    check(parameters.count == row["parameters"].count, "#{label}: parameter count")
    row["initial"].each |name, packet|: compare(sample(parameters[name]), packet, "#{label}: initial #{name}", exact: true)
    compare(extra("randn", [zeros([8])], []), row["initial_rng"], "#{label}: initialization RNG", exact: true)
    no_grad:
      row["parameters"].each |entry|:
        parameter = parameters[entry["name"]]
        check(parameter.shape == entry["shape"], "#{label}: parameter #{entry["name"]}")
        parameter.copy_from!(Generator(seed: entry["seed"]).randn!(parameter.shape) * 0.03)
    model.to!(device:, dtype: row["dtype"])
    model.train!(enabled: row["training"])
    inputs = row["inputs"].map |packet|: unpack(packet, device:, grad: true)
    extra("seed", [zeros([])], [88])
    lengths = if row["lengths"] == null then null else unpack(row["lengths"], device:)
    result = if row["method"] == "infer":
      model.infer(inputs[0], lengths:)
    elif row["training"]:
      model.call!(*inputs)
    else:
      model(*inputs)
    outputs = if Tuple === result then result.array else [result]
    check(outputs.count == row["expected"].count, "#{label}: output count")
    outputs.each_with_index |value, index|:
      packet = row["expected"][index]
      if packet == null:
        check(value == null, "#{label}: null lengths")
      else:
        compare(value, packet, "#{label}: forward #{index}", exact: row["method"] == "infer")
    if row["method"] == "forward":
      loss = null
      outputs.each_with_index |value, index|:
        term = (value * unpack(row["probes"][index], device:)).sum
        loss = if loss == null then term else loss + term
      loss.backward!
      inputs.each_with_index |value, index|: compare(value.grad, row["gradients"][index], "#{label}: input gradient #{index}")
      row["parameter_gradients"].each |name, packet|:
        if packet == null:
          check(parameters[name].grad == null, "#{label}: null gradient #{name}")
        else:
          compare(sample(parameters[name].grad), packet, "#{label}: parameter gradient #{name}")
    row["buffers"].each |name, packet|: compare(model.named_buffers[name], packet, "#{label}: buffer #{name}")
    compare(extra("randn", [zeros([8])], []), row["rng_after"], "#{label}: RNG after call", exact: true)
    print "PASS #{label}"
  0

def main(): verify()
