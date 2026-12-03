package torchaudio.models_test

from torchaudio.models import DeepSpeech, Wav2Letter, Conformer, ConvTasNet
from torchaudio.models.fully_connected import FullyConnected
from torch.tensor.factories import tensor, zeros, eye
from torch.random.generator import Generator
from torch.autograd.context import no_grad
from torch.nn.functional import stack
from torchaudio.extended import kernel as extra
from torchaudio.core import kernel
from torchaudio.checks_test import check, near

export main, verify

def compare(actual, packet, label):
  gpu = actual._core.device != "cpu"
  actual = actual.to(device: "cpu")
  expected = tensor(packet["data"], dtype: packet["dtype"])
  check(actual.shape == expected.shape and actual.dtype == expected.dtype, "#{label}: shape/dtype")
  error = (actual - expected).abs
  allowed = if gpu then expected.abs * 2e-4 + 2e-5 else expected.abs * 2e-5 + 2e-6
  if error.gt(allowed).sum.item != 0:
    print "DIFF #{label}: max=#{kernel("amax", [error.flatten], [[0], false]).item}, bad=#{error.gt(allowed).sum.item}, sum=#{error.sum.item}"
  check(error.sum.item <= allowed.sum.item and error.gt(allowed).sum.item == 0, label)

def sample(value):
  flat = value.flatten
  stack([flat[0], flat[flat.numel // 2], flat[flat.numel - 1]])

def verify(device: "cpu"):
  reference = Json.parse(fs.read_bytes("tests/fixtures/model-current.json", limit: 16 * 1024 * 1024).to_str)
  dtypes = if device == "cpu" then ["float32", "float64"] else ["float32"]
  dtypes.each |dtype|:
    layer = FullyConnected(5, 5, 0.0).to!(device:, dtype:).eval!
    no_grad:
      layer.fc.weight.copy_from!(eye(5, device:, dtype:))
      layer.fc.bias.zero!
    edge = tensor([[-1.0, 0.0, 20.0, 21.0, 5.0]], device:, dtype:, requires_grad: true)
    result = layer(edge)
    edge_reference = reference["device_regressions"][device]
    near(result, tensor(edge_reference["expected"]["data"], device:, dtype:), 0, "DeepSpeech hardtanh boundaries")
    result.sum.backward!
    near(edge.grad, tensor(edge_reference["gradient"]["data"], device:, dtype:), 0, "DeepSpeech hardtanh boundary gradients")
  reference["cases"].each |row|:
    next if device != "cpu" and row["training"] and row["options"]["dropout"] > 0
    print "CHECK #{device} #{row["id"]}"
    factories = {"DeepSpeech": DeepSpeech, "Wav2Letter": Wav2Letter, "Conformer": Conformer, "ConvTasNet": ConvTasNet}
    factory = factories[row["name"]]
    extra("seed", [zeros([])], [19])
    model = factory(*row["args"], **row["options"])
    model.train!(enabled: row["training"])
    parameters = model.named_parameters
    check(parameters.count == row["parameters"].count, "parameter count")
    row["initial"].each |name, packet|:
      compare(sample(parameters[name]), packet, "#{row["id"]}: initial #{name}")
    compare(extra("randn", [zeros([8])], []), row["initial_rng"], "#{row["id"]}: initialization RNG")
    no_grad:
      row["parameters"].each |entry|:
        parameter = parameters[entry["name"]]
        check(parameter.shape == entry["shape"], "parameter name and shape #{entry["name"]}")
        rng = Generator(seed: entry["seed"])
        parameter.copy_from!(rng.randn!(parameter.shape) * 0.03)
    model.to!(device:)
    input = tensor(row["input"]["data"], dtype: row["input"]["dtype"], device:, requires_grad: true)
    inputs = [input]
    if row["lengths"] != null:
      inputs.push!(tensor(row["lengths"]["data"], dtype: row["lengths"]["dtype"], device:))
    extra("seed", [zeros([])], [row["seed"]])
    result = if row["training"] then model.call!(*inputs) else model(*inputs)
    output = if row["name"] == "Conformer" then result[0] else result
    if row["name"] == "Conformer":
      check(result[1]._identity == inputs[1]._identity, "Conformer preserves lengths")
    compare(output, row["expected"], "#{row["id"]}: forward")
    (output * tensor(row["probe"]["data"], dtype: row["probe"]["dtype"], device:)).sum.backward!
    compare(input.grad, row["gradient"], "#{row["id"]}: backward")
    row["parameter_gradients"].each |name, packet|:
      compare(sample(parameters[name].grad), packet, "#{row["id"]}: parameter gradient #{name}")
    buffers = model.named_buffers
    row["buffers"].each |name, packet|:
      compare(buffers[name], packet, "#{row["id"]}: buffer #{name}")
    if row["name"] == "DeepSpeech":
      model.eval!
      # PyTorch 2.15 MPS rejects a combined MPS -> CPU/float64 transfer.
      # Move storage to CPU before changing dtype, including saved buffers.
      state = model.state_dict.transformed_values: $it.to(device: "cpu")
      model.to!(device: "cpu")
      model.to!(dtype: "float64")
      model.load_state_dict!(state)
      model.named_parameters.each |name, parameter|:
        check(parameter._core.dtype == "float64" and parameter.leaf?, "model placement preserves leaves")
      double_input = input.detach.to(device: "cpu").to(device: "cpu", dtype: "float64")
      check(model(double_input)._core.dtype == "float64", "model float64 forward")
      rejected = false
      try:
        model.load_state_dict!({"unrelated": zeros([])})
      rescue ValueError:
        rejected = true
      check(rejected, "strict state dict rejects unexpected and missing keys")
      model.load_state_dict!({"unrelated": zeros([])}, strict: false)
    print "PASS #{device} #{row["id"]}"
  0

def main(): verify()
