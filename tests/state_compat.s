package torchaudio.state_compat_test

from torchaudio.models import DeepSpeech, Conformer, ConvTasNet, Wav2Letter
from torchaudio.models.wavernn import ResBlock, Stretch2d
from torchaudio.transforms.spectrogram import Spectrogram
from torchaudio.transforms.mfcc import MFCC
from torchaudio.extended import kernel as extra
from torch.tensor.factories import zeros, ones
from torchaudio.wavernn_test import unpack, compare
from torchaudio.checks_test import check, near

export main, verify

def verify(device: "cpu"):
  # Positional-or-keyword argument semantics, including mixed calls.
  check(DeepSpeech(n_feature: 3, n_hidden: 4, n_class: 2).n_hidden == 4, "keyword required argument")
  check(DeepSpeech(3, 4, 2).n_hidden == 4, "optional positional arguments")
  check(ResBlock(4).named_parameters["resblock_model.0.weight"].shape == [4, 4, 1], "component positional defaults")
  check(Stretch2d(time_scale: 2, freq_scale: 3)(ones([1, 2])).shape == [3, 4], "component keyword arguments")
  check(Conformer(8, 2, 16, 1, 3, 0.0, true, false).conformer_layers.count == 1, "Conformer positional defaults")
  for options in [{"n_feature": 3}, {"unknown": 1}]:
    rejected = false
    try:
      DeepSpeech(3, **options)
    rescue TypeError:
      rejected = true
    check(rejected, "duplicate or unknown constructor argument")
  reference = Json.parse(fs.read_bytes("tests/fixtures/state-current.json", limit: 16 * 1024 * 1024).to_str)
  reference["cases"].each |row|:
    next if device != "cpu" and row["has_double"]
    extra("seed", [zeros([])], [19])
    model = if row["kind"] == "model":
      DeepSpeech(3, 4, 2)
    elif row["kind"] == "transform":
      Spectrogram(n_fft: 8, hop_length: 4)
    else:
      ResBlock(4)
    model.to!(device:)
    if row["kind"] == "block":
      model.named_buffers.each |name, value|:
        value.fill!(7) if name.ends_with?(".num_batches_tracked")
    state = row["state"].transformed_values |packet|: if Map === packet then unpack(packet) else packet
    identities = model.named_parameters.transformed_values: $it._identity
    rejected = false
    result = null
    try:
      result = model.load_state_dict!(state, strict: row["strict"])
    rescue ValueError:
      rejected = true
    check(rejected == row["error"], "#{row["id"]}: error behavior")
    unless rejected:
      if result.missing_keys != row["missing"] or result.unexpected_keys != row["unexpected"]:
        print "actual #{result.missing_keys} / #{result.unexpected_keys}; expected #{row["missing"]} / #{row["unexpected"]}"
      check(result.missing_keys == row["missing"] and result.unexpected_keys == row["unexpected"], "#{row["id"]}: incompatible keys")
      check(result[0] == result.missing_keys and result[1] == result.unexpected_keys, "state result pair")
    actual = model.named_parameters.merge(model.named_buffers)
    row["expected"].each |name, packet|: compare(actual[name], packet, "#{row["id"]}: loaded #{name}", exact: true)
    model.named_parameters.each |name, value|:
      check(value._identity == identities[name] and value.leaf? and value.requires_grad?, "load preserves parameter leaves and identity")
    print "PASS #{device} state #{row["id"]}"
  model = DeepSpeech(3, 4, 2).to!(device:).eval!
  state = model.state_dict
  weight = state["fc1.fc.weight"]
  check(not weight.requires_grad? and not weight.readonly?, "state_dict returns writable detached aliases")
  weight.fill!(0.25)
  near(model.fc1.fc.weight, ones([4, 3], device:) * 0.25, 0, "state_dict shares parameter storage")
  frozen = model.snapshot_state_dict
  weight.fill!(0.5)
  near(frozen["fc1.fc.weight"], ones([4, 3], device:) * 0.25, 0, "snapshot_state_dict owns stable storage")
  check(frozen["fc1.fc.weight"].readonly?, "explicit snapshot state is protected")
  check(model.state_dict(keep_vars: true)["fc1.fc.weight"]._identity == model.fc1.fc.weight._identity, "state_dict keep_vars retains identity")
  model.to!(dtype: "float32")
  model.named_parameters.each |name, value|:
    check(value._core.device.split(":")[0] == device, "dtype-only model placement retains device: #{value._core.device}")
  mfcc = MFCC(n_mfcc: 4, melkwargs: {"n_fft": 8, "n_mels": 4}).to!(device:)
  mfcc.to!(dtype: "float32")
  mfcc.named_buffers.each |name, value|:
    check(value._core.device.split(":")[0] == device, "dtype-only transform placement retains device")
  input = ones([1, 32], device:)
  check(mfcc(input)._core.device.split(":")[0] == device, "nested buffers remain on target device")
  0

def main(): verify()
