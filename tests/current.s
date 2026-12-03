package torchaudio.current_tests

from torchaudio.all_tests import main as all_tests
from torchaudio.optimized_mps_test import main as dsp_mps_tests
from torchaudio.models_test import verify
from torchaudio.wavernn_test import verify as wavernn_verify
from torchaudio.state_compat_test import verify as state_verify

export main

def main():
  parser = ArgParser(name: "TorchAudio current API verification")
  parser.arg("--device", choices: ["cpu", "mps"], default: "cpu")
  args = parser.parse_or_raise
  if args["device"] == "mps":
    dsp_mps_tests()
    verify(device: "mps")
    wavernn_verify(device: "mps")
    state_verify(device: "mps")
  else:
    all_tests()
  0
