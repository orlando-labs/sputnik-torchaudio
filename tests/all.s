package torchaudio.all_tests

from torchaudio.core_test import main as core_tests
from torchaudio.semantics_test import main as semantics_tests
from torchaudio.optimized_test import main as optimized_tests
from torchaudio.expanded_test import main as expanded_tests
from torchaudio.rnnt_test import main as rnnt_tests
from torchaudio.models_test import main as models_tests
from torchaudio.wavernn_test import main as wavernn_tests
from torchaudio.state_compat_test import main as state_tests
from torchaudio.constructors_test import main as constructor_tests

export main

def main():
  core_tests()
  semantics_tests()
  optimized_tests()
  expanded_tests()
  rnnt_tests()
  models_tests()
  wavernn_tests()
  state_tests()
  constructor_tests()
  0
