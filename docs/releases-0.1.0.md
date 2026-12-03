# torchaudio 0.1.0

- Python-compatible audio, DSP, transforms, Kaldi features and current models;
  legacy wav2vec/pipeline families are excluded.
- All 22 dataset adapters, metadata through the separate CSV package, and
  `datasets.resources()` for persistent sputnikbook resources.
- Exact registry dependencies: Sputnik >=1.1.3 <2, slowpilot/torch 0.1.10,
  csv 0.1.0. The first registry target is macOS 26 arm64.
- Prebuilt audio kernels share Torch's native kernel runtime. Torch and CSV
  modules and kernels are not embedded into the audio extension.
- LibTorch 2.15.0 CPU and real MPS checks disable automatic CPU fallback.

The saved Python oracle uses the upstream wheel. The Homebrew C++ build uses
different float32 FFT/vector/matrix kernels. All 229 expanded cases were audited:
the observed differences occur in float32 Kaldi filter-bank/MFCC values and
gradients. The maximum measured gradient difference is 112.16 float32 ulps of
the reference norm (about 0.00134%). Tests retain the saved componentwise bound
and add 8 normwise ulps for values and 128 for gradients in this family.
Float64 and other DSP bounds are unchanged;
nonfinite results continue to fail. The implementation and API do not change
precision or add a slower conversion to float64.
