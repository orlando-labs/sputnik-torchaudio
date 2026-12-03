#include "bridge.h"
#include "tensor/kernel_args.h"
#include <cmath>
#include <numbers>
using namespace sputnik_torch;
namespace {
at::Tensor log_energy(const at::Tensor &frames, const at::Tensor &epsilon, double floor) {
  auto energy = at::maximum(frames.pow(2).sum(1), epsilon).log();
  if (floor == 0) return energy;
  require(floor > 0, "ValueError", "energy_floor must be nonnegative");
  return at::maximum(energy, at::scalar_tensor(std::log(floor), frames.options()));
}
}
extern "C" SputnikStatus sta_audio_kaldi_window(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); ExecutionGuard mode(integer(cx, a[2]));
    const auto &input = core(cx, a[0]).tensor; KernelArgs k(cx, sputnik_make_list(cx, nullptr, 0), a[1]);
    const auto padded = k.integer(0), size = k.integer(1), shift = k.integer(2);
    const auto kind = k.string(3); const auto blackman = k.number(4);
    const auto snip = k.boolean(5), raw = k.boolean(6);
    const auto floor = k.number(7), dither = k.number(8);
    const auto remove_dc = k.boolean(9); const auto emphasis = k.number(10);
    require(input.dim() == 1 && size >= 2 && size <= input.size(0) && shift > 0 && padded >= size,
      "ValueError", "invalid Kaldi framing dimensions");
    const auto samples = input.size(0);
    auto waveform = input; int64_t count;
    if (snip) count = 1 + (samples - size) / shift;
    else {
      count = (samples + shift / 2) / shift;
      const auto pad = size / 2 - shift / 2;
      auto reversed = waveform.flip({0});
      if (pad > 0) waveform = at::cat({reversed.slice(0, std::max<int64_t>(0, samples - pad)), waveform, reversed});
      else waveform = at::cat({waveform.slice(0, -pad), reversed});
    }
    const auto stride = waveform.stride(0);
    auto frames = waveform.as_strided({count, size}, {shift * stride, stride});
    if (dither != 0) frames = frames + at::randn_like(frames) * dither;
    if (remove_dc) frames = frames - frames.mean(1, true);
    auto epsilon = at::scalar_tensor(1.1920928955078125e-7, input.options());
    at::Tensor energy;
    if (raw) energy = log_energy(frames, epsilon, floor);
    if (emphasis != 0) {
      auto previous = at::pad(frames.unsqueeze(0), {1, 0}, "replicate").squeeze(0).narrow(1, 0, size);
      frames = frames - previous * emphasis;
    }
    at::Tensor window;
    if (kind == "hanning") window = at::hann_window(size, false, input.options());
    else if (kind == "hamming") window = at::hamming_window(size, false, input.options());
    else if (kind == "povey") window = at::hann_window(size, false, input.options()).pow(0.85);
    else if (kind == "rectangular") window = at::ones({size}, input.options());
    else if (kind == "blackman") {
      auto phase = at::arange(size, input.options()) * (2 * std::numbers::pi_v<double> / (size - 1));
      window = phase.cos() * -0.5 + blackman + (phase * 2).cos() * (0.5 - blackman);
    } else throw Error("ValueError", "Invalid window type " + kind);
    frames = frames * window.unsqueeze(0);
    if (padded != size) frames = at::constant_pad_nd(frames, {0, padded - size}, 0);
    if (!raw) energy = log_energy(frames, epsilon, floor);
    const SputnikValue result[] = {wrap(cx, frames), wrap(cx, energy)};
    *out = sputnik_make_list(cx, result, 2);
  });
}
