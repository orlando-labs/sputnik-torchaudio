#include "bridge.h"
#include "tensor/kernel_args.h"
#include <cmath>
using namespace sputnik_torch;
namespace {
double measure(const at::Tensor &samples, at::Tensor spectrum, at::Tensor noise,
    const at::Tensor &window, const at::Tensor &cepstrum_window, int64_t dft,
    int64_t spectral_start, int64_t spectral_end, int64_t cep_start, int64_t cep_end,
    double reduction, double smooth, const at::Tensor &up, const at::Tensor &down, int64_t boot) {
  auto buffer = at::zeros({dft}, window.options());
  buffer.narrow(0, 0, samples.numel()).copy_(samples * window);
  auto transform = at::fft_rfft(buffer);
  const auto mult = boot >= 0 ? boot / (1.0 + boot) : smooth;
  auto band = spectrum.narrow(0, spectral_start, spectral_end - spectral_start);
  band.mul_(mult).add_(transform.narrow(0, spectral_start, spectral_end - spectral_start).abs() * (1 - mult));
  auto power = band.square(); auto zeros = at::zeros_like(power);
  auto history = noise.narrow(0, spectral_start, spectral_end - spectral_start);
  auto multiplier = boot >= 0 ? zeros : at::where(power > history, up, down);
  history.mul_(multiplier).add_(power * (1 - multiplier));
  auto residual = at::maximum(zeros, power - history * reduction).sqrt();
  auto cepstrum = at::zeros({dft / 2}, window.options());
  cepstrum.narrow(0, spectral_start, spectral_end - spectral_start).copy_(residual * cepstrum_window);
  auto value = at::fft_rfft(cepstrum).narrow(0, cep_start, cep_end - cep_start).abs().pow(2).sum().item<double>();
  value = value > 0 ? std::log(value / (cep_end - cep_start)) : -std::numeric_limits<double>::infinity();
  return std::max(0.0, 21 + value);
}
}
extern "C" SputnikStatus sta_audio_vad(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); ExecutionGuard mode(integer(cx, a[2]));
    KernelArgs k(cx, a[0], a[1]); const auto &original = core(cx, k.input(0)); auto x = original.tensor;
    const auto rate = k.integer(0); const auto frequency = k.number(10);
    require(x.dim() >= 1 && rate > 0 && frequency > 0 && k.number(2) > 0 && k.number(7) > 0 && k.number(8) > 0 && k.number(12) > 0,
      "ValueError", "invalid VAD rate or time constant");
    const auto duration = k.optional_number(11).value_or(2.0 / frequency);
    const auto length = static_cast<int64_t>(rate * duration + 0.5);
    const auto period = static_cast<int64_t>(rate / frequency + 0.5);
    const auto measures_length = static_cast<int64_t>(std::ceil(k.number(3) * frequency));
    const auto gap = static_cast<int64_t>(k.number(4) * frequency + 0.5);
    const auto fixed_pre = static_cast<int64_t>(k.number(5) * rate + 0.5);
    require(length > 0 && period > 0 && measures_length > 0 && fixed_pre >= 0, "ValueError", "invalid VAD window geometry");
    const auto samples_length = fixed_pre + measures_length * period + length;
    int64_t dft = 16;
    while (dft < length) { require(dft <= INT64_MAX / 2, "ValueError", "VAD FFT size overflow"); dft *= 2; }
    auto options = at::TensorOptions().device(x.device()).dtype(at::kFloat);
    auto window = at::full({length}, 2 / std::sqrt(double(length)), options) * at::hann_window(length, options);
    const auto spectral_start = std::max<int64_t>(1, static_cast<int64_t>(k.number(13) / rate * dft + 0.5));
    const auto spectral_end = std::min<int64_t>(dft / 2, static_cast<int64_t>(k.number(14) / rate * dft + 0.5));
    require(spectral_end > spectral_start && k.number(15) > 0 && k.number(16) > 0, "ValueError", "invalid VAD frequency range");
    auto cepstrum_window = at::full({spectral_end - spectral_start}, 2 / std::sqrt(double(spectral_end - spectral_start)), options)
      * at::hann_window(spectral_end - spectral_start, options);
    const auto cep_start = static_cast<int64_t>(std::ceil(rate * 0.5 / k.number(16)));
    const auto cep_end = std::min<int64_t>(dft / 4, static_cast<int64_t>(std::floor(rate * 0.5 / k.number(15))));
    require(cep_end > cep_start, "ValueError", "VAD cepstrum start must precede end");
    auto up = at::scalar_tensor(std::exp(-1 / (k.number(7) * frequency)), options);
    auto down = at::scalar_tensor(std::exp(-1 / (k.number(8) * frequency)), options);
    const auto smooth = std::exp(-1 / (k.number(12) * frequency));
    const auto trigger_smooth = std::exp(-1 / (k.number(2) * frequency));
    const auto boot_max = static_cast<int64_t>(k.number(6) * frequency - 0.5);
    auto packed = x.view({-1, x.size(-1)}); const auto channels = packed.size(0);
    auto mean = at::zeros({channels}, options), spectrum = at::zeros({channels, dft}, options);
    auto noise = at::zeros_like(spectrum), measures = at::zeros({channels, measures_length}, options);
    int64_t index = 0, boot = 0, flush = 0, to_flush = 0, position = 0; bool triggered = false;
    for (int64_t pos = length; pos < packed.size(-1); pos += period) {
      position = pos;
      for (int64_t channel = 0; channel < channels; ++channel) {
        const auto value = measure(packed[channel].narrow(0, pos - length, length), spectrum[channel], noise[channel],
          window, cepstrum_window, dft, spectral_start, spectral_end, cep_start, cep_end, k.number(9), smooth, up, down, boot);
        measures[channel][index].fill_(value);
        mean[channel].copy_(mean[channel] * trigger_smooth + value * (1 - trigger_smooth));
        triggered = triggered || mean[channel].item<double>() >= k.number(1);
        if (triggered) {
          auto cursor = index, trigger = measures_length, zero = measures_length; int64_t j = 0;
          for (int64_t t = 0; t < measures_length; ++t) {
            j = t; const auto recent = measures[channel][cursor].item<double>();
            if (recent >= k.number(1) && t <= trigger + gap) zero = trigger = t;
            else if (recent == 0 && trigger >= zero) zero = t;
            cursor = (cursor + measures_length - 1) % measures_length;
          }
          to_flush = std::min(std::max(to_flush, std::min(j, zero)), measures_length);
        }
      }
      index = (index + 1) % measures_length;
      if (boot >= 0) boot = boot == boot_max ? -1 : boot + 1;
      if (triggered) { flush = (measures_length - to_flush) * period; break; }
      require(!sputnik_task_cancelled(cx), "CancelledError", "VAD cancelled");
    }
    auto result = !triggered && x.size(-1) >= fixed_pre ? x.narrow(-1, 0, fixed_pre)
      : x.narrow(-1, std::max<int64_t>(position - samples_length + flush, 0), x.size(-1) - std::max<int64_t>(position - samples_length + flush, 0));
    *out = wrap(cx, result, original.readonly);
  });
}
