// Audio operators: one checked Tensor/ATen boundary per DSP operation.
// Parameter selection and composition of transforms remain in Sputnik.
#include "bridge.h"
#include "tensor/kernel_args.h"
#include <ATen/Parallel.h>
#include <cmath>
#include <numbers>
using namespace sputnik_torch;
namespace {
constexpr double pi = std::numbers::pi_v<double>;
struct Options {
  SputnikCtx *cx; SputnikValue value;
  Options(SputnikCtx *cx, SputnikValue value, size_t count) : cx(cx), value(value) {
    require(sputnik_is_list(cx, value) && sputnik_list_len(cx, value) == count, "ArgumentError", "invalid audio operator options");
  }
  SputnikValue at(size_t i) const { return sputnik_list_at(cx, value, i); }
  int64_t integer(size_t i) const { return sputnik_torch::integer(cx, at(i)); }
  double number(size_t i) const { return sputnik_torch::number(cx, at(i)); }
  bool boolean(size_t i) const { return sputnik_torch::boolean(cx, at(i)); }
  std::string string(size_t i) const { return sputnik_torch::string(cx, at(i)); }
  bool null(size_t i) const { return sputnik_is_null(cx, at(i)); }
};
void floating(const at::Tensor &x) {
  require(c10::isFloatingType(x.scalar_type()), "TypeError", "expected a floating point waveform");
  require(x.dim() >= 1, "ValueError", "waveform requires a time dimension");
}
struct Normalization { bool frame = false, window = false; };
Normalization normalization(SputnikCtx *cx, SputnikValue value) {
  int flag;
  if (sputnik_as_bool(cx, value, &flag)) return {false, bool(flag)};
  require(sputnik_is_str(cx, value), "ValueError", "normalized must be Bool, window or frame_length");
  const auto name = string(cx, value);
  require(name == "window" || name == "frame_length", "ValueError", "normalized must be Bool, window or frame_length");
  return {name == "frame_length", name == "window"};
}
at::Tensor packed(const at::Tensor &x, int64_t trailing) {
  if (x.dim() <= trailing + 1) return x;
  auto shape = x.sizes().vec();
  std::vector<int64_t> size{-1}; size.insert(size.end(), shape.end() - trailing, shape.end());
  return x.reshape(size);
}
at::Tensor restore(const at::Tensor &value, const at::Tensor &source, int64_t removed, int64_t added) {
  if (source.dim() <= removed + 1) return value;
  auto size = source.sizes().vec(); size.resize(size.size() - removed);
  size.insert(size.end(), value.sizes().end() - added, value.sizes().end());
  return value.reshape(size);
}
bool cpu_inference(const at::Tensor &x, int64_t mode) {
  return mode < 4 && x.device().is_cpu() && x.is_contiguous() &&
    (x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble) &&
    (!at::GradMode::is_enabled() || !x.requires_grad());
}
// Match the two separate ATen operations: round the product before subtraction
// or clipping, including signed zeros and NaNs. Never contract into an FMA.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
template<class T> void emphasis_cpu(const at::Tensor &x, at::Tensor &out, double coeff) {
  const auto *source = x.const_data_ptr<T>(); auto *target = out.mutable_data_ptr<T>();
  const auto length = x.size(-1), rows = x.numel() / length;
  const T factor = static_cast<T>(coeff);
  at::parallel_for(0, rows, std::max<int64_t>(1, 32768 / length), [&](int64_t first, int64_t last) {
    for (auto row = first; row < last; ++row) {
      const auto offset = row * length;
      target[offset] = source[offset];
      for (int64_t i = 1; i < length; ++i) {
        const T product = source[offset + i - 1] * factor;
        target[offset + i] = source[offset + i] - product;
      }
    }
  });
}
template<class T> void scale_cpu(const at::Tensor &x, at::Tensor &out, double scale, bool clip) {
  const auto *source = x.const_data_ptr<T>(); auto *target = out.mutable_data_ptr<T>();
  const T factor = static_cast<T>(scale);
  at::parallel_for(0, x.numel(), 32768, [&](int64_t first, int64_t last) {
    if (clip) {
      for (auto i = first; i < last; ++i) {
        const T value = source[i] * factor;
        target[i] = value < T(-1) ? T(-1) : value > T(1) ? T(1) : value;
      }
    } else {
      for (auto i = first; i < last; ++i) target[i] = source[i] * factor;
    }
  });
}
at::Tensor scale(const at::Tensor &x, double factor, bool clip, int64_t mode) {
  if (!cpu_inference(x, mode)) {
    auto result = x * factor;
    return clip ? result.clamp(-1, 1) : result;
  }
  auto result = at::empty(x.sizes(), x.options());
  if (x.scalar_type() == at::kFloat) scale_cpu<float>(x, result, factor, clip);
  else scale_cpu<double>(x, result, factor, clip);
  return result;
}
at::Tensor emphasis(const at::Tensor &x, double coeff, int64_t execution) {
  floating(x);
  if (!x.size(-1)) return x.clone();
  if (cpu_inference(x, execution)) {
    auto result = at::empty(x.sizes(), x.options());
    if (x.scalar_type() == at::kFloat) emphasis_cpu<float>(x, result, coeff);
    else emphasis_cpu<double>(x, result, coeff);
    return result;
  }
  auto tail = x.narrow(-1, 1, x.size(-1) - 1) - x.narrow(-1, 0, x.size(-1) - 1) * coeff;
  return at::cat({x.narrow(-1, 0, 1), tail}, -1);
}

}
extern "C" {
SputnikStatus sta_spectrogram(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto &x = core(cx, a[0]).tensor; const auto &window = core(cx, a[1]).tensor;
    Options o(cx, a[2], 9); floating(x);
    const auto pad = o.integer(3);
    require(pad >= 0, "ValueError", "pad must be nonnegative");
    require(o.null(4) || !(o.number(4) <= 0), "ValueError", "power must be positive or null");
    const auto norm = normalization(cx, o.at(5));
    auto input = packed(x, 1);
    if (pad) input = at::constant_pad_nd(input, {pad, pad}, 0);
    auto result = at::stft(input, o.integer(0), o.integer(1), o.integer(2), window,
      o.boolean(6), o.string(7), norm.frame, o.boolean(8), true);
    result = restore(result, x, 1, 2);
    if (norm.window) result = result / window.square().sum().sqrt();
    if (!o.null(4)) result = result.abs().pow(o.number(4));
    *out = wrap(cx, std::move(result));
  });
}
SputnikStatus sta_inverse_spectrogram(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 5); ExecutionGuard mode(integer(cx, a[4]));
    const auto &x = core(cx, a[0]).tensor; const auto &window = core(cx, a[1]).tensor;
    Options o(cx, a[2], 7); const auto norm = normalization(cx, o.at(4));
    const auto pad = o.integer(3);
    require(pad >= 0, "ValueError", "pad must be nonnegative");
    auto input = packed(x, 2);
    if (norm.window) input = input * window.square().sum().sqrt();
    const auto length = sputnik_is_null(cx, a[3]) ? std::optional<int64_t>{} : std::optional<int64_t>{integer(cx, a[3])};
    require(!length || (*length >= 0 && pad <= (std::numeric_limits<int64_t>::max() - *length) / 2),
      "ValueError", "invalid inverse spectrogram length");
    auto result = at::istft(input, o.integer(0), o.integer(1), o.integer(2), window,
      o.boolean(5), norm.frame, o.boolean(6), length ? std::optional<int64_t>(*length + 2 * pad) : std::nullopt, false);
    if (length && pad > 0) result = result.narrow(-1, pad, *length);
    *out = wrap(cx, restore(result, x, 2, 1));
  });
}
SputnikStatus sta_sinc_apply(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 6); ExecutionGuard mode(integer(cx, a[5]));
    const auto &value = core(cx, a[0]); const auto &x = value.tensor; floating(x);
    const auto &kernel = core(cx, a[1]).tensor;
    const auto width = integer(cx, a[2]), source = integer(cx, a[3]), target = integer(cx, a[4]);
    require(width >= 0 && source > 0 && target > 0, "ValueError", "invalid sinc convolution geometry");
    const auto length = x.size(-1);
    if (!length) { *out = wrap(cx, x.narrow(-1, 0, 0), value.readonly); return; }
    require(length <= (std::numeric_limits<int64_t>::max() - source + 1) / target,
      "ValueError", "resampled length exceeds int64");
    auto input = at::constant_pad_nd(x.reshape({-1, 1, length}), {width, width + source}, 0);
    auto result = at::conv1d(input, kernel, std::nullopt, std::vector<int64_t>{source}, std::vector<int64_t>{0});
    result = result.transpose(1, 2).reshape({-1, result.size(1) * result.size(2)});
    const auto count = (length * target + source - 1) / source;
    result = result.narrow(-1, 0, count);
    auto size = x.sizes().vec(); size.back() = count;
    *out = wrap(cx, result.reshape(size));
  });
}
SputnikStatus sta_sinc_weights(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 2); ExecutionGuard mode(integer(cx, a[1])); Options o(cx, a[0], 9);
    const auto source = o.integer(0), target = o.integer(1), width = o.integer(3), lowpass = o.integer(4);
    const auto base = o.number(2);
    require(source > 0 && target > 0 && width >= 0 && lowpass > 0 && base > 0 &&
      width <= (std::numeric_limits<int64_t>::max() - source) / 2,
      "ValueError", "invalid sinc kernel geometry");
    auto options = at::TensorOptions().dtype(tensor_dtype(o.string(7))).device(tensor_device(o.string(8)));
    auto index = at::arange(-width, width + source, options).reshape({1, 1, -1}) / source;
    auto phase = at::arange(target, options).reshape({-1, 1, 1}) / (-target);
    auto t = ((index + phase) * base).clamp(-lowpass, lowpass);
    at::Tensor window;
    if (o.boolean(6)) {
      const auto beta = o.null(5) ? 14.769656459379492 : o.number(5);
      auto argument = (at::ones_like(t) - (t / lowpass).square()).clamp(0, 1).sqrt() * beta;
      window = at::special_i0(argument) / at::special_i0(at::scalar_tensor(beta, options));
    } else window = (t * (pi / lowpass / 2)).cos().square();
    auto angle = t * pi;
    auto zero = angle.eq(0);
    auto sinc = at::where(zero, at::ones_like(angle), angle.sin() / (angle + zero));
    *out = wrap(cx, sinc * window * (base / source));
  });
}
SputnikStatus sta_audio_triangles(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 5); ExecutionGuard mode(integer(cx, a[4]));
    const auto &points = core(cx, a[0]).tensor;
    const auto frequencies = integer(cx, a[1]), count = integer(cx, a[2]), rate = integer(cx, a[3]);
    require(frequencies > 0 && count > 0 && points.dim() == 1 && points.size(0) - 2 == count,
      "ValueError", "invalid triangular filter geometry");
    const auto nyquist = rate / 2 - (rate < 0 && rate % 2 != 0);
    auto grid = at::linspace(0, nyquist, frequencies, at::kFloat).unsqueeze(1);
    auto left = points.narrow(0, 0, count).unsqueeze(0);
    auto middle = points.narrow(0, 1, count).unsqueeze(0);
    auto right = points.narrow(0, 2, count).unsqueeze(0);
    *out = wrap(cx, at::minimum((grid - left) / (middle - left), (right - grid) / (right - middle)).relu());
  });
}
SputnikStatus sta_audio_noise(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 5); ExecutionGuard mode(integer(cx, a[4]));
    const auto &x = core(cx, a[0]).tensor; floating(x);
    const auto &noise = core(cx, a[1]).tensor, &snr = core(cx, a[2]).tensor;
    auto signal = x, background = noise;
    if (!sputnik_is_null(cx, a[3])) {
      auto mask = at::arange(x.size(-1), x.options().dtype(at::kLong)).lt(core(cx, a[3]).tensor.unsqueeze(-1));
      signal = signal * mask; background = background * mask;
    }
    auto energy = signal.square().sum(-1), noise_energy = background.square().sum(-1);
    auto scale = (energy / noise_energy * (snr * (-std::log(10.0) / 10)).exp()).sqrt();
    *out = wrap(cx, x + noise * scale.unsqueeze(-1));
  });
}
SputnikStatus sta_audio_centroid(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); ExecutionGuard mode(integer(cx, a[2]));
    const auto &spec = core(cx, a[0]).tensor; const auto rate = integer(cx, a[1]);
    const auto nyquist = rate / 2 - (rate < 0 && rate % 2 != 0);
    auto frequencies = at::linspace(0, nyquist, spec.size(-2), spec.options()).unsqueeze(-1);
    *out = wrap(cx, (spec * frequencies).sum(-2) / spec.sum(-2));
  });
}
SputnikStatus sta_audio_amplitudes(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto &x = core(cx, a[0]).tensor;
    *out = wrap(cx, (x * (std::log(10.0) * 0.1 * number(cx, a[2]))).exp() * number(cx, a[1]));
  });
}
SputnikStatus sta_audio_project(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); ExecutionGuard mode(integer(cx, a[2]));
    const auto &x = core(cx, a[0]).tensor; const auto &matrix = core(cx, a[1]).tensor;
    *out = wrap(cx, x.transpose(-1, -2).matmul(matrix).transpose(-1, -2));
  });
}
SputnikStatus sta_decibels(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 6); ExecutionGuard mode(integer(cx, a[5]));
    const auto &x = core(cx, a[0]).tensor;
    const auto multiplier = number(cx, a[1]), amin = number(cx, a[2]), reference = number(cx, a[3]);
    require(amin > 0, "ValueError", "amin must be positive");
    const bool top = !sputnik_is_null(cx, a[4]);
    const auto limit = top ? number(cx, a[4]) : 0;
    require(!top || !(limit < 0), "ValueError", "top_db must be nonnegative");
    auto result = x.clamp_min(amin).log10() * multiplier - multiplier * reference;
    if (top) {
      require(x.dim() >= 2, "ValueError", "top_db expects frequency and time dimensions");
      const auto channels = x.dim() > 2 ? x.size(-3) : 1;
      auto batch = result.reshape({-1, channels, x.size(-2), x.size(-1)});
      result = at::maximum(batch, batch.amax({1, 2, 3}, true) - limit).reshape(x.sizes());
    }
    *out = wrap(cx, std::move(result));
  });
}
SputnikStatus sta_audio_deltas(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto &x = core(cx, a[0]).tensor;
    const auto win = integer(cx, a[1]);
    require(win >= 3, "ValueError", "win_length must be >= 3");
    require(x.dim() >= 1 && x.size(-1) > 0, "ValueError", "deltas requires nonempty time dimension");
    const auto half = (win - 1) / 2, channels = x.numel() / x.size(-1);
    auto weights = at::arange(-half, half + 1, x.options()).repeat({channels, 1, 1});
    auto input = at::pad(x.reshape({1, channels, x.size(-1)}), {half, half}, string(cx, a[2]));
    auto result = at::conv1d(input, weights, std::nullopt, std::vector<int64_t>{1},
      std::vector<int64_t>{0}, std::vector<int64_t>{1}, channels);
    *out = wrap(cx, (result / (half * (half + 1) * (2 * half + 1) / 3.0)).reshape(x.sizes()));
  });
}
SputnikStatus sta_audio_mulaw(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    auto x = core(cx, a[0]).tensor;
    const auto channels = number(cx, a[1]), mu = channels - 1;
    require(channels >= 2, "ValueError", "quantization_channels must be >= 2");
    if (boolean(cx, a[2])) {
      x = x.to(at::kFloat) * (2.0 / mu) - 1;
      *out = wrap(cx, x.sign() * ((x.abs() * std::log(channels)).exp() - 1) / mu);
    } else {
      auto value = x.sign() * (x.abs() * mu + 1).log() / std::log(channels);
      *out = wrap(cx, ((value + 1) * (mu / 2.0) + 0.5).floor().to(at::kLong));
    }
  });
}
SputnikStatus sta_audio_preemphasis(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); const auto execution = integer(cx, a[2]); ExecutionGuard mode(execution);
    *out = wrap(cx, emphasis(core(cx, a[0]).tensor, number(cx, a[1]), execution));
  });
}
SputnikStatus sta_audio_scale_clip(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); const auto execution = integer(cx, a[2]); ExecutionGuard mode(execution);
    *out = wrap(cx, scale(core(cx, a[0]).tensor, number(cx, a[1]), true, execution));
  });
}
SputnikStatus sta_audio_gain(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); const auto execution = integer(cx, a[2]); ExecutionGuard mode(execution);
    *out = wrap(cx, scale(core(cx, a[0]).tensor, std::pow(10.0, number(cx, a[1]) / 20.0), false, execution));
  });
}
SputnikStatus sta_audio_cepstra(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto &mel = core(cx, a[0]).tensor, &matrix = core(cx, a[1]).tensor;
    at::Tensor features;
    if (boolean(cx, a[2])) features = (mel + 1e-6).log();
    else {
      features = mel.clamp_min(1e-10).log10() * 10.0;
      const auto channels = mel.dim() > 2 ? mel.size(-3) : 1;
      auto batch = features.reshape({-1, channels, mel.size(-2), mel.size(-1)});
      features = at::maximum(batch, batch.amax({1, 2, 3}, true) - 80.0).reshape(mel.sizes());
    }
    *out = wrap(cx, features.transpose(-1, -2).matmul(matrix).transpose(-1, -2));
  });
}

SputnikStatus sta_audio_dct(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto count = integer(cx, a[0]), bands = integer(cx, a[1]);
    require(count > 0 && bands > 0, "ValueError", "invalid DCT dimensions");
    const bool ortho = !sputnik_is_null(cx, a[2]);
    require(!ortho || string(cx, a[2]) == "ortho", "ValueError", "norm must be null or ortho");
    auto columns = at::arange(bands, at::kFloat) + 0.5;
    auto rows = at::arange(count, at::kFloat).unsqueeze(1);
    auto result = (columns * (pi / bands) * rows).cos();
    if (ortho) {
      result.select(0, 0).mul_(1.0 / std::sqrt(2.0));
      result.mul_(std::sqrt(2.0 / bands));
    } else result.mul_(2);
    // The reference returns a transposed view. Preserve its layout as well as
    // values: BLAS accumulation can differ for an eagerly contiguous matrix.
    *out = wrap(cx, result.transpose(0, 1));
  });
}
}
