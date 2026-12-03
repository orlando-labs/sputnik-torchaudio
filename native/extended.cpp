#include "bridge.h"
#include "tensor/kernel_args.h"
#include <cmath>
#include <numbers>
using namespace sputnik_torch;
namespace {
constexpr double pi = std::numbers::pi_v<double>;
at::Tensor cmn_cpu(const at::Tensor &source, const std::vector<int64_t> &begins,
    const std::vector<int64_t> &ends, bool variance, SputnikCtx *cx) {
#pragma clang fp contract(off)
  const auto frames = source.size(-2), features = source.size(-1);
  auto x = source.contiguous().reshape({-1, frames, features});
  auto output = at::empty_like(x);
  auto initial = x.narrow(1, begins[0], ends[0] - begins[0]);
  auto sums = initial.sum(1).contiguous();
  auto squares = variance ? initial.square().cumsum(1).select(1, initial.size(1) - 1).contiguous() : at::Tensor();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "audio_cmn_cpu", [&] {
    const auto *input = x.const_data_ptr<scalar_t>();
    auto *result = output.mutable_data_ptr<scalar_t>();
    auto *sum = sums.mutable_data_ptr<scalar_t>();
    auto *sumsq = variance ? squares.mutable_data_ptr<scalar_t>() : nullptr;
    for (int64_t t = 0; t < frames; ++t) {
      require((t % 128 != 0) || !sputnik_task_cancelled(cx), "CancelledError", "CMN cancelled");
      const auto count = ends[t] - begins[t];
      for (int64_t b = 0; b < x.size(0); ++b) {
        for (int64_t f = 0; f < features; ++f) {
          const auto state = b * features + f, offset = (b * frames + t) * features + f;
          if (t > 0 && begins[t] > begins[t - 1]) {
            const auto value = input[(b * frames + begins[t - 1]) * features + f];
            sum[state] -= value;
            if (variance) sumsq[state] -= value * value;
          }
          if (t > 0 && ends[t] > ends[t - 1]) {
            const auto value = input[(b * frames + ends[t - 1]) * features + f];
            sum[state] += value;
            if (variance) sumsq[state] += value * value;
          }
          auto value = input[offset] - sum[state] / scalar_t(count);
          if (variance) {
            const auto var = sumsq[state] / scalar_t(count) - (sum[state] * sum[state]) / scalar_t(count * count);
            value = count == 1 ? scalar_t(0) : value * std::pow(var, scalar_t(-0.5));
          }
          result[offset] = value;
        }
      }
    }
  });
  return output.reshape(source.sizes());
}
at::Tensor convolution(at::Tensor x, at::Tensor y, const std::string &mode, bool fft) {
  require(x.dim() == y.dim() && x.dim() > 0, "ValueError", "convolution operands require equal positive rank");
  require(mode == "full" || mode == "valid" || mode == "same", "ValueError", "convolution mode must be full, valid or same");
  auto shape = x.sizes().vec();
  for (int64_t i = 0; i < x.dim() - 1; ++i) {
    require(x.size(i) == y.size(i) || x.size(i) == 1 || y.size(i) == 1, "ValueError", "convolution leading dimensions do not broadcast");
    shape[i] = std::max(x.size(i), y.size(i));
  }
  const auto xs = x.size(-1), ys = y.size(-1);
  require(xs > 0 && ys > 0 && xs <= std::numeric_limits<int64_t>::max() - ys + 1,
    "ValueError", "invalid convolution length");
  const auto length = xs + ys - 1;
  at::Tensor result;
  if (fft) result = at::fft_irfft(at::fft_rfft(x, length) * at::fft_rfft(y, length), length);
  else {
    if (xs < ys) std::swap(x, y);
    shape.back() = x.size(-1); x = x.expand(shape);
    shape.back() = y.size(-1); y = y.expand(shape);
    auto input = x.reshape({1, -1, x.size(-1)});
    auto weights = y.reshape({-1, 1, y.size(-1)}).flip({-1});
    result = at::conv1d(input, weights, std::nullopt, std::vector<int64_t>{1},
      std::vector<int64_t>{y.size(-1) - 1}, std::vector<int64_t>{1}, input.size(1));
    shape.back() = length; result = result.reshape(shape);
  }
  const auto target = mode == "same" ? xs : mode == "valid" ? std::abs(xs - ys) + 1 : length;
  return mode == "full" ? result : result.narrow(-1, (length - target) / 2, target);
}
at::Tensor phase_vocoder(const at::Tensor &source, double rate, const at::Tensor &advance) {
  require(source.is_complex() && source.dim() >= 2 && rate > 0 && std::isfinite(rate),
    "ValueError", "phase vocoder requires complex frequency/time input and positive rate");
  auto shape = source.sizes().vec();
  auto x = source.reshape({-1, source.size(-2), source.size(-1)});
  auto steps = at::arange(0, x.size(-1), rate, at::real(x).options());
  auto alpha = steps.remainder(1.0);
  auto first = x.narrow(-1, 0, 1).angle();
  x = at::constant_pad_nd(x, {0, 2}, 0);
  auto a = x.index_select(-1, steps.to(at::kLong));
  auto b = x.index_select(-1, (steps + 1).to(at::kLong));
  auto phase = b.angle() - a.angle() - advance;
  phase = phase - (phase / (2 * pi)).round() * (2 * pi);
  phase = phase + advance;
  phase = at::cat({first, phase.narrow(-1, 0, std::max<int64_t>(0, phase.size(-1) - 1))}, -1).cumsum(-1);
  auto magnitude = alpha * b.abs() + (1 - alpha) * a.abs();
  shape.back() = steps.numel();
  return at::polar(magnitude, phase).reshape(shape);
}
at::Tensor fade_curve(int64_t count, const std::string &shape, bool out, at::Device device) {
  auto t = at::linspace(0, 1, count, at::TensorOptions().device(device).dtype(at::kFloat));
  if (shape == "linear") return out ? 1 - t : t;
  if (shape == "exponential") return out ? at::pow(2, -t) * (1 - t) : at::pow(2, t - 1) * t;
  if (shape == "logarithmic") return out ? (1.1 - t).log10() + 1 : (0.1 + t).log10() + 1;
  if (shape == "quarter_sine") return (t * (pi / 2) + (out ? pi / 2 : 0)).sin();
  if (shape == "half_sine") return (t * pi + (out ? pi / 2 : -pi / 2)).sin() / 2 + 0.5;
  return t; // upstream leaves the initial linear ramp for an unknown shape.
}
}
extern "C" SputnikStatus sta_audio_extended(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto op = string(cx, a[0]); KernelArgs k(cx, a[1], a[2]);
    const auto &x = k.tensor(0); at::Tensor result;
    if (op == "convolve" || op == "fftconvolve") result = convolution(x, k.tensor(1), k.string(0), op == "fftconvolve");
    else if (op == "reverse") result = x.flip({-1});
    else if (op == "randn") result = at::randn_like(x);
    else if (op == "seed") { at::manual_seed(k.integer(0)); *out = k.input(0); return; }
    else if (op == "phase_vocoder") {
      if (k.number(0) == 1) { *out = sputnik_list_at(cx, a[1], 0); return; }
      result = phase_vocoder(x, k.number(0), k.tensor(1));
    } else if (op == "phase_init") {
      auto dtype = x.scalar_type() == at::kDouble ? at::kComplexDouble : at::kComplexFloat;
      result = k.boolean(0) ? at::rand(x.sizes(), x.options().dtype(dtype)) : at::ones(x.sizes(), x.options().dtype(dtype));
    } else if (op == "fade") {
      const auto in = k.integer(0), finish = k.integer(1), length = x.size(-1);
      require(in >= 0 && finish >= 0 && in <= length && finish <= length, "ValueError", "fade exceeds waveform length");
      auto options = at::TensorOptions().dtype(at::kFloat).device(x.device());
      auto fade_in = at::cat({fade_curve(in, k.string(2), false, x.device()), at::ones({length - in}, options)}).clamp(0, 1);
      auto fade_out = at::cat({at::ones({length - finish}, options), fade_curve(finish, k.string(2), true, x.device())}).clamp(0, 1);
      result = fade_in * fade_out * x;
    } else if (op == "inverse_mel") {
      require(x.dim() >= 2 && x.size(-2) == k.tensor(1).size(-1), "ValueError", "incorrect mel bin count");
      auto packed = x.view({-1, x.size(-2), x.size(-1)});
      auto solved = std::get<0>(at::linalg_lstsq(k.tensor(1).transpose(-1, -2).unsqueeze(0), packed,
        std::nullopt, k.string(0))).relu();
      auto shape = x.sizes().vec(); shape[shape.size() - 2] = k.tensor(1).size(0);
      result = solved.view(shape);
    } else if (op == "mask") {
      const auto dim = x.dim(), axis = k.integer(2); auto limit = k.integer(0);
      const auto proportion = k.number(3); const auto iid = k.boolean(4);
      require(dim >= (iid ? 3 : 2), "ValueError", "mask input has insufficient dimensions");
      require(axis == dim - 2 || axis == dim - 1, "ValueError", "mask axis must be frequency or time");
      require(proportion >= 0 && proportion <= 1, "ValueError", "mask p must be in [0,1]");
      if (proportion != 1) limit = std::min(limit, static_cast<int64_t>(x.size(axis) * proportion));
      if (limit < 1) { *out = sputnik_list_at(cx, a[1], 0); return; }
      const auto value = k.number(1);
      auto random_shape = iid ? std::vector<int64_t>(x.sizes().begin(), x.sizes().end() - 2) : std::vector<int64_t>{1};
      auto options = iid ? x.options() : at::TensorOptions().dtype(at::kFloat);
      auto width = at::rand(random_shape, options) * limit;
      auto start = (at::rand(random_shape, options) * (x.size(axis) - width)).to(at::kLong);
      auto end = start + width.to(at::kLong);
      if (iid) { start = start.unsqueeze(-1).unsqueeze(-1); end = end.unsqueeze(-1).unsqueeze(-1); }
      else { start = start.squeeze(); end = end.squeeze(); }
      auto index = at::arange(x.size(axis), x.options());
      auto mask = (index >= start) & (index < end);
      const auto tensor_value = k.boolean(5);
      if (iid) {
        auto transposed = x.transpose(axis, -1);
        result = (tensor_value ? transposed.masked_fill(mask, k.tensor(1)) : transposed.masked_fill(mask, value)).transpose(axis, -1);
      } else {
        if (axis == dim - 2) mask = mask.unsqueeze(-1);
        result = tensor_value ? x.masked_fill(mask, k.tensor(1)) : x.masked_fill(mask, value);
      }
    } else if (op == "cmn") {
      require(x.dim() >= 2, "ValueError", "CMN requires frame and feature dimensions");
      const auto window = k.integer(0), minimum = k.integer(1), frames = x.size(-2);
      const auto center = k.boolean(2), variance = k.boolean(3);
      require(window > 0 && minimum > 0, "ValueError", "CMN windows must be positive");
      std::vector<int64_t> begins, ends;
      for (int64_t t = 0; t < frames; ++t) {
        auto begin = center ? t - window / 2 : t - window;
        auto end = center ? begin + window : t + 1;
        if (begin < 0) { end -= begin; begin = 0; }
        if (!center && end > t) end = std::max(t + 1, minimum);
        if (end > frames) { begin = std::max<int64_t>(0, begin - (end - frames)); end = frames; }
        begins.push_back(begin); ends.push_back(end);
      }
      if (frames > 0 && x.device().is_cpu() && (x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble) &&
          (!at::GradMode::is_enabled() || !x.requires_grad())) {
        *out = wrap(cx, cmn_cpu(x, begins, ends, variance, cx)); return;
      }
      auto indices = at::TensorOptions().dtype(at::kLong).device(x.device());
      auto begin = at::tensor(begins, at::kLong).to(x.device());
      auto end = at::tensor(ends, at::kLong).to(x.device());
      auto shape = std::vector<int64_t>(x.dim(), 1); shape[shape.size() - 2] = frames;
      auto count = (end - begin).to(x.scalar_type()).reshape(shape);
      auto zero_shape = x.sizes().vec(); zero_shape[zero_shape.size() - 2] = 1;
      auto prefix = at::cat({at::zeros(zero_shape, x.options()), x.cumsum(-2)}, -2);
      auto sum = prefix.index_select(-2, end) - prefix.index_select(-2, begin);
      result = x - sum / count;
      if (variance) {
        auto squares = at::cat({at::zeros(zero_shape, x.options()), x.square().cumsum(-2)}, -2);
        auto sumsq = squares.index_select(-2, end) - squares.index_select(-2, begin);
        auto var = sumsq / count - sum.square() / count.square();
        result = at::where(count.eq(1), at::zeros_like(result), result * var.pow(-0.5));
      }
    } else if (op == "speed_lengths") {
      result = (x * k.integer(0) / k.integer(1)).ceil().to(x.scalar_type());
    } else if (op == "speed_index") {
      result = at::randint(k.integer(0), std::vector<int64_t>{}, at::TensorOptions().dtype(at::kLong));
    } else throw Error("ArgumentError", "unknown extended audio operator: " + op);
    *out = wrap(cx, std::move(result));
  });
}
