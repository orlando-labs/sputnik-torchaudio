#include "bridge.h"
#include "tensor/kernel_args.h"
#include <ATen/TensorIndexing.h>
#include <cmath>
#include <numbers>
using namespace sputnik_torch;
using namespace at::indexing;
namespace {
constexpr double pi = std::numbers::pi_v<double>;
at::Tensor wave_table(bool sine, bool integer, int64_t count, double low, double high, double phase, at::Device device) {
  require(count > 0, "ValueError", "effect modulation table is empty");
  auto point = (at::arange(count, at::TensorOptions().device(device).dtype(at::kInt)) +
    static_cast<int64_t>(phase / pi / 2 * count + 0.5)).remainder(count);
  at::Tensor value;
  if (sine) value = ((point.to(at::kDouble) / count * 2 * pi).sin() + 1) / 2;
  else {
    value = point.to(at::kDouble) * 2 / count;
    auto part = at::floor_divide(point * 4, count);
    value = at::where(part.eq(0), value + 0.5, at::where(part.eq(3), value - 1.5, 1.5 - value));
  }
  value = value * (high - low) + low;
  return integer ? at::where(value.lt(0), value - 0.5, value + 0.5).to(at::kInt) : value.to(at::kFloat);
}
}
extern "C" SputnikStatus sta_audio_effect(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); const auto op = string(cx, a[0]);
    KernelArgs k(cx, a[1], a[2]);
    const bool mutation = op == "dcshift" && !sputnik_is_null(cx, k.arg(1)) || op == "dither" && k.string(0) == "GPDF";
    ExecutionGuard mode(integer(cx, a[3]), mutation);
    auto x = k.tensor(0); at::Tensor result;
    if (mutation) writable(core(cx, k.input(0)));
    if (op == "dcshift") {
      const auto shift = k.number(0);
      if (sputnik_is_null(cx, k.arg(1)) || shift == 0) result = (x + shift).clamp(-1, 1);
      else {
        const auto gain = k.number(1), threshold = 1 - (std::abs(shift) - gain);
        const auto mask = shift > 0 ? x.gt(threshold) : x.lt(-threshold);
        auto selected = x.masked_select(mask);
        auto temp = (selected + (shift > 0 ? -threshold : threshold)) * gain / (1 - threshold);
        auto replacement = shift > 0 ? (temp + threshold + shift).clamp_max(threshold)
          : (temp - threshold + shift).clamp_min(-threshold);
        x.masked_scatter_(mask, replacement);
        auto complement = (x.masked_select(mask.logical_not()) + shift).clamp(-1, 1);
        x.masked_scatter_(mask.logical_not(), complement);
        *out = k.input(0); return;
      }
    } else if (op == "dither") {
      auto shape = x.sizes().vec();
      auto packed = x.reshape({-1, x.size(-1)});
      const auto channels = packed.size(0) - 1, time = packed.size(1) - 1;
      const auto channel = channels > 0 ? at::randint(channels, {1}, at::kLong).item<int64_t>() : 0;
      const auto position = time > 0 ? at::randint(time, {1}, at::kLong).item<int64_t>() : 0;
      auto scaled = packed * 32766;
      if (k.string(0) == "RPDF") scaled = scaled + (packed[channel][position] - 0.5);
      else if (k.string(0) == "GPDF") {
        auto gaussian = packed[channel][position];
        for (int i = 0; i < 6; ++i) {
          const auto c = at::randint(channels, {1}, at::kLong).item<int64_t>();
          const auto t = at::randint(time, {1}, at::kLong).item<int64_t>();
          gaussian.add_(packed[c][t]);
        }
        scaled = scaled + gaussian;
      } else scaled = scaled + at::bartlett_window(time + 1, packed.options()).repeat({channels + 1, 1});
      result = (scaled.round() / 32768).reshape(shape);
      if (k.boolean(1)) {
        auto error = result - x;
        result = result + at::constant_pad_nd(error, {1, 0}, 0).narrow(-1, 0, x.size(-1));
      }
    } else if (op == "overdrive") {
      auto flat = x.view({-1, x.size(-1)});
      auto temp = flat * std::pow(10.0, k.number(0) / 20) + k.number(1) / 200;
      temp = at::where(temp.lt(-1), at::full_like(temp, -2.0 / 3),
        at::where(temp.gt(1), at::full_like(temp, 2.0 / 3), temp - temp.pow(3) * (1.0 / 3)));
      auto last_in = at::zeros({flat.size(0)}, x.options()), last_out = at::zeros_like(last_in);
      std::vector<at::Tensor> frames;
      for (int64_t t = 0; t < flat.size(-1); ++t) {
        last_out = temp.select(-1, t) - last_in + last_out * 0.995;
        last_in = temp.select(-1, t);
        frames.push_back(flat.select(-1, t) * 0.5 + last_out * 0.75);
      }
      result = at::stack(frames, -1).clamp(-1, 1).view(x.sizes());
    } else if (op == "phaser") {
      const auto rate = k.integer(0);
      const auto delay_length = static_cast<int64_t>(k.number(3) * 0.001 * rate + 0.5);
      const auto mod_length = static_cast<int64_t>(rate / k.number(5) + 0.5);
      require(delay_length > 0, "ValueError", "phaser delay must be positive");
      auto flat = x.view({-1, x.size(-1)}) * k.number(1);
      auto table = wave_table(k.boolean(6), true, mod_length, 1, delay_length, pi / 2, x.device());
      std::vector<at::Tensor> delays(delay_length), frames;
      for (auto &value : delays) value = at::zeros({flat.size(0)}, x.options()) * k.number(4);
      int64_t delay = 0, modulation = 0;
      for (int64_t t = 0; t < flat.size(-1); ++t) {
        const auto index = (delay + table[modulation].item<int64_t>()) % delay_length;
        modulation = (modulation + 1) % mod_length; delay = (delay + 1) % delay_length;
        auto value = flat.select(-1, t) + delays[index];
        delays[delay] = value * k.number(4); frames.push_back(value);
      }
      result = (at::stack(frames, -1) * k.number(2)).clamp(-1, 1).view(x.sizes());
    } else if (op == "flanger") {
      require(x.dim() >= 2 && x.size(-2) <= 4, "ValueError", "flanger requires at most four channels");
      require(k.string(7) == "sinusoidal" || k.string(7) == "triangular", "ValueError", "invalid flanger modulation");
      require(k.string(8) == "linear" || k.string(8) == "quadratic", "ValueError", "invalid flanger interpolation");
      auto flat = x.view({-1, x.size(-2), x.size(-1)});
      const auto rate = k.integer(0), channels = flat.size(1);
      const auto feedback = k.number(3) / 100, width = k.number(4) / 100, phase = k.number(6) / 100;
      const auto low = k.number(1) / 1000, depth = k.number(2) / 1000;
      const auto length = static_cast<int64_t>((low + depth) * rate + 0.5) + 2;
      const auto mod_length = static_cast<int64_t>(rate / k.number(5));
      auto table = wave_table(k.string(7) == "sinusoidal", false, mod_length,
        std::floor(low * rate + 0.5), length - 2.0, 3 * pi / 2, x.device());
      auto buffer = at::zeros({flat.size(0), channels, length}, x.options());
      auto last = at::zeros({flat.size(0), channels}, x.options());
      auto channel_index = at::arange(channels, x.options().dtype(at::kLong));
      auto channel_phase = (channel_index * mod_length * phase + 0.5).to(at::kLong);
      std::vector<at::Tensor> frames; int64_t position = 0, modulation = 0;
      for (int64_t t = 0; t < flat.size(-1); ++t) {
        position = (position + length - 1) % length;
        auto delays = table.index_select(0, (channel_phase + modulation).remainder(mod_length));
        auto fraction = delays.frac(), integer = delays.floor().to(at::kLong);
        buffer.select(-1, position).copy_(flat.select(-1, t) + last * feedback);
        auto first = buffer.index({Slice(), channel_index, (integer + position).remainder(length)});
        auto second = buffer.index({Slice(), channel_index, (integer + position + 1).remainder(length)});
        if (k.string(8) == "linear") last = first + (second - first) * fraction;
        else {
          auto third = buffer.index({Slice(), channel_index, (integer + position + 2).remainder(length)}) - first;
          auto delta = second - first;
          last = first + ((third * 0.5 - delta) * fraction + delta * 2 - third * 0.5) * fraction;
        }
        frames.push_back(flat.select(-1, t) * (1 / (1 + width)) + last * (width / (1 + width) * (1 - std::abs(feedback))));
        modulation = (modulation + 1) % mod_length;
      }
      result = at::stack(frames, -1).clamp(-1, 1).view(x.sizes());
    } else throw Error("ValueError", "unknown audio effect");
    *out = k.result(std::move(result));
  });
}
