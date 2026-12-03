#include "bridge.h"
#include "tensor/kernel_args.h"
#include <cmath>
using namespace sputnik_torch;
extern "C" SputnikStatus sta_audio_analysis(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    const auto op = string(cx, a[0]); KernelArgs k(cx, a[1], a[2]);
    auto x = k.tensor(0); at::Tensor result;
    if (op == "loudness_gate") {
      require(x.dim() >= 2 && x.size(-2) <= 5, "ValueError", "loudness accepts at most five channels");
      const auto samples = static_cast<int64_t>(std::nearbyint(0.4 * k.integer(0)));
      const auto step = static_cast<int64_t>(std::nearbyint(samples * 0.25));
      auto energy = x.square().unfold(-1, samples, step).mean(-1);
      auto gains = at::tensor({1.0, 1.0, 1.0, 1.41, 1.41}, x.options()).narrow(0, 0, x.size(-2));
      auto weighted = (gains.unsqueeze(-1) * energy).sum(-2);
      auto loudness = weighted.log10() * 10 - 0.691;
      auto gated = loudness.gt(-70).unsqueeze(-2);
      auto filtered = (gated * energy).sum(-1) / at::count_nonzero(gated, std::vector<int64_t>{-1});
      auto relative = (gains * filtered).sum(-1).log10() * 10 - 0.691 - 10;
      gated = at::logical_and(gated.squeeze(-2), loudness.gt(relative.unsqueeze(-1))).unsqueeze(-2);
      filtered = (gated * energy).sum(-1) / at::count_nonzero(gated, std::vector<int64_t>{-1});
      result = (gains * filtered).sum(-1).log10() * 10 - 0.691;
    } else if (op == "pitch") {
      const auto rate = k.integer(0), smoothing = k.integer(2), low = k.integer(3), high = k.integer(4);
      require(x.dim() >= 1 && rate > 0 && low > 0 && high > 0 && smoothing > 0 && k.number(1) > 0,
        "ValueError", "pitch parameters must be positive");
      const auto lags = static_cast<int64_t>(std::ceil(double(rate) / low));
      const auto size = static_cast<int64_t>(std::ceil(rate * k.number(1)));
      const auto frames = (x.size(-1) + size - 1) / size;
      const auto length = x.size(-1);
      auto shape = x.sizes().vec();
      auto padded = at::constant_pad_nd(x.reshape({-1, length}), {0, lags + frames * size - length}, 0);
      std::vector<at::Tensor> columns;
      auto first = padded.narrow(-1, 0, frames * size).unfold(-1, size, size);
      auto first_norm = (at::linalg_vector_norm(first, 2, {-1}) + 1e-9).pow(2);
      for (int64_t lag = 1; lag <= lags; ++lag) {
        auto second = padded.narrow(-1, lag, frames * size).unfold(-1, size, size);
        auto value = (first * second).sum(-1) / first_norm /
          (at::linalg_vector_norm(second, 2, {-1}) + 1e-9).pow(2);
        columns.push_back(value.unsqueeze(-1));
      }
      auto correlation = at::cat(columns, -1);
      const auto minimum = static_cast<int64_t>(std::ceil(double(rate) / high)), half = lags / 2;
      auto best = correlation.narrow(-1, minimum, lags - minimum).max(-1);
      auto early = correlation.narrow(-1, minimum, half - minimum).max(-1);
      auto index = at::where(std::get<0>(early) > std::get<0>(best) * 0.99,
        std::get<1>(early), std::get<1>(best)) + minimum + 1;
      const auto pad = (smoothing - 1) / 2;
      auto median_input = at::cat({index.narrow(-1, 0, 1).expand({index.size(0), pad}), index}, -1);
      auto smoothed = std::get<0>(median_input.unfold(-1, smoothing, 1).median(-1));
      result = rate / (smoothed.to(at::kFloat) + 1e-9);
      shape.back() = result.size(-1); result = result.reshape(shape);
    } else if (op == "fix_length") {
      const auto length = k.integer(0);
      result = x.size(-1) > length ? x.narrow(-1, 0, length) : at::constant_pad_nd(x, {0, length - x.size(-1)}, 0);
    } else if (op == "frechet") {
      const auto sx = k.tensor(1), my = k.tensor(2), sy = k.tensor(3);
      require(x.dim() == 1 && sx.dim() == 2 && sx.size(0) == sx.size(1) && sx.size(0) == x.size(0),
        "ValueError", "Frechet requires a mean vector and square covariance");
      require(x.sizes() == my.sizes() && sx.sizes() == sy.sizes(), "ValueError", "Frechet distribution shapes must match");
      result = (x - my).square().sum() + sx.trace() + sy.trace() - at::real(at::linalg_eigvals(sx.matmul(sy)).sqrt()).sum() * 2;
    } else throw Error("ValueError", "unknown audio analysis operator");
    *out = wrap(cx, std::move(result));
  });
}
