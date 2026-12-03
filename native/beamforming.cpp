#include "bridge.h"
#include "tensor/kernel_args.h"
using namespace sputnik_torch;
namespace {
at::Tensor matrix_trace(const at::Tensor &x) { return x.diagonal(0, -2, -1).sum(-1); }
void validate_psd(const at::Tensor &x) {
  require(x.is_complex(), "TypeError", "PSD matrices must be complex");
  require(x.dim() >= 3 && x.size(-1) == x.size(-2), "ValueError", "PSD matrices require equal channel dimensions");
}
void compatible(const at::Tensor &x, const at::Tensor &y) {
  validate_psd(x); validate_psd(y);
  require(x.sizes() == y.sizes(), "ValueError", "PSD matrices require equal shapes");
}
at::Tensor regularize(const at::Tensor &x, double reg) {
  auto amount = at::real(matrix_trace(x)).unsqueeze(-1).unsqueeze(-1) * reg + 1e-8;
  return x + amount * at::eye(x.size(-1), x.options());
}
at::Tensor reference(const at::Tensor &x, SputnikCtx *cx, SputnikValue ref, bool matrix) {
  if (sputnik_is_int(cx, ref)) return x.select(-1, integer(cx, ref));
  auto vector = core(cx, ref).tensor.to(x.scalar_type());
  return matrix ? (x * vector.unsqueeze(-2).unsqueeze(-2)).sum(-1) : (x * vector.unsqueeze(-2)).sum(-1);
}
}
extern "C" SputnikStatus sta_audio_beamforming(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    KernelArgs k(cx, a[1], a[2]); const auto op = string(cx, a[0]);
    auto x = k.tensor(0); at::Tensor result;
    if (op == "psd") {
      require(x.dim() >= 3, "ValueError", "PSD requires channel/frequency/time input");
      x = x.transpose(-3, -2);
      result = at::einsum("...ct,...et->...tce", {x, x.conj()});
      if (!sputnik_is_null(cx, k.input(1))) {
        auto mask = k.tensor(1); auto expected = x.sizes().vec(); expected.erase(expected.end() - 2);
        require(mask.sizes() == at::IntArrayRef(expected), "ValueError", "PSD mask shape mismatch");
        if (k.boolean(0)) mask = mask / (mask.sum(-1, true) + k.number(1));
        result = result * mask.unsqueeze(-1).unsqueeze(-1);
      }
      result = result.sum(-3);
    } else if (op == "rtf_evd") {
      validate_psd(x); result = std::get<1>(at::linalg_eigh(x)).select(-1, x.size(-1) - 1);
    } else if (op == "beamform") {
      auto spec = k.tensor(1);
      require(x.is_complex() && spec.is_complex(), "TypeError", "beamforming inputs must be complex");
      require(x.dim() >= 2 && spec.dim() == x.dim() + 1, "ValueError", "beamforming rank mismatch");
      auto expected = spec.sizes().vec(); expected.resize(expected.size() - 3);
      auto leading = x.sizes().vec(); leading.resize(leading.size() - 2);
      require(leading == expected, "ValueError", "beamforming leading shape mismatch");
      result = at::einsum("...fc,...cft->...ft", {x.conj(), spec});
    } else {
      auto noise = k.tensor(1);
      if (op == "mvdr_rtf") {
        validate_psd(noise);
        require(x.is_complex() && x.sizes() == noise.sizes().slice(0, noise.dim() - 1), "ValueError", "RTF/noise shape mismatch");
      } else compatible(x, noise);
      if (k.boolean(0)) noise = regularize(noise, k.number(1));
      if (op == "mvdr_souden") {
        auto numerator = at::linalg_solve(noise, x);
        auto weights = numerator / (matrix_trace(numerator).unsqueeze(-1).unsqueeze(-1) + k.number(2));
        result = reference(weights, cx, k.arg(3), true);
      } else if (op == "mvdr_rtf") {
        auto numerator = at::linalg_solve(noise, x.unsqueeze(-1)).squeeze(-1);
        auto denominator = at::einsum("...d,...d->...", {x.conj(), numerator});
        result = numerator / (at::real(denominator).unsqueeze(-1) + k.number(2));
        if (!sputnik_is_null(cx, k.arg(3))) result = result * reference(x.conj(), cx, k.arg(3), false).unsqueeze(-1);
      } else if (op == "rtf_power") {
        const auto count = k.integer(2);
        require(count > 0, "ValueError", "RTF iteration count must be positive");
        auto phi = at::linalg_solve(noise, x);
        result = reference(phi, cx, k.arg(3), true).unsqueeze(-1);
        if (count >= 2) {
          for (int64_t i = 0; i < count - 2; ++i) result = phi.matmul(result);
          result = x.matmul(result);
        } else result = noise.matmul(result);
        result = result.squeeze(-1);
      } else throw Error("ValueError", "unknown beamforming kernel");
    }
    *out = wrap(cx, std::move(result));
  });
}
