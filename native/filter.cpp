#include "bridge.h"
#include <ATen/Parallel.h>
#include <torch/csrc/autograd/custom_function.h>
using namespace sputnik_torch;
namespace {
template<class T> void recurrence_cpu(const at::Tensor &input, const at::Tensor &coeff, at::Tensor &padded) {
  const auto channels = coeff.size(0), order = coeff.size(1), length = input.size(-1);
  const auto *x = input.const_data_ptr<T>(), *a = coeff.const_data_ptr<T>();
  auto *y = padded.mutable_data_ptr<T>();
  const auto body = [&](int64_t first, int64_t last) {
    for (auto row = first; row < last; ++row) {
      const auto *weights = a + (row % channels) * order;
      const auto *source = x + row * length;
      auto *result = y + row * (length + order - 1) + order - 1;
      for (int64_t t = 0; t < length; ++t) {
        // Include the initially zero current output: nonfinite a0 propagates
        // exactly as the reference padded-window dot product.
        T feedback = weights[0] * T(0);
        for (int64_t i = 1; i < order; ++i) feedback += weights[i] * result[t - i];
        result[t] = source[t] - feedback;
      }
    }
  };
  const auto rows = input.size(0) * channels;
  if (input.numel() >= 32768 && rows > 1) at::parallel_for(0, rows, 1, body);
  else body(0, rows);
}
at::Tensor iir_forward(const at::Tensor &input, const at::Tensor &coeff) {
  const auto order = coeff.size(1), length = input.size(-1);
  auto padded = at::zeros({input.size(0), input.size(1), length + order - 1}, input.options());
  if (input.is_cpu()) {
    auto x = input.contiguous(), a = coeff.contiguous();
    if (x.scalar_type() == at::kDouble) recurrence_cpu<double>(x, a, padded);
    else recurrence_cpu<float>(x, a, padded);
  } else {
    auto weights = coeff.flip({1}).unsqueeze(2);
    for (int64_t t = 0; t < length; ++t) {
      auto previous = padded.narrow(-1, t, order);
      auto feedback = previous.transpose(0, 1).matmul(weights).squeeze(-1).transpose(0, 1);
      padded.select(-1, t + order - 1).copy_(input.select(-1, t) - feedback);
    }
  }
  return padded.narrow(-1, order - 1, length);
}
class IIR : public torch::autograd::Function<IIR> {
public:
  static at::Tensor forward(torch::autograd::AutogradContext *context, at::Tensor input, at::Tensor coeff) {
    auto result = iir_forward(input, coeff);
    context->save_for_backward({coeff, result});
    return result;
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext *context,
                                               torch::autograd::variable_list gradients) {
    auto saved = context->get_saved_variables();
    const auto &a = saved[0], &y = saved[1];
    auto adjoint = IIR::apply(gradients[0].flip({2}).contiguous(), a).flip({2});
    at::Tensor da;
    if (context->needs_input_grad(1)) {
      const auto channels = a.size(0), order = a.size(1);
      auto windows = at::constant_pad_nd(y, {order - 1, 0}, 0).unfold(2, order, 1)
        .transpose(0, 1).reshape({channels, -1, order});
      da = -adjoint.transpose(0, 1).reshape({channels, 1, -1}).matmul(windows).squeeze(1).flip({1});
    }
    return {context->needs_input_grad(0) ? adjoint : at::Tensor{}, da};
  }
};
}
extern "C" SputnikStatus sta_audio_lfilter(SputnikCtx *cx, const SputnikValue *args, size_t count, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(count, 6); const auto execution = integer(cx, args[5]); ExecutionGuard mode(execution);
    require(execution < 4, "Torch.Errors.ONNXError", "lfilter ONNX export is not implemented");
    auto x = core(cx, args[0]).tensor;
    auto a = core(cx, args[1]).tensor, b = core(cx, args[2]).tensor;
    require(a.sizes() == b.sizes() && a.dim() >= 1 && a.dim() <= 2 && a.size(-1) > 0,
      "ValueError", "lfilter requires equal nonempty coefficient vectors or matrices");
    require(x.dim() >= 1 && (x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble),
      "ValueError", "lfilter requires a floating waveform with a time dimension");
    require(x.scalar_type() == a.scalar_type() && x.scalar_type() == b.scalar_type() &&
      x.device() == a.device() && x.device() == b.device(), "ValueError", "lfilter input and coefficients must share dtype/device");
    if (a.dim() == 2) {
      if (boolean(cx, args[4]))
        require(x.dim() >= 2 && x.size(-2) == a.size(0), "ValueError", "lfilter channel/filter batch mismatch");
      else {
        auto shape = x.sizes().vec(); shape.insert(shape.end() - 1, a.size(0));
        x = x.unsqueeze(-2).expand(shape);
      }
    } else { a = a.unsqueeze(0); b = b.unsqueeze(0); }
    auto shape = x.sizes().vec();
    const auto channels = a.size(0), order = a.size(1), length = x.size(-1);
    auto input = x.reshape({-1, channels, length});
    auto a0 = a.narrow(1, 0, 1);
    auto weights = (b / a0).flip({1}).contiguous().unsqueeze(1);
    auto fir = at::conv1d(at::constant_pad_nd(input, {order - 1, 0}, 0), weights,
      std::nullopt, std::vector<int64_t>{1}, std::vector<int64_t>{0}, std::vector<int64_t>{1}, channels);
    auto normalized = a / a0;
    auto result = at::GradMode::is_enabled() && (fir.requires_grad() || normalized.requires_grad())
      ? IIR::apply(fir, normalized) : iir_forward(fir, normalized);
    if (boolean(cx, args[3])) result = result.clamp(-1, 1);
    *out = wrap(cx, result.reshape(shape));
  });
}
