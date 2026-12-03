#include "bridge.h"
#include "tensor/kernel_args.h"
using namespace sputnik_torch;
extern "C" {
SputnikStatus sta_model_gru(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 5); ExecutionGuard mode(integer(cx, a[4]));
    require(sputnik_is_list(cx, a[2]) && sputnik_list_len(cx, a[2]) == 4,
      "ArgumentError", "GRU requires four parameter tensors");
    std::vector<at::Tensor> weights;
    for (size_t i = 0; i < 4; ++i) weights.push_back(core(cx, sputnik_list_at(cx, a[2], i)).tensor);
    auto result = at::gru(core(cx, a[0]).tensor, core(cx, a[1]).tensor, weights,
      true, 1, 0.0, boolean(cx, a[3]), false, true);
    const SputnikValue values[] = {wrap(cx, std::get<0>(result)), wrap(cx, std::get<1>(result))};
    *out = sputnik_make_list(cx, values, 2);
  });
}
SputnikStatus sta_model_load(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); ExecutionGuard mode(integer(cx, a[2]), true); at::NoGradGuard no_grad;
    auto &target = core(cx, a[0]); writable(target);
    const auto &source = core(cx, a[1]);
    require(target.tensor.sizes() == source.tensor.sizes(), "Torch.Errors.ShapeError", "state tensor shape mismatch");
    target.tensor.copy_(source.tensor); *out = a[0];
  });
}
SputnikStatus sta_model_categorical(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 2); ExecutionGuard mode(integer(cx, a[1]));
    *out = wrap(cx, at::multinomial(core(cx, a[0]).tensor, 1));
  });
}
SputnikStatus sta_model_stretch(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    auto value = core(cx, a[0]).tensor;
    *out = wrap(cx, value.repeat_interleave(integer(cx, a[1]), -2).repeat_interleave(integer(cx, a[2]), -1));
  });
}
SputnikStatus sta_model_place(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 5); ExecutionGuard mode(integer(cx, a[4]), true);
    auto &c = core(cx, a[0]); writable(c);
    auto device = tensor_device(string(cx, a[1]));
    const auto name = string(cx, a[2]);
    auto type = name == "same" ? c.tensor.scalar_type() : tensor_dtype(name);
    require(name == "same" || c10::isFloatingType(type) || c10::isComplexType(type),
      "TypeError", "model dtype must be floating point or complex");
    if (!c.tensor.is_floating_point() && !c.tensor.is_complex()) type = c.tensor.scalar_type();
    if (boolean(cx, a[3])) {
      at::NoGradGuard no_grad;
      auto moved = c.tensor.to(device, type);
      auto gradient = c.tensor.grad();
      c.tensor.set_data(moved);
      if (gradient.defined()) gradient.set_data(gradient.to(device, type));
    } else c.tensor = c.tensor.to(device, type);
    *out = sputnik_make_null(cx);
  });
}
SputnikStatus sta_model_uniform(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 3); ExecutionGuard mode(integer(cx, a[2]), true); at::NoGradGuard no_grad;
    auto &c = core(cx, a[0]); writable(c); const auto bound = number(cx, a[1]);
    c.tensor.uniform_(-bound, bound); *out = sputnik_make_null(cx);
  });
}
SputnikStatus sta_model_dropout(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    *out = wrap(cx, at::dropout(core(cx, a[0]).tensor, number(cx, a[1]), boolean(cx, a[2])));
  });
}
SputnikStatus sta_model_attention(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 6); ExecutionGuard mode(integer(cx, a[5]));
    auto mask = sputnik_is_null(cx, a[3]) ? std::optional<at::Tensor>() : std::optional<at::Tensor>(core(cx, a[3]).tensor);
    *out = wrap(cx, at::scaled_dot_product_attention(core(cx, a[0]).tensor, core(cx, a[1]).tensor,
      core(cx, a[2]).tensor, mask, number(cx, a[4]), false));
  });
}
}
