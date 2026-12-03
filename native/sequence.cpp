#include "bridge.h"
#include "tensor/kernel_args.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <cmath>
using namespace sputnik_torch;
namespace {
void validate_transducer(const at::Tensor &logits, const at::Tensor &targets,
    const at::Tensor &lengths, const at::Tensor &target_lengths, int64_t blank) {
  require(logits.dim() == 4 && targets.dim() == 2 && lengths.dim() == 1 && target_lengths.dim() == 1 &&
    targets.size(0) == logits.size(0) && lengths.size(0) == logits.size(0) && target_lengths.size(0) == logits.size(0),
    "ValueError", "RNNT input shapes are incompatible");
  require(targets.scalar_type() == at::kInt && lengths.scalar_type() == at::kInt && target_lengths.scalar_type() == at::kInt,
    "TypeError", "RNNT targets and lengths must be int32");
  require(blank >= 0 && blank < logits.size(3), "ValueError", "invalid RNNT blank index");
}
template<class T> T log_add(T a, T b) {
  if (a == -std::numeric_limits<T>::infinity()) return b;
  if (b == -std::numeric_limits<T>::infinity()) return a;
  return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}
std::pair<at::Tensor, at::Tensor> transducer_cpu(const at::Tensor &logits, const at::Tensor &targets,
    const at::Tensor &lengths, const at::Tensor &target_lengths, int64_t blank, bool softmax, bool backward) {
#pragma clang fp contract(off)
  auto input = logits.contiguous();
  auto labels = targets.contiguous(), times = lengths.contiguous(), sizes = target_lengths.contiguous();
  auto costs = at::empty({logits.size(0)}, logits.options());
  auto gradient = backward ? at::zeros_like(input) : at::Tensor();
  const auto max_time = logits.size(1), max_units = logits.size(2), alphabet = logits.size(3);
  const auto *target = labels.const_data_ptr<int32_t>(), *time_data = times.const_data_ptr<int32_t>();
  const auto *target_size = sizes.const_data_ptr<int32_t>();
  AT_DISPATCH_FLOATING_TYPES(logits.scalar_type(), "audio_rnnt_cpu", [&] {
    const auto *p = input.const_data_ptr<scalar_t>();
    auto *loss = costs.mutable_data_ptr<scalar_t>();
    auto *grad = backward ? gradient.mutable_data_ptr<scalar_t>() : nullptr;
    for (int64_t batch = 0; batch < logits.size(0); ++batch) {
      const int64_t time = time_data[batch], units = int64_t(target_size[batch]) + 1;
      require(time > 0 && time <= max_time && units > 0 && units <= max_units && units - 1 <= targets.size(1),
        "ValueError", "RNNT sequence lengths exceed input shapes");
      for (int64_t u = 0; u < units - 1; ++u) {
        const auto label = target[batch * targets.size(1) + u];
        require(label >= 0 && label < alphabet, "ValueError", "RNNT target out of alphabet range");
      }
      auto raw = [&](int64_t t, int64_t u, int64_t symbol) {
        return p[((batch * max_time + t) * max_units + u) * alphabet + symbol];
      };
      auto label = [&](int64_t u) { return target[batch * targets.size(1) + u]; };
      std::vector<scalar_t> denominator(time * units, 0);
      if (softmax) {
        // Preserve the reference CPU kernel's scalar logsumexp and arithmetic
        // grouping. ATen log_softmax is equivalent but rounds differently.
        for (int64_t t = 0; t < time; ++t) {
          for (int64_t u = 0; u < units; ++u) {
            scalar_t maximum = raw(t, u, 0), sum = 0;
            for (int64_t c = 1; c < alphabet; ++c) maximum = std::max(maximum, raw(t, u, c));
            for (int64_t c = 0; c < alphabet; ++c) sum = sum + std::exp(raw(t, u, c) - maximum);
            denominator[t * units + u] = maximum + std::log(sum);
          }
        }
      }
      auto probability = [&](int64_t t, int64_t u, int64_t symbol) {
        return raw(t, u, symbol) - denominator[t * units + u];
      };
      std::vector<scalar_t> beta(time * units, -std::numeric_limits<scalar_t>::infinity());
      beta.back() = probability(time - 1, units - 1, blank);
      for (int64_t t = time - 1; t >= 0; --t) {
        for (int64_t u = units - 1; u >= 0; --u) {
          if (t == time - 1 && u == units - 1) continue;
          auto value = t + 1 < time ? beta[(t + 1) * units + u] + probability(t, u, blank)
            : -std::numeric_limits<scalar_t>::infinity();
          if (u + 1 < units) value = log_add(value, beta[t * units + u + 1] + probability(t, u, label(u)));
          beta[t * units + u] = value;
        }
      }
      const auto cost = -beta[0]; loss[batch] = cost;
      if (!backward) continue;
      std::vector<scalar_t> alpha(time * units, -std::numeric_limits<scalar_t>::infinity());
      alpha[0] = 0;
      for (int64_t t = 0; t < time; ++t) {
        for (int64_t u = 0; u < units; ++u) {
          if (t == 0 && u == 0) continue;
          auto value = t > 0 ? alpha[(t - 1) * units + u] + probability(t - 1, u, blank)
            : -std::numeric_limits<scalar_t>::infinity();
          if (u > 0) value = log_add(value, alpha[t * units + u - 1] + probability(t, u - 1, label(u - 1)));
          alpha[t * units + u] = value;
        }
      }
      for (int64_t t = 0; t < time; ++t) {
        for (int64_t u = 0; u < units; ++u) {
          auto *row = grad + ((batch * max_time + t) * max_units + u) * alphabet;
          const auto prefix = alpha[t * units + u] + cost - denominator[t * units + u];
          if (softmax) {
            for (int64_t c = 0; c < alphabet; ++c) {
              const auto g = raw(t, u, c) + prefix;
              row[c] = std::exp(g + beta[t * units + u]);
              if (c == blank && t + 1 < time) row[c] -= std::exp(g + beta[(t + 1) * units + u]);
              else if (c == blank && t == time - 1 && u == units - 1) row[c] -= std::exp(g);
              else if (u + 1 < units && c == label(u)) row[c] -= std::exp(g + beta[t * units + u + 1]);
            }
          } else {
            if (t + 1 < time) row[blank] = -std::exp((cost + raw(t, u, blank)) + alpha[t * units + u] + beta[(t + 1) * units + u]);
            else if (u == units - 1) row[blank] = -std::exp((cost + raw(t, u, blank)) + alpha[t * units + u]);
            if (u + 1 < units) row[label(u)] = -std::exp((cost + raw(t, u, label(u))) + alpha[t * units + u] + beta[t * units + u + 1]);
          }
        }
      }
    }
  });
  return {costs, gradient};
}
bool cpu_transducer(const at::Tensor &x, const at::Tensor &targets, const at::Tensor &lengths, const at::Tensor &sizes) {
  return x.is_cpu() && targets.is_cpu() && lengths.is_cpu() && sizes.is_cpu() &&
    (x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble);
}
at::Tensor transducer(const at::Tensor &logits, const at::Tensor &targets,
    const at::Tensor &lengths, const at::Tensor &target_lengths, int64_t blank, bool softmax) {
  validate_transducer(logits, targets, lengths, target_lengths, blank);
  if (cpu_transducer(logits, targets, lengths, target_lengths))
    return transducer_cpu(logits, targets, lengths, target_lengths, blank, softmax, false).first;
  auto probabilities = softmax ? logits.log_softmax(-1) : logits;
  std::vector<at::Tensor> costs;
  for (int64_t batch = 0; batch < logits.size(0); ++batch) {
    const auto time = lengths[batch].item<int64_t>(), labels = target_lengths[batch].item<int64_t>();
    require(time > 0 && time <= logits.size(1) && labels >= 0 && labels <= targets.size(1) && labels + 1 <= logits.size(2),
      "ValueError", "RNNT sequence lengths exceed input shapes");
    std::vector<at::Tensor> previous, current;
    for (int64_t t = 0; t < time; ++t) {
      current.clear(); current.reserve(labels + 1);
      for (int64_t u = 0; u <= labels; ++u) {
        at::Tensor value;
        if (t == 0 && u == 0) value = at::zeros({}, logits.options());
        if (t > 0) value = previous[u] + probabilities[batch][t - 1][u][blank];
        if (u > 0) {
          const auto label = targets[batch][u - 1].item<int64_t>();
          require(label >= 0 && label < logits.size(3), "ValueError", "RNNT target out of alphabet range");
          auto emit = current[u - 1] + probabilities[batch][t][u - 1][label];
          value = value.defined() ? at::logaddexp(value, emit) : emit;
        }
        current.push_back(value);
      }
      previous = current;
    }
    costs.push_back(-(previous.back() + probabilities[batch][time - 1][labels][blank]));
  }
  return at::stack(costs);
}
class Transducer : public torch::autograd::Function<Transducer> {
public:
  static at::Tensor forward(torch::autograd::AutogradContext *context, at::Tensor logits, at::Tensor targets,
      at::Tensor lengths, at::Tensor target_lengths, int64_t blank, double clamp, bool softmax) {
    if (cpu_transducer(logits, targets, lengths, target_lengths)) {
      // Validate before reading typed pointers, including batched size metadata.
      validate_transducer(logits, targets, lengths, target_lengths, blank);
      auto [costs, gradient] = transducer_cpu(logits, targets, lengths, target_lengths, blank, softmax, true);
      if (clamp > 0) gradient = gradient.clamp(-clamp, clamp);
      context->save_for_backward({gradient});
      return costs;
    }
    at::AutoGradMode enabled(true);
    auto input = logits.detach().set_requires_grad(true);
    auto costs = transducer(input, targets, lengths, target_lengths, blank, softmax);
    auto gradient = torch::autograd::grad({costs.sum()}, {input})[0];
    if (clamp > 0) gradient = gradient.clamp(-clamp, clamp);
    context->save_for_backward({gradient});
    return costs.detach();
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext *context,
      torch::autograd::variable_list gradients) {
    auto gradient = context->get_saved_variables()[0];
    return {gradient * gradients[0].reshape({-1, 1, 1, 1}), {}, {}, {}, {}, {}, {}};
  }
};
}
extern "C" SputnikStatus sta_audio_sequence(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); const auto execution = integer(cx, a[3]); ExecutionGuard mode(execution);
    KernelArgs k(cx, a[1], a[2]); const auto op = string(cx, a[0]);
    auto x = k.tensor(0), targets = k.tensor(1);
    if (op == "rnnt") {
      require(execution < 4, "Torch.Errors.ONNXError", "RNNT ONNX export is not implemented");
      auto blank = k.integer(0); if (blank < 0) blank += x.size(-1);
      auto lengths = k.tensor(2), target_lengths = k.tensor(3);
      auto costs = at::GradMode::is_enabled() && x.requires_grad()
        ? Transducer::apply(x, targets, lengths, target_lengths, blank, k.number(1), k.boolean(3))
        : transducer(x, targets, lengths, target_lengths, blank, k.boolean(3));
      const auto reduction = k.string(2);
      require(reduction == "none" || reduction == "mean" || reduction == "sum", "ValueError", "invalid RNNT reduction");
      *out = wrap(cx, reduction == "none" ? costs : reduction == "sum" ? costs.sum() : costs.mean());
    } else if (op == "forced_align") {
      at::NoGradGuard no_grad;
      require(x.dim() == 3 && targets.dim() == 2 && x.size(0) == 1 && targets.size(0) == 1,
        "ValueError", "forced_align supports a single batch");
      const auto time = sputnik_is_null(cx, k.input(2)) ? x.size(1) : k.tensor(2)[0].item<int64_t>();
      const auto labels = sputnik_is_null(cx, k.input(3)) ? targets.size(1) : k.tensor(3)[0].item<int64_t>();
      const auto blank = k.integer(0);
      require(time > 0 && time <= x.size(1) && labels >= 0 && labels <= targets.size(1) && blank >= 0 && blank < x.size(2),
        "ValueError", "invalid forced alignment lengths or blank");
      std::vector<int64_t> sequence{blank}; int64_t repeats = 0, last = -1;
      for (int64_t u = 0; u < labels; ++u) {
        const auto label = targets[0][u].item<int64_t>();
        require(label >= 0 && label < x.size(2) && label != blank, "ValueError", "invalid forced alignment target");
        repeats += label == last; last = label; sequence.push_back(label); sequence.push_back(blank);
      }
      require(time >= labels + repeats, "ValueError", "insufficient frames for forced alignment");
      const auto states = static_cast<int64_t>(sequence.size());
      auto indices = at::tensor(sequence, at::kLong).to(x.device());
      auto emissions = x[0].narrow(0, 0, time).index_select(1, indices);
      auto score = at::full({states}, -std::numeric_limits<double>::infinity(), x.options());
      score[0].copy_(emissions[0][0]); if (states > 1) score[1].copy_(emissions[0][1]);
      std::vector<at::Tensor> choices;
      for (int64_t t = 1; t < time; ++t) {
        std::vector<at::Tensor> values, predecessors;
        for (int64_t state = 0; state < states; ++state) {
          std::vector<at::Tensor> candidates{score[state]};
          if (state > 0) candidates.push_back(score[state - 1]);
          if (state > 1 && sequence[state] != blank && sequence[state] != sequence[state - 2]) candidates.push_back(score[state - 2]);
          auto best = at::stack(candidates).max(0);
          values.push_back(std::get<0>(best) + emissions[t][state]); predecessors.push_back(std::get<1>(best));
        }
        score = at::stack(values); choices.push_back(at::stack(predecessors));
      }
      auto state = states == 1 ? 0 : states - 2 + score.narrow(0, states - 2, 2).argmax().item<int64_t>();
      std::vector<int64_t> path(time);
      for (int64_t t = time - 1; t >= 0; --t) {
        path[t] = sequence[state];
        if (t > 0) state -= choices[t - 1][state].item<int64_t>();
      }
      auto paths = at::tensor(path, at::kLong).to(targets.options()).unsqueeze(0);
      auto scores = x.narrow(1, 0, time).gather(-1, paths.to(at::kLong).unsqueeze(-1)).squeeze(-1);
      const SputnikValue result[] = {wrap(cx, paths), wrap(cx, scores)};
      *out = sputnik_make_list(cx, result, 2);
    } else throw Error("ValueError", "unknown audio sequence kernel");
  });
}
