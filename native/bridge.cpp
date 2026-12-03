#include "bridge.h"
#include "tensor/kernel_args.h"
#include "audio.h"
#include <mutex>
using namespace sputnik_torch;
namespace {
constexpr char decoder_tag[] = "torchaudio.DecoderCore";
struct Decoder { std::unique_ptr<sputnik_audio::Reader> reader; std::mutex mutex; };
Decoder &decoder(SputnikCtx *cx, SputnikValue value) {
  void *p = nullptr;
  if (!sputnik_handle_ptr(cx, value, decoder_tag, &p)) throw FaultPending{};
  return *static_cast<Decoder *>(p);
}
}
extern "C" {
SputnikStatus sta_backends(SputnikCtx *cx, const SputnikValue *, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 0);
    const SputnikValue values[] = {text(cx, "wav")
#ifdef __APPLE__
      , text(cx, "coreaudio")
#endif
    };
    *out = sputnik_make_list(cx, values, sizeof(values) / sizeof(values[0]));
  });
}
void sta_decoder_free(void *p) { delete static_cast<Decoder *>(p); }
SputnikStatus sta_open(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 2);
    auto p = std::make_unique<Decoder>(); p->reader = sputnik_audio::open(string(cx, a[0]), string(cx, a[1]));
    *out = sputnik_make_handle(cx, decoder_tag, p.get()); if (!*out) throw FaultPending{}; p.release();
  });
}
SputnikStatus sta_metadata(SputnikCtx *cx, SputnikValue self, const SputnikValue *, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 0); auto &d = decoder(cx, self); std::lock_guard lock(d.mutex); auto &m = d.reader->metadata;
    const SputnikValue fields[] = {sputnik_make_int(cx, m.sample_rate), sputnik_make_int(cx, m.frames),
      sputnik_make_int(cx, m.channels), sputnik_make_int(cx, m.bits), text(cx, m.encoding)};
    *out = sputnik_make_list(cx, fields, 5);
  });
}
SputnikStatus sta_seek(SputnikCtx *cx, SputnikValue self, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] { argc_check(n, 1); auto &d = decoder(cx, self); std::lock_guard lock(d.mutex);
    d.reader->seek(integer(cx, a[0])); *out = sputnik_make_null(cx); });
}
SputnikStatus sta_read(SputnikCtx *cx, SputnikValue self, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] { argc_check(n, 3); auto &d = decoder(cx, self); std::lock_guard lock(d.mutex);
    require(!sputnik_task_cancelled(cx), "CancelledError", "audio decoding cancelled");
    *out = wrap(cx, d.reader->read(integer(cx, a[0]), boolean(cx, a[1]), boolean(cx, a[2]))); });
}
SputnikStatus sta_save(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] { argc_check(n, 6);
    sputnik_audio::save_wav(string(cx, a[0]), core(cx, a[1]).tensor, integer(cx, a[2]), boolean(cx, a[3]), string(cx, a[4]), integer(cx, a[5]));
    *out = sputnik_make_null(cx); });
}
SputnikStatus sta_kernel(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 4); ExecutionGuard mode(integer(cx, a[3]));
    KernelArgs k(cx, a[1], a[2]); auto op = string(cx, a[0]); at::Tensor result;
    if (op == "stft") result = at::stft(k.tensor(0), k.integer(0), k.integer(1), k.integer(2), k.tensor(1),
      k.boolean(3), k.string(4), k.boolean(5), k.boolean(6), true);
    else if (op == "istft") result = at::istft(k.tensor(0), k.integer(0), k.integer(1), k.integer(2), k.tensor(1),
      k.boolean(3), k.boolean(4), k.boolean(5), k.optional_integer(6), false);
    else if (op == "window") {
      auto options = at::TensorOptions().dtype(tensor_dtype(k.string(2))).device(tensor_device(k.string(3)));
      if (k.string(4) == "hann") result = at::hann_window(k.integer(0), k.boolean(1), options);
      else if (k.string(4) == "hamming") result = at::hamming_window(k.integer(0), k.boolean(1), options);
      else throw Error("ValueError", "unknown window");
    }
    else if (op == "minimum") result = at::minimum(k.tensor(0), k.tensor(1));
    else if (op == "maximum") result = at::maximum(k.tensor(0), k.tensor(1));
    else if (op == "pad") result = at::pad(k.tensor(0), k.integers(0), k.string(1), k.number(2));
    else if (op == "conv1d") result = at::conv1d(k.tensor(0), k.tensor(1), std::nullopt,
      std::vector<int64_t>{k.integer(0)}, std::vector<int64_t>{0}, std::vector<int64_t>{1}, k.integer(1));
    else if (op == "pow_base") result = at::pow(k.number(0), k.tensor(0));
    else if (op == "where") result = at::where(k.tensor(0), k.tensor(1), k.tensor(2));
    else if (op == "i0") result = at::special_i0(k.tensor(0));
    else if (op == "amax") result = k.tensor(0).amax(k.integers(0), k.boolean(1));
    else if (op == "sign") result = k.tensor(0).sign();
    else if (op == "floor") result = k.tensor(0).floor();
    else if (op == "log10") result = k.tensor(0).log10();
    else throw Error("ArgumentError", "unknown audio kernel: " + op);
    *out = wrap(cx, std::move(result));
  });
}
}
