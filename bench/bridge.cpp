// Benchmark-only artifact transport and resource observation. Never part of the public API.
#include "bridge.h"
#include <bit>
#include <fstream>
#include <dlfcn.h>
#include <filesystem>
#include <ATen/Parallel.h>
#include <sys/resource.h>
using namespace sputnik_torch;
extern "C" SputnikStatus sta_bench_parallel(SputnikCtx *cx, const SputnikValue *, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 0);
#if defined(_OPENMP) && AT_PARALLEL_OPENMP
    *out = text(cx, "openmp");
#elif AT_PARALLEL_NATIVE
    *out = text(cx, "native");
#else
    *out = text(cx, "serial-extension");
#endif
  });
}
extern "C" SputnikStatus sta_bench_parallel_library(SputnikCtx *cx, const SputnikValue *, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 0);
#if defined(_OPENMP) && AT_PARALLEL_OPENMP
    Dl_info info{};
    require(dladdr(reinterpret_cast<void *>(&omp_get_num_threads), &info) != 0, "IOError", "cannot identify OpenMP runtime");
    *out = text(cx, std::filesystem::canonical(info.dli_fname).string());
#else
    *out = text(cx, "");
#endif
  });
}
extern "C" SputnikStatus sta_bench_library(SputnikCtx *cx, const SputnikValue *, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 0); Dl_info info{};
    require(dladdr(reinterpret_cast<void *>(&at::get_num_threads), &info) != 0,
      "IOError", "cannot identify loaded LibTorch CPU library");
    *out = text(cx, std::filesystem::canonical(info.dli_fname).string());
  });
}
extern "C" SputnikStatus sta_bench_threads(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 1);
    auto count = integer(cx, a[0]);
    require(count > 0, "ValueError", "thread count must be positive");
    at::set_num_threads(count);
    at::set_num_interop_threads(1);
    *out = sputnik_make_null(cx);
  });
}
extern "C" SputnikStatus sta_bench_dump(SputnikCtx *cx, const SputnikValue *a, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 2);
    auto tensor = core(cx, a[0]).tensor.detach().cpu();
    if (tensor.is_complex()) tensor = at::view_as_real(tensor.resolve_conj());
    tensor = tensor.to(at::kDouble).contiguous();
    auto path = string(cx, a[1]);
    require(path.find('\0') == std::string::npos, "ValueError", "invalid benchmark output path");
    std::ofstream file(path, std::ios::binary);
    require(bool(file), "IOError", "cannot open benchmark output");
    static_assert(std::endian::native == std::endian::little);
    file.write(reinterpret_cast<const char *>(tensor.const_data_ptr<double>()), tensor.numel() * sizeof(double));
    require(bool(file), "IOError", "cannot write benchmark output");
    *out = sputnik_make_null(cx);
  });
}
extern "C" SputnikStatus sta_bench_resources(SputnikCtx *cx, const SputnikValue *, size_t n, SputnikValue *out) {
  return boundary(cx, [&] {
    argc_check(n, 0); rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "IOError", "getrusage failed");
    int64_t bytes = usage.ru_maxrss;
#ifndef __APPLE__
    bytes *= 1024;
#endif
    const SputnikValue values[] = {sputnik_make_int(cx, bytes),
      sputnik_make_float(cx, usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6),
      sputnik_make_float(cx, usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6)};
    *out = sputnik_make_list(cx, values, 3);
  });
}
