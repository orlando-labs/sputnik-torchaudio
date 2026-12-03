#include "runtime/sputnik_ext.h"
extern "C" SputnikStatus sta_kernel(SputnikCtx *, const SputnikValue *, size_t, SputnikValue *);
// Keep the adapter in the dependency closure even with --as-needed linking.
extern "C" __attribute__((used)) SputnikFreeFn sta_native_anchor() { return &sta_kernel; }
