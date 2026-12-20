#pragma once
#include "dla.h"

// Call once per 16-byte vector from the producer kernel. Extra lanes are
// ignored. Use a grid stride if the producer has fewer threads than vectors.
static __host__ __device__ inline unsigned dlaResetCount(dlaResetView view) {
    return view.tiles * (view.bytes / 16);
}
static __device__ __forceinline__ void dlaResetAt(dlaResetView view, unsigned index) {
    if (index >= dlaResetCount(view)) return;
    const unsigned count = view.bytes / 16;
    const unsigned tile = index / count;
    const unsigned word = index % count;
    auto *dst = static_cast<uint4 *>(view.dest);
    const auto *src = static_cast<const uint4 *>(view.initial);
    dst[tile * (view.stride / 16) + word] = src[word];
}
