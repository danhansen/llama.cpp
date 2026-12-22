#pragma once

#include "common-env.cuh"
#include <cstdint>

// Only the explicit experimental buckets change arithmetic. Preserve the
// prefill policy for every other width, including the 2048-token microbatch.
static inline int sm72_wide_verify(int64_t rows) {
    static const int mode = ggml_cuda_env_int("GGML_CUDA_SM72_VERIFY_WIDE", 0);
    return (mode == 1 || mode == 2) &&
           (rows == 20 || rows == 24 || rows == 28 || rows == 32 || rows == 48 || rows == 64) ? mode : 0;
}
