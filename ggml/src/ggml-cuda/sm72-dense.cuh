#pragma once

#include "common-context.cuh"

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080

// Entry points shared by fusion dispatch, the RMS producer, the matrix
// kernels and the CUDA buffer that owns optional packed weights.
bool sm72_lt_pair(ggml_backend_cuda_context & ctx, ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
bool sm72_lt_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul,
                  ggml_tensor * dst, ggml_tensor * scratch, float eps);
bool sm72_rms_sequence(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * weighted,
                       ggml_tensor * sum, ggml_tensor * pre, ggml_tensor * dst);

bool sm72_lt_saved(const ggml_tensor * w, cudaStream_t stream, float2 ** gains, unsigned ** codes);
#endif
