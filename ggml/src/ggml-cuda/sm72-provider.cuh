#pragma once

#include "ggml-backend.h"
#include <cuda_runtime_api.h>

// Providers are local to the inference thread. The phase stays an integer for ABI compatibility.
// A text query only proposes a split. The GPU may reject the plan before
// submit. An accepted plan receives submit and join even for a zero suffix,
// so a provider can stage work for a later projection on the same branch.
// A positive vision query can already enqueue packing. Zero declines the
// vision split and receives no other calls. Submit and join must return
// the queried row count on both paths.
enum sm72_split_phase {
    SM72_SPLIT_QUERY  = 0,
    SM72_SPLIT_SUBMIT = 1,
    SM72_SPLIT_JOIN   = 2,
};

using sm72_split_cb = int (*)(cudaStream_t, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *);
using sm72_product_cb = bool (*)(cudaStream_t, ggml_tensor *, const ggml_tensor *, ggml_tensor *);

extern "C" {
    // Vision counts the GPU prefix. Text counts the provider suffix.
    GGML_BACKEND_API void sm72_vision_register(sm72_split_cb cb);
    GGML_BACKEND_API void sm72_product_register(sm72_product_cb cb);
#if CUDART_VERSION >= 11080
    GGML_BACKEND_API void sm72_swiglu_register(sm72_split_cb cb);
    GGML_BACKEND_API void sm72_projection_register(sm72_split_cb cb);
#endif
}

#if defined(GGML_CUDA_SM72_PROVIDER)
// A linked provider owns one submission thread. Returning zero from start
// leaves the graph unmodified and eligible for CUDA graph replay. A negative
// value indicates a setup failure before submission. For a positive plan,
// the provider receives exactly one end call on the same stream. The callback
// must release all per-graph hooks before end returns.
// A stable versioned capability name for device discovery. No work is submitted.
extern "C" const char * sm72_provider_name();
extern "C" int sm72_provider_start(ggml_cgraph * graph, cudaStream_t stream);
extern "C" void sm72_provider_end(int plan, cudaStream_t stream);
#endif
