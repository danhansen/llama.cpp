#pragma once

#include "common-context.cuh"

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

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

static inline bool sm72_can_submit(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status == cudaStreamCaptureStatusNone;
}

bool sm72_vision_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * act, ggml_tensor * dst);
bool sm72_vision_split(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * add, ggml_tensor * act, ggml_tensor * dst);

#if CUDART_VERSION >= 11080

// Packed inputs are live through the last projection in the current
// graph split. A corrected-only producer needs a single matrix at the
// start of scratch. A lazy correction preserves the ordinary view first.
struct sm72_tail_entry {
    int index;
    float value;
};

static constexpr int sm72_tail_limit = 64;
static constexpr int sm72_pack_layout_param = GGML_CUDA_CONVERT_PARAM_TYPE + 1;
enum sm72_pack_layout : int32_t {
    sm72_ordinary_only,
    sm72_ordinary_and_tail,
    sm72_tail_only,
};

static inline size_t sm72_pack_bytes(int k, int rows, sm72_pack_layout layout) {
    const size_t view = size_t(k) + sizeof(float);
    const size_t tail = sm72_tail_limit*sizeof(sm72_tail_entry) + sizeof(int);
    return size_t(rows)*((layout == sm72_ordinary_and_tail ? 2 : 1)*view + (layout == sm72_ordinary_only ? 0 : tail));
}

// Entry points shared by fusion dispatch, the RMS producer, the matrix
// kernels and the CUDA buffer that owns optional packed weights.
bool sm72_verify_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
bool sm72_lt_pair(ggml_backend_cuda_context & ctx, ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
bool sm72_rms_can_pack(const ggml_backend_cuda_context & ctx, const ggml_tensor * x);
bool sm72_gate_can_pack(const ggml_backend_cuda_context & ctx, const ggml_tensor * x);
bool sm72_sigmoid_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, ggml_tensor * dst);
bool sm72_lt_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul,
                  ggml_tensor * dst, ggml_tensor * scratch, float eps, bool prefer_tail);
bool sm72_rms_sequence(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * weighted,
                       ggml_tensor * sum, ggml_tensor * pre, ggml_tensor * dst, bool prefer_tail);

const unsigned char * sm72_compact_lookup(
        const ggml_tensor * w, const ggml_tensor * gate, cudaStream_t stream);

// The verifier publishes a layout only after checking all Q4_K headers.
// The original CUDA weight buffer owns the derived data and its generation.
const uint4 * sm72_verify_lookup(const ggml_tensor * w, cudaStream_t stream, bool & packed);
void sm72_verify_prepare(const ggml_tensor * w, uint4 * dst, int * status, bool packed, cudaStream_t stream);

// Reversible, GPU-only tables. All readers must support the current
// tensor and arithmetic policy before the graph can retain a table.
// Only the one-row projections on existing packed tables are eligible.
bool sm72_direct_imma(int64_t rows);
bool sm72_resident_supported(const ggml_tensor * y, int cc);
bool sm72_resident_packed(const ggml_tensor * w);
void sm72_resident_export(const ggml_tensor * w, void * dst, cudaStream_t stream);

bool sm72_lt_saved(const ggml_tensor * w, cudaStream_t stream, float2 ** gains, unsigned ** codes);
#endif // CUDART_VERSION >= 11080
#endif // CUDA
