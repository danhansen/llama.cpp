#pragma once

#include "common-context.cuh"

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080

// The packed RMS scratch is live through the last projection in the
// current graph split. The optional second view holds a different INT8
// encoding, its scales, sparse correction entries and a count per row.
struct sm72_tail_entry {
    int index;
    float value;
};

static constexpr int sm72_tail_limit = 64;
static constexpr int sm72_tail_ready = GGML_CUDA_CONVERT_PARAM_TYPE + 1;

static inline size_t sm72_tail_bytes(int k, int rows) {
    return size_t(rows)*(2*(k + sizeof(float)) + sm72_tail_limit*sizeof(sm72_tail_entry) + sizeof(int));
}

// Entry points shared by fusion dispatch, the RMS producer, the matrix
// kernels and the CUDA buffer that owns optional packed weights.
bool sm72_lt_pair(ggml_backend_cuda_context & ctx, ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
bool sm72_lt_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul,
                  ggml_tensor * dst, ggml_tensor * scratch, float eps);
bool sm72_rms_sequence(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * weighted,
                       ggml_tensor * sum, ggml_tensor * pre, ggml_tensor * dst);

const unsigned char * sm72_compact_lookup(
        const ggml_tensor * w, const ggml_tensor * gate, cudaStream_t stream);

// The verifier publishes a layout only after checking all Q4_K headers.
// The original CUDA weight buffer owns the derived data and its generation.
const uint4 * sm72_verify_lookup(const ggml_tensor * w, cudaStream_t stream, bool & packed);
void sm72_verify_prepare(const ggml_tensor * w, uint4 * dst, int * status, bool packed, cudaStream_t stream);

// Reversible, GPU-only tables. All readers must support the current
// tensor and arithmetic policy before the graph can retain a table.
bool sm72_resident_supported(const ggml_tensor * y, int cc);
bool sm72_resident_packed(const ggml_tensor * w);
void sm72_resident_export(const ggml_tensor * w, void * dst, cudaStream_t stream);

bool sm72_lt_saved(const ggml_tensor * w, cudaStream_t stream, float2 ** gains, unsigned ** codes);
#endif
