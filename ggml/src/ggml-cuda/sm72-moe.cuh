#pragma once

#include "common-env.cuh"
#include "ggml.h"
#include <algorithm>
#include <cstdint>

struct ggml_backend_cuda_context;

// A full tile covers 32 routed columns. Each expert can have one tail.
// Budget space for both lists without copying a counter to the host.
struct sm72_moe_split {
    int narrow;
    int wide;
    int group;

    static sm72_moe_split make(int experts, int routed, int width, int group) {
        if (width != 32 || routed < 17 || group < 1 || group > 16 || (group & (group - 1))) {
            return {};
        }
        const int narrow = std::min(experts, routed);
        // Wide tiles contain at least 17 columns. Each expert can leave
        // at most 15 unused columns in its final wide tile.
        const int wide = std::min(routed/17, (routed + 15*experts)/32);
        while (wide % group) {
            group /= 2;
        }
        return { narrow, wide, group };
    }
};

struct sm72_moe_plan {
    int  columns; // Zero selects the ordinary backend.
    bool int8;
};

// The same selection is used for isolated projections, a fused pair and
// both ends of a chain. Graph planning can check the mask before the
// microbatch length and addresses are known.
struct sm72_moe_policy {
    int  products;
    int  int8_products;
    int  width;
    bool chain;

    static constexpr int bit(ggml_type type, bool down) {
        return down ? 4 : type == GGML_TYPE_Q6_K ? 2 : 1;
    }

    // Graph allocation may depend on fixed options, never on the length
    // or addresses of a particular microbatch. Either automatic width
    // supports INT8, but a forced eight-column tile is FP16 only.
    constexpr bool int8_enabled(ggml_type type, bool down) const {
        return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
               (width == 0 || width == 16 || width == 32) && (products & int8_products & bit(type, down)) != 0;
    }

    constexpr bool enabled(ggml_type type, bool down) const {
        const bool fp16 = (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
                          (width == 0 || width == 8 || width == 16 || width == 32) && (products & bit(type, down)) != 0;
        return fp16 || int8_enabled(type, down);
    }

    constexpr bool can_chain(ggml_type up, ggml_type down) const {
        return chain && int8_enabled(up, false) && int8_enabled(down, true);
    }

    static bool accepts_input(const ggml_tensor * x) {
        return x->ne[2] >= 32 && x->ne[2] <= 2048 && !(uintptr_t(x->data) & 15u);
    }

    sm72_moe_plan select(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * gate = nullptr) const {
        const bool down = x->ne[1] != 1;
        const int64_t n = x->ne[2];
        const int columns = width ? width : (n > 256 ? 32 : 16);
        if (!enabled(w->type, down) || !accepts_input(x)) {
            return {};
        }
        const bool integer = int8_enabled(w->type, down) &&
                             !(uintptr_t(w->data) & 15u) && (!gate || !(uintptr_t(gate->data) & 15u));
        // The FP16 specialization only handles Q5_K and Q6_K.
        if (!integer && w->type == GGML_TYPE_Q4_K) {
            return {};
        }
        return { columns, integer };
    }
};

inline const sm72_moe_policy & sm72_moe_options() {
    static const sm72_moe_policy options{
        ggml_cuda_env_int("GGML_CUDA_SM72_MMA",   0),
        ggml_cuda_env_int("GGML_CUDA_SM72_INT8",  7),
        ggml_cuda_env_int("GGML_CUDA_SM72_WIDTH", 0),
        ggml_cuda_env_int("GGML_CUDA_SM72_CHAIN", 1) != 0,
    };
    return options;
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool sm72_try_routed_chain(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
                           const ggml_tensor * gate, ggml_tensor * down);
#endif

// The model supplies dimensions. Tensor Core and K-quant formats determine
// the tile sizes. Keep this predicate identical at graph and launch time.
// The scheduler can match a graph before storage or a batch size is final.
struct sm72_moe_shape {
    int64_t hidden;
    int64_t intermediate;
    int64_t experts;
    int64_t routes;

    // 128 float4s in the input pack. One warp group emits 32 intermediate
    // rows. The K dimension of each quantized product must
    // contain complete GGUF blocks. Only the down projection consumes
    // the intermediate dimension as K.
    constexpr bool supported() const {
        return hidden >= 512 && hidden <= 8192 && hidden % 512 == 0 &&
               intermediate >= 256 && intermediate <= 16384 && intermediate % 64 == 0 &&
               routes >= 2 && routes <= 16 && routes <= experts && experts <= 512;
    }

    // The non-transposed side has one activation per token on the way
    // into the expert and one per selected route on the way out.
    static bool matches(const ggml_tensor * w, const ggml_tensor * x,
                        const ggml_tensor * ids, const ggml_tensor * out) {
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] % sizeof(int32_t) || ids->nb[1] < size_t(ids->ne[0]) * sizeof(int32_t) ||
            ids->nb[1] / sizeof(int32_t) > INT32_MAX / 2048 ||
            ids->ne[1] != x->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
        const bool down = x->ne[1] == ids->ne[0];
        const sm72_moe_shape shape{w->ne[down ? 1 : 0], w->ne[down ? 0 : 1], w->ne[2], ids->ne[0]};
        return shape.supported() && w->ne[0] % 256 == 0 && (down || x->ne[1] == 1) &&
               w->ne[3] == 1 && x->ne[3] == 1 && out->ne[3] == 1 &&
               x->ne[0] == w->ne[0] && out->ne[0] == w->ne[1] &&
               out->ne[1] == shape.routes && out->ne[2] == x->ne[2] &&
               x->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32 &&
               (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K) &&
               ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(out);
    }
};
