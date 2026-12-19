#pragma once

#include "ggml.h"
#include <cstdint>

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
