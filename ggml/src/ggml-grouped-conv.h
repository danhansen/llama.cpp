#pragma once

#include "ggml.h"

#include <climits>

// Two-tap causal convolution with per-token, per-group coefficient deltas.
// x and dst are [channels, tokens], delta is [groups, 2, tokens], base is
// [channels, 2]. Delta may be a slice of interleaved input/output weights.
static inline bool ggml_grouped_conv_2_supported(const ggml_tensor * op) {
    const auto * x = op->src[0];
    const auto * delta = op->src[1];
    const auto * base = op->src[2];
    const int block = op->op_params[GGML_INTERNAL_OP_PARAMS];
    // A custom_inplace output would overwrite x while other workers
    // still need the preceding token in the same convolution block.
    if (!x || !delta || !base || op->src[3] || op->view_src || block <= 0 ||
            x->type != GGML_TYPE_F32 || delta->type != GGML_TYPE_F32 ||
            base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(base) || !ggml_is_contiguous(op) ||
            !ggml_is_matrix(x) || !ggml_is_matrix(base) || !ggml_are_same_shape(x, op)) {
        return false;
    }
    const int64_t channels = x->ne[0], tokens = x->ne[1], groups = delta->ne[0];
    return channels > 0 && tokens > 0 && channels <= INT_MAX/2 && tokens <= INT_MAX/channels &&
           tokens % block == 0 && groups > 0 && channels % groups == 0 &&
           base->ne[0] == channels && base->ne[1] == 2 &&
           delta->ne[1] == 2 && delta->ne[2] == tokens && delta->ne[3] == 1 &&
           delta->nb[0] == sizeof(float) && delta->nb[1] == size_t(groups)*sizeof(float) &&
           delta->nb[2] >= 2*delta->nb[1] && delta->nb[2] % sizeof(float) == 0 &&
           delta->nb[2]/sizeof(float) <= size_t(INT_MAX/tokens);
}
