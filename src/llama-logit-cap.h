#pragma once

#include "ggml-backend.h"

#include <cmath>
#include <cstring>

// Only defer a fresh terminal projection with the exact arithmetic supported
// by the optional backend procedure. An expanded, aliased or otherwise
// observable tensor must retain its ordinary graph node and lifetime.
inline ggml_tensor * llama_defer_logit_cap(ggml_cgraph * gf, ggml_tensor * scores,
                                           ggml_backend_logit_cap & out) {
    ggml_backend_logit_cap op{};
    auto plain = [&](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && !t->view_src && !t->flags &&
               ggml_is_matrix(t) && ggml_is_contiguous(t) && ggml_are_same_shape(t, scores);
    };
    auto scale = [&](const ggml_tensor * t, float & factor) {
        if (!plain(t) || t->op != GGML_OP_SCALE) {
            return false;
        }
        float pair[2];
        std::memcpy(pair, t->op_params, sizeof(pair));
        factor = pair[0];
        // The ordinary scale adds a positive zero bias.
        return std::isfinite(factor) && factor > 0 && pair[1] == 0 && !std::signbit(pair[1]);
    };

    if (!scale(scores, op.cap)) {
        return nullptr;
    }
    auto * activation = scores->src[0];
    if (!plain(activation) || activation->op != GGML_OP_UNARY ||
            ggml_get_unary_op(activation) != GGML_UNARY_OP_TANH) {
        return nullptr;
    }
    auto * inner = activation->src[0];
    if (!scale(inner, op.inverse_cap) || !scale(inner->src[0], op.multiplier)) {
        return nullptr;
    }
    auto * projection = inner->src[0]->src[0];
    if (!plain(projection) || projection->op != GGML_OP_MUL_MAT) {
        return nullptr;
    }
    for (int i = 0, count = ggml_graph_n_nodes(gf); i < count; ++i) {
        if (ggml_graph_node(gf, i) == projection) {
            return nullptr;
        }
    }

    out = op;
    return projection;
}
