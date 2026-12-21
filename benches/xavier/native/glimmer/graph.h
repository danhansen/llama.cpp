#pragma once

#include "ggml.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace xavier_dla {
// Match the entire name. For malformed names do not accept a partial
// decimal conversion or overflow "%d" on a label supplied by a GGUF.
inline int block_id(std::string_view name, std::string_view suffix, int blocks) {
    if (name.size() < 5 || name.substr(0, 4) != "blk.") {
        return -1;
    }
    name.remove_prefix(4);
    int    id = 0;
    size_t n  = 0;
    while (n < name.size() && name[n] >= '0' && name[n] <= '9') {
        if (n && name.front() == '0') {
            return -1;
        }
        const int digit = name[n++] - '0';
        if (blocks <= digit || id > (blocks - 1 - digit) / 10) {
            return -1;
        }
        id = 10 * id + digit;
    }
    return n && name.substr(n) == suffix ? id : -1;
}

inline bool matrix(const ggml_tensor * t, ggml_type type, int in, int out) {
    return t && t->data && t->type == type && t->ne[0] == in && t->ne[1] == out && t->ne[2] == 1 && t->ne[3] == 1 &&
           (reinterpret_cast<uintptr_t>(t->data) & 15) == 0 && ggml_is_contiguous(t);
}

// A pair uses the index of the first product in the graph. The backend
// checks adjacency, consumers and storage before accepting a fused split.
enum class Kind { Attention, Expansion, Contraction };
struct Candidate {
    Kind kind;
    int layer;
    int index;
    const ggml_tensor * output;
    const ggml_tensor * gate;
};

// Accept only full prompt chunks on which the query and attention gate
// consume the same normalized activation, and all five projections are
// present exactly once in block order. No hooks or allocations on a miss.
template <class Shape, class Get, class Check> bool matches_graph(int count, Get node, Check ready) {
    constexpr int layers = Shape::blocks;
    constexpr int batch  = Shape::batch;
    using S              = Shape;

    struct Product {
        std::string_view suffix;
        int              in;
        int              out;
    };

    constexpr Product products[] = {
        { ".attn_q.weight",    S::hidden,       S::attention    },
        { ".attn_gate.weight", S::hidden,       S::attention    },
        { ".ffn_up.weight",    S::hidden,       S::intermediate },
        { ".ffn_gate.weight",  S::hidden,       S::intermediate },
        { ".ffn_down.weight",  S::intermediate, S::hidden       },
    };
    if (count < 5 * layers) {
        return false;
    }
    std::array<int, 5>  seen{};
    const ggml_tensor * attention_input = nullptr;
    const ggml_tensor * expansion_first = nullptr;
    int                 expansion_index = -1;
    for (int i = 0; i < count; ++i) {
        const auto * y = node(i);
        if (!y || y->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const auto *w = y->src[0], *x = y->src[1];
        if (!w || !x) {
            continue;
        }
        // Reject verification and decode on the first substantial product.
        if (w->ne[0] == S::hidden && x->ne[1] < batch && seen[0] == 0) {
            return false;
        }
        for (size_t p = 0; p < seen.size(); ++p) {
            const auto & spec = products[p];
            if (w->ne[0] != spec.in || w->ne[1] != spec.out) {
                continue;
            }
            const int layer = block_id(w->name, spec.suffix, layers);
            if (layer < 0) {
                continue;
            }
            // A disabled node receives no callback. MUL_MAT src[2:4] hold
            // optional weight and input scales absent from the offline bank.
            if (layer != seen[p]++ || !(y->flags & GGML_TENSOR_FLAG_COMPUTE) || y->src[2] || y->src[3] ||
                !matrix(w, GGML_TYPE_Q4_K, spec.in, spec.out) || !matrix(x, GGML_TYPE_F32, spec.in, batch) ||
                !matrix(y, GGML_TYPE_F32, spec.out, batch)) {
                return false;
            }
            if (p < 2 && !ready(Candidate{ Kind::Attention, layer, i, y, nullptr })) {
                return false;
            }
            switch (p) {
                case 0:
                    if (attention_input) {
                        return false;
                    }
                    attention_input = x;
                    break;
                case 1:
                    if (attention_input != x) {
                        return false;
                    }
                    attention_input = nullptr;
                    break;
                case 2:
                case 3:
                    if (seen[4] != layer) {
                        return false;
                    }
                    if (!expansion_first) {
                        expansion_first = y;
                        expansion_index = i;
                    } else {
                        const auto * up   = p == 2 ? y : expansion_first;
                        const auto * gate = p == 3 ? y : expansion_first;
                        if (expansion_first->src[1] != x ||
                            !ready(Candidate{ Kind::Expansion, layer, expansion_index, up, gate })) {
                            return false;
                        }
                    }
                    break;
                case 4:
                    if (seen[2] != layer + 1 || seen[3] != layer + 1 ||
                        !ready(Candidate{ Kind::Contraction, layer, i, y, nullptr })) {
                        return false;
                    }
                    expansion_first = nullptr;
                    break;
            }
            break;
        }
    }
    for (int n : seen) {
        if (n != layers) {
            return false;
        }
    }
    return !attention_input && !expansion_first;
}
}  // namespace xavier_dla
