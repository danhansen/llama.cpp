#pragma once

#include "ggml-backend.h"

// The head-256 Volta kernel handles four queries per tile, sharing an
// ordered union of selected cells. A four-query list costs up to 9,216
// entries. Shorter histories can be cheaper with the original mask.
struct sm72_attn_rows {
    uint32_t prompt = 10240;
    uint32_t decode = 3072;
    uint32_t verify = 3072;

    // Only move the crossover earlier. A wider dense graph can exceed
    // the scratch space reserved for an indexed prompt.
    static constexpr uint32_t threshold(int value, uint32_t fallback) {
        return value >= 2048 && uint32_t(value) <= fallback && value % 256 == 0 ? uint32_t(value) : fallback;
    }

    constexpr int32_t choose(int cc, const ggml_backend_attn_rows_params & p) const {
        if (cc != 720 || p.type_k != GGML_TYPE_F16 || p.type_v != GGML_TYPE_F16 ||
            p.d_k != 256 || p.d_v != 256 || p.n_head != 16 || p.n_head_kv != 2 ||
            p.n_query == 0 || p.n_query > 4096 || p.n_kv == 0 || p.max_rows < 2048 || p.max_rows > 2304) {
            return -1;
        }
        const bool small = p.n_query <= 8;
        const uint32_t limit = p.n_query == 1 ? decode : small ? verify : prompt;
        return p.n_kv <= limit ? 0 : small ? 1 : 4;
    }
};
