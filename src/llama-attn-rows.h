#pragma once

#include "ggml-backend.h"

// Resolve once per graph. Devices without a hint, mixed placements and
// unsupported formats retain the generic mask/list decision.
struct llm_attn_rows {
    ggml_backend_dev_t device = nullptr;
    ggml_backend_dev_attn_rows_t select = nullptr;
    ggml_backend_attn_rows_params shape = {};

    void bind(ggml_backend_dev_t dev, const ggml_backend_attn_rows_params & params) {
        device = dev;
        shape = params;
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        select = reg ? reinterpret_cast<ggml_backend_dev_attn_rows_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_attn_rows_v1")) : nullptr;
    }

    uint32_t group(uint32_t n_query, uint32_t n_seq, uint32_t n_kv, bool probe) const {
        const uint32_t fallback = n_query <= 8ULL*n_seq && n_query <= 64 ? 1 : 8;
        if (!select || n_seq != 1) {
            return fallback;
        }
        auto p = shape;
        p.n_query = n_query;
        p.n_kv = n_kv;
        const int32_t hint = select(device, &p);
        if (hint == 0 && !probe) {
            return 0;
        }
        // A support probe must exercise the row-list operation.
        return hint == 1 || hint == 2 || hint == 4 || hint == 8 ? uint32_t(hint) : fallback;
    }
};
