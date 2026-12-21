#pragma once

#include "llama-graph.h"

// A draft can consume an ordered prefix of the shared device features
// without uploading an identity permutation and gathering a second copy.
// Reserve-only batches have no original indices and must size the full path.
class llm_graph_input_feature_view final : public llm_graph_input_i {
public:
    llm_graph_input_feature_view(ggml_tensor * source, uint32_t rows) :
        source(source), rows(rows), data(source->data), buffer(source->buffer),
        width(source->ne[0]), stride(source->nb[1]) {}

    static bool ordered(const llama_ubatch & ubatch, const ggml_tensor * src) {
        if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_is_matrix(src) ||
                !ubatch.embd_row || ubatch.embd || ubatch.token || !ubatch.n_tokens ||
                ubatch.n_tokens > src->ne[1] || !ubatch.data ||
                ubatch.data->batch_idxs.size() != ubatch.n_tokens) {
            return false;
        }
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (ubatch.embd_row[i] != int32_t(i)) {
                return false;
            }
        }
        return true;
    }

    bool can_reuse(const llm_graph_params & params) override {
        return source == params.layer_inp_src && matches(params.ubatch);
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch && matches(*ubatch));
    }

private:
    // Reconfiguring the target can recycle the tensor descriptor while
    // changing storage. The graph view retains the old address and layout.
    bool matches(const llama_ubatch & ubatch) const {
        return rows == ubatch.n_tokens && data == source->data && buffer == source->buffer &&
               width == source->ne[0] && stride == source->nb[1] && ordered(ubatch, source);
    }

    const ggml_tensor * source;
    uint32_t rows;
    const void * data;
    ggml_backend_buffer_t buffer;
    int64_t width;
    size_t stride;
};
