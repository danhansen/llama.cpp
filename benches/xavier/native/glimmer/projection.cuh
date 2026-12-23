#pragma once

#include "assets.h"
#include "dla_pair.cuh"
#include "dla_slices.cuh"
#include "graph.h"
#include "sm72-provider.cuh"

#include <array>
#include <memory>
#include <string_view>

namespace glimmer {
using Bank = xavier_dla::ProjectionBank<Layout::input_channels>;
static_assert(Layout::slices == xavier_dla::Codes::slices);

// The GPU is free to discard a query before it commits. Only submit
// acquires output rows. Validate the tensors and stream at the join and
// count the projection once. A partial commit can never be retried.
template <class Item, int Layers = Layout::blocks> struct Projection {
    std::array<std::unique_ptr<Item>, Layers> programs;
    std::vector<int>                          order;
    size_t                                    completed = 0;
    const ggml_tensor *                       input = nullptr, *weight = nullptr, *other = nullptr;
    ggml_tensor *                             output   = nullptr;
    cudaStream_t                              owner    = nullptr;
    const void *                              src_data = nullptr;
    void *                                    dst_data = nullptr;

    template <class Work>
    int run(Work &              work,
            cudaStream_t        stream,
            int                 phase,
            const ggml_tensor * w,
            const ggml_tensor * g,
            const ggml_tensor * x,
            ggml_tensor *       y,
            std::string_view    suffix,
            int                 channels,
            int                 rows,
            int                 side,
            int                 tokens = Layout::batch) {
        using xavier_dla::check;
        if (!w || !x || !y || x->ne[1] != tokens) {
            return 0;
        }
        const int layer = xavier_dla::block_id(w->name, suffix, Layers);
        if (layer < 0 || !programs[layer]) {
            return 0;
        }
        check(completed < order.size() && order[completed] == layer, "DLA projection order");
        check(xavier_dla::matrix(w, GGML_TYPE_Q4_K, channels, rows) &&
                  xavier_dla::matrix(x, GGML_TYPE_F32, channels, tokens) &&
                  xavier_dla::matrix(y, GGML_TYPE_F32, rows, tokens),
              "DLA projection layout");
        if (g) {
            check(xavier_dla::block_id(g->name, ".ffn_gate.weight", Layers) == layer &&
                      xavier_dla::matrix(g, GGML_TYPE_Q4_K, channels, rows),
                  "DLA gate layout");
        }
        switch (phase) {
            case SM72_SPLIT_QUERY:
                check(!input, "DLA query while busy");
                break;
            case SM72_SPLIT_SUBMIT:
                check(!input, "duplicate DLA submit");
                input    = x;
                weight   = w;
                other    = g;
                output   = y;
                owner    = stream;
                src_data = x->data;
                dst_data = y->data;
                programs[layer]->t0.record(stream);
                programs[layer]->start(work, static_cast<const float *>(x->data));
                break;
            case SM72_SPLIT_JOIN:
                check(input == x && weight == w && other == g && output == y && owner == stream &&
                          src_data == x->data && dst_data == y->data,
                      "DLA projection join");
                programs[layer]->finish(work, stream, static_cast<float *>(y->data));
                input = weight = other = nullptr;
                output                 = nullptr;
                owner                  = nullptr;
                src_data               = nullptr;
                dst_data               = nullptr;
                ++completed;
                break;
            default:
                throw std::runtime_error("unknown DLA phase");
        }
        return side;
    }

    void finish_graph(dlaExec_t left, dlaExec_t right) {
        xavier_dla::check(completed == order.size() && !input, "DLA projection coverage");
        xavier_dla::sync_pair(left, right);
        completed = 0;
    }
};
}  // namespace glimmer
