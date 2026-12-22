// Compare the two-tap grouped convolution with separately rounded products.
// Compile against ggml-base and ggml-cpu, or add -DTEST_CUDA and ggml-cuda.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef TEST_CUDA
#include "ggml-cuda.h"
#endif
#include "../../ggml/src/ggml-grouped-conv.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int check(ggml_backend_t backend, int channels, int groups, int block, int blocks, int side) {
    const int tokens = block*blocks;
    auto * ctx = ggml_init({2*1024*1024, nullptr, true});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, tokens);
    auto * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, 2, 2);
    auto * delta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, groups, 2, 2, tokens);
    auto * b = ggml_view_2d(ctx, base, channels, 2, base->nb[1], side*base->nb[2]);
    auto * d = ggml_view_3d(ctx, delta, groups, 2, tokens, delta->nb[1], delta->nb[3], side*delta->nb[2]);
    ggml_tensor * args[] = { x, d, b };
    auto * id = const_cast<char *>("ggml_internal_grouped_conv_2");
    auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, channels, tokens, 1, 1, args, 3, nullptr,
            GGML_N_TASKS_MAX, id);
    auto rejected = [&](const ggml_tensor * op) {
        GGML_ASSERT(!ggml_grouped_conv_2_supported(op));
        GGML_ASSERT(!ggml_backend_supports_op(backend, op));
    };
    rejected(out);
    out->op_params[GGML_INTERNAL_OP_PARAMS] = tokens+1;
    rejected(out);
    out->op_params[GGML_INTERNAL_OP_PARAMS] = block;
    d->nb[2] = d->nb[1];
    rejected(out);
    d->nb[2] = delta->nb[3];
    // A preceding input row remains live while the next token is evaluated.
    auto * alias = ggml_custom_inplace(ctx, x, args+1, 2, nullptr, GGML_N_TASKS_MAX, id);
    alias->op_params[GGML_INTERNAL_OP_PARAMS] = block;
    rejected(alias);
    GGML_ASSERT(ggml_grouped_conv_2_supported(out));
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(42);
    auto inputs = [&](ggml_tensor * t) {
        std::vector<float> data(ggml_nelements(t));
        for (auto & f : data) f = rng()%11 == 0 ? 0.0f : float(int(rng()%20001)-10000)/5197;
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        return data;
    };
    const auto values = inputs(x), weights = inputs(base), coefficients = inputs(delta);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(values.size());
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < channels; ++c) {
            const int i = t*channels+c;
            auto weight = [&](int tap) {
                const int offset = 2*side + tap;
                return weights[offset*channels+c] + coefficients[(t*4+offset)*groups+c*groups/channels];
            };
            const volatile float first = weight(0)*values[i];
            const volatile float second = weight(1)*(t%block == 0 ? 0.0f : values[i-channels]);
            const float expected = first + second;
            GGML_ASSERT(std::memcmp(&expected, &actual[i], sizeof(float)) == 0);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return int(actual.size());
}

int main() {
#ifdef TEST_CUDA
    auto backend = ggml_backend_cuda_init(0);
#else
    auto backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 3);
#endif
    GGML_ASSERT(backend);
    int count = 0;
    for (int side : {0, 1}) {
        count += check(backend, 6656, 416, 16, 1, side);
        count += check(backend, 30, 5, 7, 3, side);
        count += check(backend, 13, 1, 2, 5, side);
        count += check(backend, 32, 32, 8, 3, side);
    }
    std::printf("%s grouped convolution passed for %d outputs\n", ggml_backend_name(backend), count);
    ggml_backend_free(backend);
}
