// Check that the optional Xavier weight cache is bypassed after writes.
// The large buffer reproduces a model allocation. Only the first matrix
// is initialized. Run in a fresh process with at least 7 GiB free.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

constexpr int k = 1280;
constexpr int m = 1024;
constexpr int n = 192;
constexpr size_t row = 144*(k/256);

std::vector<uint8_t> contents(int scale) {
    std::vector<uint8_t> data(row*m, 0);
    for (size_t i = 0; i < data.size(); i += 144) {
        // Q4_K with a common half precision gain and no minimum.
        // Updating the gain also changes the nibbles. A stale gain or a
        // stale packed matrix alone must be enough to fail this test.
        data[i+1] = scale == 1 ? 0x3c : 0x40;
        std::fill_n(data.begin()+i+4, 4, 1);
        std::fill_n(data.begin()+i+12, 4, 1);
        std::fill_n(data.begin()+i+16, 128, scale == 1 ? 0xff : 0x77);
    }
    return data;
}

void exercise(ggml_backend_t gpu, int how) {
    auto * ctx = ggml_init({4<<20,nullptr,true});
    require(ctx, "context");
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, m);
    auto * source = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, m);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * y = ggml_mul_mat(ctx, weights, input);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * model = ggml_backend_alloc_buffer(gpu, size_t(4096)<<20);
    require(model, "model buffer");
    ggml_backend_buffer_set_usage(model, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    require(ggml_backend_tensor_alloc(model, weights, ggml_backend_buffer_get_base(model)) == GGML_STATUS_SUCCESS, "weight tensor");
    auto * work = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(work && weights->buffer == model, "compute buffer");
    const auto first = contents(1);
    const auto second = contents(2);
    require(ggml_nbytes(weights) == first.size(), "Q4_K layout");
    ggml_backend_tensor_set(weights, first.data(), 0, first.size());
    ggml_backend_tensor_set(source, second.data(), 0, second.size());
    std::vector<float> a(k*n, 1.f), result(m*n);
    auto test = [&](float value, float scale) {
        std::fill(a.begin(), a.end(), value);
        ggml_backend_tensor_set(input, a.data(), 0, ggml_nbytes(input));
        require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "graph");
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        const float expected = value * k * 15 * scale;
        for (float r : result) {
            require(std::abs(r-expected) < .1f, "incorrect matrix or stale cache entry");
        }
    };
    test(1,1);
    test(2,1);
    const size_t offset = 0, size = second.size();
    const ggml_tensor * src = source;
    switch (how) {
        case 0: ggml_backend_tensor_set(weights, second.data(), 0, second.size()); break;
        case 1: ggml_backend_tensor_set_async(gpu, weights, second.data(), 0, second.size()); break;
        case 2: ggml_backend_tensor_set_2d(weights, second.data(), 0, row, m, row, row); break;
        case 3: ggml_backend_tensor_set_2d_async(gpu, weights, second.data(), 0, row, m, row, row); break;
        case 4: ggml_backend_tensor_memset(weights, 0, 0, second.size()); break;
        case 5: ggml_backend_buffer_clear(model, 0); break;
        case 6: ggml_backend_tensor_copy(source, weights); break;
        case 7: ggml_backend_tensor_copy_async(gpu, gpu, source, weights); break;
        case 8: ggml_backend_tensor_copy_n(&src, &weights, 1); break;
        case 9: ggml_backend_tensor_set_n(&weights, second.data(), &offset, &size, &offset, 1); break;
    }
    ggml_backend_synchronize(gpu);
    // Codes 7/15 convert to round(7*127/15) = 59 with the new gain.
    const float expected = how == 4 || how == 5 ? 0.f : 2.f*59/127;
    test(-1, expected);
    test(1, expected);
    ggml_backend_buffer_free(work);
    ggml_backend_buffer_free(model);
    ggml_free(ctx);
}
}

int main() try {
    auto * gpu = ggml_backend_cuda_init(0);
    require(gpu, "CUDA");
    for (int how = 0; how < 10; ++how) {
        exercise(gpu, how);
    }
    ggml_backend_free(gpu);
    std::puts("All 40 projections matched across ten buffer update methods.");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "check_cache failed %s\n", e.what());
    return 1;
}
