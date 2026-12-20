// Compare the actual ggml graph with sampled double-precision attention.
// Build against the same ggml, ggml-base and ggml-cuda as the model.
// GGML_CUDA_SM72_MHA96=64 GGML_CUDA_SM72_MHA96_ACC=2 ./check_mha96
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int dim = 96;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void check(ggml_backend_t gpu, int n, int heads, int batch, int mode) {
    ggml_context * ctx = ggml_init({4 << 20, nullptr, true});
    require(ctx, "ggml context");
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads, n, batch);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, heads, n, batch);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, heads, n, batch);
    auto * mask = mode ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, n+3) : nullptr;
    auto perm = [&](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    const float scale = 1.f/std::sqrt(float(dim));
    auto * out = ggml_flash_attn_ext(ctx, perm(q), perm(k), perm(v), mask, scale, 0, 0);
    require(ggml_prec_set_acc(out, GGML_PREC_F32) && ggml_backend_supports_op(gpu, out), "attention backend");
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(buf && ggml_is_contiguous(out), "output layout");
    const int count = dim*heads*n*batch;
    std::vector<float> x(count), y(count), repeat(count);
    std::vector<ggml_fp16_t> a(count), b(count), bias;
    std::mt19937 rng(9047+n+mode);
    auto value = [&]() { return (int(rng()%10007)-5003)/3500.f; };
    for (int i = 0; i < count; ++i) {
        x[i] = value()*((i/dim)%5 == 0 ? 3.4f : 1.f);
        a[i] = ggml_fp32_to_fp16(value());
        b[i] = ggml_fp32_to_fp16(value());
    }
    ggml_backend_tensor_set(q, x.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, a.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, b.data(), 0, ggml_nbytes(v));
    if (mask) {
        bias.assign(n*(n+3), ggml_fp32_to_fp16(-INFINITY));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                float add = -INFINITY;
                if (mode == 1 && i/53 == j/53) add = 0.f;
                if (mode == 2 && j <= i && (j == i || (i+7*j)%11)) add = value();
                if (mode == 3 && j == n-1) add = 0.f;
                bias[i*n+j] = ggml_fp32_to_fp16(add);
            }
        }
        ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    }
    for (auto * dst : {&y, &repeat}) {
        ggml_backend_tensor_memset(out, 255, 0, ggml_nbytes(out));
        require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "graph compute");
        ggml_backend_tensor_get(out, dst->data(), 0, ggml_nbytes(out));
    }
    require(y == repeat && std::all_of(y.begin(), y.end(), [](float t) { return std::isfinite(t); }),
            "unstable or non-finite output");
    double err = 0, norm = 0, peak = 0;
    const int trials = std::min(n*heads*batch, 256);
    for (int t = 0; t < trials; ++t) {
        const int batch_id = t%batch, head = (t*7+t/11)%heads;
        const int row = t == 0 ? 0 : t == 1 ? n-1 : t < 34 ? n-t : int(rng()%n);
        const int base = (batch_id*n*heads+head)*dim, qr = base+row*heads*dim;
        std::vector<double> scores(n);
        for (int j = 0; j < n; ++j) {
            double dot = 0;
            for (int l = 0; l < dim; ++l) dot += double(x[qr+l])*ggml_fp16_to_fp32(a[base+j*heads*dim+l]);
            scores[j] = dot*scale+(mask ? ggml_fp16_to_fp32(bias[row*n+j]) : 0.f);
        }
        const double top = *std::max_element(scores.begin(), scores.end());
        double den = 0;
        std::vector<double> result(dim);
        for (int j = 0; j < n; ++j) {
            const double p = std::exp(scores[j]-top);
            den += p;
            for (int l = 0; l < dim; ++l) result[l] += p*ggml_fp16_to_fp32(b[base+j*heads*dim+l]);
        }
        for (int l = 0; l < dim; ++l) {
            const double ref = result[l]/den;
            const double delta = y[qr+l]-ref;
            err += delta*delta;
            norm += ref*ref;
            peak = std::max(peak, std::abs(delta));
        }
    }
    std::printf("%d,%d,%d,%d,%d,%.8g,%.8g\n", n, heads, batch, mode, trials, std::sqrt(err/norm), peak);
    std::fflush(stdout);
    require(norm > 0 && err/norm < 1.e-4 && peak < 0.03, "numerical attention check");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
} // namespace

int main() try {
    auto gpu = ggml_backend_cuda_init(0);
    require(gpu, "CUDA device");
    std::puts("length,heads,batch,mask,rows,relative_l2,max_abs");
    check(gpu, 64, 3, 2, 0);
    check(gpu, 1024, 16, 4, 0);
    check(gpu, 4096, 16, 1, 0);
    const auto * flag = std::getenv("GGML_CUDA_SM72_MHA96_ACC");
    if (flag && std::atoi(flag) == 2) {
        for (int n : {65, 95, 127, 135, 180, 988, 1680}) {
            for (int mode : {0, 1, 2, 3}) check(gpu, n, 3, 2, mode);
        }
        check(gpu, 1024, 16, 1, 1);
    }
    ggml_backend_free(gpu);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
