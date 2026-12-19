// Check SM72 two-scale INT8 products against an independent CPU calculation.
// Build with the same ggml headers and libraries as the CUDA backend under test.
// This test checks the quantized arithmetic, not agreement with FP32 inference.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

struct stats {
    int64_t outputs = 0;
    int zero = 0, normal = 0, sparse = 0, full = 0, overflow = 0;
    double max_error = 0;
};

uint32_t sample(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float row_unit(int row) {
    return row == 0 ? 0.f : 1.f/(64 << (row%4));
}

void test(ggml_backend_t gpu, int k, int n, stats & totals, int mask, int sigma) {
    constexpr int m = 256;
    auto * ctx = ggml_init({4<<20,nullptr,true});
    check(ctx, "context");
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, m);
    auto * y = ggml_mul_mat(ctx, w, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    check(buf, "buffer");

    // Vary the power-of-two scale by row, including a zero row. The
    // CPU reader recovers the signed codes from the actual Q4_K bytes.
    std::vector<uint8_t> packed(ggml_nbytes(w));
    check(packed.size() == size_t(k/256)*m*144, "block layout");
    uint32_t rng = 19937;
    for (size_t off = 0; off < packed.size(); off += 144) {
        auto * p = packed.data()+off;
        const int row = int(off / ggml_row_size(GGML_TYPE_Q4_K, k));
        const ggml_fp16_t unit = ggml_fp32_to_fp16(row_unit(row));
        std::memcpy(p, &unit, 2);
        std::memcpy(p+2, &unit, 2);
        std::memset(p+4, 1, 4);
        std::memset(p+8, 8, 4);
        std::memset(p+12, 0x81, 4);
        for (int j = 16; j < 144; ++j) p[j] = uint8_t(sample(rng));
    }
    std::vector<float> decoded(k);
    std::vector<int8_t> codes(k*m);
    for (int row = 0; row < m; ++row) {
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(
                packed.data()+row*ggml_row_size(GGML_TYPE_Q4_K, k), decoded.data(), k);
        for (int i = 0; i < k; ++i) {
            const float q = row ? decoded[i]/row_unit(row) : 0.f;
            check(row || decoded[i] == 0.f, "zero weight");
            check(q >= -8 && q <= 7 && q == int(q), "weight encoding");
            // The affine conversion rounds exact ties upward.
            codes[row*k+i] = int8_t(std::floor(q*(127.f/8.f)+0.5f));
        }
    }
    std::vector<float> in(n*k), out(n*m);
    // Vary the first and last indices, spread entries through every warp,
    // and include rows with exactly 64 and more than 64 exceptional inputs.
    const int patterns[] = {0,0,1,2,4,7,8,15,16,17,31,32,33,63,64,65,128};
    for (int r = 0; r < n; ++r) {
        const int pattern = r%(sizeof patterns/sizeof *patterns);
        float * a = in.data()+r*k;
        if (!pattern) continue;
        for (int j = 0; j < k; ++j) a[j] = float(int(sample(rng)%7)-3);
        for (int i = 0; i < patterns[pattern]; ++i) {
            const int index = (i*257 + (r%2 == 0 ? 0 : k-1)) % k;
            a[index] = (i+r)%2 == 0 ? 300.f : -300.f;
        }
    }
    ggml_backend_tensor_set(w,packed.data(),0,packed.size());
    ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
    std::vector<float> first(out.size());
    for (int trial = 0; trial < 4; ++trial) {
        check(ggml_backend_graph_compute(gpu,graph)==GGML_STATUS_SUCCESS, "graph");
        ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
        if (trial == 0) first = out;
        else check(std::memcmp(first.data(),out.data(),ggml_nbytes(y))==0, "nondeterministic");
    }

    std::vector<int8_t> activations(k);
    std::vector<int> indices;
    const int bucket = k > 8192 ? 1 : k <= 4096 ? 2 : 4;
    const float cutoff = sigma > 0 ? float(sigma) : k > 8192 ? 10.f : 6.f;
    for (int r = 0; r < n; ++r) {
        const float * a = in.data()+r*k;
        float peak = 0, ss = 0;
        for (int i = 0; i < k; ++i) {
            peak = std::max(peak, std::abs(a[i]));
            ss += a[i]*a[i];
        }
        float cap = (mask & bucket) ? std::min(peak, cutoff*std::sqrt(ss/k)) : peak;
        indices.clear();
        for (int i = 0; i < k; ++i) if (std::abs(a[i]) > cap) indices.push_back(i);
        if (peak == 0) ++totals.zero;
        else if (indices.empty()) ++totals.normal;
        else if (indices.size() > 64) ++totals.overflow;
        else if (indices.size() == 64) ++totals.full;
        else ++totals.sparse;
        if (indices.empty() || indices.size() > 64) {
            cap = peak;
            indices.clear();
        }
        const float inv = cap > 0 ? 127.f/cap : 0;
        for (int j = 0; j < k; ++j) {
            activations[j] = std::abs(a[j]) > cap ? 0 : int8_t(std::nearbyint(a[j]*inv));
        }
        // Check both sides of tile boundaries and rotate other rows.
        for (int s = 0; s < 16; ++s) {
            const int row = s < 8 ? (s*32 + (r%2 ? 31 : 0)) : (s*59+r*43)%m;
            const auto * wq = codes.data()+row*k;
            int dot = 0;
            for (int j = 0; j < k; ++j) dot += int(activations[j])*int(wq[j]);
            const double base = double(dot)*cap/127;
            double exact = base;
            for (int j : indices) exact += double(wq[j])*a[j];
            const double unit = row_unit(row)*(8./127);
            const double error = std::abs(out[r*m+row]-exact*unit);
            totals.max_error = std::max(totals.max_error,error);
            ++totals.outputs;
            if (!(error <= 0.0003 + 0.000001*(std::abs(base)+std::abs(exact))*unit)) {
                std::fprintf(stderr, "k=%d n=%d token=%d row=%d carried=%zu got=%.9g expected=%.9g\n",
                             k,n,r,row,indices.size(),out[r*m+row],exact*unit);
                throw std::runtime_error("incorrect product");
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
}

int main() try {
    const char * lt = std::getenv("GGML_CUDA_SM72_LT8");
    check(lt && (std::atoi(lt)==1 || std::atoi(lt)==2), "set GGML_CUDA_SM72_LT8 to 1 or 2");
    const char * enabled = std::getenv("GGML_CUDA_SM72_LT8_OUTLIERS");
    const char * scale = std::getenv("GGML_CUDA_SM72_LT8_SIGMA");
    const int mask = enabled ? std::atoi(enabled) : 0;
    const int sigma = scale ? std::atoi(scale) : 0;
    auto * gpu = ggml_backend_cuda_init(0);
    check(gpu,"CUDA");
    stats totals;
    for (int k : {2048,4096,4352,6656,8192,8448,19968,20480}) {
        for (int n : {129,256}) test(gpu,k,n,totals,mask,sigma);
    }
    ggml_backend_free(gpu);
    check(totals.zero && totals.normal && totals.outputs==49280, "coverage");
    if (mask==7 && !sigma) {
        check(totals.sparse && totals.full && totals.overflow, "outlier coverage");
    }
    if (!mask) check(!totals.sparse && !totals.full && !totals.overflow, "ordinary mode");
    std::printf("outputs=%lld zero=%d ordinary=%d sparse=%d full=%d overflow=%d max_abs_error=%.8g\n",
                (long long)totals.outputs,totals.zero,totals.normal,totals.sparse,totals.full,totals.overflow,totals.max_error);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"check_outliers: %s\n",e.what());
    return 1;
}
