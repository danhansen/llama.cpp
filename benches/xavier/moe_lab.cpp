// Check real CUDA MUL_MAT_ID -> SwiGLU -> MUL_MAT_ID graphs on several
// shapes. The CPU oracle dequantizes sampled GGUF rows and computes both
// projections from scratch. Neither labels nor routing depend on a model.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

struct shape {
    int hidden;
    int inner;
    int experts;
    int routes;
    int tokens;
    ggml_type up;
    ggml_type down;
};

float sample(uint32_t & x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return (int(x >> 8) - 8388608) * (1.f / 8388608.f);
}

struct matrix {
    ggml_tensor * tensor;
    std::vector<uint8_t> data;

    void upload(uint32_t seed) {
        const int k = tensor->ne[0];
        const int rows = tensor->ne[1] * tensor->ne[2];
        const auto * type = ggml_get_type_traits(tensor->type);
        require(type->from_float_ref && type->to_float, "quantization type");
        std::vector<float> row(k);
        const size_t stride = ggml_row_size(tensor->type,k);
        data.resize(ggml_nbytes(tensor));
        // Cycle through a prime number of quantized rows. Different experts
        // start at different offsets, even with power-of-two dimensions.
        for (int r = 0; r < rows; ++r) {
            uint8_t * dest = data.data() + r*stride;
            if (r < 1031) {
                for (float & v : row) v = sample(seed) / std::sqrt(float(k));
                type->from_float_ref(row.data(),dest,k);
            } else {
                std::memcpy(dest,data.data()+(r%1031)*stride,stride);
            }
        }
        ggml_backend_tensor_set(tensor,data.data(),0,data.size());
    }

    std::vector<float> apply(int expert, const std::vector<float> & input) const {
        const int k = tensor->ne[0], m = tensor->ne[1];
        require(int(input.size())==k, "inner dimension");
        std::vector<float> result(m), w(k);
        const auto * type = ggml_get_type_traits(tensor->type);
        for (int i = 0; i < m; ++i) {
            type->to_float(data.data() + size_t(expert*m+i)*ggml_row_size(tensor->type,k), w.data(), k);
            double sum = 0;
            for (int j = 0; j < k; ++j) sum += double(w[j])*input[j];
            result[i] = float(sum);
        }
        return result;
    }
};

void quantize(std::vector<float> & x) {
    require(x.size()%32 == 0, "activation blocks");
    for (size_t i = 0; i < x.size(); i += 32) {
        float peak = 0;
        for (size_t j = i; j < i+32; ++j) peak = std::max(peak,std::abs(x[j]));
        if (peak == 0) continue;
        for (size_t j = i; j < i+32; ++j) x[j] = std::nearbyint(x[j]*(127.f/peak)) * (peak*(1.f/127.f));
    }
}

void run(ggml_backend_t gpu, const shape & s, int index, bool profile) {
    const int h = s.hidden, f = s.inner, e = s.experts, r = s.routes, n = s.tokens;
    auto * ctx = ggml_init({8u<<20,nullptr,true});
    require(ctx, "ggml context");
    matrix gate{ggml_new_tensor_3d(ctx,s.up,h,f,e),{}};
    matrix up{ggml_new_tensor_3d(ctx,s.up,h,f,e),{}};
    matrix down{ggml_new_tensor_3d(ctx,s.down,f,h,e),{}};
    auto * input = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,h,1,n);
    // Extra stride exercises the ID indexing in the pack and gather kernels.
    auto * buffer = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,r+2,n);
    auto * ids = ggml_view_2d(ctx,buffer,r,n,(r+2)*sizeof(int32_t),0);
    auto * g = ggml_mul_mat_id(ctx,gate.tensor,input,ids);
    auto * u = ggml_mul_mat_id(ctx,up.tensor,input,ids);
    auto * y = ggml_mul_mat_id(ctx,down.tensor,ggml_swiglu_split(ctx,g,u),ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    auto storage = ggml_backend_alloc_ctx_tensors(ctx,gpu);
    require(storage, "tensor allocation");
    gate.upload(221);
    up.upload(563);
    down.upload(987);
    std::vector<float> x(h*n);
    std::vector<int32_t> route((r+2)*n,-1);
    uint32_t rng = 73;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < r; ++j) route[i*(r+2)+j] = (i*7+(i%3)*5+j)%e;
        for (int j = 0; j < h; ++j) x[i*h+j] = i==0 || j%256<32 ? 0.f : sample(rng);
    }
    ggml_backend_tensor_set(input,x.data(),0,ggml_nbytes(input));
    ggml_backend_tensor_set(buffer,route.data(),0,ggml_nbytes(buffer));
    auto launch = [&]() {
        require(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS,"CUDA graph");
        ggml_backend_synchronize(gpu);
    };
    for (int j=0; j<3; ++j) launch();
    const auto name = "shape_" + std::to_string(index);
    std::vector<double> samples(profile ? 1 : 9);
    if (profile) nvtxRangePushA(name.c_str());
    for (double & us : samples) {
        const auto start = Clock::now();
        launch();
        us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
    if (profile) nvtxRangePop();
    std::sort(samples.begin(),samples.end());
    std::vector<float> out(n*r*h);
    ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
    uint64_t hash = 14695981039346656037ULL;
    for (float v : out) {
        require(std::isfinite(v), "non-finite result");
        uint32_t bits;
        std::memcpy(&bits,&v,sizeof(bits));
        hash = (hash^bits)*1099511628211ULL;
    }
    require(std::all_of(out.begin(),out.begin()+r*h,[](float v){return v==0.f;}),"zero activation");
    double worst = 0;
    for (const int q : {r, 2*r-1, (n/2)*r, n*r-1}) {
        const int token = q/r, id = route[token*(r+2)+q%r];
        std::vector<float> a(x.begin()+token*h,x.begin()+(token+1)*h);
        quantize(a);
        auto v = up.apply(id,a);
        const auto b = gate.apply(id,a);
        for (int i = 0; i < f; ++i) v[i] *= b[i] / (1.f+std::exp(-b[i]));
        quantize(v);
        const auto expected = down.apply(id,v);
        double norm = 0, err = 0;
        for (int i = 0; i < h; ++i) {
            const double d = out[q*h+i]-expected[i];
            norm += double(expected[i])*expected[i];
            err += d*d;
        }
        require(norm>0 && std::isfinite(err),"reference");
        worst = std::max(worst,std::sqrt(err/norm));
    }
    std::printf("%s,%d,%d,%d,%d,%d,%s,%s,%016llx,%.8g,%.3f\n",name.c_str(),h,f,e,r,n,
                ggml_type_name(s.up),ggml_type_name(s.down),(unsigned long long)hash,worst,samples[samples.size()/2]);
    std::fflush(stdout);
    // Allow occasional boundary differences between the float-dot reference
    // and signed products with separate affine corrections and requantization.
    require(worst < 0.005, "CPU reference mismatch");
    ggml_backend_buffer_free(storage);
    ggml_free(ctx);
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc==2 && (std::string(argv[1])=="time" || std::string(argv[1])=="profile"),"moe_lab time|profile");
    const bool profile = std::string(argv[1])=="profile";
    const shape shapes[] = {
        { 512, 2304, 24,  3,  33, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K},
        {1024,  256, 32, 16,  64, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K},
        {1536,  768, 16,  4, 273, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K},
        {2048,  512, 32,  8, 257, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K},
        {3072, 1024,  8,  2, 113, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
        {4096, 1536,  8,  6,  96, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K},
    };
    auto gpu = ggml_backend_cuda_init(0);
    require(gpu,"CUDA device");
    std::puts("case,hidden,inner,experts,routes,tokens,up,down,hash,worst_relative_l2,median_us");
    if (profile) require(cudaProfilerStart()==cudaSuccess,"profile start");
    int index=0;
    for (const auto & s : shapes) run(gpu,s,index++,profile);
    if (profile) require(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"moe_lab: %s\n",e.what());
    return 1;
}
