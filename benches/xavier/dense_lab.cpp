// Dense projection benchmark with real GGUF weights and deterministic inputs.
// The CPU check uses float dequantization, double accumulation and unmodified
// activations. It includes conversion error as well as multiplication error.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

struct matrix {
    int k, m;
    ggml_type type;
    std::vector<uint8_t> data;

    matrix(const gguf_context * meta, std::ifstream & file, const std::string & name) {
        const int64_t id = gguf_find_tensor(meta,name.c_str());
        check(id >= 0, "missing weight");
        const int64_t * shape = gguf_get_tensor_ne(meta,id);
        check(shape[2] == 1 && shape[3] == 1 && shape[0] > 0 && shape[0] <= 65536 &&
              shape[1] > 0 && shape[1] <= 524288, "matrix dimensions");
        k = int(shape[0]);
        m = int(shape[1]);
        type = gguf_get_tensor_type(meta,id);
        check(ggml_get_type_traits(type)->to_float, "dequantizer");
        const size_t size = gguf_get_tensor_size(meta,id);
        check(ggml_row_size(type,k)*m == size && size <= size_t(2)*1024*1024*1024, "matrix size");
        data.resize(size);
        file.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id));
        check(bool(file.read(reinterpret_cast<char *>(data.data()),size)), "weight read");
    }

    double dot(int row, const float * x, std::vector<float> & work) const {
        ggml_get_type_traits(type)->to_float(data.data()+row*ggml_row_size(type,k),work.data(),k);
        double sum = 0;
        for (int j=0; j<k; ++j) sum += double(work[j])*x[j];
        return sum;
    }
};

float sample(uint32_t & seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return float(int(seed>>8)-8388608)*(1.f/8388608.f);
}

void run(ggml_backend_t gpu, const std::string & label, const matrix & w, const matrix * gate,
         int n, int reps, bool profile) {
    const int k = w.k, m = w.m;
    check(n > 0 && n <= 2048 && size_t(m)*n < (1u<<28), "input width");
    auto * ctx = ggml_init({4<<20,nullptr,true});
    check(ctx,"context");
    auto * input = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
    auto * weights = ggml_new_tensor_2d(ctx,w.type,k,m);
    auto * up = ggml_mul_mat(ctx,weights,input);
    ggml_tensor * g = nullptr;
    auto * y = up;
    if (gate) {
        check(gate->k==k && gate->m==m && gate->type==w.type,"gate shape or type");
        g = ggml_new_tensor_2d(ctx,w.type,k,m);
        y = ggml_swiglu_split(ctx,ggml_mul_mat(ctx,g,input),up);
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx,gpu);
    check(buf,"buffer");
    ggml_backend_tensor_set(weights,w.data.data(),0,w.data.size());
    if (g) ggml_backend_tensor_set(g,gate->data.data(),0,gate->data.size());
    std::vector<float> x(size_t(k)*n);
    uint32_t seed = 1729;
    for (int t=0; t<n; ++t) {
        for (int i=0; i<k; ++i) {
            float v = sample(seed);
            v += sample(seed);
            v += sample(seed);
            if (i%1009==513) v *= 3.f;
            if (i%1024<32 || (n>2 && t==1)) v = 0;
            x[t*k+i] = v;
        }
    }
    ggml_backend_tensor_set(input,x.data(),0,ggml_nbytes(input));
    auto execute = [&]() {
        check(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS,"graph");
        ggml_backend_synchronize(gpu);
    };
    for (int i=0; i<4; ++i) execute();
    const std::string name = "dense_"+label+"_"+std::to_string(n);
    std::vector<double> times(profile ? 1 : reps);
    if (profile) nvtxRangePushA(name.c_str());
    for (double & t : times) {
        const auto begin = Clock::now();
        execute();
        t = std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
    }
    if (profile) nvtxRangePop();
    std::sort(times.begin(),times.end());
    std::vector<float> result(size_t(m)*n), tmp(k);
    ggml_backend_tensor_get(y,result.data(),0,ggml_nbytes(y));
    uint64_t digest = 14695981039346656037ULL;
    for (float v : result) {
        check(std::isfinite(v),"non-finite output");
        uint32_t bits;
        std::memcpy(&bits,&v,sizeof(bits));
        digest = (digest^bits)*1099511628211ULL;
    }
    if (n>2) {
        check(std::all_of(result.begin()+m,result.begin()+2*m,[](float v){return v==0.f;}),"zero input");
    }
    double norm=0, error=0;
    for (int i=0; i<256; ++i) {
        const int token = i<2 ? (i==0 ? 0 : n-1) : int((i*113+7)%n);
        const int row = i<2 ? (i==0 ? 0 : m-1) : int((i*2099+37)%m);
        const float * activation = x.data()+token*k;
        double expected = w.dot(row,activation,tmp);
        if (gate) {
            const double a = gate->dot(row,activation,tmp);
            expected *= a/(1.+std::exp(-a));
        }
        const double delta = result[token*m+row]-expected;
        error += delta*delta;
        norm += expected*expected;
    }
    const double rel = std::sqrt(error/norm);
    const double us = times[times.size()/2];
    const int p = gate ? 2 : 1;
    std::printf("%s,%d,%d,%d,%d,%s,%016llx,%.8g,%.3f,%.3f,%.3f,%.5f,%.4f\n",name.c_str(),
                k,m,n,p,ggml_type_name(w.type),(unsigned long long)digest,rel,
                times.front(),us,times.back(),2.*p*k*m*n/(us*1.e6),p*w.data.size()/(us*1.e3));
    std::fflush(stdout);
    check(norm>0 && std::isfinite(rel) && rel<.075, "relative error versus float inputs");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
}

int main(int argc, char ** argv) try {
    check(argc>=6,"dense_lab time|profile MODEL REPEATS TENSOR[+GATE] N...");
    const bool profile = std::string(argv[1])=="profile";
    check(profile || std::string(argv[1])=="time","mode");
    const int reps = std::stoi(argv[3]);
    check(reps>0 && reps<=99,"repeats");
    std::ifstream file(argv[2],std::ios::binary);
    auto * meta = gguf_init_from_file(argv[2],{true,nullptr});
    check(file.good() && meta,"model");
    auto * gpu = ggml_backend_cuda_init(0);
    check(gpu,"CUDA");
    std::puts("case,k,m,n,projections,type,hash,relative_l2,min_us,median_us,max_us,tops,logical_gbs");
    if (profile) check(cudaProfilerStart()==cudaSuccess,"profile start");
    for (int i=4; i<argc;) {
        const std::string label=argv[i++];
        const auto sep = label.find('+');
        matrix w(meta,file,label.substr(0,sep));
        std::vector<matrix> gate;
        if (sep != std::string::npos) gate.emplace_back(meta,file,label.substr(sep+1));
        const int start=i;
        while (i<argc && argv[i][0]>='0' && argv[i][0]<='9') {
            run(gpu,label,w,gate.empty()?nullptr:&gate.front(),std::stoi(argv[i++]),reps,profile);
        }
        check(start<i,"missing token count");
    }
    if (profile) check(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    gguf_free(meta);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"dense_lab: %s\n",e.what());
    return 1;
}
