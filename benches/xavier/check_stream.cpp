// Compare narrow Q4_K output and fused one-token SwiGLU byte-for-byte across
// fresh processes. Exercise graph warmup, replay, writes and replay after
// invalidation. This needs the CUDA backend but no model or network.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Independently vary the two half scales, all six bits of the per-block
// minimum, and the code nibbles. The last block may break uniformity.
std::vector<uint8_t> contents(int k, int m, unsigned seed, bool mixed) {
    std::vector<uint8_t> data(size_t(m)*(k/256)*144);
    uint32_t state = 104729u*seed;
    for (size_t i=0; i<data.size(); i+=144) {
        unsigned b = unsigned(i/144), t = (7*b+seed)&63;
        uint16_t gain[2] = {uint16_t(0x1800+(17*b+seed)%2048), uint16_t(0x1000+(31*b+seed)%2048)};
        std::memcpy(data.data()+i, gain, 4);
        for (int j=0; j<4; ++j) {
            data[i+4+j] = 1;
            data[i+8+j] = t | ((t>>4)<<6);
            data[i+12+j] = 1 | ((t&15)<<4);
        }
        for (int j=16; j<144; ++j) {
            state = 1664525u*state + 1013904223u;
            data[i+j] = state>>24;
        }
    }
    if (mixed) {
        data[data.size()-144+7] = 0xda;
        data[data.size()-144+14] = 0x4f;
    }
    return data;
}

size_t exercise(ggml_backend_t gpu, std::ofstream & dump, int how, bool pair,
                int k=6656, int m=512, bool mixed=false, int n=1) {
    const std::string prefix=n==1?"":std::to_string(n)+"_";
    const auto label=prefix+std::to_string(k)+"_"+std::to_string(m)+"_"+std::to_string(how)+
                     (pair ? "_pair" : "_single")+(mixed ? "_mixed" : "");
    const size_t row = 144*(k/256);
    auto * model_ctx = ggml_init({4<<20,nullptr,true});
    auto * ctx = ggml_init({4<<20,nullptr,true});
    require(ctx && model_ctx, "contexts");
    auto * up = ggml_new_tensor_2d(model_ctx, GGML_TYPE_Q4_K, k, m);
    auto * gate = pair ? ggml_new_tensor_2d(model_ctx, GGML_TYPE_Q4_K, k, m) : nullptr;
    auto * source = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, m);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * y = ggml_mul_mat(ctx, up, input);
    if (pair) y = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, gate, input), y);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * model = ggml_backend_alloc_ctx_tensors(model_ctx, gpu);
    require(model, "model buffer");
    ggml_backend_buffer_set_usage(model, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * work = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(work && up->buffer == model && (!pair || gate->buffer == model), "compute buffer");
    const auto first = contents(k,m,11,mixed && !pair);
    const auto other = contents(k,m,37,mixed && pair);
    const auto second = contents(k,m,73,false);
    require(first.size()==ggml_nbytes(up), "Q4_K layout");
    ggml_backend_tensor_set(up, first.data(), 0, first.size());
    if (pair) ggml_backend_tensor_set(gate, other.data(), 0, other.size());
    ggml_backend_tensor_set(source, second.data(), 0, second.size());
    std::vector<float> a(k*n), result(m*n), before;
    auto * other_gpu=how==12 ? ggml_backend_cuda_init(0) : nullptr;
    require(how!=12 || other_gpu,"second CUDA context");
    auto test = [&](int step, bool changed) {
        for (int j=0; j<k*n; ++j) a[j] = float((13*j+11*step)%101-50)/128;
        ggml_backend_tensor_set(input, a.data(), 0, ggml_nbytes(input));
        nvtxRangePushA((label+(changed ? "_after_" : "_before_")+std::to_string(step)).c_str());
        require(ggml_backend_graph_compute(other_gpu && (step&1) ? other_gpu : gpu, graph) == GGML_STATUS_SUCCESS, "graph");
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        nvtxRangePop();
        require(std::all_of(result.begin(),result.end(),[](float v){return std::isfinite(v);}),"non-finite");
        if (step==0) {
            if (changed) require(before!=result,"write had no effect");
            else before=result;
        }
        dump.write(reinterpret_cast<const char *>(result.data()),m*n*sizeof(float));
        require(dump.good(),"write result");
    };
    auto * weights = pair && (how&1) ? gate : up;
    for (int i=0; i<4; ++i) {
        if (i==1 && (how==10 || how==11)) {
            auto * view=ggml_view_tensor(model_ctx,weights);
            require(view && ggml_backend_view_init(view)==GGML_STATUS_SUCCESS && view->data==weights->data,"weight alias");
            weights=view;
        }
        test(i,false);
    }
    const size_t offset = 0, size = second.size();
    const ggml_tensor * src = source;
    switch (how) {
        case 10:
        case 12:
        case 0: ggml_backend_tensor_set(weights, second.data(), 0, second.size()); break;
        case 11:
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
    for (int i=0; i<4; ++i) test(i,true);
    if (other_gpu) ggml_backend_free(other_gpu);
    ggml_backend_buffer_free(work);
    ggml_backend_buffer_free(model);
    ggml_free(ctx);
    ggml_free(model_ctx);
    return 8*m*n;
}
}

int main(int argc,char ** argv) try {
    const bool narrow=argc==3 && std::string(argv[2])=="--verifier";
    require(argc==2 || narrow,"check_stream NEW_OUTPUT_FILE [--verifier]");
    require(!std::ifstream(argv[1]).good(),"use a fresh output file");
    std::ofstream dump(argv[1],std::ios::binary);
    require(dump.is_open(),"open results");
    auto * gpu = ggml_backend_cuda_init(0);
    require(gpu,"CUDA");
    size_t floats = 0;
    require(cudaProfilerStart()==cudaSuccess,"profile start");
    if (narrow) {
        for (int how=0; how<13; ++how) floats+=exercise(gpu,dump,how,false,6656,512,false,16);
        for (int n : {4,13,16}) {
            floats+=exercise(gpu,dump,0,false,6656,256,false,n);
            floats+=exercise(gpu,dump,0,false,4096,64,false,n);
            floats+=exercise(gpu,dump,0,false,19968,768,false,n);
            floats+=exercise(gpu,dump,0,false,6656,512,true,n);
            floats+=exercise(gpu,dump,0,false,4096,80,false,n);
        }
    } else for (bool pair : {false,true}) {
        for (int how=0; how<10; ++how) floats+=exercise(gpu,dump,how,pair);
        floats+=exercise(gpu,dump,0,pair,19968,128,true);
        floats+=exercise(gpu,dump,0,pair,1024,64);
        floats+=exercise(gpu,dump,0,pair,1280,64);
        floats+=exercise(gpu,dump,0,pair,4096,127);
    }
    require(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    dump.close();
    require(dump.good(),"close results");
    std::printf("Captured %zu floats across 224 graph evaluations.\n",floats);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"check_stream failed %s\n",e.what());
    return 1;
}
