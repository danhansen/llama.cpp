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

// Compare transitions between narrow verification, direct generation,
// wider prompts and a non-zero-offset weight view. Keep the graphs alive
// across transitions to catch captured kernels with stale pointers.
size_t exercise_cycles(ggml_backend_t gpu, std::ofstream & dump, bool tails) {
    constexpr int k = 6656;
    const int m = tails ? 1024 : 256;
    constexpr size_t stride = k/256*144;
    auto * model_ctx = ggml_init({4<<20, nullptr, true});
    auto * ctx = ggml_init({8<<20, nullptr, true});
    require(ctx && model_ctx, "cycle contexts");
    auto * up = ggml_new_tensor_2d(model_ctx, GGML_TYPE_Q4_K, k, m);
    auto * gate = ggml_new_tensor_2d(model_ctx, GGML_TYPE_Q4_K, k, m);
    auto * model = ggml_backend_alloc_ctx_tensors(model_ctx, gpu);
    require(model, "cycle weights");
    ggml_backend_buffer_set_usage(model, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto a = contents(k, m, 127, false);
    const auto b = contents(k, m, 23, false);
    ggml_backend_tensor_set(up, a.data(), 0, a.size());
    ggml_backend_tensor_set(gate, b.data(), 0, b.size());
    auto * view = ggml_view_2d(model_ctx, gate, k, 64, stride, 64*stride);
    require(ggml_backend_view_init(view)==GGML_STATUS_SUCCESS, "cycle view");
    struct task {
        ggml_cgraph * graph;
        ggml_tensor * input;
        ggml_tensor * output;
    };
    std::vector<task> graphs;
    const std::vector<int> widths={16,1,3,12,17,129,4,16,2048,512,2,25,33,58,67,85,98,128};
    for (int width : widths) {
        if (!tails && graphs.size()==10) break;
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, width);
        auto * y = graphs.size()==7 ? ggml_mul_mat(ctx, view, input) :
                ggml_swiglu_split(ctx, ggml_mul_mat(ctx, gate, input), ggml_mul_mat(ctx, up, input));
        auto * graph = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(graph, y);
        graphs.push_back({graph,input,y});
    }
    auto * work = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(work, "cycle compute buffer");
    size_t floats = 0;
    int call = 0;
    for (int g : {5,0,1,0,2,0,3,0,4,0,5,0,8,9,0,6,0,7,0,10,11,12,13,14,15,16,17,0,1}) {
        if (!tails && g>=10) break;
        const auto & t = graphs[g];
        for (int rep=0; rep<4; ++rep) {
            std::vector<float> x(ggml_nelements(t.input)), y(ggml_nelements(t.output));
            for (size_t j=0; j<x.size(); ++j) x[j]=float((17*j+11*rep)%137)/128-.5f;
            ggml_backend_tensor_set(t.input,x.data(),0,ggml_nbytes(t.input));
            const auto label = "cycle_"+std::to_string(call++)+"_"+std::to_string(g)+"_"+std::to_string(rep);
            nvtxRangePushA(label.c_str());
            require(ggml_backend_graph_compute(gpu,t.graph)==GGML_STATUS_SUCCESS, "cycle graph");
            ggml_backend_tensor_get(t.output,y.data(),0,ggml_nbytes(t.output));
            nvtxRangePop();
            require(std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);}), "cycle output");
            dump.write(reinterpret_cast<const char *>(y.data()),y.size()*sizeof(float));
            floats+=y.size();
        }
    }
    std::vector<uint8_t> readback(a.size());
    for (auto * w : {up,gate}) {
        ggml_backend_tensor_get(w,readback.data(),0,a.size());
        require(readback==(w==up?a:b), "cycle weight restore");
    }
    ggml_backend_buffer_free(work);
    ggml_backend_buffer_free(model);
    ggml_free(ctx);
    ggml_free(model_ctx);
    return floats;
}

// Every read must expose the exact uploaded bytes, including the half
// bit patterns. The last case mutates only a slice of the original.
size_t exercise_read(ggml_backend_t gpu, std::ofstream & dump, int how,
                     int k=4096, int m=128, bool mixed=false) {
    constexpr int n=16;
    const size_t stride=k/256*144, size=m*stride, offset=0;
    auto * c = ggml_init({2<<20,nullptr,true});
    auto * model_ctx = ggml_init({2<<20,nullptr,true});
    require(c && model_ctx, "read contexts");
    auto * w = ggml_new_tensor_2d(model_ctx,GGML_TYPE_Q4_K,k,m);
    auto * model = ggml_backend_alloc_ctx_tensors(model_ctx,gpu);
    require(model,"read model");
    ggml_backend_buffer_set_usage(model,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * view=ggml_view_tensor(model_ctx,w);
    require(ggml_backend_view_init(view)==GGML_STATUS_SUCCESS, "read view");
    const ggml_tensor * source=view;
    auto * copy=ggml_new_tensor_2d(c,GGML_TYPE_Q4_K,k,m);
    auto * x=ggml_new_tensor_2d(c,GGML_TYPE_F32,k,n);
    auto * y=ggml_mul_mat(c,w,x);
    auto * graph=ggml_new_graph_custom(c,32,false);
    ggml_build_forward_expand(graph,y);
    auto * work=ggml_backend_alloc_ctx_tensors(c,gpu);
    require(work,"read workspace");
    auto data=contents(k,m,71,mixed);
    if (m>128) ggml_set_name(w, m==202048 ? "output.weight" : mixed ? "mixed" : "rows");
    std::vector<uint8_t> got(size);
    std::vector<float> in(k*n), out(m*n);
    for (int i=0; i<k*n; ++i) in[i]=float(i%101-50)/128;
    ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
    ggml_backend_tensor_set(w,data.data(),0,size);
    nvtxRangePushA(("read_"+std::to_string(how)).c_str());
    require(ggml_backend_graph_compute(gpu,graph)==GGML_STATUS_SUCCESS,"read graph");
    ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
    dump.write(reinterpret_cast<const char *>(out.data()),ggml_nbytes(y));
    switch (how) {
        case 0: ggml_backend_tensor_get(source,got.data(),0,size); break;
        case 1: ggml_backend_tensor_get_async(gpu,source,got.data(),0,size); break;
        case 2: ggml_backend_tensor_get_2d(source,got.data(),0,stride,m,stride,stride); break;
        case 3: ggml_backend_tensor_get_2d_async(gpu,source,got.data(),0,stride,m,stride,stride); break;
        case 4: ggml_backend_tensor_get_n(&source,got.data(),&offset,&size,&offset,1); break;
        case 5: ggml_backend_tensor_copy(source,copy); break;
        case 6: ggml_backend_tensor_copy_async(gpu,gpu,source,copy); break;
        case 7: ggml_backend_tensor_copy_n(&source,&copy,1); break;
        case 8: {
            const auto replace=contents(k,3,13,false);
            const size_t start=(m==128 ? 1 : m-3)*stride;
            ggml_backend_tensor_set(view,replace.data()+stride,start,2*stride);
            std::memcpy(data.data()+start,replace.data()+stride,2*stride);
            break;
        }
    }
    ggml_backend_synchronize(gpu);
    if (how>=5) ggml_backend_tensor_get(how==8?w:copy,got.data(),0,size);
    nvtxRangePop();
    require(got==data,"weight read or partial write through alias");
    ggml_backend_buffer_free(work);
    ggml_backend_buffer_free(model);
    ggml_free(c);
    ggml_free(model_ctx);
    return m*n;
}
}

int main(int argc,char ** argv) try {
    const bool chunks=argc==3 && std::string(argv[2])=="--chunks";
    const bool tails=argc==3 && std::string(argv[2])=="--tails";
    const bool resident=tails || (argc==3 && std::string(argv[2])=="--resident");
    const bool narrow=resident || (argc==3 && std::string(argv[2])=="--verifier");
    require(argc==2 || narrow || chunks,"check_stream NEW_OUTPUT_FILE [--verifier|--resident|--tails|--chunks]");
    require(!std::ifstream(argv[1]).good(),"use a fresh output file");
    std::ofstream dump(argv[1],std::ios::binary);
    require(dump.is_open(),"open results");
    auto * gpu = ggml_backend_cuda_init(0);
    require(gpu,"CUDA");
    size_t floats = 0;
    require(cudaProfilerStart()==cudaSuccess,"profile start");
    if (chunks) {
        // Exercise all accessors with a small scratch budget. Include a
        // rejection in the last block, then a large shared-head shape.
        for (int how=0; how<=8; ++how) floats+=exercise_read(gpu,dump,how,6656,1024);
        floats+=exercise_read(gpu,dump,0,6656,1024,true);
        floats+=exercise_read(gpu,dump,8,6656,202048);
    } else if (tails) {
        for (int n : {1,2,3}) for (bool pair : {false,true}) {
            for (int how=0; how<13; ++how) floats+=exercise(gpu,dump,how,pair,6656,512,false,n);
            floats+=exercise(gpu,dump,0,pair,19968,128,true,n);
            floats+=exercise(gpu,dump,0,pair,1024,64,false,n);
            floats+=exercise(gpu,dump,0,pair,1280,64,false,n);
            floats+=exercise(gpu,dump,0,pair,4096,127,false,n);
            floats+=exercise(gpu,dump,0,pair,4096,1024,false,n);
        }
    } else if (narrow) {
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
    if (resident) {
        floats+=exercise_cycles(gpu,dump,tails);
        for (int how=0; how<=8; ++how) floats+=exercise_read(gpu,dump,how);
    }
    require(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    dump.close();
    require(dump.good(),"close results");
    std::printf("Captured %zu floats across %d graph evaluations.\n",floats,chunks?11:tails?989:resident?309:224);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"check_stream failed %s\n",e.what());
    return 1;
}
