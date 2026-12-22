// Compare full projections with the work of one tensor-parallel rank.
// This microbenchmark never communicates with another host. Shared weights
// are generated locally. It measures the active ggml backend, not token/s.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

uint32_t step(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    return s ^= s << 5;
}

// Realistic sizes and distinct working sets. Synthetic values only. Use
// repeated affine coefficients across all eight subgroups of a Q4_K block.
void fill_weight(ggml_tensor * w, uint32_t & seed) {
    const bool q4 = w->type == GGML_TYPE_Q4_K;
    const size_t stride = ggml_type_size(w->type);
    require((q4 && stride == 144) || (w->type == GGML_TYPE_Q8_0 && stride == 34), "weight type");
    std::vector<uint8_t> chunk(stride*32768);
    for (size_t start = 0; start < ggml_nbytes(w); start += chunk.size()) {
        const size_t size = std::min(chunk.size(), ggml_nbytes(w)-start);
        require(size%stride==0, "partial block");
        for (size_t j = 0; j < size; j += stride) {
            auto * const q = chunk.data()+j;
            const auto d = ggml_fp32_to_fp16(1.f/((q4 ? 256 : 4096) << (step(seed)%3)));
            std::memcpy(q,&d,2);
            if (q4) {
                std::memcpy(q+2,&d,2);
                std::memset(q+4,1,4);
                std::memset(q+8,8,4);
                std::memset(q+12,0x81,4);
            }
            for (size_t l = q4 ? 16 : 2; l < stride; l += 4) {
                const uint32_t word = step(seed);
                std::memcpy(q+l,&word,4);
            }
        }
        ggml_backend_tensor_set(w,chunk.data(),start,size);
    }
}

void fill_x(ggml_tensor * x, uint32_t & seed) {
    std::vector<float> b(ggml_nelements(x));
    for (auto & v : b) v = (int(step(seed)%8193)-4096)/4096.f;
    ggml_backend_tensor_set(x,b.data(),0,ggml_nbytes(x));
}

enum class stage { attention, ffn, head };

// The three inner dimensions are split evenly between ranks. The O
// projection preserves the full residual width, as does the FFN down path.
struct shape {
    int residual = 6656;
    int attention = 4096;
    int kv = 256;
    int ffn = 19968;
    int vocab = 202048;
};

void measure(ggml_backend_t gpu, ggml_backend_t cpu, const shape & dim, enum ggml_type type,
             stage part, int ranks, int n, bool replay) {
    const int d = dim.residual;
    const char * kind = part==stage::attention ? "attn" : part==stage::ffn ? "ffn" : "head";
    const std::string name = std::string("shard/")+ggml_type_name(type)+"/"+kind+
        "/"+std::to_string(ranks)+"/"+std::to_string(n);
    auto * data = ggml_init({1<<20,nullptr,true});
    auto * ctx = ggml_init({4<<20,nullptr,true});
    auto * input = ggml_init({1<<20,nullptr,true});
    require(data && ctx && input, "graphs");
    auto * x = ggml_new_tensor_2d(input,GGML_TYPE_F32,d,n);
    ggml_tensor * mix = nullptr;
    std::vector<ggml_tensor *> weights, outputs;
    size_t bytes = 0;
    auto linear = [&](ggml_tensor * src, int width, const char * key) {
        auto * w = ggml_new_tensor_2d(data,type,src->ne[0],width);
        ggml_set_name(w,key);
        weights.push_back(w);
        bytes += ggml_nbytes(w);
        return ggml_mul_mat(ctx,w,src);
    };
    if (part == stage::attention) {
        const int width = dim.attention/ranks;
        outputs.push_back(linear(x,width,"blk.0.attn_q.weight"));
        outputs.push_back(linear(x,dim.kv/ranks,"blk.0.attn_k.weight"));
        outputs.push_back(linear(x,dim.kv/ranks,"blk.0.attn_v.weight"));
        // Stand in for attention itself. Include the output gate and O.
        mix = ggml_new_tensor_2d(input,GGML_TYPE_F32,width,n);
        auto * gate = linear(x,width,"blk.0.attn_gate.weight");
        auto * gated = ggml_mul(ctx,mix,ggml_sigmoid(ctx,gate));
        outputs.push_back(linear(gated,d,"blk.0.attn_output.weight"));
    } else if (part == stage::ffn) {
        auto * up = linear(x,dim.ffn/ranks,"blk.0.ffn_up.weight");
        auto * gate = linear(x,dim.ffn/ranks,"blk.0.ffn_gate.weight");
        outputs.push_back(linear(ggml_swiglu_split(ctx,gate,up),d,"blk.0.ffn_down.weight"));
    } else {
        outputs.push_back(linear(x,dim.vocab/ranks,"output.weight"));
    }

    auto * wb = ggml_backend_alloc_ctx_tensors(data,gpu);
    auto * xb = ggml_backend_alloc_ctx_tensors(input,gpu);
    require(wb && xb,"device buffers");
    uint32_t seed = 991;
    ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto * w : weights) fill_weight(w,seed);
    fill_x(x,seed);
    if (mix) fill_x(mix,seed);
    auto * graph = ggml_new_graph(ctx);
    for (auto * y : outputs) {
        ggml_set_output(y);
        ggml_build_forward_expand(graph,y);
    }
    ggml_backend_t backends[] = {gpu,cpu};
    auto * sched = ggml_backend_sched_new(backends,nullptr,2,GGML_DEFAULT_GRAPH_SIZE,false,true);
    require(sched && ggml_backend_sched_alloc_graph(sched,graph), "allocation");
    require(ggml_backend_sched_get_n_splits(sched)==1 &&
            ggml_backend_sched_get_tensor_backend(sched,outputs.back())==gpu, "device split");
    auto run = [&] {
        require(ggml_backend_sched_graph_compute(sched,graph)==GGML_STATUS_SUCCESS, "compute");
    };
    auto read_back = [&] {
        std::vector<float> out;
        for (auto * y : outputs) {
            const size_t i = out.size();
            out.resize(i+ggml_nelements(y));
            ggml_backend_tensor_get(y,out.data()+i,0,ggml_nbytes(y));
            require(std::any_of(out.begin()+i,out.end(),[](float v) { return v!=0.f; }), "empty output");
        }
        require(std::all_of(out.begin(),out.end(),[](float v){ return std::isfinite(v); }), "non-finite result");
        return out;
    };
    for (int i=0;i<3;++i) run();
    const auto before = read_back();
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    const int count = replay ? 1 : n > 128 ? 7 : 15;
    for (int i=0;i<count;++i) {
        if (replay) nvtxRangePushA(name.c_str());
        const auto start = clock::now();
        run();
        times.push_back(std::chrono::duration<double,std::micro>(clock::now()-start).count());
        if (replay) nvtxRangePop();
    }
    const auto after = read_back();
    require(before.size()==after.size() && !std::memcmp(before.data(),after.data(),after.size()*sizeof(float)),
            "repeated graph mismatch");
    uint64_t hash = UINT64_C(14695981039346656037);
    for (float v : after) {
        uint32_t word;
        std::memcpy(&word,&v,4);
        hash = (hash^word)*UINT64_C(1099511628211);
    }
    std::sort(times.begin(),times.end());
    std::printf("%s,%s,%d,%d,%zu,%zu,%d,%.3f,%.3f,%016llx\n",ggml_type_name(type),kind,ranks,n,bytes,
        ggml_backend_sched_get_buffer_size(sched,gpu),count,times[count/2],times[(9*count-1)/10],
        static_cast<unsigned long long>(hash));
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(xb);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(data);
    ggml_free(input);
}
// Sample independently reconstructed dot products. Use the GPU input
// bytes and the received activation values. Only aggregates are emitted.
void check_linear(ggml_backend_t gpu, ggml_backend_t cpu, int k, int m, int n) {
    constexpr int samples = 32;
    auto * data = ggml_init({1<<20,nullptr,true});
    auto * ctx = ggml_init({4<<20,nullptr,true});
    require(data && ctx,"reference context");
    auto * w = ggml_new_tensor_2d(data,GGML_TYPE_Q8_0,k,m);
    auto * x = ggml_new_tensor_2d(data,GGML_TYPE_F32,k,n);
    auto * buf = ggml_backend_alloc_ctx_tensors(data,gpu);
    require(buf,"reference buffer");
    uint32_t seed = 1033;
    fill_weight(w,seed);
    fill_x(x,seed);
    auto * y = ggml_mul_mat(ctx,w,x);
    ggml_set_output(y);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    ggml_backend_t backends[] = {gpu,cpu};
    auto * sched = ggml_backend_sched_new(backends,nullptr,2,GGML_DEFAULT_GRAPH_SIZE,false,true);
    require(sched && ggml_backend_sched_alloc_graph(sched,graph), "reference allocation");
    require(ggml_backend_sched_get_n_splits(sched)==1 &&
            ggml_backend_sched_get_tensor_backend(sched,y)==gpu, "reference split");
    const std::string name = "dot/"+std::to_string(k)+"/"+std::to_string(m)+"/"+std::to_string(n);
    nvtxRangePushA(name.c_str());
    require(ggml_backend_sched_graph_compute(sched,graph)==GGML_STATUS_SUCCESS, "reference compute");
    nvtxRangePop();
    std::vector<uint8_t> row(size_t(k/32)*34);
    std::vector<float> act(k), out(m);
    std::vector<double> dequant(samples*size_t(k));
    const size_t stride = row.size();
    require(k%32==0 && ggml_nbytes(w)==size_t(m)*stride, "Q8_0 row storage");
    for (int i=0;i<samples;++i) {
        ggml_backend_tensor_get(w,row.data(),size_t(i*(m-1)/(samples-1))*stride,stride);
        for (int b=0;b<k/32;++b) {
            ggml_fp16_t h;
            std::memcpy(&h,row.data()+34*b,2);
            const double gain = ggml_fp16_to_fp32(h);
            for (int j=0;j<32;++j) {
                const int byte = row[34*b+2+j];
                dequant[size_t(i)*k+32*b+j] = gain*(byte>=128 ? byte-256 : byte);
            }
        }
    }
    double err = 0, norm = 0, max_abs = 0;
    uint64_t signature = 0;
    for (int c=0;c<samples;++c) {
        const size_t col = size_t(c)*(n-1)/(samples-1);
        ggml_backend_tensor_get(x,act.data(),col*k*sizeof(float),k*sizeof(float));
        ggml_backend_tensor_get(y,out.data(),col*m*sizeof(float),m*sizeof(float));
        for (int i=0;i<samples;++i) {
            const double * weights = dequant.data()+size_t(i)*k;
            double dot = 0;
            for (int j=0;j<k;++j) dot += weights[j]*act[j];
            const float value = out[i*(m-1)/(samples-1)];
            require(std::isfinite(value) && std::isfinite(dot), "non-finite dot");
            const double diff = value-dot;
            err += diff*diff;
            norm += dot*dot;
            max_abs = std::max(max_abs,std::abs(diff));
            uint32_t bits;
            std::memcpy(&bits,&value,sizeof(bits));
            signature = signature*UINT64_C(1099511628211)+bits;
        }
    }
    require(norm>0, "empty reference sample");
    std::printf("%d,%d,%d,%d,%.10g,%.10g,%016llx\n",k,m,n,samples*samples,
                100*std::sqrt(err/norm),max_abs,static_cast<unsigned long long>(signature));
    std::fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_free(data);
}

void check_q8(ggml_backend_t gpu, ggml_backend_t cpu, const shape & dim) {
    std::puts("k,m,rows,dots,relative_rms_pct,max_abs,signature");
    for (int n : {512,1024,2048}) {
        for (int ranks : {1,2}) {
            check_linear(gpu,cpu,dim.residual,dim.ffn/ranks,n);
            check_linear(gpu,cpu,dim.ffn/ranks,dim.residual,n);
        }
    }
    // Outside the opt-in dimensions and above the conversion footprint.
    check_linear(gpu,cpu,20608,1024,512);
    check_linear(gpu,cpu,8192,16512,512);
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc==2 && (!std::strcmp(argv[1],"time") || !std::strcmp(argv[1],"profile") || !std::strcmp(argv[1],"check")),
            "usage: shard_probe time|profile|check");
    const bool replay = !std::strcmp(argv[1],"profile");
    auto * gpu = ggml_backend_cuda_init(0);
    auto * cpu = ggml_backend_cpu_init();
    require(gpu && cpu,"backends");
    const shape dim;
    if (!std::strcmp(argv[1],"check")) {
        check_q8(gpu,cpu,dim);
        ggml_backend_free(cpu);
        ggml_backend_free(gpu);
        return 0;
    }
    std::puts("type,stage,ranks,rows,weight_B,scratch_B,iterations,us,p90_us,signature");
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (int rows : {16,1,512,1024,2048}) {
            for (auto part : {stage::attention,stage::ffn,stage::head}) {
                if (part == stage::head && rows>16) continue;
                for (int rank : {1,2}) {
                    const int ranks = (rows==1 || rows==1024) ? 3-rank : rank;
                    measure(gpu,cpu,dim,type,part,ranks,rows,replay);
                }
            }
        }
    }
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"shard_probe: %s\n",e.what());
    return 1;
}
