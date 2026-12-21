// Standalone SM72 full forward pass with real Glimmer Q4_K weights.
// See MUSE.md for the graph comparison, validation and limitations.
#include "ggml.h"
#include "gguf.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <nvtx3/nvToolsExt.h>
#include "nsys_range.h"

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "layout_ref.cuh"
#include "verify_q4.cuh"
#include "tile_q4.cuh"

static __device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {
    return x/(1.0f+expf(-x));
}
#include "../../ggml/src/ggml-cuda/sm72-verify.cuh"
#include "mega_pass.cuh"

#include "mega_model.cuh"

namespace mega {
constexpr int threads_y = 4;
using clock_type = std::chrono::steady_clock;

struct stream_owner {
    cudaStream_t s;
    stream_owner() { gpu(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~stream_owner() { cudaStreamDestroy(s); }
};

// A second graph retains all surrounding work but uses the production
// Xavier projection templates and their independent launch dimensions.
static __global__ void mega_transform(float * x, int n, float scale, float cap) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = cap*tanhf((x[i]*scale)*(1.f/cap));
    }
}

template<bool Single = false>
static void tuned(pass p, const layer * weights, cudaStream_t s) {
    require(!Single || p.rows == 1,"one-column graph");
    auto * t = p.tmp;
    const auto mat = [&](const uint4 * a, float * y, int m, int k) {
        // The full mask=15 specialization never loads the unpacked
        // source. Use a valid, sufficiently large backing range for the
        // address expressions shared with partially packed templates.
        sm72_tile_q4<4,5,15,1,1,0,-1,false,Single><<<m/64,dim3(32,4),0,s>>>(
                p.net.embedding,a,t->packed,y,k/256,m,p.rows);
    };
    const auto small = [&](const uint4 * a, float * y) {
        constexpr int blocks = hidden/256;
        sm72_split_q4<13,2,1><<<kv/16,dim3(32,13),blocks*256*sizeof(float),s>>>(
                a,t->packed,y,blocks,kv,p.rows);
    };
    submit<threads_y,embed>(p,0,s);
    for (int i = 0; i < layers; ++i) {
        const auto & w = weights[i];
        submit<threads_y,prepare_qkv>(p,i,s);
        mat(w.q,t->q,channels,hidden);
        small(w.k,t->k);
        small(w.v,t->v);
        mat(w.gate,t->gate,channels,hidden);
        submit<threads_y,write_kv>(p,i,s);
        submit<threads_y,attend>(p,i,s);
        submit<threads_y,pack_attention>(p,i,s);
        mat(w.out,t->projected,hidden,channels);
        submit<threads_y,prepare_ffn>(p,i,s);
        sm72_pair_q4<2,6,0,Single><<<expanded/32,dim3(32,2),0,s>>>(
                w.up,w.ffn_gate,t->packed,t->ff,hidden/256,expanded,p.rows);
        submit<threads_y,pack_ffn>(p,i,s);
        mat(w.down,t->projected,hidden,expanded);
    }
    submit<threads_y,prepare_head>(p,layers,s);
    mat(p.net.output,t->logits,vocab,hidden);
    const int count = p.rows*vocab;
    mega_transform<<<(count+255)/256,256,0,s>>>(t->logits,count,p.net.scale,p.net.cap);
    submit<threads_y,choose>(p,layers,s);
}

struct graph_owner {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    graph_owner(pass p, cudaStream_t s, int grid = 0, const layer * weights = nullptr) {
        gpu(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        if (weights && p.output) {
            // Use the same static column count as the cooperative decode
            // path. The independent host loop keeps the generic dispatch.
            tuned<true>(p,weights,s);
        } else if (weights) {
            tuned(p,weights,s);
        } else {
            forward<threads_y>(p,s,grid);
        }
        gpu(cudaStreamEndCapture(s,&graph));
        size_t n = 0;
        gpu(cudaGraphGetNodes(graph,nullptr,&n));
        require(n == (weights ? 5+layers*13 : 4+layers*10),"graph stage count");
        gpu(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    }
    ~graph_owner() {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
};

struct approach {
    const char * name;
    const void * fn;
    int grid;
    int registers;
    int local;
    int per_sm;
    const graph_owner * owner = nullptr;
    void launch(pass p, cudaStream_t stream) const {
        if (!fn) {
            gpu(cudaGraphLaunch(owner->exec,stream));
        } else {
            void * args[] = {&p};
            gpu(cudaLaunchCooperativeKernel(fn,dim3(grid),dim3(32,threads_y),args,0,stream));
        }
    }
};

template<int R, bool Single = false>
static approach make_mega(const char * label, int sms) {
    auto fn = mega_forward<threads_y,R,false,Single>;
    cudaFuncAttributes attrs{};
    gpu(cudaFuncGetAttributes(&attrs,fn));
    int blocks = 0;
    gpu(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,32*threads_y,0));
    require(blocks > 0 && attrs.binaryVersion == 72,"resident cooperative launch");
    return {label,reinterpret_cast<const void *>(fn),sms*blocks,attrs.numRegs,
            int(attrs.localSizeBytes),blocks};
}

struct result {
    std::vector<unsigned char> scratch_bytes;
    std::vector<unsigned char> history;
    std::vector<float> logits;
    std::vector<int> ids;
};

static void equal(const std::vector<unsigned char> & a, const std::vector<unsigned char> & b, const char * label) {
    require(a.size()==b.size(),"result size");
    if (memcmp(a.data(),b.data(),a.size()) != 0) {
        const auto i = std::mismatch(a.begin(),a.end(),b.begin()).first-a.begin();
        throw std::runtime_error(std::string(label)+" mismatch at byte "+std::to_string(i));
    }
}

static result read_back(pass p, const std::vector<unsigned char> & prefix, int written = 0) {
    const int count = written ? written : p.rows;
    require(count >= p.rows && p.position+count <= p.capacity,"history extent");
    result r;
    const auto * t = p.tmp;
    r.scratch_bytes.resize(sizeof(scratch));
    r.history.resize(prefix.size());
    r.logits.resize(size_t(p.rows)*vocab);
    r.ids.resize(p.rows);
    gpu(cudaMemcpy(r.scratch_bytes.data(),t,sizeof(scratch),cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(r.history.data(),p.cache,prefix.size(),cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(r.logits.data(),t->logits,r.logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(r.ids.data(),t->best,p.rows*sizeof(int),cudaMemcpyDeviceToHost));
    for (int i = 0; i < 2*layers; ++i) {
        const size_t stride = p.capacity*kv*sizeof(half);
        const size_t offset = i*stride;
        const size_t begin = p.position*kv*sizeof(half);
        const size_t end = (p.position+count)*kv*sizeof(half);
        const auto * before = prefix.data()+offset;
        const auto * after = r.history.data()+offset;
        require(!memcmp(before,after,begin) && !memcmp(before+end,after+end,stride-end),"prefix or tail changed");
        // The unused rows start with a finite sentinel. A skipped row or a bad
        // reduction cannot silently validate against another missing write.
        for (size_t j = begin; j < end; j += kv*sizeof(half)) {
            require(memcmp(after+j,before+j,kv*sizeof(half))!=0,"missing KV row");
        }
        for (size_t j = begin; j < end; j += sizeof(uint16_t)) {
            uint16_t v;
            memcpy(&v,after+j,sizeof(v));
            if ((v&0x7c00u) == 0x7c00u) {
                throw std::runtime_error("nonfinite KV at plane "+std::to_string(i));
            }
        }
    }
    for (int i = 0; i < p.rows; ++i) {
        const float * a = r.logits.data()+i*vocab;
        require(std::all_of(a,a+vocab,[](float x){return std::isfinite(x);}),"nonfinite output");
        const auto limits = std::minmax_element(a,a+vocab);
        require(*limits.second-*limits.first > 1.f && *limits.second <= p.net.cap+1e-4f &&
                *limits.first >= -p.net.cap-1e-4f,"logit range");
        require(std::max_element(a,a+vocab)-a == r.ids[i],"greedy choice");
    }
    return r;
}

static void compare(const result & actual, const result & expected) {
    const bool same = !memcmp(actual.logits.data(),expected.logits.data(),expected.logits.size()*sizeof(float));
    if (!same) {
        double max_error = 0;
        size_t changed = 0;
        for (size_t i = 0; i < expected.logits.size(); ++i) {
            if (expected.logits[i] != actual.logits[i]) {
                ++changed;
                max_error = std::max(max_error,fabs(double(expected.logits[i])-actual.logits[i]));
            }
        }
        fprintf(stderr,"changed=%zu max_abs=%.8f ids_same=%d\n",changed,max_error,actual.ids==expected.ids);
    }
    equal(actual.history,expected.history,"KV");
    equal(actual.scratch_bytes,expected.scratch_bytes,"scratch");
    require(same && actual.ids==expected.ids,"output mismatch");
}

// Separate diagnostic launch, never timed as a candidate. These are
// per-warp GPU timestamps. They locate the slowest stages and imbalance.
// They include instrumentation and cannot be charged to an unmarked run.
static void trace_stages(pass p, int sms, cudaStream_t s, const result & expected,
                         const std::vector<unsigned char> & prefix) {
    const auto fn = mega_forward<threads_y,3,true>;
    constexpr int stages = layers*10+4;
    int blocks = 0;
    gpu(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,32*threads_y,0));
    cudaFuncAttributes attr{};
    gpu(cudaFuncGetAttributes(&attr,fn));
    require(blocks > 0,"trace grid");
    const int warps = blocks*sms*threads_y;
    allocations store;
    std::vector<ulonglong2> clocks(warps*stages);
    p.trace = store.reserve<ulonglong2>(clocks.size());
    gpu(cudaMemsetAsync(p.trace,0,clocks.size()*sizeof(ulonglong2),s));
    gpu(cudaMemcpyAsync(p.cache,prefix.data(),prefix.size(),cudaMemcpyHostToDevice,s));
    gpu(cudaMemsetAsync(p.tmp,0,sizeof(scratch),s));
    gpu(cudaMemsetAsync(p.tmp->logits,0xff,sizeof(p.tmp->logits),s));
    void * args[] = {&p};
    gpu(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(fn),dim3(blocks*sms),
                                   dim3(32,threads_y),args,0,s));
    gpu(cudaStreamSynchronize(s));
    compare(read_back(p,prefix),expected);
    gpu(cudaMemcpy(clocks.data(),p.trace,clocks.size()*sizeof(ulonglong2),cudaMemcpyDeviceToHost));
    fprintf(stderr,"diagnostic rows=%d warps=%d registers=%d local=%zu\n",
            p.rows,warps,attr.numRegs,attr.localSizeBytes);
    const auto zero = std::min_element(clocks.begin(),clocks.end(),[](ulonglong2 a, ulonglong2 b) {
        return a.x < b.x;
    })->x;
    for (int i = 0; i < stages; ++i) {
        unsigned long long first = ~0ull, last = 0, active = 0, longest = 0;
        for (int j = 0; j < warps; ++j) {
            const auto v = clocks[i*warps+j];
            require(v.x && v.y >= v.x,"timestamps");
            first = std::min(first,v.x);
            last = std::max(last,v.y);
            active += v.y-v.x;
            longest = std::max(longest,v.y-v.x);
        }
        fprintf(stderr,"stage,%d,%d,%llu,%llu,%llu,%llu\n",
                p.rows,i,first-zero,last-zero,active/warps,longest);
    }
}

// Compare the first causal row at the same launch shape. Changing the
// suffix must not affect that row, even when all paths share a bug. Keep
// only one KV row per plane so this check does not duplicate the history.
struct suffix_check {
    std::vector<float> logits;
    std::vector<half> first_kv;

    void read(pass p) {
        logits.resize(size_t(p.rows)*vocab);
        first_kv.resize(2*layers*kv);
        gpu(cudaMemcpy(logits.data(),p.tmp->logits,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
        gpu(cudaMemcpy2D(first_kv.data(),kv*sizeof(half),p.cache+size_t(p.position)*kv,
                         size_t(p.capacity)*kv*sizeof(half),kv*sizeof(half),2*layers,cudaMemcpyDeviceToHost));
        require(std::all_of(logits.begin(),logits.end(),[](float x){ return std::isfinite(x); }),
                "nonfinite changed-suffix scores");
    }

    void verify(pass p, const result & original) const {
        require(original.logits.size()==logits.size() && p.rows>1,"suffix extent");
        require(!memcmp(original.logits.data(),logits.data(),vocab*sizeof(float)),"suffix changed first logits");
        require(memcmp(original.logits.data()+vocab,logits.data()+vocab,(logits.size()-vocab)*sizeof(float)),
                "changed suffix had no effect");
        for (int i = 0; i < 2*layers; ++i) {
            const size_t offset = (size_t(i)*p.capacity+p.position)*kv*sizeof(half);
            if (memcmp(original.history.data()+offset,first_kv.data()+i*kv,kv*sizeof(half))) {
                throw std::runtime_error("suffix changed first KV at plane "+std::to_string(i));
            }
        }
    }
};

static void study(pass p, int sms, bool profile, cudaStream_t s, const std::string & output) {
    // Capture a stable address and change its contents, leaving the
    // caller's real token sequence untouched.
    allocations inputs;
    std::vector<int> original(p.rows);
    gpu(cudaMemcpy(original.data(),p.ids,p.rows*sizeof(int),cudaMemcpyDeviceToHost));
    auto altered = original;
    for (int i = 1; i < p.rows; ++i) {
        altered[i] = (original[i]+i)%vocab;
    }
    int * ids = inputs.upload(original.data(),original.size());
    p.ids = ids;
    layer weights[layers];
    gpu(cudaMemcpy(weights,p.net.weights,sizeof(weights),cudaMemcpyDeviceToHost));
    const auto best = make_mega<3>("mega3",sms);
    graph_owner graph(p,s);
    graph_owner fixed(p,s,best.grid);
    graph_owner native(p,s,0,weights);
    std::vector<approach> cases = {
        {"graph",nullptr,0,0,0,0,&graph},
        {"grid",nullptr,best.grid,0,0,0,&fixed},
        {"tuned",nullptr,0,0,0,0,&native},
        best,
    };
    std::vector<unsigned char> prefix(size_t(2)*layers*p.capacity*kv*sizeof(half));
    gpu(cudaMemcpy(prefix.data(),p.cache,prefix.size(),cudaMemcpyDeviceToHost));
    result expected;
    for (const auto & v : cases) {
        fprintf(stderr,"check rows=%d path=%s grid=%d registers=%d local=%d\n",
                p.rows,v.name,v.grid,v.registers,v.local);
        const auto replay = [&](const std::vector<int> & tokens) {
            gpu(cudaMemcpyAsync(ids,tokens.data(),p.rows*sizeof(int),cudaMemcpyHostToDevice,s));
            gpu(cudaMemsetAsync(p.tmp,0,sizeof(scratch),s));
            gpu(cudaMemsetAsync(p.tmp->logits,0xff,sizeof(p.tmp->logits),s));
            gpu(cudaMemcpyAsync(p.cache,prefix.data(),prefix.size(),cudaMemcpyHostToDevice,s));
            v.launch(p,s);
            gpu(cudaStreamSynchronize(s));
        };
        suffix_check suffix;
        if (p.rows > 1) {
            replay(altered);
            suffix.read(p);
        }
        replay(original);
        auto current = read_back(p,prefix);
        if (p.rows > 1) {
            suffix.verify(p,current);
            fprintf(stderr,"causal rows=%d path=%s first_logits=%d kv_planes=%d\n",p.rows,v.name,vocab,2*layers);
        }
        if (expected.ids.empty()) {
            expected = std::move(current);
        } else {
            compare(current,expected);
        }
        fprintf(stderr,"verified rows=%d path=%s logits=%zu kv_planes=%d first=%d last=%d\n",
                p.rows,v.name,expected.logits.size(),2*layers,expected.ids.front(),expected.ids.back());
    }
    if (!output.empty()) {
        const auto path = output+std::to_string(p.rows)+".f32";
        require(!std::ifstream(path).good(),"refuse to overwrite score dump");
        std::ofstream f(path,std::ios::binary);
        f.write(reinterpret_cast<const char *>(expected.logits.data()),expected.logits.size()*sizeof(float));
        f.close();
        require(bool(f),"score dump");
    }

    cudaEvent_t start,stop;
    gpu(cudaEventCreate(&start));
    gpu(cudaEventCreate(&stop));
    int * sample;
    gpu(cudaMallocHost(&sample,sizeof(int)*p.rows));
    std::vector<std::vector<float>> events(cases.size()), wall(cases.size());
    const int rounds = profile ? 2 : 9;
    // Counterbalance scheduling and temperature drift. One ID copy, one
    // completion per pass in both paths. Validation and I/O stay outside.
    for (int i = -2; i < rounds; ++i) {
        for (int j = 0; j < int(cases.size()); ++j) {
            const int k = i%2 ? int(cases.size())-1-j : j;
            const auto & v = cases[k];
            const auto label = std::string(v.name)+"_"+std::to_string(p.rows)+"_"+std::to_string(i);
            if (i >= 0 && profile) {
                nvtxRangePushA(label.c_str());
            }
            const auto before = clock_type::now();
            gpu(cudaEventRecord(start,s));
            v.launch(p,s);
            gpu(cudaEventRecord(stop,s));
            gpu(cudaMemcpyAsync(sample,p.tmp->best,p.rows*sizeof(int),cudaMemcpyDeviceToHost,s));
            gpu(cudaStreamSynchronize(s));
            const auto after = clock_type::now();
            if (i >= 0 && profile) {
                nvtxRangePop();
            }
            require(std::equal(expected.ids.begin(),expected.ids.end(),sample),"changed prediction");
            float ms = 0;
            gpu(cudaEventElapsedTime(&ms,start,stop));
            if (i >= 0) {
                events[k].push_back(ms);
                wall[k].push_back(std::chrono::duration<float,std::milli>(after-before).count());
            }
        }
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & v = cases[i];
        auto & e = events[i];
        auto & w = wall[i];
        std::sort(e.begin(),e.end());
        std::sort(w.begin(),w.end());
        printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f\n",v.name,p.position,p.rows,
               v.grid,32*threads_y,v.per_sm,v.registers,v.local,rounds,
               e[rounds/2],w[rounds/2],w[0],w[rounds*9/10]);
    }
    fflush(stdout);
    if (profile) {
        trace_stages(p,sms,s,expected,prefix);
    }
    gpu(cudaMemcpy(p.cache,prefix.data(),prefix.size(),cudaMemcpyHostToDevice));
    gpu(cudaFreeHost(sample));
    gpu(cudaEventDestroy(start));
    gpu(cudaEventDestroy(stop));
}

} // namespace mega

#include "mega_rollout.cuh"

namespace mega {
static void run(const char * model_path, const char * tokens, bool profile, bool generate,
                const std::string & output) {
    cudaDeviceProp info{};
    gpu(cudaGetDeviceProperties(&info,0));
    require(info.major == 7 && info.minor == 2 && info.cooperativeLaunch,"requires cooperative SM72");
    std::ifstream file(tokens);
    std::vector<int> ids;
    // Only whitespace may end the file. An overflowing integer or a
    // lone sign can set both failbit and eofbit after a complete block.
    while ((file >> std::ws).good()) {
        int t;
        require(bool(file >> t),"invalid token ID");
        require(t >= 0 && t < vocab && ids.size() < 8192+width,"ID range");
        ids.push_back(t);
    }
    require(file.eof() && !file.bad() && ids.size() >= 2*width && ids.size()%width==0,
            "expected full blocks of token IDs");
    const int n = int(ids.size()) - (generate ? 0 : width);
    require(n <= 8192,"prompt extent");
    static_assert(rollout_steps%width == 0);
    const int capacity = n + width + (generate ? rollout_steps : 0);
    size_t free_bytes,total;
    gpu(cudaMemGetInfo(&free_bytes,&total));
    require(free_bytes >= (size_t(19)<<30),"insufficient free device memory");
    allocations memory;
    const auto net = loader(model_path,memory).load();
    const auto * sequence = memory.upload(ids.data(),ids.size());
    auto * cache = memory.reserve<half>(size_t(2)*layers*kv*capacity);
    auto * tmp = memory.reserve<scratch>(1);
    stream_owner stream;
    auto s = stream.s;
    gpu(cudaMemsetAsync(tmp,0,sizeof(scratch),s));
    // Masked tail keys can share a WMMA tile with one current row. Keep
    // their sentinel finite so a zero probability times padding is zero.
    gpu(cudaMemsetAsync(cache,0x5a,size_t(2)*layers*kv*capacity*sizeof(half),s));
    pass p{net,tmp,cache,sequence,0,capacity,width};
    // Build a real causal history with the same arithmetic. These passes
    // are outside all measured ranges, as are graph capture and warm-up.
    for (int pos = 0; pos < n; pos += width) {
        p.position = pos;
        p.ids = sequence+pos;
        forward<threads_y>(p,s);
        gpu(cudaGetLastError());
        gpu(cudaStreamSynchronize(s));
    }
    int first;
    gpu(cudaMemcpy(&first,tmp->best+width-1,sizeof(int),cudaMemcpyDeviceToHost));
    fprintf(stderr,"prefix=%d first_prediction=%d supplied=%d allocation=%zu\n",n,first,generate ? -1 : ids[n],memory.bytes);
    p.position = n;
    if (generate) {
        p.rows = 1;
        rollout(p,first,info.multiProcessorCount,profile,s,output);
        return;
    }
    p.ids = sequence+n;
    puts("path,prefix,rows,grid,threads,blocks_per_sm,registers,local_bytes,repeats,gpu_ms,median_ms,min_ms,p90_ms");
    if (profile) {
        gpu(cudaProfilerStart());
    }
    for (int active : {1, width}) {
        p.rows = active;
        study(p,info.multiProcessorCount,profile,s,output);
    }
    if (profile) {
        gpu(cudaProfilerStop());
    }
}
} // namespace mega

int main(int argc, char ** argv) {
    try {
        const std::string mode = argc >= 2 ? argv[1] : "";
        const bool generate = mode=="roll" || mode=="roll-profile";
        mega::require((argc == 4 || argc == 5) && (generate || mode=="time" || mode=="profile"),
                      "time|profile|roll|roll-profile model.gguf token-ids.txt [output-prefix]");
        mega::run(argv[2],argv[3],mode=="profile" || mode=="roll-profile",generate,argc == 5 ? argv[4] : "");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr,"error: %s\n",e.what());
        return 1;
    }
}
