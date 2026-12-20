// Grouped-query attention on Xavier. Measure a single GGML graph with
// the real K/V strides. Check sampled heads in double with a causal mask,
// optional left truncation and optionally unused rows in the KV allocation.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int heads=32, kv_heads=2, dim=128;

void check(bool ok, const char *s) {
    if(!ok) throw std::runtime_error(s);
}

// Run the same quantized row update as a real cache, outside the timed
// graph. Decode the stored bytes on the CPU before the double reference.
// At a half-way tie a fast reciprocal can change the rounded code by one.
void put_cache(ggml_backend_t gpu, ggml_tensor * t, std::vector<ggml_fp16_t> & values) {
    if (t->type == GGML_TYPE_F16) {
        ggml_backend_tensor_set(t, values.data(), 0, values.size()*sizeof(ggml_fp16_t));
        return;
    }
    check(t->type == GGML_TYPE_Q4_1 && ggml_is_contiguous(t), "cache format");
    auto * ctx = ggml_init({4<<20, nullptr, true});
    check(ctx, "cache context");
    const int64_t rows = t->ne[2], width = t->ne[0]*t->ne[1];
    auto * source = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto * index = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows);
    auto * update = ggml_set_rows(ctx, ggml_reshape_2d(ctx, t, width, rows), source, index);
    check(ggml_backend_supports_op(gpu, update), "CUDA Q4_1 row store");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, update);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    check(buffer, "cache input buffer");
    std::vector<float> input(values.size());
    std::vector<int64_t> ids(rows);
    for (int64_t i = 0; i < rows; ++i) ids[i] = i;
    ggml_fp16_to_fp32_row(values.data(), input.data(), input.size());
    ggml_backend_tensor_set(source, input.data(), 0, ggml_nbytes(source));
    ggml_backend_tensor_set(index, ids.data(), 0, ggml_nbytes(index));
    check(ggml_backend_graph_compute_async(gpu, graph) == GGML_STATUS_SUCCESS, "cache upload");
    ggml_backend_synchronize(gpu);
    std::vector<uint8_t> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    check(data.size() == values.size()/32*20, "packed length");
    for (size_t i = 0; i < values.size(); i += 32) {
        const uint8_t * block = data.data() + (i/32)*20;
        ggml_fp16_t dm[2];
        std::memcpy(dm, block, sizeof(dm));
        const auto bounds = std::minmax_element(input.data()+i, input.data()+i+32);
        const float low = *bounds.first;
        const float scale = (*bounds.second-low)/15.f;
        check(dm[0] == ggml_fp32_to_fp16(scale) && dm[1] == ggml_fp32_to_fp16(low), "scale or minimum");
        const float d = ggml_fp16_to_fp32(dm[0]);
        for (int j = 0; j < 32; ++j) {
            const int code = (block[4 + j%16] >> (j/16*4)) & 15;
            const float ideal = scale == 0 ? 0 : (input[i+j]-low)/scale;
            check(std::abs(code-ideal) < .50001f, "packed code");
            input[i+j] = d*code + low;
        }
    }
    ggml_fp32_to_fp16_row(input.data(), values.data(), input.size());
}

enum class inputs { random, unit, large, alternating };
struct sample { int n,kv,window; int pattern = 0; inputs mode = inputs::random; };

// With K zero the mask alone determines the probabilities. All queries in
// one row and KV head group therefore have the same value-weighted output.
// The small suite uses random Q and V and multiple visible keys per row.
void check_zero_keys(const std::vector<float> & initial, const std::vector<float> & replay, int rows) {
    static_assert(heads % kv_heads == 0);
    constexpr int group_size = (heads/kv_heads)*dim;
    for (int group = 0; group < rows*kv_heads; ++group) {
        const int start = group*group_size;
        bool changed = false;
        bool nonzero = false;
        for (int j = 0; j < group_size; ++j) {
            const float value = replay[start + j];
            check(std::isfinite(value) && std::abs(value - replay[start + j%dim]) < 1e-5f,
                    "Zero keys produced different outputs within a KV group");
            changed |= value != initial[start + j];
            nonzero |= value != 0.f;
        }
        check(changed && nonzero, "Replay did not see zero keys with the original values");
    }
}

bool run(ggml_backend_t gpu,sample c,bool profile,int reps,const char *dir, bool refresh) {
    const bool uniform = c.mode != inputs::random;
    const float magnitude = c.mode == inputs::large ? 8.f : 1.f;
    const int n=c.n,kv=c.kv,window=c.window;
    const int past=kv-n-((!uniform && kv-n>=64)?37:0);
    const int padded=((n+31)/32)*32;
    auto *ctx=ggml_init({4<<20,nullptr,true});
    check(ctx,"GGML context");
    auto *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dim,heads,n);
    const char * packed = std::getenv("XAVIER_GQA_LAB_Q4_1");
    const auto type = packed && std::strcmp(packed, "1") == 0 ? GGML_TYPE_Q4_1 : GGML_TYPE_F16;
    auto *k=ggml_new_tensor_3d(ctx,type,dim,kv_heads,kv);
    auto *v=ggml_new_tensor_3d(ctx,type,dim,kv_heads,kv);
    auto *mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,kv,padded);
    auto perm=[&](ggml_tensor *t){return ggml_permute(ctx,t,0,2,1,3);};
    const float scale=1.f/std::sqrt(float(dim));
    auto *out=ggml_flash_attn_ext(ctx,perm(q),perm(k),perm(v),mask,scale,0,0);
    ggml_prec_set_acc(out,GGML_PREC_F32);
    check(ggml_backend_supports_op(gpu,out),"No CUDA backend support");
    auto *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    check(buf,"Tensor buffer");
    std::mt19937 rng(72+kv+n);
    std::vector<float> x(dim*heads*n),result(dim*heads*n);
    std::vector<ggml_fp16_t> a(dim*kv_heads*kv),b(dim*kv_heads*kv),m(size_t(padded)*kv);
    auto value=[&](){return (int(rng()%2049)-1024)/512.f;};
    if (uniform) {
        // Zero Q and K make every live score equal. Each channel is constant
        // across keys, so even with a split softmax its output must equal V.
        std::fill(b.begin(), b.end(), ggml_fp32_to_fp16(magnitude));
        if (c.mode == inputs::alternating) {
            static_assert(dim % 2 == 0);
            const auto negative = ggml_fp32_to_fp16(-magnitude);
            for (size_t i = 1; i < b.size(); i += 2) b[i] = negative;
        }
    } else {
        for(auto &w:x) w=value();
        for(auto &w:a) w=ggml_fp32_to_fp16(value());
        for(auto &w:b) w=ggml_fp32_to_fp16(value());
    }
    // A circular KV store can leave a very large masked gap between
    // two live regions. Use power-of-two kv for the odd-stride cases.
    auto physical=[&](int j) {
        if (!c.pattern || c.pattern == 4) return j;
        const int offset=kv-past+window/2;
        return ((c.pattern==3?13:1)*j+offset)%kv;
    };
    auto bias=[&](int i,int j){
        return c.pattern==2 || c.pattern==3 ? float((i+3*j)%17-8)*.125f : 0.f;
    };
    // Patterns 4 and 5 interleave four paths after a common root. Siblings
    // occupy distinct slots at the same position in the sliding window.
    const int paths = c.pattern == 4 || c.pattern == 5 ? 4 : 1;
    auto visible = [&](int i, int j) {
        if (i >= n || j > past + i) return false;
        if (j > past) {
            const int distance = past + i - j;
            return distance % paths == 0 && (!window || distance/paths < window);
        }
        const int depth = (i + paths - 1)/paths;
        return !window || past + depth - j < window;
    };
    int64_t pairs = 0;
    for (int i = 0; i < padded; ++i) {
        int live = 0;
        for (int j = 0; j < kv; ++j) {
            const bool valid = visible(i, j);
            m[size_t(i)*kv + physical(j)] = ggml_fp32_to_fp16(valid ? bias(i,j) : -INFINITY);
            live += valid;
        }
        const int history = past + 1 + (i + paths - 1)/paths;
        check(live == (i < n ? std::min(history, window ? window : kv) : 0), "wrong visible path length");
        pairs += live;
    }
    ggml_backend_tensor_set(q,x.data(),0,x.size()*4);
    put_cache(gpu, k, a);
    put_cache(gpu, v, b);
    ggml_backend_tensor_set(mask,m.data(),0,m.size()*2);
    const auto name="gqa_"+std::to_string(n)+"_"+std::to_string(kv)+"_"+std::to_string(window)+
        (c.pattern?"_pattern"+std::to_string(c.pattern):"") + (uniform ? "_uniform" : "") +
        (c.mode == inputs::large ? "_v8" : c.mode == inputs::alternating ? "_signed" : "");
    auto execute=[&](){
        check(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS,"Attention failed");
        ggml_backend_synchronize(gpu);
    };
    for (int i=0; i<3; ++i) execute();
    using clock=std::chrono::steady_clock;
    std::vector<double> dt(profile?1:reps);
    if (profile) nvtxRangePushA(name.c_str());
    for(auto &us:dt){
        const auto t0=clock::now();
        execute();
        us=std::chrono::duration<double,std::micro>(clock::now()-t0).count();
    }
    if (profile) nvtxRangePop();
    std::sort(dt.begin(),dt.end());
    ggml_backend_tensor_get(out,result.data(),0,result.size()*4);
    if (dir) {
        const std::string path=std::string(dir)+"/"+(profile?"profile_":"timed_")+name+".f32";
        FILE *f=std::fopen(path.c_str(),"wbx");
        check(f,"new output matrix");
        const size_t written=std::fwrite(result.data(),sizeof(float),result.size(),f);
        check(std::fclose(f)==0 && written==result.size(),"matrix export");
    }
    uint64_t digest=14695981039346656037ULL;
    double err=0,norm=0,worst=0;
    for (size_t i = 0; i < result.size(); ++i) {
        const float val = result[i];
        if (uniform) {
            const double target = ggml_fp16_to_fp32(b[i%dim]);
            const double d = std::isfinite(val) ? std::abs(double(val) - target) : INFINITY;
            err += d*d;
            norm += target*target;
            worst = std::max(worst, d);
        } else {
            check(std::isfinite(val),"Output was not finite");
        }
        uint32_t bits;
        std::memcpy(&bits,&val,sizeof(bits));
        digest=(digest^bits)*1099511628211ULL;
    }
    const int trials = uniform ? 0 : 16;
    for(int trial=0;trial<trials;++trial) {
        const int i=trial<4 ? (trial%2?n-1:0) : int(rng()%n);
        const int h=trial<4 ? (trial<2?0:heads-1) : int(rng()%heads);
        const int g=h/(heads/kv_heads);
        // Walk ancestors back to the root, then the shared prefix. This
        // oracle does not reuse the predicate which generated the mask.
        std::vector<int> keys;
        const int limit = window ? window : kv;
        keys.reserve(std::min(limit, past + i + 1));
        for (int j = past + i; j > past && int(keys.size()) < limit; j -= paths) keys.push_back(j);
        for (int j = past; j >= 0 && int(keys.size()) < limit; --j) keys.push_back(j);
        std::reverse(keys.begin(), keys.end());
        // Convert one contiguous head at a time. Keep both dot products
        // and the per-channel value sums in the original reduction order.
        float decoded[dim];
        std::vector<double> prob(keys.size());
        for (size_t r = 0; r < keys.size(); ++r) {
            const int j = keys[r];
            ggml_fp16_to_fp32_row(a.data() + (physical(j)*kv_heads + g)*dim, decoded, dim);
            double dot = 0;
            for (int u = 0; u < dim; ++u) {
                dot += double(x[(i*heads+h)*dim+u])*decoded[u];
            }
            prob[r] = dot*scale + bias(i,j);
        }
        const double mx=*std::max_element(prob.begin(),prob.end());
        double sum=0;
        for(double &p:prob) sum+=(p=std::exp(p-mx));
        double accum[dim] = {};
        for (size_t r = 0; r < keys.size(); ++r) {
            ggml_fp16_to_fp32_row(b.data() + (physical(keys[r])*kv_heads + g)*dim, decoded, dim);
            for (int u = 0; u < dim; ++u) {
                accum[u] += prob[r]*decoded[u];
            }
        }
        for (int u = 0; u < dim; ++u) {
            const double ref = accum[u]/sum;
            const double d=result[(i*heads+h)*dim+u]-ref;
            worst=std::max(worst,std::abs(d));
            err+=d*d;
            norm+=ref*ref;
        }
    }
    const double rel=std::sqrt(err/norm);
    const double us=dt[dt.size()/2];
    std::printf("%s,%d,%d,%d,%d,%016llx,%.8g,%.8g,%.4f,%.4f,%.4f,%.6f\n",name.c_str(),n,kv,past,window,
                (unsigned long long)digest,rel,worst,dt.front(),us,dt.back(),4.*pairs*heads*dim/(us*1e6));
    std::fflush(stdout);
    const bool matched = rel < .025 && worst < .04;
    if (refresh) {
        // Both cache formats decode an all-zero bit pattern to zero.
        // Mutate one tensor at a time without changing any graph address.
        std::vector<float> changed(result.size());
        auto replay_zero = [&](ggml_tensor * t) {
            std::vector<uint8_t> saved(ggml_nbytes(t));
            ggml_backend_tensor_get(t, saved.data(), 0, saved.size());
            ggml_backend_tensor_memset(t, 0, 0, saved.size());
            execute();
            ggml_backend_tensor_get(out, changed.data(), 0, ggml_nbytes(out));
            ggml_backend_tensor_set(t, saved.data(), 0, saved.size());
        };
        replay_zero(k);
        check_zero_keys(result, changed, n);
        replay_zero(v);
        check(std::all_of(changed.begin(), changed.end(), [](float u) { return u == 0.f; }),
                "Replay did not see zero values");
        execute();
        ggml_backend_tensor_get(out, changed.data(), 0, ggml_nbytes(out));
        check(std::memcmp(changed.data(), result.data(), ggml_nbytes(out)) == 0,
                "Replay did not see restored keys and values");
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!uniform) check(matched,"Mismatch with CPU attention");
    return matched;
}
}

int main(int argc,char ** argv) try {
    check(argc==4 || argc==5,"gqa_lab time|profile REPEATS full|screen|masks|verify|depths|rates|small|uniform [OUTPUT_DIR]");
    const auto cmd=std::string(argv[1]);
    const bool profile=cmd=="profile";
    const int reps=std::stoi(argv[2]);
    const std::string test=argv[3];
    const bool uniform = test == "uniform";
    check((test=="full"||test=="screen"||test=="masks"||test=="verify"||test=="depths"||test=="rates"||test=="small"||uniform) && (profile || cmd=="time") && reps>=1 && reps<=31,"bad arguments");
    auto gpu=ggml_backend_cuda_init(0);
    check(gpu,"CUDA");
    std::puts("case,n,kv,past,window,hash,relative_l2,worst,min_us,median_us,max_us,causal_tops");
    std::vector<sample> cases={{4,512,0},{16,2048,0},{16,8192,0},{16,32768,0},{177,256,0},
                               {512,512,0},{512,2048,0},{512,4096,2048},{512,8192,0}};
    if (test=="full") {
        for (auto c : std::vector<sample>{{1,512,0},{1,32768,0},{5,2048,0},{9,4096,2048},{15,4096,0},
                 {19,512,0},{31,256,0},{64,512,0},{176,256,0},{256,2048,0},{512,32768,0},
                 {1024,1024,0},{1024,4096,2048},{2048,2048,0}}) cases.push_back(c);
    }
    if (test=="masks") {
        cases={{127,256,113,1},{128,512,64,2},{129,2048,256,3},{131,1024,511,2},
               {177,2048,1,1},{512,4096,2048,1},{512,8192,2048,2},{1024,8192,2048,1},
               {129,32768,2048,1}};
    }
    if (test=="verify") {
        cases.clear();
        for (int kv:{256,512,2048,2304,4096,4352,8192,8448,16384,32768,65536}) {
            cases.push_back({16,kv,0});
            if (kv>2048) cases.push_back({16,kv,2048});
        }
        for (auto c : std::vector<sample>{{16,768,33,1},{16,2048,64,2},{16,4096,2048,1},
                 {16,8192,128,3},{16,8192,1,1},{16,4352,2048,4},{16,16384,0,4},
                 {16,32768,2048,2},{16,65536,2048,1},{15,4096,2048},{17,4096,0}}) cases.push_back(c);
    }
    if (test == "depths") {
        // Cross the existing prefill and verification bounds, including a
        // split in the middle of a mask word. Exercise wraps, padded query
        // tiles, sibling branches and the next KV pad beyond 400 Ki tokens.
        cases.clear();
        for (int kv : {32768, 33024, 65536, 65792, 131072, 131584, 262144, 409600, 409856}) {
            cases.push_back({128, kv, 0});
            cases.push_back({16, kv, 0, 4});
        }
        cases.push_back({129, 131072, 2048, 1});
        cases.push_back({16, 131584, 2048, 5});
        cases.push_back({129, 262144, 2048, 3});
        cases.push_back({16, 65792, 2048, 2});
        cases.push_back({129, 409600, 2048, 1});
        cases.push_back({16, 409600, 2048, 1});
        cases.push_back({16, 409856, 2048, 5}); // four branches across a circular wrap
    }
    if (test == "small") {
        // Direct decode, short tails and the usual verification tree.
        cases.clear();
        for (int keys : {4096, 8192, 8448, 33024, 131328}) {
            for (int queries : {1, 2, 4, 8, 15, 16}) {
                cases.push_back({queries, keys, 0, queries > 4 ? 4 : 0});
            }
        }
    }
    if (test == "rates") {
        // Compare a full prompt batch and a small verification tree at the
        // next padded KV size. Keep two wrapped, short-history controls.
        cases = {{2048, 2048, 0}, {2048, 4096, 2048, 1}, {16, 4096, 2048, 5}};
        for (int kv : {4096, 32768, 65536, 131072}) {
            cases.push_back({2048, kv, 0});
            cases.push_back({16, kv+256, 0, 4});
        }
    }
    if (uniform) {
        // Bracket long FP16 value reductions with and without a K split.
        cases.clear();
        for (int kv : {2048, 8192, 16384, 17408, 32768, 34816, 65536, 131072, 409600, 409856}) {
            cases.push_back({128, kv, 0, 0, inputs::unit});
            cases.push_back({16, kv, 0, 0, inputs::unit});
        }
        cases.push_back({128, 409600, 2048, 1, inputs::unit});
        cases.push_back({16, 409600, 2048, 5, inputs::unit});
        for (int n : {128, 16}) {
            // The numerator exceeds FP16 range before division, even with
            // four partial sums. Check lane signs separately at short depth.
            cases.push_back({n, 409600, 0, 0, inputs::large});
            cases.push_back({n, 2048, 0, 0, inputs::alternating});
        }
    }
    if(profile) check(cudaProfilerStart()==cudaSuccess,"start capture");
    bool matched = true;
    for (auto s:cases) {
        // A failed uniform row must not hide deeper cases or the window controls.
        if (!run(gpu,s,profile,reps,argc==5?argv[4]:nullptr,test=="small")) matched = false;
    }
    if(profile) check(cudaProfilerStop()==cudaSuccess,"end capture");
    ggml_backend_free(gpu);
    check(matched, "Mismatch with constant-value attention");
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"gqa_lab: %s\n",e.what());
    return 1;
}
