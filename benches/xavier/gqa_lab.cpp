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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int heads=32, kv_heads=2, dim=128;

void check(bool ok, const char *s) {
    if(!ok) throw std::runtime_error(s);
}

struct sample { int n,kv,window; int pattern = 0; };
void run(ggml_backend_t gpu,sample c,bool profile,int reps,const char *dir) {
    const int n=c.n,kv=c.kv,window=c.window;
    const int past=kv-n-((kv-n>=64)?37:0);
    const int padded=((n+31)/32)*32;
    auto *ctx=ggml_init({4<<20,nullptr,true});
    check(ctx,"GGML context");
    auto *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dim,heads,n);
    auto *k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,dim,kv_heads,kv);
    auto *v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,dim,kv_heads,kv);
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
    for(auto &w:x) w=value();
    for(auto &w:a) w=ggml_fp32_to_fp16(value());
    for(auto &w:b) w=ggml_fp32_to_fp16(value());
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
    auto visible=[&](int i,int j) {
        // Four branches share a prefix and a root, but not sibling keys.
        if (c.pattern==4 && j>past && (j-past-1)%4!=(i-1)%4) return false;
        return i<n && j<=past+i && (!window || j>past+i-window);
    };
    for(int i=0;i<padded;i++) for(int j=0;j<kv;j++) {
        const bool valid=visible(i,j);
        m[i*kv+physical(j)]=ggml_fp32_to_fp16(valid?bias(i,j):-INFINITY);
    }
    ggml_backend_tensor_set(q,x.data(),0,x.size()*4);
    ggml_backend_tensor_set(k,a.data(),0,a.size()*2);
    ggml_backend_tensor_set(v,b.data(),0,b.size()*2);
    ggml_backend_tensor_set(mask,m.data(),0,m.size()*2);
    const auto name="gqa_"+std::to_string(n)+"_"+std::to_string(kv)+"_"+std::to_string(window)+
        (c.pattern?"_pattern"+std::to_string(c.pattern):"");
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
    for (float val:result) {
        check(std::isfinite(val),"Output was not finite");
        uint32_t bits;
        std::memcpy(&bits,&val,sizeof(bits));
        digest=(digest^bits)*1099511628211ULL;
    }
    double err=0,norm=0,worst=0;
    for(int trial=0;trial<16;++trial) {
        const int i=trial<4 ? (trial%2?n-1:0) : int(rng()%n);
        const int h=trial<4 ? (trial<2?0:heads-1) : int(rng()%heads);
        const int g=h/(heads/kv_heads);
        const int lo=window ? std::max(0,past+i-window+1):0;
        std::vector<double> prob(past+i+1-lo);
        for(int j=lo;j<=past+i;++j){
            double dot=0;
            for(int u=0;u<dim;++u) dot+=double(x[(i*heads+h)*dim+u])*ggml_fp16_to_fp32(a[(physical(j)*kv_heads+g)*dim+u]);
            prob[j-lo]=visible(i,j)?dot*scale+bias(i,j):-INFINITY;
        }
        const double mx=*std::max_element(prob.begin(),prob.end());
        double sum=0;
        for(double &p:prob) sum+=(p=std::exp(p-mx));
        for(int u=0;u<dim;++u){
            double ref=0;
            for(int j=lo;j<=past+i;++j) ref+=prob[j-lo]*ggml_fp16_to_fp32(b[(physical(j)*kv_heads+g)*dim+u]);
            ref/=sum;
            const double d=result[(i*heads+h)*dim+u]-ref;
            worst=std::max(worst,std::abs(d));
            err+=d*d;
            norm+=ref*ref;
        }
    }
    int64_t pairs=0;
    for(int t=0;t<n;++t) {
        if (c.pattern!=4) {
            pairs+=std::min(past+t+1,window?window:kv);
        } else {
            for(int j=0;j<=past+t;++j) pairs+=visible(t,j);
        }
    }
    const double rel=std::sqrt(err/norm);
    const double us=dt[dt.size()/2];
    std::printf("%s,%d,%d,%d,%d,%016llx,%.8g,%.8g,%.4f,%.4f,%.4f,%.6f\n",name.c_str(),n,kv,past,window,
                (unsigned long long)digest,rel,worst,dt.front(),us,dt.back(),4.*pairs*heads*dim/(us*1e6));
    std::fflush(stdout);
    check(rel<.025 && worst<.04,"Mismatch with CPU attention");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
}

int main(int argc,char ** argv) try {
    check(argc==4 || argc==5,"gqa_lab time|profile REPEATS full|screen|masks|verify|depths [OUTPUT_DIR]");
    const auto cmd=std::string(argv[1]);
    const bool profile=cmd=="profile";
    const int reps=std::stoi(argv[2]);
    const std::string test=argv[3];
    check((test=="full"||test=="screen"||test=="masks"||test=="verify"||test=="depths") && (profile || cmd=="time") && reps>=1 && reps<=31,"bad arguments");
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
        for (int kv : {32768, 33024, 65536, 65792, 262144, 409600, 409856}) {
            cases.push_back({128, kv, 0});
            cases.push_back({16, kv, 0, 4});
        }
        cases.push_back({129, 262144, 2048, 3});
        cases.push_back({16, 65792, 2048, 2});
        cases.push_back({129, 409600, 2048, 1});
        cases.push_back({16, 409600, 2048, 1});
    }
    if(profile) check(cudaProfilerStart()==cudaSuccess,"start capture");
    for (auto s:cases) run(gpu,s,profile,reps,argc==5?argv[4]:nullptr);
    if(profile) check(cudaProfilerStop()==cudaSuccess,"end capture");
    ggml_backend_free(gpu);
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"gqa_lab: %s\n",e.what());
    return 1;
}
