// Replay selected rows from Qwen4 exactly. Layout zero uses the full mask.
// Nonzero layouts use one joint row list for each group, with independent
// masks. The table excludes layout preparation and model work outside attention.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "attention_sample.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
using namespace std;
using namespace samples;
using Clock=chrono::steady_clock;

struct Test {
    Header a{};
    vector<int> offsets, ids;
    vector<float> x,baseline;
    vector<ggml_fp16_t> keys,values;
    vector<pair<int,array<double,D>>> gold;
    Test(const string &dir,int boundary,int n) {
        ifstream in(dir+"/"+tag(boundary,n)+".bin",ios::binary);
        in.read(reinterpret_cast<char*>(&a),sizeof(a));
        require(in && a.magic==0x5141544e && a.version==1 && a.boundary==boundary && a.n==n &&
                a.kv>=boundary-4 && a.kv<=32768 && a.kv%256==0 && a.layer==5 && a.choices>0 &&
                a.choices<=2304*n && a.scale>0 && a.scale<2,"sample header");
        offsets.resize(n+1);ids.resize(a.choices);
        x.resize(n*H*D);baseline.resize(x.size());
        keys.resize(a.kv*HK*D);values.resize(keys.size());
        read(in,offsets);read(in,ids);read(in,x);read(in,keys);read(in,values);read(in,baseline);
        require(in.peek()==EOF && offsets.front()==0 && offsets.back()==a.choices &&
                is_sorted(offsets.begin(),offsets.end()) && all_of(ids.begin(),ids.end(),
                [&](int j){return j>=0 && j<a.kv;}),"corrupt sample");
        for(int i=0;i<n;i++) {
            auto lo=ids.begin()+offsets[i],hi=ids.begin()+offsets[i+1];
            sort(lo,hi);
            require(hi>lo && hi-lo<=2304 && adjacent_find(lo,hi)==hi,"live rows");
        }
        // Check both KV heads, including the last valid key position, with
        // an independent double-precision accumulation and stable softmax.
        for(int i=0;i<n;i++) if(i==0 || i==n/2 || i==n-1)for(int h:{1,14}) {
            const int c=(i*H+h)*D;
            vector<double> prob;
            for(int j=offsets[i];j<offsets[i+1];j++) {
                int k=(ids[j]*HK+h/(H/HK))*D;
                double dot=0;
                for(int d=0;d<D;d++)dot+=double(x[c+d])*ggml_fp16_to_fp32(keys[k+d]);
                prob.push_back(dot*a.scale);
            }
            double m=*max_element(prob.begin(),prob.end()),sum=0;
            array<double,D> ref{};
            for(int j=offsets[i];j<offsets[i+1];j++){
                int k=(ids[j]*HK+h/(H/HK))*D;
                double p=exp(prob[j-offsets[i]]-m);
                sum+=p;
                for(int d=0;d<D;d++)ref[d]+=p*ggml_fp16_to_fp32(values[k+d]);
            }
            for(auto &r:ref)r/=sum;
            gold.emplace_back(c,ref);
        }
    }
    void run(ggml_backend_t gpu,int g,bool profile) {
        const int n=a.n,m=g?g:n,s=(n+m-1)/m,cap=g?2304*g:a.kv;
        const auto name=tag(a.boundary,n)+"g"+to_string(g);
        auto *ctx=ggml_init({4<<20,nullptr,true});
        require(ctx!=nullptr,"ggml init");
        auto *q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,D,H,m,s);
        auto *k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,D,HK,a.kv);
        auto *v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,D,HK,a.kv);
        auto *mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,cap,m,1,s);
        auto *r=g?ggml_new_tensor_2d(ctx,GGML_TYPE_I32,cap,s):nullptr;
        auto perm=[&](ggml_tensor *p){return ggml_permute(ctx,p,0,2,1,3);};
        auto *out=g?ggml_flash_attn_ext_rows(ctx,perm(q),perm(k),perm(v),mask,r,a.scale,0,0)
                   :ggml_flash_attn_ext(ctx,perm(q),perm(k),perm(v),mask,a.scale,0,0);
        ggml_prec_set_acc(out,GGML_PREC_F32);
        require(ggml_backend_supports_op(gpu,out),"CUDA dispatch "+name);
        auto *graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,out);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
        require(buf,"probe buffers");
        vector<ggml_fp16_t> matr(s*m*cap,ggml_fp32_to_fp16(-INFINITY));
        vector<int> list(s*cap,-1),pos(a.kv,-1),rows;
        int total=0;
        for(int b=0;b<s;b++) {
            const int i0=b*m,i1=min(i0+m,n);
            if(g) {
                rows.assign(ids.begin()+offsets[i0],ids.begin()+offsets[i1]);
                sort(rows.begin(),rows.end());
                rows.erase(unique(rows.begin(),rows.end()),rows.end());
                require(int(rows.size())<=cap,"selection capacity");
                copy(rows.begin(),rows.end(),list.begin()+b*cap);
                for(int j=0;j<int(rows.size());j++)pos[rows[j]]=j;
                total+=rows.size();
            }else total+=cap;
            for(int i=i0;i<i1;i++)for(int j=offsets[i];j<offsets[i+1];j++)
                matr[i*cap+(g?pos[ids[j]]:ids[j])]=0;
        }
        vector<float> query=x;query.resize(s*m*H*D);
        ggml_backend_tensor_set(q,query.data(),0,query.size()*4);
        ggml_backend_tensor_set(k,keys.data(),0,keys.size()*2);
        ggml_backend_tensor_set(v,values.data(),0,values.size()*2);
        ggml_backend_tensor_set(mask,matr.data(),0,matr.size()*2);
        if(g)ggml_backend_tensor_set(r,list.data(),0,list.size()*4);
        auto launch=[&](){
            require(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS,"compute "+name);
        };
        launch();launch();
        ggml_backend_synchronize(gpu);
        vector<double> times;
        const int reps=profile?1:(n<=3?16:1);
        for(int step=0;step<(profile?1:13);step++){
            if(profile)nvtxRangePushA(name.c_str());
            auto t=Clock::now();
            for(int j=0;j<reps;j++)launch();
            ggml_backend_synchronize(gpu);
            times.push_back(chrono::duration<double,micro>(Clock::now()-t).count()/reps);
            if(profile)nvtxRangePop();
        }
        sort(times.begin(),times.end());
        vector<float> got(x.size());
        ggml_backend_tensor_get(out,got.data(),0,got.size()*4);
        double err=0,norm=0,err_ref=0,norm_ref=0,mx=0;
        for(size_t j=0;j<got.size();j++){
            double diff=double(got[j])-baseline[j];
            err+=diff*diff;norm+=double(baseline[j])*baseline[j];mx=max(mx,abs(diff));
        }
        for(auto &[p,ref]:gold)for(int d=0;d<D;d++){
            double diff=double(got[p+d])-ref[d];
            err_ref+=diff*diff;norm_ref+=ref[d]*ref[d];
        }
        printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.10g,%.10g,%.10g,%.6f,%.6f\n",
               name.c_str(),a.boundary,n,a.kv,a.group,g,s,cap,total,reps,err/norm,err_ref/norm_ref,
               mx,times[times.size()/2],times[(9*times.size())/10]);
        fflush(stdout);
        require(err/norm<5e-4 && err_ref/norm_ref<5e-4,"attention error "+name);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};
int main(int argc,char **argv) try {
    require(argc==3 && (string(argv[1])=="time"||string(argv[1])=="profile"),"time|profile directory");
    bool profile=string(argv[1])=="profile";
    auto gpu=ggml_backend_cuda_init(0);
    require(gpu,"GPU");
    puts("case,boundary,tokens,kv,source_group,group,slices,capacity,live_rows,reps,nmse,fp64_nmse,max_abs,median_us,p90_us");
    if(profile)require(cudaProfilerStart()==cudaSuccess,"start trace");
    for(int b:boundaries)for(int n:{512,3,1}) {
        Test t(argv[2],b,n);
        vector<int> groups=n==512?vector<int>{0,4,8}:n==3?vector<int>{0,1,2,4}:vector<int>{0,1};
        for(int g:groups)t.run(gpu,g,profile);
    }
    if(profile)require(cudaProfilerStop()==cudaSuccess,"stop trace");
    ggml_backend_free(gpu);
    return 0;
} catch(const exception &e){
    fprintf(stderr,"replay: %s\n",e.what());return 1;
}
