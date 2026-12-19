// Test the exact paired QSA row list and visibility mask with graph capture
// off. Runs independent CPU checks on every word of both CUDA outputs.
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
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
static void check(bool ok,const string &msg) { if(!ok)throw runtime_error(msg); }

static void run(ggml_backend_t gpu,int kv,int n,int g,int fault,bool profile) {
    constexpr int k=512;
    const int pool=kv/4+64, ng=(n+g-1)/g, cap=2304*g;
    string name="v"+to_string(kv)+"n"+to_string(n)+"g"+to_string(g)+"f"+to_string(fault);
    mt19937 r(721+kv+n+g+fault);
    vector<int> picks(n*k),cells(4*pool),tail(n*3),perm(pool);
    vector<float> score(n*pool);
    iota(perm.begin(),perm.end(),0);
    iota(cells.begin(),cells.end(),0);
    for(int i=0;i<n;++i) {
        shuffle(perm.begin(),perm.end(),r);
        copy_n(perm.begin(),k,picks.begin()+i*k);
        int lim=kv-n+i+1;
        for(int j=0;j<pool;++j) score[i*pool+j]=(j<lim/4 && (j+i)%97!=0)?1.0f:-INFINITY;
        for(int j=0;j<3;++j) tail[i*3+j]=j<lim%4?lim/4*4+j:kv;
        if(fault==1) {
            picks[i*k+20]=-1;
            picks[i*k+19]=picks[i*k+11];
            picks[i*k+7]=pool+7;
            picks[i*k+4]=pool-7;
            picks[i*k+5]=i%100;
            cells[(i%100)*4+2]=-1;
            score[i*pool+picks[i*k+13]]=NAN;
            score[i*pool+picks[i*k+14]]=INFINITY;
            tail[i*3+2]=-3;
        }
    }
    if(fault==2)fill(score.begin(),score.end(),-INFINITY);
    if(fault==3) {
        check(pool>=k*g,"unique groups");
        for(int i=0;i<n;++i)for(int j=0;j<k;++j) picks[i*k+j]=(i%g+1)*k-j-1;
        fill(score.begin(),score.end(),1.0f);
    }
    vector<int> list(ng*cap,-1);
    vector<ggml_fp16_t> mask(ng*g*cap,0xfc00);
    for(int b=0;b<ng;++b) {
        int pos=0;
        auto append=[&](int c,int rows) {
            check(pos<cap,"capacity");
            if(c>=0 && c<kv) {
                list[b*cap+pos]=c;
                for(int j=0;j<g;++j) if(rows&(1<<j))mask[(b*g+j)*cap+pos]=0;
            }
            ++pos;
        };
        if(g==1) {
            vector<int> order(picks.begin()+b*k,picks.begin()+(b+1)*k);
            sort(order.begin(),order.end());
            for(int p:order) {
                bool ok=p>=0 && p<pool && score[b*pool+p]>-INFINITY;
                for(int j=0;j<4;++j)append(ok?cells[p*4+j]:-1,1);
            }
        } else {
            vector<int> visible(pool);
            for(int j=0;j<g && b*g+j<n;++j)for(int z=0;z<k;++z) {
                int i=b*g+j, p=picks[i*k+z];
                if(p>=0 && p<pool && score[i*pool+p]>-INFINITY) visible[p]|=1<<j;
            }
            for(int p=0;p<pool;++p)if(visible[p])for(int j=0;j<4;++j)append(cells[4*p+j],visible[p]);
        }
        for(int j=0;j<g;++j)for(int z=0;z<3;++z) {
            int i=b*g+j;
            append(i<n?tail[3*i+z]:-1,1<<j);
        }
    }
    auto *ctx=ggml_init({4<<20,nullptr,true});
    check(ctx,"init");
    ggml_tensor *args[]={
        ggml_new_tensor_2d(ctx,GGML_TYPE_I32,k,n),
        ggml_new_tensor_2d(ctx,GGML_TYPE_F32,pool,n),
        ggml_new_tensor_2d(ctx,GGML_TYPE_I32,4,pool),
        ggml_new_tensor_2d(ctx,GGML_TYPE_I32,3,n)
    };
    auto op=[&](ggml_type type) {
        auto *a=ggml_custom_4d(ctx,type,cap,type==GGML_TYPE_I32?ng:ng*g,1,1,args,4,
                    nullptr,GGML_N_TASKS_MAX,const_cast<char*>("ggml_internal_top_k_rows"));
        int32_t params[2]={kv,g};
        memcpy(&a->op_params[GGML_INTERNAL_OP_PARAMS],params,sizeof params);
        ggml_set_output(a);
        check(ggml_backend_supports_op(gpu,a),"internal op");
        return a;
    };
    auto *out=op(GGML_TYPE_I32), *sel=op(GGML_TYPE_F16);
    auto *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,fault%2?out:sel);
    ggml_build_forward_expand(graph,fault%2?sel:out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    check(buf,"alloc");
    ggml_backend_tensor_set(args[0],picks.data(),0,picks.size()*4);
    ggml_backend_tensor_set(args[1],score.data(),0,score.size()*4);
    ggml_backend_tensor_set(args[2],cells.data(),0,cells.size()*4);
    ggml_backend_tensor_set(args[3],tail.data(),0,tail.size()*4);
    auto launch=[&](){check(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS,"launch");};
    launch();launch();ggml_backend_synchronize(gpu);
    vector<double> times;
    int reps=profile?1:(n<=7?64:n==512?6:2);
    for(int i=0;i<(profile?1:15);++i){
        if(profile)nvtxRangePushA(name.c_str());
        auto start=Clock::now();
        for(int j=0;j<reps;++j)launch();
        ggml_backend_synchronize(gpu);
        times.push_back(chrono::duration<double,micro>(Clock::now()-start).count()/reps);
        if(profile)nvtxRangePop();
    }
    sort(times.begin(),times.end());
    vector<int> got(list.size());
    vector<ggml_fp16_t> m(mask.size());
    ggml_backend_tensor_get(out,got.data(),0,got.size()*4);
    ggml_backend_tensor_get(sel,m.data(),0,m.size()*2);
    check(got==list,"row mismatch "+name+" at "+to_string(mismatch(got.begin(),got.end(),list.begin()).first-got.begin()));
    check(m==mask,"visibility mismatch "+name+" at "+to_string(mismatch(m.begin(),m.end(),mask.begin()).first-m.begin()));
    printf("%s,%d,%d,%d,%d,%d,%d,%zu,%zu,%d,%.6f,%.6f\n",name.c_str(),kv,n,g,pool,ng,fault,
        list.size(),mask.size(),reps,times[times.size()/2],times[times.size()*9/10]);
    fflush(stdout);
    ggml_backend_buffer_free(buf);ggml_free(ctx);
}

int main(int argc,char **argv) try {
    check(argc==2 && (string(argv[1])=="time" || string(argv[1])=="profile"),"time|profile");
    bool prof=string(argv[1])=="profile";
    auto gpu=ggml_backend_cuda_init(0);
    check(gpu,"CUDA");
    puts("case,kv,tokens,group,pool,groups,fault,list_checked,mask_checked,reps,median_us,p90_us");
    if(prof)check(cudaProfilerStart()==cudaSuccess,"profile start");
    for(int k:{2048,4096,8192,16384,32768})for(int n:{1,3,512,2048})run(gpu,k,n,n>3?4:1,0,prof);
    for(int fault:{1,2,3})for(int g:{1,4})run(gpu,32768,7,g,fault,prof);
    if(prof)check(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    return 0;
} catch(const exception &e) {
    fprintf(stderr,"QSA test failed %s\n",e.what());
    return 1;
}
