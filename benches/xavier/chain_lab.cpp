// Run the actual grouped gate, up, SwiGLU, down graph on saved XL activations.
// Captures and timed graphs are disjoint. Hash all outputs outside the timer.
#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
static void require(bool ok,const string &s){ if(!ok)throw runtime_error(s); }
using Clock=chrono::steady_clock;
constexpr int H=2048,F=512,E=256,R=8;
struct Case {
    string tag;
    int n;
    ggml_tensor *x,*ids,*y;
    ggml_cgraph *graph;
    uint64_t h=14695981039346656037ULL;
    int active=0;
};

static void upload(ggml_tensor *a,ifstream &src,bool exact) {
    size_t n=ggml_nbytes(a);
    vector<char> data(n);
    require(bool(src.read(data.data(),n)) && (!exact || src.peek()==EOF),"tensor read");
    ggml_backend_tensor_set(a,data.data(),0,n);
}

static void measure(ggml_backend_t gpu,gguf_context *meta,ifstream &model,
                    int layer,const string &dir,bool trace) {
    auto *ctx=ggml_init({16u<<20,nullptr,true});
    require(ctx,"ggml context");
    string head="blk."+to_string(layer)+".ffn_";
    auto weight=[&](string which,bool down) {
        string name=head+which+"_exps.weight";
        int idx=gguf_find_tensor(meta,name.c_str());
        require(idx>=0,name);
        auto type=gguf_get_tensor_type(meta,idx);
        auto *w=ggml_new_tensor_3d(ctx,type,down?F:H,down?H:F,E);
        require(ggml_nbytes(w)==gguf_get_tensor_size(meta,idx),"wrong tensor type");
        ggml_set_name(w,name.c_str());
        return w;
    };
    auto *g=weight("gate",false),*u=weight("up",false),*d=weight("down",true);
    require(g->type==u->type,"gate/up formats");
    vector<Case> jobs;
    for(int n:{2048,1024,512,128,3,1}){
        auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,H,1,n);
        auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,n);
        auto *gate=ggml_mul_mat_id(ctx,g,x,ids);
        auto *up=ggml_mul_mat_id(ctx,u,x,ids);
        auto *act=ggml_swiglu_split(ctx,gate,up);
        auto *y=ggml_mul_mat_id(ctx,d,act,ids);
        auto *gr=ggml_new_graph(ctx);
        ggml_build_forward_expand(gr,y);
        jobs.push_back({"l"+to_string(layer)+"n"+to_string(n),n,x,ids,y,gr});
    }
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    require(buf,"weights + graphs");
    for(auto *w:{g,u,d}){
        int idx=gguf_find_tensor(meta,ggml_get_name(w));
        model.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,idx));
        upload(w,model,false);
    }
    for(auto &j:jobs) {
        ifstream f(dir+"/"+j.tag+".f32",ios::binary);
        upload(j.x,f,true);
        ifstream idx(dir+"/"+j.tag+".i32",ios::binary);
        vector<int> r(R*j.n);
        require(bool(idx.read((char *)r.data(),R*j.n*4)) && idx.peek()==EOF,"ID read");
        bool used[E]={};
        for(int k=0;k<int(r.size());++k){
            int v=r[k];
            require(0<=v && v<E && find(r.begin()+k-k%R,r.begin()+k,v)==r.begin()+k,"ID check");
            j.h=(j.h^v)*1099511628211ULL;
            if(!used[v])++j.active;
            used[v]=true;
        }
        ggml_backend_tensor_set(j.ids,r.data(),0,ggml_nbytes(j.ids));
    }
    ggml_backend_synchronize(gpu);
    for(auto &j:jobs) {
        auto launch=[&]() {
            require(ggml_backend_graph_compute_async(gpu,j.graph)==GGML_STATUS_SUCCESS,"graph failure");
            ggml_backend_synchronize(gpu);
        };
        for(int i=0;i<4;++i)launch();
        vector<double> times(trace?1:15);
        int reps=j.n<32?8:1;
        if(trace)nvtxRangePushA(j.tag.c_str());
        for(double &t:times) {
            auto start=Clock::now();
            for(int i=0;i<(trace?1:reps);++i)launch();
            t=chrono::duration<double,micro>(Clock::now()-start).count()/reps;
        }
        if(trace)nvtxRangePop();
        sort(times.begin(),times.end());
        vector<float> y(j.n*R*H);
        ggml_backend_tensor_get(j.y,y.data(),0,ggml_nbytes(j.y));
        uint64_t h=14695981039346656037ULL,c=h;
        double norm=0;
        for(float v:y) {
            uint32_t bits;
            memcpy(&bits,&v,4);
            h=(h^bits)*1099511628211ULL;
            c=(c^(v==0.f?0u:bits))*1099511628211ULL;
            norm+=double(v)*v;
        }
        require(norm>0 && isfinite(norm),"invalid result");
        printf("%s,%d,%d,%s,%s,%d,%016llx,%016llx,%016llx,%.13g,%d,%.6f,%.6f\n",
               j.tag.c_str(),layer,j.n,ggml_type_name(g->type),ggml_type_name(d->type),j.active,
               (unsigned long long)j.h,(unsigned long long)h,(unsigned long long)c,
               norm,reps,times[times.size()/2],times[times.size()*9/10]);
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc,char **argv) try {
    require(argc==4 && (string(argv[1])=="time" || string(argv[1])=="profile"),
            "chain_lab time|profile gguf input_dir");
    const bool trace=string(argv[1])=="profile";
    auto *meta=gguf_init_from_file(argv[2],{true,nullptr});
    ifstream file(argv[2],ios::binary);
    require(meta && file.good(),"model");
    auto gpu=ggml_backend_cuda_init(0);
    require(gpu,"CUDA device");
    puts("case,layer,n,gate,down,active,id_hash,output_hash,canonical,norm2,reps,median_us,p90_us");
    if(trace)require(cudaProfilerStart()==cudaSuccess,"profile start");
    for(int l:{0,20,34})measure(gpu,meta,file,l,argv[3],trace);
    if(trace)require(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    gguf_free(meta);
    return 0;
} catch(const exception &e){fprintf(stderr,"chain_lab: %s\n",e.what());return 1;}
