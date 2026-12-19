// Profile the prefill cost of grouping real and synthetic top-eight routes.
// Only the real and token-permuted cases have model semantics. The graph
// includes gate, up, SwiGLU, down and routing to the original token slots.
// Router scoring, top-k and the final weighted sum are outside this test.
#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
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
};

static void upload(ggml_tensor *a,ifstream &src,bool exact) {
    size_t n=ggml_nbytes(a);
    vector<char> data(n);
    require(bool(src.read(data.data(),n)) && (!exact || src.peek()==EOF),"tensor read");
    ggml_backend_tensor_set(a,data.data(),0,n);
}

static void measure(ggml_backend_t gpu,gguf_context *meta,ifstream &model,
                    int layer,const string &dir,bool trace,int pass) {
    auto *ctx=ggml_init({16u<<20,nullptr,true});
    require(ctx,"ggml context");
    string head="blk."+to_string(layer)+".ffn_";
    auto weight=[&](string which,bool down) {
        string name=head+which+"_exps.weight";
        int idx=gguf_find_tensor(meta,name.c_str());
        require(idx>=0,name);
        auto type=gguf_get_tensor_type(meta,idx);
        const auto * ne=gguf_get_tensor_ne(meta,idx);
        require(ne[0]==(down ? F : H) && ne[1]==(down ? H : F) && ne[2]==E && ne[3]==1,
                "unexpected expert dimensions");
        auto *w=ggml_new_tensor_3d(ctx,type,down?F:H,down?H:F,E);
        require(ggml_nbytes(w)==gguf_get_tensor_size(meta,idx),"wrong tensor type");
        ggml_set_name(w,name.c_str());
        return w;
    };
    auto *g=weight("gate",false),*u=weight("up",false),*d=weight("down",true);
    require(g->type==u->type,"gate/up formats");
    vector<Case> jobs;
    for(int n : (pass ? vector<int>{512,1024,2048} : vector<int>{2048,1024,512})){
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
    // Hold the ggml graph, input shape, weight bytes and number of assignments
    // fixed. Change route order without changing the pairs, then isolate the
    // cost of alternative assignment histograms. The matched cases restore each
    // token to its original position before checking every output byte.
    for (auto & j : jobs) {
        auto at = [&](const std::string & ext, void * dst, size_t size) {
            ifstream f(dir+"/"+j.tag+ext,ios::binary);
            require(bool(f.read(static_cast<char *>(dst),size)) && f.peek()==EOF,"capture");
        };
        vector<int> saved(j.n*R), positions(j.n);
        vector<float> inputs(j.n*H);
        at(".i32",saved.data(),saved.size()*sizeof(int));
        at(".f32",inputs.data(),inputs.size()*sizeof(float));
        require(all_of(inputs.begin(),inputs.end(),[](float v){return isfinite(v);}),"activation");
        int count[E]={};
        for (int k=0;k<int(saved.size());++k) {
            int v=saved[k];
            require(v>=0 && v<E && find(saved.begin()+k-k%R,saved.begin()+k,v)==saved.begin()+k,"route");
            ++count[v];
        }
        vector<int> active(E);
        iota(active.begin(),active.end(),0);
        stable_sort(active.begin(),active.end(),[&](int a,int b){return count[a]>count[b];});
        int used=int(count_if(count,count+E,[](int x){return x>0;}));
        require(used>=R && j.n*R/16>=used,"cannot construct aligned assignment");
        auto launch=[&]() {
            require(ggml_backend_graph_compute_async(gpu,j.graph)==GGML_STATUS_SUCCESS,"graph failure");
            ggml_backend_synchronize(gpu);
        };
        vector<float> ref;
        vector<string> modes={"first","shuffle","flat","aligned","uniform","hot64","hot8"};
        if (pass==1) reverse(modes.begin(),modes.end());
        modes.insert(modes.begin(),"actual");
        modes.push_back("repeat");
        for (const string & mode : modes) {
            bool same=(mode=="actual" || mode=="repeat" || mode=="first" || mode=="shuffle");
            int k=mode=="hot8" ? 8 : mode=="hot64" ? 64 : mode=="uniform" ? E : used;
            int span=mode=="aligned" ? 16 : 1;
            iota(positions.begin(),positions.end(),0);
            mt19937 rnd(72+layer*10000+j.n);
            if (mode=="first") {
                stable_sort(positions.begin(),positions.end(),[&](int a,int b){return saved[a*R]<saved[b*R];});
            } else if (mode=="shuffle" || !same) {
                shuffle(positions.begin(),positions.end(),rnd);
            }
            vector<int> ids(j.n*R), histogram(E);
            vector<float> x(inputs.size());
            uint64_t ih=14695981039346656037ULL;
            for (int t=0;t<j.n;++t) {
                int pos=positions[t];
                memcpy(x.data()+t*H,inputs.data()+(same ? pos : t)*H,H*sizeof(float));
                for (int q=0;q<R;++q) {
                    int id=same ? saved[pos*R+q] : active[(pos/span*R+q)%k];
                    require(id>=0 && id<E && find(ids.begin()+t*R,ids.begin()+t*R+q,id)==ids.begin()+t*R+q,
                            "duplicate or invalid expert");
                    ids[t*R+q]=id;
                    ++histogram[id];
                    ih=(ih^id)*1099511628211ULL;
                }
            }
            if (same) require(equal(histogram.begin(),histogram.end(),count),"changed histogram");
            int small=0,large=0,peak=0,experts=0;
            for (int n : histogram) {
                if (n) ++experts;
                peak=max(n,peak);
                // Count full 32-row tiles plus each tail at its actual width.
                small+=(n%32>0 && n%32<=16);
                large+=n/32+(n%32>16);
            }
            require(experts==k && (span==1 || small*16+large*32==j.n*R),"coverage");
            ggml_backend_tensor_set(j.ids,ids.data(),0,ggml_nbytes(j.ids));
            ggml_backend_tensor_set(j.x,x.data(),0,ggml_nbytes(j.x));
            ggml_backend_synchronize(gpu);
            for (int i=0;i<3;++i) launch();
            string label=j.tag+"_"+mode+"_"+to_string(pass);
            vector<double> times(trace?1:11);
            if (trace) nvtxRangePushA(label.c_str());
            for (double & t : times) {
                auto start=Clock::now();
                launch();
                t=chrono::duration<double,micro>(Clock::now()-start).count();
            }
            if (trace) nvtxRangePop();
            sort(times.begin(),times.end());
            vector<float> y(j.n*R*H);
            ggml_backend_tensor_get(j.y,y.data(),0,ggml_nbytes(j.y));
            if (mode=="actual") ref=y;
            if (same) {
                for (int t=0;t<j.n;++t) {
                    require(!memcmp(y.data()+t*R*H,ref.data()+positions[t]*R*H,R*H*sizeof(float)),
                            "restored output differs");
                }
            }
            uint64_t hash=14695981039346656037ULL;
            double norm=0;
            for (float v : y) {
                uint32_t bits;
                memcpy(&bits,&v,4);
                hash=(hash^bits)*1099511628211ULL;
                norm+=double(v)*v;
            }
            require(norm>0 && isfinite(norm),"invalid result");
            printf("%s,%d,%d,%d,%s,%s,%s,%d,%d,%d,%d,%d,%016llx,%016llx,%.13g,%.6f,%.6f\n",
                   label.c_str(),pass,layer,j.n,mode.c_str(),ggml_type_name(g->type),ggml_type_name(d->type),
                   experts,peak,small,large,int(same),(unsigned long long)ih,(unsigned long long)hash,
                   norm,times[times.size()/2],times[times.size()*9/10]);
            fflush(stdout);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc,char **argv) try {
    require(argc==4 && (string(argv[1])=="time" || string(argv[1])=="profile"),
            "route_lab time|profile gguf input_dir");
    const bool trace=string(argv[1])=="profile";
    auto *meta=gguf_init_from_file(argv[2],{true,nullptr});
    ifstream file(argv[2],ios::binary);
    require(meta && file.good(),"model");
    auto gpu=ggml_backend_cuda_init(0);
    require(gpu,"CUDA device");
    puts("case,pass,layer,n,mode,gate,down,active,peak,w16,w32,matched,id_hash,output_hash,norm2,median_us,p90_us");
    if(trace)require(cudaProfilerStart()==cudaSuccess,"profile start");
    for (int pass : {0,1}) {
        for (int l : (pass ? vector<int>{34,20,0} : vector<int>{0,20,34})) {
            measure(gpu,meta,file,l,argv[3],trace,pass);
        }
    }
    if(trace)require(cudaProfilerStop()==cudaSuccess,"profile stop");
    ggml_backend_free(gpu);
    gguf_free(meta);
    return 0;
} catch(const exception &e){fprintf(stderr,"route_lab: %s\n",e.what());return 1;}
