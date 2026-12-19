// Collect actual XL router assignments under several microbatch sizes.
// Callbacks split the GPU graph. Use for numerical checks only.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
using namespace std;
static void require(bool ok,const char *s){ if(!ok)throw runtime_error(s); }
static void quiet(ggml_log_level level,const char *s,void*){
    if(level!=GGML_LOG_LEVEL_DEBUG)fputs(s,stderr);
}

struct Logged {
    int n=0,pos=0,seen=0;
    bool failed=false;
    string out;
    bool wanted(int l) const {
        return !out.empty() && (l==0 || l==20 || l==34) &&
               ((n==2048 && pos==0) || n==1024 || n==512 || n==128 || n==3 || n==1);
    }
    void save(int l,const char *ext,const void *p,size_t bytes){
        ofstream f(out+"/l"+to_string(l)+"n"+to_string(n)+ext,ios::binary);
        require(bool(f.write((const char *)p,bytes)),"tensor write");
    }
    void inputs(ggml_tensor *t,int l) {
        auto *a=t->src[1];
        require(a && a->type==GGML_TYPE_F32 && a->ne[0]==2048 && a->ne[1]==n &&
                ggml_nbytes(a)==size_t(2048*n*4) && ggml_is_contiguous(a),"token inputs");
        vector<float> x(n*2048);
        ggml_backend_tensor_get(a,x.data(),0,ggml_nbytes(a));
        save(l,".f32",x.data(),ggml_nbytes(a));
    }
    void route(ggml_tensor *t) {
        int l=-1;
        require(sscanf(t->name,"ffn_moe_topk-%d",&l)==1 && l==seen,"layer index");
        require(t->type==GGML_TYPE_I32 && t->ne[0]==8 && t->nb[0]==4 && t->nb[1]%4==0 &&
                (t->ne[1]==n || (l==39 && t->ne[1]==1)),"router shape");
        vector<int32_t> raw(ggml_nbytes(t)/4);
        ggml_backend_tensor_get(t,raw.data(),0,ggml_nbytes(t));
        if (wanted(l)) {
            vector<int32_t> ids;
            require(t->ne[1]==n,"source rows");
            for(int i=0;i<n;++i) {
                const int32_t *v=&raw[i*t->nb[1]/4];
                ids.insert(ids.end(),v,v+8);
            }
            save(l,".i32",ids.data(),ids.size()*4);
        }
        int counts[256]={};
        uint64_t hash=14695981039346656037ULL;
        for(int i=0;i<t->ne[1];++i) {
            const int32_t *v=&raw[i*t->nb[1]/4];
            for(int j=0;j<8;++j){
                require(v[j]>=0 && v[j]<256 && find(v,v+j,v[j])==v+j,"duplicate or invalid expert");
                counts[v[j]]++;
                hash=(hash^v[j])*1099511628211ULL;
            }
        }
        printf("%d,%d,%d,%d,%016llx",pos,n,l,int(t->ne[1]),(unsigned long long)hash);
        for(int v:counts)printf(",%d",v);
        putchar('\n');
        ++seen;
    }
};

static bool eval_node(ggml_tensor *node,bool ask,void *user) {
    auto &cap=*static_cast<Logged *>(user);
    int l=-1;
    bool x=cap.n>0 && sscanf(node->name,"ffn_moe_logits-%d",&l)==1 && cap.wanted(l);
    if(ask)return cap.n>0 && (x || string(node->name).rfind("ffn_moe_topk-",0)==0);
    try{
        if(x) cap.inputs(node,l);
        else cap.route(node);
        return true;
    }
    catch(const exception &e){
        fprintf(stderr,"route capture failed pos=%d n=%d at %d %s: %s\n",cap.pos,cap.n,cap.seen,node->name,e.what());
        cap.failed=true;
        return false;
    }
}
int main(int argc,char **argv) try {
    if(argc!=4)return 2;
    ifstream f(argv[2]);
    stringstream input;input<<f.rdbuf();
    string source=input.str();
    require(source.size()>=32768,"source file");
    llama_log_set(quiet,nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    mp.progress_callback=[](float,void*){return true;};
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model,"model");
    auto *vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    vector<llama_token> tok(source.size()+8);
    int length=llama_tokenize(vocab,source.data(),source.size(),tok.data(),tok.size(),true,false);
    require(length>=32768 && nv==248320,"tokenization");
    auto cp=llama_context_default_params();
    cp.n_ctx=32768;
    cp.n_batch=cp.n_ubatch=2048;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=3;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    Logged cap;
    if(getenv("SM72_GRID_DIR"))cap.out=getenv("SM72_GRID_DIR");
    cp.cb_eval=eval_node;cp.cb_eval_user_data=&cap;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx)==32768,"32K context");
    auto *mem=llama_get_memory(ctx);
    auto *batch=llama_batch_ext_init(ctx);
    require(batch,"batch");
    auto forward=[&](int pos,int n,bool all){
        llama_batch_ext_clear(batch);
        for(int i=0;i<n;i++){
            llama_pos p=pos+i;
            int id=llama_batch_ext_add_token(batch,0,tok[p]);
            require(id>=0 && llama_batch_ext_set_pos(batch,id,&p) &&
                    llama_batch_ext_set_output_logits(batch,id,all||i==n-1),"batch");
        }
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"inference");
    };

    printf("position,batch,layer,rows,id_hash");
    for(int i=0;i<256;++i)printf(",x%d",i);
    puts("");
    ofstream logits(argv[3],ios::binary|ios::out);
    int pos=0;
    for (int n:{2048,2048,1536,1024,768,512,256,128,32,3,1}) {
        cap.pos=pos;cap.n=n;cap.seen=0;
        forward(pos,n,false);
        llama_synchronize(ctx);
        require(!cap.failed && cap.seen==40 && llama_memory_seq_pos_max(mem,0)==pos+n-1,"missing routes");
        const float *v=llama_get_logits_ith(ctx,-1);
        require(v && bool(logits.write((const char*)v,nv*sizeof(float))),"prompt logits");
        fflush(stdout);
        pos+=n;
    }
    logits.close();
    require(bool(logits),"logit file");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const exception &e) {
    fprintf(stderr,"capture: %s\n",e.what());
    return 1;
}
