// Validate expert assignments on exact, uncached Qwen4 prefill tokens.
// Observe the active CUDA stream after fusion decisions. Use for numerical checks only.
#include <cuda_runtime_api.h>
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
    int prompt=0,n=0,pos=0,seen=0;
    bool failed=false;
    cudaStream_t stream=nullptr;
    void read(void * dest, const ggml_tensor * tensor, size_t bytes) {
        cudaStreamCaptureStatus state;
        require(cudaStreamIsCapturing(stream,&state)==cudaSuccess && state==cudaStreamCaptureStatusNone,
                "observation requires direct launches");
        require(cudaMemcpyAsync(dest,tensor->data,bytes,cudaMemcpyDeviceToHost,stream)==cudaSuccess &&
                cudaStreamSynchronize(stream)==cudaSuccess,"observation copy");
    }
    string dump;
    void activation(const ggml_tensor *t,int layer) {
        auto *x=t->src[1];
        require(t->op==GGML_OP_MUL_MAT && t->ne[0]==12288 && x && ggml_is_contiguous(x) &&
                x->type==GGML_TYPE_F32 && x->ne[0]==2048 && x->ne[1]==n &&
                ggml_nbytes(x)==size_t(2048*n*4),"QKVZ source");
        vector<float> values(2048*n);
        read(values.data(),x,ggml_nbytes(x));
        ofstream f(dump+"/qkvz"+to_string(n)+"-"+to_string(layer)+".f32",ios::binary);
        require(bool(f.write((const char *)values.data(),ggml_nbytes(x))),"QKVZ write");
    }
    void route(const ggml_tensor *t) {
        int l=-1;
        require(sscanf(t->name,"ffn_moe_topk-%d",&l)==1 && l==seen,"layer index");
        require(t->type==GGML_TYPE_I32 && t->ne[0]==8 && t->nb[0]==4 && t->nb[1]%4==0 &&
                (t->ne[1]==n || (l==39 && t->ne[1]==1)),"router shape");
        vector<int32_t> raw(ggml_nbytes(t)/4);
        read(raw.data(),t,ggml_nbytes(t));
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
        printf("%d,%d,%d,%d,%d,%016llx",prompt,pos,n,l,int(t->ne[1]),(unsigned long long)hash);
        for(int v:counts)printf(",%d",v);
        putchar('\n');
        ++seen;
    }
};

static Logged * live=nullptr;

extern "C" void sm72_observe_routes(cudaStream_t stream,const ggml_tensor * node) {
    if (!live || !live->n || live->failed) return;
    try {
        live->stream=stream;
        live->route(node);
    } catch (const exception & e) {
        fprintf(stderr,"route %s %lld x %lld after %d layers: %s\n",node->name,
                (long long) node->ne[0],(long long) node->ne[1],live->seen,e.what());
        live->failed=true;
    }
}

extern "C" void sm72_observe_qkv(cudaStream_t stream,const ggml_tensor * node) {
    if (!live || live->n!=live->prompt || (live->n!=512 && live->n!=2048) ||
            live->dump.empty() || live->failed) return;
    int l=-1;
    if (sscanf(node->name,"linear_attn_qkvz-%d",&l)!=1 || (l!=0 && l!=20)) return;
    try {
        live->stream=stream;
        live->activation(node,l);
    } catch (const exception & e) {
        fprintf(stderr,"QKVZ %s: %s\n",node->name,e.what());
        live->failed=true;
    }
}

static string text_file(const char * path) {
    ifstream file(path,ios::binary);
    require(bool(file),"missing input");
    stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

static void write_buffer(const string & path, const void * data, size_t size) {
    ofstream file(path,ios::binary|ios::out);
    require(bool(file.write(static_cast<const char *>(data),size)),"write");
    file.close();
    require(bool(file),"close");
}

int main(int argc,char ** argv) try {
    if (argc<8 || (string(argv[1])!="capture" && string(argv[1])!="control")) {
        fprintf(stderr,"route_live capture|control MODEL SOURCE PREFIX SUFFIX DIR SIZE [SIZE...]\n");
        return 2;
    }
    const bool record=string(argv[1])=="capture";
    const string out=argv[6];
    llama_log_set(quiet,nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    mp.progress_callback=[](float, void*){return true;};
    auto * model=llama_model_load_from_file(argv[2],mp);
    require(model,"model");
    auto * vocab=llama_model_get_vocab(model);
    const int nv=llama_vocab_n_tokens(vocab);
    require(nv==248320,"Qwen4 vocabulary");
    auto tokenize=[&](const string & text, bool add, bool special) {
        vector<llama_token> tokens(text.size()+16);
        const int count=llama_tokenize(vocab,text.data(),text.size(),tokens.data(),tokens.size(),add,special);
        require(count>0,"tokenization");
        tokens.resize(count);
        return tokens;
    };
    const auto source=tokenize(text_file(argv[3]),false,false);
    const auto prefix=tokenize(text_file(argv[4]),true,true);
    const auto suffix=tokenize(text_file(argv[5]),false,true);
    auto cp=llama_context_default_params();
    cp.n_ctx=32768;
    cp.n_batch=cp.n_ubatch=2048;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=3;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    Logged cap;
    if (getenv("SM72_QKVZ_CAPTURE")) cap.dump=out;
    if (record) live=&cap;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx)==32768,"context");
    auto * mem=llama_get_memory(ctx);
    auto * batch=llama_batch_ext_init(ctx);
    require(mem && batch,"batch");
    printf("prompt,position,batch,layer,rows,id_hash");
    for (int i=0;i<256;i++) printf(",x%d",i);
    puts("");
    for (int arg=7;arg<argc;++arg) {
        const int total=stoi(argv[arg]);
        const int take=total-int(prefix.size())-int(suffix.size());
        require(total>0 && total<=32768 && take>0 && take<=int(source.size()),"prompt size");
        vector<llama_token> ids=prefix;
        ids.insert(ids.end(),source.begin(),source.begin()+take);
        ids.insert(ids.end(),suffix.begin(),suffix.end());
        require(ids.size()==size_t(total),"prompt IDs");
        const string stem=out+"/pp"+to_string(total);
        write_buffer(stem+".i32",ids.data(),ids.size()*sizeof(llama_token));
        cap.prompt=total;
        llama_memory_clear(mem,true);
        for (int pos=0;pos<total;pos+=2048) {
            const int n=min(2048,total-pos);
            cap.pos=pos; cap.n=n; cap.seen=0;
            llama_batch_ext_clear(batch);
            for (int i=0;i<n;i++) {
                llama_pos p=pos+i;
                const int id=llama_batch_ext_add_token(batch,0,ids[p]);
                require(id>=0 && llama_batch_ext_set_pos(batch,id,&p) &&
                        llama_batch_ext_set_output_logits(batch,id,p==total-1),"input batch");
            }
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"inference");
            llama_synchronize(ctx);
            require(!cap.failed && (!record || cap.seen==39+int(pos+n==total)) &&
                    llama_memory_seq_pos_max(mem,0)==pos+n-1,"layer or position count");
            fflush(stdout);
        }
        const float * v=llama_get_logits_ith(ctx,-1);
        require(v,"missing logits");
        write_buffer(stem+".f32",v,size_t(nv)*sizeof(float));
        int best=int(max_element(v,v+nv)-v);
        fprintf(stderr,"Completed prompt %d, best token %d\n",total,best);
        cap.n=0;
    }
    live=nullptr;
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const exception & e) {
    fprintf(stderr,"prompt capture: %s\n",e.what());
    return 1;
}
