// Capture the middle attention layer of a continuous 32K inference.
// Keep original F32 queries, F16 K/V, per-token live rows and F32 answers.
// This run only collects inputs. Do not use it as a throughput measurement.
#include "llama.h"
#include "ggml-backend.h"
#include "attention_sample.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
using namespace std;
using namespace samples;

static void quiet(ggml_log_level level,const char *s,void*){
    if(level!=GGML_LOG_LEVEL_DEBUG)fputs(s,stderr);
}

template<class T> static vector<T> tensor_data(ggml_tensor *a,ggml_type t) {
    require(a && a->type==t && ggml_nbytes(a)%sizeof(T)==0,"tensor type");
    vector<T> raw(ggml_nbytes(a)/sizeof(T));
    ggml_backend_tensor_get(a,raw.data(),0,raw.size()*sizeof(T));
    return raw;
}
// Permuted [D,N,H,S] tensors can have a larger physical stride.
// Save the live submatrix as [S*N,H,D] in C order.
template<class T> static vector<T> unpack(ggml_tensor *a,ggml_type t,int n,int h) {
    require(a->ne[0]==D && a->ne[2]==h && a->ne[1]*a->ne[3]>=n &&
            a->nb[0]==sizeof(T),"input shape");
    auto raw=tensor_data<T>(a,t);
    vector<T> out(n*h*D);
    for(int i=0;i<n;i++)for(int j=0;j<h;j++){
        size_t offset=(a->nb[1]*(i%a->ne[1])+a->nb[2]*j+a->nb[3]*(i/a->ne[1]))/sizeof(T);
        require(offset+D<=raw.size(),"tensor offset");
        copy_n(raw.begin()+offset,D,out.begin()+(i*h+j)*D);
    }
    return out;
}
struct Capture {
    string root;
    int boundary=0,n=0,seen=0,written=0;
    bool failed=false;
    void record(ggml_tensor *a) {
        auto q=a->src[0],k=a->src[1],v=a->src[2],m=a->src[3],r=a->src[5];
        int kv=k->ne[1],width=q->ne[1],slices=q->ne[3],capacity=m?m->ne[0]:0;
        require(kv>=boundary-4 && kv<=32768 && kv%256==0 && width*slices>=n &&
                width>0 && slices==(n+width-1)/width && k->ne[3]==1 && v->ne[3]==1,"cache shape");
        require(m && ggml_is_contiguous(m) && m->ne[2]==1 && m->ne[1]>=width &&
                m->ne[3]==slices && capacity>0 && !a->src[4],"mask shape");
        auto mask=tensor_data<ggml_fp16_t>(m,GGML_TYPE_F16);
        vector<int> indices;
        if(r) {
            require(r->ne[0]==capacity && ggml_is_contiguous(r) && ggml_nelements(r)==slices*capacity,
                    "row list");
            indices=tensor_data<int>(r,GGML_TYPE_I32);
        }else require(capacity==kv && slices==1,"dense attention");
        vector<int> offsets{0}, choices, marked(kv,-1);
        for(int i=0;i<n;i++){
            int slice=i/width;
            size_t row=(i%width+slice*m->ne[1])*capacity;
            for(int j=0;j<capacity;j++){
                float x=ggml_fp16_to_fp32(mask[row+j]);
                if (x==-INFINITY)continue;
                require(x==0,"unexpected mask value");
                int id=r?indices[slice*capacity+j]:j;
                require(id>=0 && id<kv && marked[id]!=i,"invalid or repeated live K/V row");
                marked[id]=i;
                choices.push_back(id);
            }
            int size=int(choices.size())-offsets.back();
            require(size>0 && size<=2304,"unexpected selection size");
            offsets.push_back(choices.size());
        }
        float scale;
        memcpy(&scale,a->op_params,sizeof(scale));
        require(isfinite(scale) && scale>0 && scale<2 && ggml_is_contiguous(a),"attention output");
        Header header{0x5141544e,1,boundary,n,kv,r?width:0,seen,int(choices.size()),scale};
        ofstream out(root+"/"+tag(boundary,n)+".bin",ios::binary);
        out.write(reinterpret_cast<const char*>(&header),sizeof(header));
        write(out,offsets);
        write(out,choices);
        write(out,unpack<float>(q,GGML_TYPE_F32,n,H));
        write(out,unpack<ggml_fp16_t>(k,GGML_TYPE_F16,kv,HK));
        write(out,unpack<ggml_fp16_t>(v,GGML_TYPE_F16,kv,HK));
        auto score=tensor_data<float>(a,GGML_TYPE_F32);
        require(int(score.size())>=n*H*D,"attention output size");
        score.resize(n*H*D);
        require(all_of(score.begin(),score.end(),[](float z){return isfinite(z);}),"nonfinite attention");
        write(out,score);
        out.close();
        require(bool(out),"sample close");
        printf("%d,%d,%d,%d,%d,%d,%d,%.10g\n",boundary,n,kv,header.group,seen,capacity,header.choices,scale);
        fflush(stdout);
        written++;
    }
};
static bool eval_node(ggml_tensor *node,bool ask,void *user) {
    auto &cap=*static_cast<Capture*>(user);
    if(ask)return cap.n>0 && node->op==GGML_OP_FLASH_ATTN_EXT && ++cap.seen==5;
    try{cap.record(node);return true;}
    catch(const exception &e){
        fprintf(stderr,"attention capture at %d n=%d failed: %s\n",cap.boundary,cap.n,e.what());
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
    cp.n_batch=cp.n_ubatch=512;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=3;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    Capture cap{argv[3]};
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

    puts("boundary,tokens,kv,group,ordinal,capacity,choices,scale");
    int pos=0;
    for(int end:boundaries) {
        cap.boundary=end;
        cap.n=0;
        while(pos<end-516) {
            int n=min(512,end-516-pos);
            forward(pos,n,false);
            pos+=n;
        }
        for(int n:{512,3,1}) {
            cap.n=n;cap.seen=0;cap.written=0;
            forward(pos,n,n==3);
            llama_synchronize(ctx);
            pos+=n;
            require(!cap.failed && cap.seen==10 && cap.written==1 &&
                    llama_memory_seq_pos_max(mem,0)==pos-1,"missing attention layer");
        }
        require(pos==end,"capture boundary");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const exception &e) {
    fprintf(stderr,"capture: %s\n",e.what());
    return 1;
}
