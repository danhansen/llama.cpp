// Score every reference token after its actual Python prefix, with no sampling.
// Never import, run, compile or emit any of the supplied code.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <string>
using namespace std;
static void require(bool ok,const string &s){if(!ok)throw runtime_error(s);}
static void quiet(ggml_log_level level,const char *s,void*){
    if(level!=GGML_LOG_LEVEL_DEBUG)fputs(s,stderr);
}
struct Row {int top,rank;double nll,prob,top_prob,margin;};
static Row score(const float *v,int n,int target) {
    int top=0,rank=1;
    for(int i=0;i<n;i++) {
        if(v[i]>v[top])top=i;
        if(v[i]>v[target])rank++;
    }
    double sum=0;
    for(int i=0;i<n;i++)sum+=expf(v[i]-v[top]);
    double delta=double(v[top])-v[target];
    return {top,rank,log(sum)+delta,exp(-delta)/sum,1/sum,delta};
}
int main(int argc,char **argv) try {
    if(argc!=3)return 2;
    ifstream in(argv[2],ios::binary);
    char version[8];
    in.read(version,8);
    require(in && string(version,8)=="HENLLv01","data header");
    llama_log_set(quiet,nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;mp.load_mode=LLAMA_LOAD_MODE_DIRECT_IO;mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    mp.progress_callback=[](float,void*){return true;};
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model,"model");
    auto *vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    require(nv>0,"vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=32768;
    cp.n_batch=cp.n_ubatch=512;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=96;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx)==32768,"32K context");
    auto *mem=llama_get_memory(ctx);
    auto *batch=llama_batch_ext_init(ctx);
    require(batch,"batch");

    auto text=[&](bool prefix){
        uint32_t length=0;
        in.read(reinterpret_cast<char*>(&length),4);
        require(in && length>0 && length<=4096,"record length");
        string str(length,' ');
        in.read(str.data(),length);
        require(bool(in),"record input");
        // A completion API fixes the prompt IDs before proposing any token.
        // Tokenize each continuation separately, preserving its initial spaces.
        vector<llama_token> result(length+16);
        int size=llama_tokenize(vocab,str.data(),length,result.data(),result.size(),prefix,false);
        require(size>0 && size<=int(result.size()),"tokenization");
        result.resize(size);
        return result;
    };
    puts("problem,prompt,length,position,token,top,rank,nll,p_true,p_top,margin,sequence_hash");
    for(int id=0;id<164;id++) {
        auto tok=text(true);
        const int prefix=tok.size();
        auto answer=text(false);
        tok.insert(tok.end(),answer.begin(),answer.end());
        require(prefix>0 && tok.size()<=32768,"sequence length");
        uint64_t hash=14695981039346656037ull;
        for(int t:tok) {
            require(t>=0 && t<nv,"vocabulary");
            for(int j=0;j<4;j++){hash^=uint8_t(t>>(8*j));hash*=1099511628211ull;}
        }
        llama_memory_clear(mem,false);
        int pos=0,labels=0;
        while(pos<int(tok.size())-1) {
            int end=min({int(tok.size())-1,pos+512,prefix-1+labels+96});
            int outputs=0;
            require(end>pos,"empty batch");
            llama_batch_ext_clear(batch);
            for(int j=pos;j<end;j++) {
                llama_pos p=j;
                const bool emit=j+1>=prefix;
                int b=llama_batch_ext_add_token(batch,0,tok[j]);
                require(b>=0 && llama_batch_ext_set_pos(batch,b,&p) &&
                        llama_batch_ext_set_output_logits(batch,b,emit),"batch");
                outputs+=emit;
            }
            require(outputs<=96 && llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"forward pass");
            llama_synchronize(ctx);
            require(llama_memory_seq_pos_max(mem,0)==end-1,"wrong state position");
            vector<const float*> predictions(outputs);
            vector<Row> results(outputs);
            for(int j=0;j<outputs;j++){
                predictions[j]=llama_get_logits_ith(ctx,j-outputs);
                require(predictions[j]!=nullptr,"missing logits");
            }
#pragma omp parallel for schedule(static) num_threads(4)
            for(int j=0;j<outputs;j++)
                results[j]=score(predictions[j],nv,answer[labels+j]);
            for(auto &r:results) {
                require(r.nll>=0 && isfinite(r.nll) && r.top_prob>0 && r.top_prob<=1,"invalid loss");
                printf("%d,%d,%zu,%d,%d,%d,%d,%.10g,%.10g,%.10g,%.10g,%016llx\n",
                       id,prefix,answer.size(),labels,answer[labels],r.top,r.rank,r.nll,r.prob,r.top_prob,
                       r.margin,(unsigned long long)hash);
                labels++;
            }
            pos=end;
        }
        require(labels==int(answer.size()),"missing labels");
        fflush(stdout);
    }
    require(in.peek()==EOF,"unexpected trailing data");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const exception &e){
    fprintf(stderr,"reference loss: %s\n",e.what());
    return 1;
}
