// Score an uninterrupted 32K source file at 16 depths. Never sample or time.
// Compare the same positions using ordinary one-token decoding or verification
// widths. Preserve all vocabulary logits for offline probability comparisons.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}


void score(const float * logits, int vocab, int next, int depth, int step, int position, int width,
           uint64_t token_digest, std::ofstream & dump) {
    require(logits != nullptr, "missing logits");
    int best = 0;
    uint64_t digest = 14695981039346656037ULL;
    for (int j = 0; j < vocab; ++j) {
        require(std::isfinite(logits[j]), "non-finite logits");
        if (logits[j] > logits[best]) best = j;
        uint32_t bits;
        std::memcpy(&bits, &logits[j], sizeof(bits));
        digest = (digest ^ bits) * 1099511628211ULL;
    }
    double total = 0;
    for (int j = 0; j < vocab; ++j) total += std::exp(double(logits[j] - logits[best]));
    const double nll = std::log(total) + logits[best] - logits[next];

    dump.write(reinterpret_cast<const char *>(logits),size_t(vocab)*sizeof(float));
    require(dump.good(),"logits");
    std::printf("%d,%d,%d,%d,%d,%d,%d,%016llx,%.10f,%016llx\n",depth,step,position,width,
                 vocab,next,best,(unsigned long long)digest,nll,(unsigned long long)token_digest);
}
}

int main(int argc,char ** argv) try {
    const bool slot = argc==7 && std::string(argv[6])=="--slot";
    require(argc==6 || slot,"muse_history MODE MODEL SOURCE BATCH LOGITS [--slot]");
    const std::string mode=argv[1];
    require(mode=="direct" || mode=="verify","mode");
    const int prompt=std::stoi(argv[4]);
    require(prompt==512 || prompt==2048,"batch");
    std::ifstream f(argv[3]);
    require(bool(f), "input text");
    const std::string source((std::istreambuf_iterator<char>(f)), {});
    require(!std::ifstream(argv[5]).good(),"use a fresh output file");
    std::ofstream dump(argv[5],std::ios::binary);
    require(dump.is_open(),"output");
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.progress_callback = [](float,void *) { return true; };
    auto * model = llama_model_load_from_file(argv[2],mp);
    require(model, "model");
    auto * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tokens(source.size()+16);
    const int length = llama_tokenize(vocab,source.data(),source.size(),tokens.data(),tokens.size(),true,false);
    require(length > 32768 && nv > 0, "short input");
    uint64_t token_digest = 14695981039346656037ULL;
    for (int i=0; i<=32768; ++i) {
        require(tokens[i]>=0 && tokens[i]<nv,"token id");
        token_digest = (token_digest ^ uint32_t(tokens[i])) * 1099511628211ULL;
    }
    std::fprintf(stderr,"Input token checksum %016llx\n",(unsigned long long)token_digest);
    auto cp = llama_context_default_params();
    cp.n_ctx = 32768;
    cp.n_batch = cp.n_ubatch = prompt;
    cp.n_rs_seq = 0;
    if (slot) {
        // Match a single text slot. A full-size SWA allocation occupies about
        // 1.1 GiB more and can prevent the direct projection cache from loading.
        cp.swa_full = false;
        cp.kv_unified = false;
    }
    const int max_outputs = 16;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = max_outputs;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx) == cp.n_ctx, "context");
    auto * mem = llama_get_memory(ctx);
    auto * batch = llama_batch_ext_init(ctx);
    require(mem && batch, "batch");

    // Use the first input ID to populate immutable layouts, then remove all
    // sequences. Both control and candidate run this prelude before scoring.
    if (slot) {
        llama_batch_ext_clear(batch);
        llama_pos p=0;
        const int idx=llama_batch_ext_add_token(batch,0,tokens[0]);
        require(idx>=0 && llama_batch_ext_set_pos(batch,idx,&p) &&
                llama_batch_ext_set_output_logits(batch,idx,true),"warmup input");
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"warmup");
        llama_synchronize(ctx);
        llama_memory_clear(mem,true);
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem,0)==-1,"empty after warmup");
    }

    std::puts("depth,offset,position,width,vocab,next,top1,hash,nll,input_hash");
    int pos=0;
    for (int depth=0; depth<16; ++depth) {
        const int count=depth%2 ? 1920 : 2048;
        auto forward=[&](int n,int offset) {
            llama_batch_ext_clear(batch);
            for (int j=0; j<n; ++j) {
                llama_pos p=pos+j;
                const int index=llama_batch_ext_add_token(batch,0,tokens[p]);
                require(index>=0 && llama_batch_ext_set_pos(batch,index,&p) &&
                        llama_batch_ext_set_output_logits(batch,index,offset>0 || j==n-1),"token");
            }
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
            llama_synchronize(ctx);
            require(llama_memory_seq_pos_max(mem,0)==pos+n-1,"state");
            if (offset>=0) {
                for (int j=offset>0 ? 0 : n-1;j<n;++j) {
                    score(llama_get_logits_ith(ctx,j-n),nv,tokens[pos+j+1],depth,
                          offset>0 ? offset+j : 0,pos+j+1,n,token_digest,dump);
                }
            }
            pos+=n;
        };
        for (int left=count;left>0;) {
            const int cur=std::min(prompt,left);
            left-=cur;
            forward(cur,left ? -1 : 0);
        }
        int offset=1;
        for (int width : {1,3,12,16,16,16}) {
            if (mode=="verify") forward(width,offset);
            else for (int j=0;j<width;++j) forward(1,offset+j);
            offset+=width;
        }
        std::fflush(stdout);
        require(offset==65,"continuation");
    }
    require(pos==32768,"coverage");
    dump.close();
    require(dump.good(),"logit output");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "muse_history: %s\n",e.what());
    return 1;
}
