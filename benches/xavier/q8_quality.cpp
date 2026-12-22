// Score one prompt boundary and 16 consecutive 16-row target blocks.
// Use identical real continuations for all checkpoints and arithmetic settings.
// No sampling, retrieval, drafter, KV reuse or generated code execution.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int continuation = 257;
constexpr int verify = 16;
constexpr int records = 96;

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void quiet(ggml_log_level level, const char * msg, void *) {
    if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(msg, stderr);
}

struct row {
    int top, rank;
    double nll, p_top, gap;
};

row score(const float * v, int nv, int label) {
    int first = 0, second = 1;
    if (v[second] > v[first]) std::swap(first, second);
    int rank = 1;
    for (int i = 0; i < nv; ++i) {
        rank += v[i] > v[label];
        if (i < 2) continue;
        if (v[i] > v[first]) {
            second = first;
            first = i;
        } else if (v[i] > v[second]) {
            second = i;
        }
    }
    double denom = 0;
    for (int i = 0; i < nv; ++i) denom += std::exp(v[i] - v[first]);
    return {first, rank, std::log(denom) + (double(v[first])-v[label]), 1./denom, double(v[first])-v[second]};
}

std::vector<llama_token> read_doc(std::ifstream & f, const llama_vocab * vocab) {
    uint32_t length;
    require(bool(f.read(reinterpret_cast<char *>(&length), 4)) && length >= 23996 && length <= 24000,
            "excerpt extent");
    std::string raw(length, ' ');
    require(bool(f.read(raw.data(), length)), "excerpt bytes");
    std::vector<llama_token> v(length+32);
    const int n = llama_tokenize(vocab, raw.data(), length, v.data(), v.size(), true, false);
    require(n >= continuation+256 && n <= int(v.size()), "too few tokens");
    v.resize(n);
    return v;
}

void run(llama_context * ctx, int prefix, int nv, int id, const std::vector<llama_token> & tokens) {
    // Each row predicts the token immediately after the input position.
    const int stop = prefix+continuation-1;
    const bool probe = id < 2;
    // The first distribution comes from the final prompt token. The
    // next verify/2 distributions see only unchanged continuation IDs.
    constexpr int same = 1 + verify/2;
    uint64_t hash = 14695981039346656037ULL;
    for (int i=0; i<=stop; ++i) {
        const int t=tokens.at(i);
        require(t >= 0 && t < nv, "token ID");
        hash = (hash ^ uint32_t(t)) * 1099511628211ULL;
    }
    auto * mem = llama_get_memory(ctx);
    auto * batch = llama_batch_ext_init(ctx);
    require(mem && batch, "batch allocation");
    std::vector<float> saved(probe ? size_t(same+1)*nv : 0);
    std::vector<row> rows(continuation);
    for (int trial=0; trial<=int(probe); ++trial) {
        llama_memory_clear(mem, true);
        int pos=0, count=0;
        while (pos < stop) {
            const bool prefill=pos==0;
            const int n=prefill ? prefix : std::min(stop-pos,verify);
            const int outputs=prefill ? 1 : n;
            llama_batch_ext_clear(batch);
            for (llama_pos p=pos; p<pos+n; ++p) {
                // On the second pass perturb only the latter part of the first narrow block.
                const int t=trial && p>=prefix+verify/2 ? (tokens[p]+17)%nv : tokens[p];
                const int index=llama_batch_ext_add_token(batch,0,t);
                require(index>=0 && llama_batch_ext_set_pos(batch,index,&p) &&
                        llama_batch_ext_set_output_logits(batch,index,p+1>=prefix), "input flags");
            }
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0, "forward pass");
            llama_synchronize(ctx);
            pos+=n;
            require(llama_memory_seq_pos_max(mem,0)==pos-1 && pos-outputs+1==prefix+count, "context depth");
            const float * logits[verify];
            for (int i=0; i<outputs; ++i) {
                logits[i]=llama_get_logits_ith(ctx,i-outputs);
                require(logits[i], "missing logits");
                if (probe && count+i<=same) {
                    float * dst=saved.data()+size_t(count+i)*nv;
                    if (!trial) {
                        std::memcpy(dst,logits[i],nv*sizeof(float));
                    } else if (count+i<same) {
                        require(std::memcmp(dst,logits[i],nv*sizeof(float))==0, "future tokens changed prefix");
                    } else {
                        // A replay that silently ignored the new IDs would
                        // otherwise pass the identical-prefix check.
                        require(std::all_of(logits[i],logits[i]+nv,[](float x) { return std::isfinite(x); }) &&
                                !std::equal(dst,dst+nv,logits[i]), "invalid or stale perturbed logits");
                    }
                }
            }
            if (trial) {
                if (!prefill) break;
            } else {
#pragma omp parallel for schedule(static) num_threads(4)
                for (int i=0; i<outputs; ++i) {
                    rows[count+i]=score(logits[i],nv,tokens[prefix+count+i]);
                }
            }
            count+=outputs;
        }
        if (!trial) require(count==continuation, "incomplete continuation");
    }
    if (probe) std::fprintf(stderr, "Causality check %d passed for %zu raw FP32 logits\n", id, size_t(same)*nv);
    for (int i=0; i<continuation; ++i) {
        const row & x=rows[i];
        require(x.nll>=0 && std::isfinite(x.nll) && x.p_top>0 && x.p_top<=1 &&
                x.gap>=0 && std::isfinite(x.gap), "invalid score");
        const int pos=prefix+i;
        std::printf("%d,%016llx,%d,%d,%d,%d,%.10g,%.10g,%.10g\n",id,
                    (unsigned long long)hash,pos,tokens[pos],x.top,x.rank,x.nll,x.p_top,x.gap);
    }
    require(std::fflush(stdout)==0 && !std::ferror(stdout),"output");
    llama_batch_ext_free(batch);
}
}

int main(int argc, char ** argv) try {
    require(argc==6, "q8_quality MODEL INPUT BATCH START STOP");
    const int batch = std::stoi(argv[3]), lo = std::stoi(argv[4]), hi = std::stoi(argv[5]);
    require((batch==1024 || batch==512) && lo>=0 && lo<hi && hi<=records, "request");
    std::ifstream f(argv[2],std::ios::binary);
    char hdr[8];
    require(bool(f.read(hdr,8)) && std::memcmp(hdr,"MSWIN001",8)==0,"input header");
    llama_log_set(quiet,nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    mp.no_host=true;
    mp.use_extra_bufts=false;
    mp.progress_callback=[](float,void*){return true;};
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model, "model");
    auto * vocab=llama_model_get_vocab(model);
    const int nv=llama_vocab_n_tokens(vocab);
    require(nv==202048, "vocabulary");
    std::vector<std::vector<llama_token>> documents;
    const int prefix=batch;
    for (int i=0; i<records; ++i) {
        documents.push_back(read_doc(f,vocab));
        require(int(documents.back().size())>=prefix+continuation, "short sample");
    }
    require(f.peek()==EOF, "input trailer");
    std::fprintf(stderr,"Common prompt %d tokens, continuation %d, verification width %d\n",
                 prefix,continuation,verify);
    auto cp=llama_context_default_params();
    cp.n_ctx=8192;
    cp.n_batch=cp.n_ubatch=batch;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=verify;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx)==8192, "context");
    std::puts("doc,token_hash,pos,label,top,rank,nll,p_top,top_margin");
    for (int i=lo; i<hi; ++i) run(ctx,prefix,nv,i,documents[i]);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "q8_quality: %s\n",e.what());
    return 1;
}
