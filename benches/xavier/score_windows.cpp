// Score the second half of each fixed 2048-token input on the same model.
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
constexpr int width = 2048;
constexpr int begin = width/2;
constexpr int cut = 1373;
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
    require(n >= width+1 && n <= int(v.size()), "too few tokens");
    v.resize(width+1);
    return v;
}

void run(llama_context * ctx, int batch_size, int nv, int id, std::vector<llama_token> & tokens) {
    const bool probe = id < 2;
    uint64_t hash = 14695981039346656037ULL;
    for (int t : tokens) {
        require(t >= 0 && t < nv, "token ID");
        hash = (hash ^ uint32_t(t)) * 1099511628211ULL;
    }
    auto * mem = llama_get_memory(ctx);
    auto * batch = llama_batch_ext_init(ctx);
    require(batch, "batch allocation");
    std::vector<float> saved(probe ? size_t(cut-1-begin)*nv : 0);
    std::vector<row> rows(width-begin);
    for (int trial = 0; trial <= int(probe); ++trial) {
        if (trial) {
            // Perturb every future token, leaving the tested inputs and labels fixed.
            for (int i = cut; i < width; ++i) tokens[i] = (tokens[i]+17) % nv;
        }
        llama_memory_clear(mem, false);
        int count = 0;
        for (int start = 0; start < width; start += batch_size) {
            const int end = start + batch_size;
            const int outputs = std::max(0, end-std::max(begin,start));
            llama_batch_ext_clear(batch);
            for (llama_pos p = start; p < end; ++p) {
                const int i = llama_batch_ext_add_token(batch, 0, tokens[p]);
                require(i >= 0 && llama_batch_ext_set_pos(batch,i,&p) &&
                        llama_batch_ext_set_output_logits(batch,i,p >= begin), "input flags");
            }
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0, "forward pass");
            llama_synchronize(ctx);
            require(llama_memory_seq_pos_max(mem,0)==end-1, "context depth");
            std::vector<const float *> logits(outputs);
            for (int i = 0; i < outputs; ++i) {
                logits[i] = llama_get_logits_ith(ctx, i-outputs);
                require(logits[i], "missing logits");
                if (probe && begin+count+i+1 < cut) {
                    float * dst = saved.data()+size_t(count+i)*nv;
                    if (!trial) std::memcpy(dst, logits[i], nv*sizeof(float));
                    else require(std::memcmp(dst, logits[i], nv*sizeof(float))==0, "future tokens changed prefix");
                }
            }
            if (!trial) {
#pragma omp parallel for schedule(static) num_threads(4)
                for (int i = 0; i < outputs; ++i) {
                    rows[count+i] = score(logits[i], nv, tokens[begin+count+i+1]);
                }
            }
            count += outputs;
        }
        require(count==width-begin, "missing predictions");
    }
    if (probe) std::fprintf(stderr, "Causality check %d passed for %zu raw FP32 logits\n", id, saved.size());
    for (int i = 0; i < width-begin; ++i) {
        const row & x = rows[i];
        require(x.nll >= 0 && std::isfinite(x.nll) && x.p_top > 0 && x.p_top <= 1 &&
                x.gap >= 0 && std::isfinite(x.gap), "invalid score");
        const int pos = begin+i+1;
        std::printf("%d,%016llx,%d,%d,%d,%d,%.10g,%.10g,%.10g\n", id,
                    (unsigned long long)hash, pos, tokens[pos], x.top, x.rank, x.nll, x.p_top, x.gap);
    }
    std::fflush(stdout);
    llama_batch_ext_free(batch);
}
}

int main(int argc, char ** argv) try {
    require(argc==6, "score_windows MODEL INPUT BATCH START STOP");
    const int batch = std::stoi(argv[3]), lo = std::stoi(argv[4]), hi = std::stoi(argv[5]);
    require((batch==512 || batch==width) && lo>=0 && lo<hi && hi<=records, "request");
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
    mp.progress_callback=[](float,void*){return true;};
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model, "model");
    auto * vocab=llama_model_get_vocab(model);
    const int nv=llama_vocab_n_tokens(vocab);
    require(nv>1, "vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=32768;
    cp.n_batch=cp.n_ubatch=batch;
    cp.n_outputs_max=cp.n_outputs_max_per_seq=std::min(batch, width-begin);
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx)==32768, "context");
    std::puts("doc,token_hash,pos,label,top,rank,nll,p_top,top_margin");
    for (int i=0; i<records; ++i) {
        auto tokens=read_doc(f,vocab);
        if (i>=lo && i<hi) run(ctx,batch,nv,i,tokens);
    }
    require(f.peek()==EOF, "input trailer");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "score_windows: %s\n",e.what());
    return 1;
}
