// Fixed tokens, fixed positions. Measure the model only. Verify all returned
// logits, including the rejected part of each speculative batch.
#include "nsys_range.h"
#include <nvtx3/nvToolsExt.h>
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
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
using Clock = std::chrono::steady_clock;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

struct step {
    int count;
    int keep;
    const char * phase;
};

std::vector<step> schedule(const std::string & mode, int prompt) {
    std::vector<step> out{{prompt, prompt, "prefill"}};
    if (mode == "widths" || mode == "serial") {
        // Score the same continuation with all output rows, either in
        // short verification batches or a token at a time.
        for (int n=1; n<=16; ++n) {
            if (mode == "serial") {
                for (int j=0; j<n; ++j) out.push_back({1,1,"single"});
            } else {
                out.push_back({n,n,"verify"});
            }
        }
    } else if (mode == "rollback") {
        // Force all acceptance lengths, wrap the history repeatedly, then
        // cross a long batch with pending updates and resume verification.
        for (int repeat = 0; repeat < 2; ++repeat) {
            for (int k : {3, 1, 2, 3, 2, 1, 3, 3, 3}) out.push_back({3,k,"verify"});
            out.insert(out.end(), {{2,1,"pair"},{1,1,"single"},{2,2,"pair"},{3,1,"verify"},{37,37,"resume"}});
        }
        out.push_back({1,1,"single"});
    } else {
        require(mode == "direct" || mode == "mixed", "mode");
        if (mode == "mixed") {
            for (int i = 0; i < 6; ++i) out.push_back({3,3,"verify"});
        }
        for (int i = 0; i < (mode == "mixed" ? 8 : 40); ++i) out.push_back({1,1,"single"});
    }
    return out;
}

void record(const float * logits, int vocab, int next, const std::string & name,
            int rep, int pos, const step & s, int i, double us, std::ofstream & dump) {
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
    if (dump.is_open() && rep == 0) {
        dump.write(reinterpret_cast<const char *>(logits), size_t(vocab)*sizeof(float));
        require(dump.good(), "logit dump");
    }
    std::printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%016llx,%.9f,%.3f\n", name.c_str(), rep, pos, s.count,
                s.keep, i, vocab, next, best, (unsigned long long) digest, nll, us);
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 7 || argc == 8,
            "sequence_lab time|profile MODEL SOURCE direct|mixed|rollback|widths|serial PROMPT REPEATS [logits.f32]");
    const bool trace = std::string(argv[1]) == "profile";
    require(trace || std::string(argv[1]) == "time", "time or profile");
    const std::string mode = argv[4];
    const int prompt = std::stoi(argv[5]), reps = std::stoi(argv[6]);
    require(prompt >= 64 && prompt <= 2048 && reps > 0 && reps <= 99, "dimensions");
    const auto steps = schedule(mode,prompt);
    std::ifstream f(argv[3]);
    require(bool(f), "input text");
    const std::string source((std::istreambuf_iterator<char>(f)), {});
    std::ofstream dump;
    if (argc == 8) {
        dump.open(argv[7],std::ios::binary);
        require(dump.is_open(), "logits file");
    }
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
    require(length > prompt+256 && nv > 1, "short input");
    auto cp = llama_context_default_params();
    cp.n_ctx = 32768;
    cp.n_batch = cp.n_ubatch = prompt;
    cp.n_rs_seq = mode == "rollback" ? 2 : 0;
    const int max_outputs = mode == "widths" || mode == "serial" ? 16 : 3;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = max_outputs;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx) == cp.n_ctx, "context");
    auto * mem = llama_get_memory(ctx);
    auto * batch = llama_batch_ext_init(ctx);
    require(mem && batch, "batch");
    std::puts("phase,rep,pos,n,keep,index,vocab,next,top1,hash,nll,step_us");
    for (int rep = -1; rep < (trace ? 1 : reps); ++rep) {
        llama_memory_clear(mem,false);
        int pos = 0;
        if (trace && rep == 0) require(cudaProfilerStart() == cudaSuccess, "start profiler");
        int id = 0;
        for (const auto & s : steps) {
            const std::string name = std::string(s.phase) + "_" + std::to_string(id++);
            llama_batch_ext_clear(batch);
            for (int i = 0; i < s.count; ++i) {
                llama_pos p = pos+i;
                int index = llama_batch_ext_add_token(batch,0,tokens[p]);
                require(index >= 0 && llama_batch_ext_set_pos(batch,index,&p) &&
                        llama_batch_ext_set_output_logits(batch,index,s.count<=max_outputs || i==s.count-1), "batch");
            }
            if (trace && rep == 0) nvtxRangePushA(name.c_str());
            const auto start = Clock::now();
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0, "decode");
            llama_synchronize(ctx);
            const double us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if (trace && rep == 0) nvtxRangePop();
            require(llama_memory_seq_pos_max(mem,0) == pos+s.count-1, "position before rollback");
            if (rep >= 0) {
                for (int i = s.count<=max_outputs ? 0 : s.count-1; i < s.count; ++i) {
                    record(llama_get_logits_ith(ctx,i-s.count),nv,tokens[pos+i+1],name,
                           rep,pos,s,i,us,dump);
                }
            }
            pos += s.keep;
            if (s.keep < s.count) require(llama_memory_seq_rm(mem,0,pos,-1), "rollback");
            require(llama_memory_seq_pos_max(mem,0) == pos-1, "position after rollback");
        }
        if (trace && rep == 0) require(cudaProfilerStop() == cudaSuccess, "stop profiler");
        std::fflush(stdout);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "sequence_lab: %s\n",e.what());
    return 1;
}
