// Audit a greedy server trace using a target model alone.
// The prompt and every history are held fixed, even after a disagreement.
// Each input is a space-separated group of nonnegative integers:
// case_id prompt_count answer_count <prompt IDs> <streamed IDs including EOS>
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct example {
    int id, prompt, answer;
    std::vector<llama_token> tokens;
    uint64_t digest = 14695981039346656037ULL;

    void score(const float * logits, int nv, int position, int width) const {
        require(logits && position >= prompt && position < prompt + answer, "missing output");
        int best = 0;
        int next = tokens[position];
        int rank = 1;
        for (int i = 0; i < nv; ++i) {
            require(std::isfinite(logits[i]), "nonfinite logits");
            if (logits[i] > logits[best]) {
                best = i;
            }
            rank += logits[i] > logits[next];
        }
        double total = 0;
        for (int i = 0; i < nv; ++i) {
            total += std::exp(double(logits[i]) - logits[best]);
        }
        const double gap = double(logits[best]) - logits[next];
        std::printf("%d,%016llx,%d,%d,%d,%d,%d,%d,%d,%.10f,%.12g,%.12g\n",
                    id, (unsigned long long) digest, prompt, position - prompt, position,
                    width, next, best, rank, gap, 1.0 / total, std::exp(-gap) / total);
    }

    void run(llama_context * ctx, int nv, int limit, int width) const {
        auto * memory = llama_get_memory(ctx);
        auto * batch  = llama_batch_ext_init(ctx);
        require(memory && batch, "memory or batch");
        llama_memory_clear(memory, true);
        int pos = 0;
        // Consume up to the penultimate recorded token, predicting the last.
        const int stop = prompt + answer - 1;
        while (pos < stop) {
            const bool prefill = pos < prompt;
            const int count = prefill ? std::min(prompt - pos, limit) : std::min(stop - pos, width);
            llama_batch_ext_clear(batch);
            for (int j = 0; j < count; ++j) {
                llama_pos p = pos + j;
                const int index = llama_batch_ext_add_token(batch, 0, tokens[p]);
                const bool output = p + 1 >= prompt;
                require(index >= 0 && llama_batch_ext_set_pos(batch, index, &p) &&
                        llama_batch_ext_set_output_logits(batch, index, output), "batch row");
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode");
            llama_synchronize(ctx);
            pos += count;
            require(llama_memory_seq_pos_max(memory, 0) == pos - 1, "position");
            if (pos >= prompt) {
                const int outputs = prefill ? 1 : count;
                for (int j = -outputs; j < 0; ++j) {
                    score(llama_get_logits_ith(ctx, j), nv, pos + j + 1, count);
                }
            }
        }
        llama_batch_ext_free(batch);
        std::fflush(stdout);
        require(!std::ferror(stdout), "output");
    }
};

} // namespace

int main(int argc, char ** argv) try {
    require(argc == 5, "usage: replay_tokens MODEL BATCH WIDTH INPUT");
    const int limit = std::stoi(argv[2]);
    const int width = std::stoi(argv[3]);
    require(limit >= 16 && limit <= 32768 && width > 0 && width <= 16, "batch or width");
    std::ifstream input(argv[4]);
    require(input.good(), "input");

    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.progress_callback = [](float, void *) { return true; };
    auto * model = llama_model_load_from_file(argv[1], mp);
    require(model, "model");
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    cp.n_ctx = 32768;
    cp.n_batch = cp.n_ubatch = limit;
    cp.n_rs_seq = 0;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 16;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model, cp);
    require(ctx && llama_n_ctx(ctx) == cp.n_ctx && nv > 0, "context");

    std::puts("case,input_hash,prompt,step,position,width,observed,top1,rank,gap,p_top,p_observed");
    int last = -1;
    while ((input >> std::ws).peek() != std::char_traits<char>::eof()) {
        example x{};
        require(bool(input >> x.id >> x.prompt >> x.answer), "header");
        require(x.id > last && x.prompt > 0 && x.prompt < 32768 &&
                x.answer > 0 && x.answer <= 32768 - x.prompt, "invalid size or order");
        last = x.id;
        x.tokens.resize(x.prompt + x.answer);
        for (auto & t : x.tokens) {
            require((input >> t) && t >= 0 && t < nv, "vocabulary");
            x.digest = (x.digest ^ uint32_t(t)) * 1099511628211ULL;
        }
        x.run(ctx, nv, limit, width);
    }
    require(last >= 0 && input.eof() && !input.bad(), "incomplete input");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "replay_tokens: %s\n", e.what());
    return 1;
}
