// Graph shapes and logits for a unified target verifier. No external model required.
#include "llama-graph.h"
#include "llama-feature-view.h"
#include "llama-logit-cap.h"
#include "llama-greedy.h"
#include "models/qwen4exp-mtp.h"

#include "llama-cpp.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

static void test_deferred_cap() {
    ggml_context_ptr ctx(ggml_init({ 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true }));
    auto * c = ctx.get();
    auto * gf = ggml_new_graph_custom(c, 32, false);
    auto * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8, 64);
    auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8, 3);
    auto * raw = ggml_mul_mat(c, w, x);
    auto * scaled = ggml_scale(c, raw, 0.25f);
    auto * inner = ggml_scale(c, scaled, 0.05f);
    auto * scores = ggml_scale(c, ggml_tanh(c, inner), 20.0f);
    ggml_backend_logit_cap op{};
    GGML_ASSERT(llama_defer_logit_cap(gf, scores, op) == raw);
    GGML_ASSERT(op.multiplier == 0.25f && op.inverse_cap == 0.05f && op.cap == 20.0f);
    auto reject = [&](ggml_tensor * t) {
        ggml_backend_logit_cap empty{};
        GGML_ASSERT(!llama_defer_logit_cap(gf, t, empty));
        GGML_ASSERT(!empty.cap && !empty.inverse_cap && !empty.multiplier);
    };
    auto cap = [&](ggml_tensor * v) { return ggml_scale(c, ggml_tanh(c, v), 20.0f); };
    reject(nullptr);
    reject(raw);
    reject(cap(scaled));
    reject(cap(ggml_scale_bias(c, scaled, 0.05f, 0.25f)));
    reject(cap(ggml_scale(c, scaled, -0.05f)));
    reject(cap(ggml_scale(c, scaled, INFINITY)));
    reject(cap(ggml_scale(c, scaled, NAN)));
    reject(cap(ggml_scale(c, scaled, 0.0f)));
    reject(cap(ggml_scale_inplace(c, scaled, 0.05f)));
    reject(ggml_scale(c, ggml_silu(c, inner), 20.0f));
    reject(ggml_scale_inplace(c, ggml_tanh(c, inner), 20.0f));
    ggml_build_forward_expand(gf, scaled);
    reject(scores);
}

// Compare changing path masks to a context which has to rebuild its graph
// after every width change. Both contexts use the same in-memory weights.
static void compare_logits(bool swa_full) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "muse-glimmer");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta.get(), "muse-glimmer.vocab_size", 64);
    gguf_set_val_u32(meta.get(), "muse-glimmer.context_length", 1024);
    gguf_set_val_u32(meta.get(), "muse-glimmer.embedding_length", 32);
    gguf_set_val_u32(meta.get(), "muse-glimmer.feed_forward_length", 64);
    gguf_set_val_u32(meta.get(), "muse-glimmer.block_count", 4);
    gguf_set_val_u32(meta.get(), "muse-glimmer.attention.head_count", 1);
    gguf_set_val_u32(meta.get(), "muse-glimmer.attention.sliding_window", 32);
    gguf_set_val_f32(meta.get(), "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(meta.get(), "muse-glimmer.logit_scale", 0.75f);
    gguf_set_val_f32(meta.get(), "muse-glimmer.final_logit_softcapping", 2.0f);
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = devices;
    uint32_t rng = 42;
    auto fill = [](ggml_tensor * t, void * arg) {
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        uint32_t & state = *static_cast<uint32_t *>(arg);
        std::vector<float> data(ggml_nelements(t));
        for (float & v : data) {
            state = 1664525u*state + 1013904223u;
            v = ggml_is_vector(t) ? 1.f : (int(state >> 24) - 128)/512.f;
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    };
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill, &rng, mp));
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_seq_max = 12;
    cp.n_batch = cp.n_ubatch = llama_greedy_path::limit;
    cp.n_outputs_max = cp.n_batch;
    cp.n_outputs_max_per_seq = 16;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.kv_unified = true;
    cp.swa_full = swa_full;
    cp.no_perf = false;
    llama_context_ptr cached(llama_init_from_model(model.get(), cp));
    llama_context_ptr rebuilt(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(cached && rebuilt);
    llama_set_embeddings_layer_inp(cached.get(), 1, true);
    llama_set_embeddings_layer_inp_dev(cached.get(), true);

    const char * env = std::getenv("LLAMA_GRAPH_REUSE_DISABLE");
    const bool disabled = env && std::atoi(env) != 0;
    llama_pos start = 0;
    const int paths[] = { 1, 3, 12, 2, 9, 5, 8, 4, 7, 6, 10, 11 };
    // First exercise the same width across a cache padding boundary.
    // Then change width and repeat it with different branch memberships.
    constexpr int widths[] = {8, 12, 20, 24, 28, 32, 48, 64};
    constexpr int fixed = 72;
    constexpr int passes = fixed + 2*(sizeof(widths)/sizeof(widths[0]));
    for (int pass = 0; pass < passes; ++pass) {
        const int rows = pass < fixed ? 16 : widths[(pass-fixed)/2];
        const int count = pass < fixed ? paths[pass % 12] : 6 + pass%2;
        const auto reused_before = llama_perf_context(cached.get()).n_reused;
        for (auto * ctx : { cached.get(), rebuilt.get() }) {
            const auto mem = llama_get_memory(ctx);
            for (int i = 1; i < count; ++i) {
                llama_memory_seq_cp(mem, 0, i, 0, start);
            }
            llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
            for (int j = 0; j < rows; ++j) {
                const int seq = j == 0 ? 0 : (j-1)%count;
                const llama_pos pos = start + (j == 0 ? 0 : (j-1)/count + 1);
                GGML_ASSERT(llama_batch_ext_add_token(batch.get(), seq, (pass*7 + j)%64) == j);
                if (j == 0) {
                    for (int i = 1; i < count; ++i) {
                        GGML_ASSERT(llama_batch_ext_add_seq(batch.get(), j, i));
                    }
                }
                GGML_ASSERT(llama_batch_ext_set_pos(batch.get(), j, &pos));
                GGML_ASSERT(llama_batch_ext_set_output_logits(batch.get(), j, true));
            }
            // Alternate the cap request between contexts. CPU has no
            // procedure, so the cached graph must still hit on every
            // eligible pass and all scores must match ordinary decoding.
            if (ctx == (pass % 2 == 0 ? rebuilt.get() : cached.get())) {
                llama_greedy_path path{};
                path.rows = rows;
                path.defer_cap = true;
                path.cooperative = pass % 4 == 0;
                for (int j = 0; j < path.rows; ++j) {
                    path.parent[j] = j > count ? j-count : (j ? 0 : -1);
                    path.token[j] = (pass*7 + j)%64;
                }
                GGML_ASSERT(llama_decode_greedy_path_v2(ctx, batch.get(), &path) == 0);
                GGML_ASSERT(!path.count && !path.submitted);
            } else {
                GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            }
        }
        for (int j = 0; j < rows; ++j) {
            const auto * a = llama_get_logits_ith(cached.get(), j);
            const auto * b = llama_get_logits_ith(rebuilt.get(), j);
            GGML_ASSERT(a && b);
            for (int v = 0; v < 64; ++v) {
                GGML_ASSERT(std::isfinite(a[v]) && a[v] == b[v]);
            }
            GGML_ASSERT(a[0] != a[1]);
        }
        for (auto * ctx : { cached.get(), rebuilt.get() }) {
            const auto mem = llama_get_memory(ctx);
            for (int i = 1; i < count; ++i) {
                GGML_ASSERT(llama_memory_seq_rm(mem, i, -1, -1));
            }
        }
        // Initially both masks keep the same padded size. Later, changes
        // in KV length or the row-selection layout must still reject reuse.
        if (pass < 24) {
            GGML_ASSERT(llama_perf_context(cached.get()).n_reused == (disabled ? 0 : pass));
        }
        start = llama_memory_seq_pos_max(llama_get_memory(cached.get()), 0) + 1;
        GGML_ASSERT(start == llama_memory_seq_pos_max(llama_get_memory(rebuilt.get()), 0) + 1);
        if (pass >= fixed && pass % 2 == 0) {
            GGML_ASSERT(llama_perf_context(cached.get()).n_reused == reused_before);
        }
        if (pass+1 == fixed) {
            GGML_ASSERT(start > 256);
            GGML_ASSERT(llama_perf_context(cached.get()).n_reused < fixed-1);
        }
    }
    GGML_ASSERT(llama_perf_context(rebuilt.get()).n_reused == 0);
}


static void test_feature_view() {
    const ggml_init_params init = { ggml_tensor_overhead()*3, nullptr, true };
    ggml_context_ptr ctx(ggml_init(init));
    GGML_ASSERT(ctx);
    llm_graph_params p = {};
    p.layer_inp_src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 16);
    auto & b = p.ubatch;
    b.n_tokens = 16;
    b.data = std::make_shared<llama_ubatch::data_t>();
    int32_t indices[16] = {};
    b.embd_row = indices;
    llm_graph_input_feature_view input(p.layer_inp_src, 16);
    for (int i = 0; i < 16; ++i) {
        indices[i] = i;
    }
    GGML_ASSERT(!input.can_reuse(p));
    b.data->batch_idxs.resize(16);
    GGML_ASSERT(input.can_reuse(p));
    input.set_input(&b);
    // Reuse of the same descriptor after reallocating the feature buffer
    // must invalidate the old view, even if both layouts are contiguous.
    const auto original = *p.layer_inp_src;
    float replacement[16*64] = {};
    p.layer_inp_src->data = replacement;
    GGML_ASSERT(!input.can_reuse(p));
    *p.layer_inp_src = original;
    p.layer_inp_src->ne[0] /= 2;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        p.layer_inp_src->nb[d] /= 2;
    }
    GGML_ASSERT(ggml_is_contiguous(p.layer_inp_src));
    GGML_ASSERT(!input.can_reuse(p));
    *p.layer_inp_src = original;
    GGML_ASSERT(input.can_reuse(p));
    for (int i = 0; i < 16; ++i) {
        for (int j : {-1,0,1,15,16}) {
            indices[i] = j;
            GGML_ASSERT(input.can_reuse(p) == (i == j));
        }
        indices[i] = i;
    }
    b.n_tokens = 8;
    b.data->batch_idxs.resize(8);
    GGML_ASSERT(!input.can_reuse(p));
    GGML_ASSERT(llm_graph_input_feature_view::ordered(b, p.layer_inp_src));
    b.n_tokens = 16;
    b.data->batch_idxs.resize(16);
    p.layer_inp_src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 16);
    GGML_ASSERT(!input.can_reuse(p));
    p.layer_inp_src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 8);
    GGML_ASSERT(!llm_graph_input_feature_view::ordered(b, p.layer_inp_src));
}

static void test_qwen4exp_mtp() {
    namespace mtp = qwen4exp_mtp;

    GGML_ASSERT(mtp::parse(nullptr) == 0);
    for (const char * value : { "", "0", "4095", "-4096", "4097", "65536x", " 4096", "248320", "99999999999999" }) {
        GGML_ASSERT(mtp::parse(value) == 0);
    }
    for (const char * value : { "4096", "65536", "131072", "248064" }) {
        GGML_ASSERT(mtp::parse(value) == std::atoi(value));
    }
    std::vector<llama_token> previous = { -1, mtp::ordinary_end, mtp::vocab - 1, mtp::vocab };
    previous.insert(previous.end(), 7, 42);
    GGML_ASSERT(mtp::select(previous, 65536) == mtp::vocab);
    previous.push_back(42);
    GGML_ASSERT(mtp::select(previous, 65536) == 65536);
    previous.insert(previous.end(), 3, mtp::first_band);
    GGML_ASSERT(mtp::select(previous, 65536) == 65536);
    previous.push_back(mtp::first_band);
    GGML_ASSERT(mtp::select(previous, 65536) == mtp::second_band);
    GGML_ASSERT(mtp::select(previous, 196608) == 196608);
    previous.insert(previous.end(), 2, mtp::second_band);
    GGML_ASSERT(mtp::select(previous, 65536) == mtp::second_band);
    previous.push_back(mtp::second_band);
    GGML_ASSERT(mtp::select(previous, 65536) == mtp::vocab);

    ggml_context_ptr ctx(ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true }));
    for (const int width : { 1024, 2048, 3072 }) {
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 1);
        for (auto type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            auto * w = ggml_new_tensor_2d(ctx.get(), type, width, mtp::vocab);
            GGML_ASSERT(mtp::eligible(w, input, false, false));
            GGML_ASSERT(!mtp::eligible(w, input, true, false));
            GGML_ASSERT(!mtp::eligible(w, input, false, true));
            auto * prefix = ggml_view_2d(ctx.get(), w, width, 65536, w->nb[1], 0);
            GGML_ASSERT(!mtp::eligible(prefix, input, false, false));
            GGML_ASSERT(ggml_nbytes(prefix) == 65536 * w->nb[1]);
            auto * many = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 2);
            GGML_ASSERT(!mtp::eligible(w, many, false, false));
        }
        auto * half = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, mtp::vocab);
        GGML_ASSERT(!mtp::eligible(half, input, false, false));
    }
}

int main() {
    test_qwen4exp_mtp();
    test_feature_view();
    llama_token tokens[16] = {};
    ggml_tensor features = {};
    llm_graph_params p = {};
    p.gtype = LLM_GRAPH_TYPE_DEFAULT;
    p.cparams.kv_unified = true;
    p.cparams.causal_attn = true;
    p.cparams.embeddings_layer_inp_dev = true;
    p.cparams.n_seq_max = 12;
    p.layer_inp_dev = &features;
    p.n_outputs = 16;
    p.ubatch.n_tokens = 16;
    p.ubatch.n_seqs = 16;
    p.ubatch.n_pos = 1;
    p.ubatch.n_seq_tokens = 1;
    p.ubatch.token = tokens;

    for (uint32_t before = 1; before <= p.cparams.n_seq_max; ++before) {
        p.ubatch.n_seqs_unq = before;
        for (uint32_t after = 1; after <= p.cparams.n_seq_max; ++after) {
            auto other = p;
            other.ubatch.n_seqs_unq = after;
            GGML_ASSERT(p.allow_reuse(other) == (before == after));
            GGML_ASSERT(p.allow_reuse(other, true));
            if (before == after) {
                continue;
            }

            // Even with the annotation, retain the strict test whenever
            // one side is ineligible or another topology property changes.
            auto reject = [&](auto change) {
                auto q = other;
                change(q);
                GGML_ASSERT(!p.allow_reuse(q, true));
                GGML_ASSERT(!q.allow_reuse(p, true));
            };
            reject([](auto & q) { q.defer_logit_cap = true; });
            reject([](auto & q) { q.cparams.kv_unified = false; });
            reject([](auto & q) { q.cparams.causal_attn = false; });
            reject([](auto & q) { q.cparams.embeddings = true; });
            reject([](auto & q) { q.cparams.embeddings_nextn = true; });
            reject([](auto & q) { q.cparams.training = true; });
            reject([](auto & q) { q.cparams.embeddings_layer_inp_dev = false; });
            reject([](auto & q) { q.layer_inp_dev = nullptr; });
            reject([](auto & q) { q.samplers.emplace(0, nullptr); });
            reject([](auto & q) { q.ubatch.b_equal_seqs = 1; });
            reject([](auto & q) { q.ubatch.token = nullptr; });
            reject([](auto & q) { q.ubatch.n_seqs_unq = 0; });
            reject([](auto & q) { q.ubatch.n_seqs_unq = 13; });
            reject([](auto & q) { ++q.cparams.n_seq_max; });
            reject([](auto & q) { ++q.ubatch.n_pos; });
            reject([](auto & q) { ++q.ubatch.n_seq_tokens; });
            reject([](auto & q) { --q.ubatch.n_seqs; });
            reject([](auto & q) { --q.ubatch.n_tokens; });
            reject([](auto & q) { --q.n_outputs; });
            reject([](auto & q) { q.gtype = LLM_GRAPH_TYPE_ENCODER; });
        }
    }

    // The legacy equal-count rule must still work when both batches are
    // unrelated to verification. A model opt-in must never bypass pooling.
    p.ubatch.n_seqs_unq = 1;
    p.cparams.embeddings = true;
    GGML_ASSERT(p.allow_reuse(p, true));
    auto other = p;
    other.ubatch.n_seqs_unq = 2;
    GGML_ASSERT(!p.allow_reuse(other, true));
    test_deferred_cap();
    compare_logits(true);
    compare_logits(false);
    return 0;
}
