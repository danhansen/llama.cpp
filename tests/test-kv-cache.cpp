#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include <cstdlib>
#include "llama-model.h"
#include "llama-text-hint.h"
#include "models/qwen4exp-ple.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

// A single client can verify branches in a shared rolling window. Keep the
// prefix of every allocated branch current, including temporarily idle ones.
// Check the logical visible keys after the ring wraps and a new branch wins.
static void test_shared_window() {
    constexpr int window = 128;
    constexpr int capacity = 256;
    constexpr int leaves = 12;
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);
    llama_kv_cache cache(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, capacity, leaves, window, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);

    llama_seq_id seq[leaves];
    std::iota(seq, seq + leaves, 0);
    std::vector<uint32_t> committed;
    ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
    llm_attn_mask mask;
    mask.raw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, capacity, leaves + 1);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf);

    for (int step = 0; step < 700; ++step) {
        const llama_pos start = (llama_pos) committed.size();
        // Some leaves go unused for longer than a complete cache rotation.
        const int active = step < 96 || step >= 500 ? leaves : (step%5 == 0 ? 1 : 2);
        for (int i = 1; i < leaves; ++i) {
            cache.seq_cp(0, i, cache.seq_pos_max(i) + 1, start);
        }

        llama_pos      pos[leaves + 1] = { start };
        int32_t        count[leaves + 1] = { active };
        llama_seq_id * ids[leaves + 1] = { seq };
        for (int i = 1; i <= active; ++i) {
            pos[i]   = start + 1;
            count[i] = 1;
            ids[i]   = seq + i - 1;
        }

        llama_ubatch ub = {};
        ub.n_tokens = ub.n_seq_tokens = active + 1;
        ub.n_seqs   = ub.n_seqs_unq   = active;
        ub.n_pos      = 1;
        ub.pos        = pos;
        ub.n_seq_id   = count;
        ub.seq_id     = ids;
        ub.seq_id_unq = seq;

        const auto slot = cache.find_slot(ub, false);
        GGML_ASSERT(!slot.empty());
        cache.apply_ubatch(slot, ub);
        const auto & columns = slot.idxs[0];
        cache.set_input_attn_mask(mask, &ub, true);
        const auto * data = static_cast<const float *>(mask.raw->data);
        for (int i = 0; i <= active; ++i) {
            std::vector<float> expected(capacity, -std::numeric_limits<float>::infinity());
            for (int p = std::max(0, pos[i] - window + 1); p < start; ++p) {
                expected[committed[p]] = 0.0f;
            }
            expected[columns[0]] = 0.0f;
            expected[columns[i]] = 0.0f;
            GGML_ASSERT(std::equal(expected.begin(), expected.end(), data + i*capacity));
        }

        const int chosen = step%active;
        const bool keep_child = step%3 != 0;
        const llama_pos end = start + 1 + keep_child;
        GGML_ASSERT(cache.seq_rm(0, chosen == 0 ? end : start, -1));
        if (chosen != 0) {
            cache.seq_cp(chosen, 0, start, end);
        }
        for (int i = 1; i < active; ++i) {
            GGML_ASSERT(cache.seq_rm(i, start, -1));
        }
        committed.push_back(columns[0]);
        if (keep_child) {
            committed.push_back(columns[chosen + 1]);
        }
        GGML_ASSERT(cache.seq_pos_max(0) == end - 1);
    }
}

// Compare every column to a scalar mask as a long prompt wraps and
// fragments. A sequence may share cells and a slice may reorder columns.
static void test_prompt_masks(int window, ggml_type type, bool sliced) {
    constexpr int width = 256;
    constexpr int batch = 64;
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);
    const auto swa = window ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE;
    llama_kv_cache cache(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, width, 2, window, swa, nullptr, nullptr, nullptr, nullptr);
    ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
    llm_attn_mask mask;
    mask.n_kv = width;
    mask.raw = ggml_new_tensor_2d(ctx.get(), type, width, batch);
    if (sliced) {
        mask.rows = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, width, 1);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf);

    llama_seq_id seq = 0;
    std::vector<llama_pos> pos(batch), at(width, -1);
    std::vector<llama_seq_id *> ids(batch, &seq);
    std::vector<int32_t> counts(batch, 1);
    llama_ubatch ub = {};
    ub.n_tokens = ub.n_seq_tokens = batch;
    ub.n_seqs   = ub.n_seqs_unq   = 1;
    ub.n_pos      = 1;
    ub.pos        = pos.data();
    ub.n_seq_id   = counts.data();
    ub.seq_id     = ids.data();
    ub.seq_id_unq = &seq;
    for (int step = 0; step < (window ? 10 : 4); ++step) {
        std::iota(pos.begin(), pos.end(), step*batch);
        const auto slot = cache.find_slot(ub, false);
        GGML_ASSERT(!slot.empty());
        cache.apply_ubatch(slot, ub);
        for (int i = 0; i < batch; ++i) {
            at[slot.idxs[0][i]] = pos[i];
        }
        cache.seq_cp(0, 1, pos[0], pos[0] + 12);
        // Dense rows first, a hole shared with another sequence, then
        // enough gaps to force the scalar fallback. Include a dense wrap.
        const int holes = step == (window ? 7 : 2) ? 15 : (step == 1 ? 1 : 0);
        for (int i = 3; i <= 3*holes; i += 3) {
            GGML_ASSERT(cache.seq_rm(0, pos[i], pos[i] + 1));
            at[slot.idxs[0][i]] = -1;
        }
        cache.set_input_attn_mask(mask, &ub, true);
        const auto * rows = sliced ? static_cast<const int32_t *>(mask.rows->data) : nullptr;
        for (int i = 0; i < batch; ++i) {
            for (int j = 0; j < width; ++j) {
                const int c = rows ? rows[j] : j;
                const int p = c < 0 ? -1 : at.at(c);
                const bool keep = p >= 0 && p <= pos[i] && (!window || pos[i] - p < window);
                const float expected = keep ? 0.0f : -std::numeric_limits<float>::infinity();
                GGML_ASSERT(ggml_get_f32_1d(mask.raw, i*width + j) == expected);
            }
        }
        GGML_ASSERT(cache.seq_rm(1, -1, -1));
    }
}

// Exercise the public cache constructors with an interleaved pattern.
static void test_rolling_storage() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 4);
    auto & hp = model->hparams;
    hp.n_embd_head_k_full = hp.n_embd_head_k_swa = 128;
    hp.n_embd_head_v_full = hp.n_embd_head_v_swa = 128;
    hp.n_swa = 128;
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hp.set_swa_pattern(4);
    const char * env = std::getenv("LLAMA_SWA_CACHE_F16");
    const bool mixed = env && std::string(env) == "1";
    for (ggml_type type : { GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32 }) {
        llama_kv_cache_iswa kv(*model, false, type, type, false, false, false, true,
                1024, 1, 128, nullptr, nullptr, nullptr, nullptr);
        const auto global = kv.get_base();
        const auto local = kv.get_swa();
        const ggml_type expected = mixed && ggml_is_quantized(type) ? GGML_TYPE_F16 : type;
        GGML_ASSERT(global->type_k() == type && global->type_v() == type);
        GGML_ASSERT(local->type_k() == expected && local->type_v() == expected);
        GGML_ASSERT(global->get_size() == 1024 && local->get_size() == 256);
        GGML_ASSERT(global->get_layer_ids() == std::vector<uint32_t>({3}));
        GGML_ASSERT(local->get_layer_ids() == std::vector<uint32_t>({0, 1, 2}));
    }
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    {
        // Physical cell order is not position order. Include duplicate
        // positions, shared cells, complete words, holes and a partial tail.
        llama_kv_cells cells;
        cells.resize(259);
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (i >= 128 && i < 192) {
                continue;
            }
            cells.pos_set(i, (i*17 % 259)/2);
            cells.seq_add(i, 0);
            if (i < 64 || i % 3 == 0) {
                cells.seq_add(i, 1);
            }
        }
        auto check = [&](llama_seq_id seq, llama_pos p, uint32_t n, bool expected) {
            std::vector<uint16_t> row(n + 1, 42);
            GGML_ASSERT(cells.try_fill_causal_mask<uint16_t>(seq, p, n, row.data(), 0, 0xfc00) == expected);
            for (uint32_t i = 0; i < n; ++i) {
                const bool keep = !cells.is_empty(i) && cells.seq_has(i, seq) && cells.pos_get(i) <= p;
                GGML_ASSERT(row[i] == (expected ? (keep ? 0 : 0xfc00) : 42));
            }
            GGML_ASSERT(row.back() == 42);
        };
        for (auto n : { 63u, 64u, 65u, 128u, 193u, 258u, 259u }) {
            check(0, 129, n, true);
            check(0, 113, n, true);
            check(1, 110, n, true);
            check(0,   0, n, false);
            check(2, 128, n, false);
        }
        const auto saved = cells.cp(0, 66);
        cells.seq_rm(0, 115, 130);
        check(0, 103, 259, true);
        check(1, 120, 259, true);
        cells.set(0, saved);
        check(0, 113, 259, true);
        cells.reset();
        check(0, 113, 259, true);
    }

    llama_backend_init();
    test_shared_window();
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        for (bool sliced : { false, true }) {
            test_prompt_masks(0, type, sliced);
            test_prompt_masks(128, type, sliced);
        }
    }
    test_rolling_storage();

    {
        // Two heads per n-gram, with 64-bit multipliers that wrap on multiplication.
        llama_hparams hp = {};
        hp.ple_ngram_size = 4;
        hp.ple_heads_per_ngram = 2;
        hp.ple_n_heads = 6;
        hp.ple_eos_token_id = 42;
        hp.ple_head_vocab_sizes = {7, 11, 13, 17, 19, 23};
        hp.ple_head_offsets = {0, 7, 18, 31, 48, 67};
        hp.ple_layer_multipliers = {0xf000000000000067ULL, 0x400000001dULL, 0x33000000001ULL, 0x700000000000023ULL};

        auto check = [&](llama_token token, std::array<llama_token, 3> prev, std::array<int32_t, 6> expected) {
            std::array<int32_t, 6> rows;
            qwen4exp_ple_rows(hp, token, prev.data(), rows.data());
            GGML_ASSERT(rows == expected);
        };
        check(18, {5, 9, 3},                {5, 13, 22, 39, 52, 70});
        check(18, {5, 42, 3},               {5, 13, 30, 35, 49, 75});
        check(18, {5, LLAMA_TOKEN_NULL, 3}, {5, 13, 30, 35, 49, 75});
        check(42, {5, 9, 3},                {0, 16, 27, 42, 64, 71});
    }

    {
        // Only the lazily mapped table can benefit from prompt lookahead.
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        init_model(*model, 1);
        auto & hp = model->hparams;
        hp.ple_ngram_size = 3;
        hp.ple_n_heads = 2;
        hp.ple_heads_per_ngram = 1;
        hp.ple_head_vocab_sizes = {7, 11};
        hp.ple_head_offsets = {0, 7};
        hp.ple_layer_multipliers = {17, 47, 71};

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
        auto * table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 18);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buffer);
        ggml_backend_buffer_clear(buffer.get(), 0);
        GGML_ASSERT(!sm72_can_hint_text(model.get()));
        model->per_layer_tok_embd = table;
        GGML_ASSERT(!sm72_can_hint_text(model.get()));
        model->can_prefetch.insert(table);
        GGML_ASSERT(sm72_can_hint_text(model.get()));
        const llama_token text[] = {1, 2, 3, 4};
        GGML_ASSERT(sm72_hint_text(model.get(), text, 4, 1) == 0);
        GGML_ASSERT(sm72_hint_text(model.get(), text, 4, 2) == 4);
        hp.ple_head_offsets[1] = 8;
        GGML_ASSERT(!sm72_can_hint_text(model.get()));
        hp.ple_head_offsets[1] = 7;
        model->can_prefetch.clear();
        GGML_ASSERT(sm72_hint_text(model.get(), text, 4, 2) == 0);
    }

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // A shifted position plus the mask reuse margin can exceed INT32_MAX.
    // Both the scalar fallback and the membership bits must expose each new key.
    for (uint32_t capacity : { 64u, 4096u }) {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, capacity, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        llama_seq_id   seq = 0;
        llama_seq_id * ids[] = { &seq, &seq, &seq };
        int32_t        counts[] = { 1, 1, 1 };
        llama_pos      pos[] = { 0, 1, 2 };
        llama_ubatch ubatch = {};
        ubatch.n_tokens = ubatch.n_seq_tokens = 3;
        ubatch.n_seqs   = ubatch.n_seqs_unq   = 1;
        ubatch.n_pos      = 1;
        ubatch.pos        = pos;
        ubatch.n_seq_id   = counts;
        ubatch.seq_id     = ids;
        ubatch.seq_id_unq = &seq;

        const auto slot = kv.find_slot(ubatch, false);
        GGML_ASSERT(!slot.empty());
        kv.apply_ubatch(slot, ubatch);
        const llama_pos shift = std::numeric_limits<llama_pos>::max() - 3;
        kv.seq_add(seq, -1, -1, shift);
        for (auto & p : pos) {
            p += shift;
        }

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
        llm_attn_mask mask;
        mask.n_kv = capacity;
        mask.raw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, capacity, ubatch.n_tokens);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf);
        kv.set_input_attn_mask(mask, &ubatch, true);
        const auto * data = static_cast<const float *>(mask.raw->data);
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (uint32_t j = 0; j < ubatch.n_tokens; ++j) {
                GGML_ASSERT(data[i*capacity + slot.idxs[0][j]] == (j <= i ? 0.f : -std::numeric_limits<float>::infinity()));
            }
        }
    }

    // Sequence removal and same-stream copies use [p0, p1). A negative bound is open.
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // Copy the prefix and then only its extension. Include every cell
        // at a repeated position, even if the new cells wrap to lower indices.
        GGML_ASSERT(kv.seq_rm(1, -1, -1));
        const auto & cells = kv.get_cells(0);
        kv.seq_cp(0, 1, -1, 5);
        GGML_ASSERT(cells.seq_n_cells(1) == 3);
        const auto first = add(0, 5, 1);
        const auto other = add(0, 5, 1);
        const auto last  = add(0, 6, 1);
        kv.seq_cp(0, 1, 5, 5);
        GGML_ASSERT(cells.seq_n_cells(1) == 3);
        kv.seq_cp(0, 1, 5, 6);
        GGML_ASSERT(cells.seq_n_cells(1) == 5);
        GGML_ASSERT(cells.seq_has(first, 1) && cells.seq_has(other, 1) && !cells.seq_has(last, 1));

        // Repeating a copy over an existing prefix must be idempotent.
        kv.seq_cp(0, 1, -1, -1);
        kv.seq_cp(1, 1, -1, -1);
        GGML_ASSERT(cells.seq_pos_get(1) == cells.seq_pos_get(0));
        GGML_ASSERT(cells.seq_has(last, 1));
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);
        GGML_ASSERT(!cells.seq_has(first, 0) && !cells.seq_has(other, 0));
        GGML_ASSERT(cells.seq_has(first, 1) && cells.seq_has(other, 1));
        GGML_ASSERT(kv.seq_rm(1, 5, 6));
        GGML_ASSERT(cells.seq_n_cells(1) == 4 && cells.seq_has(last, 1));

        // Fill a hole before the last position, then copy from an empty source.
        const auto middle = add(0, 5, 1);
        kv.seq_cp(0, 1, 5, 6);
        GGML_ASSERT(cells.seq_n_cells(1) == 5 && cells.seq_has(middle, 1) && cells.seq_has(last, 1));
        GGML_ASSERT(kv.seq_rm(0, -1, -1));
        kv.seq_cp(0, 1, -1, -1);
        GGML_ASSERT(cells.seq_n_cells(1) == 5 && kv.seq_pos_max(1) == 6);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
