#include "sampling-unique.h"
#include "../src/llama-greedy.h"
#include "../tools/server/server-dflash-tree.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

static void test_unique_choice() {
    using namespace common_greedy;
    common_params_sampling p;
    p.temp = 0.0f;
    GGML_ASSERT(eligible(p));
    auto changed = p;
    changed.samplers.erase(changed.samplers.begin());
    GGML_ASSERT(!eligible(changed));
    changed = p;
    changed.logit_bias.push_back({ 1, 0.25f });
    GGML_ASSERT(!eligible(changed));
    p.penalty_repeat = 1.1f;
    GGML_ASSERT(!eligible(p));
    p.penalty_repeat = 1.0f;
    p.n_probs = 1;
    GGML_ASSERT(!eligible(p));
    for (int n : {1, 3, 4, 17, 202048}) {
        std::vector<float> a(n, -3.0f);
        for (int i : { 0, n/2, n-1 }) {
            for (float x : { -1.0f, 1.0f, 1234.5f }) {
                a[i] = x;
                GGML_ASSERT(unique_max(a.data(), n) == i);
                if (n > 1) {
                    a[(i+1)%n] = x;
                    GGML_ASSERT(unique_max(a.data(), n) == LLAMA_TOKEN_NULL);
                    a[(i+1)%n] = -3.0f;
                }
            }
            a[i] = -3.0f;
        }
    }
    for (float x : { INFINITY, -INFINITY, NAN }) {
        const float b[] = { 1.0f, x, 2.0f };
        GGML_ASSERT(unique_max(b, 3) == LLAMA_TOKEN_NULL);
    }
    for (int n : {1023, 1024, 1025, 2049, 4097}) {
        for (float best : { -1.f, 1.f }) {
            std::vector<float> values(n, -3.f);
            values[0] = best;
            values[1] = best;
            GGML_ASSERT(unique_max(values.data(), n) == LLAMA_TOKEN_NULL);
            values[1] = -3.f;
            values[n-2] = best;
            GGML_ASSERT(unique_max(values.data(), n) == LLAMA_TOKEN_NULL);
            values[n-1] = best + 0.5f;
            GGML_ASSERT(unique_max(values.data(), n) == n-1);
            values[0] = -INFINITY;
            GGML_ASSERT(unique_max(values.data(), n) == LLAMA_TOKEN_NULL);
        }
    }
    GGML_ASSERT(unique_max(nullptr, 0) == LLAMA_TOKEN_NULL);
    for (float tiny : { std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min() }) {
        const float d[] = { tiny, -1.f };
        GGML_ASSERT(unique_max(d, 2) == LLAMA_TOKEN_NULL);
    }
    const float zeros[] = { -0.0f, 0.0f, -1.0f };
    GGML_ASSERT(unique_max(zeros, 3) == LLAMA_TOKEN_NULL);
}

// A compact hit may use the whole initialized prefix as a direct view.
// A miss must follow the accepted branch even when gather was requested.
static void test_feature_indices() {
    server_dflash_tree verifier{};
    verifier.start = 119;
    verifier.width = 16;
    for (int rows : {8, 12, 16, 20, 24, 28, 32, 48, 64}) {
        verifier.verify_rows = rows;
        const std::vector<int> path = {0, 2, rows-1};
        server_greedy_path device{};
        device.result.rows = rows;
        device.result.gather = true;
        for (bool hit : {false, true}) {
            device.result.count = hit ? int(path.size()) : 0;
            common_batch inj;
            verifier.add_path_features(inj, path, device);
            GGML_ASSERT(inj.size() == verifier.width);
            for (int i = 0; i < inj.size(); ++i) {
                const auto & t = inj.tokens[i];
                const int original = i < int(path.size()) ? path[i] : 0;
                GGML_ASSERT(t.embd_row == (hit ? (i < rows ? i : 0) : original));
                GGML_ASSERT(t.pos[0] == verifier.start+i && t.seq_id == 0 && !t.output);
            }
        }
    }
}

// A smaller target retry may still fit the entire original linear batch.
// The compact table is single-use and there is no host lattice to rebuild it.
static void test_compact_retry(llama_context * ctx) {
    GGML_ASSERT(!llama_get_embeddings_nextn(ctx));
    server_dflash_tree verifier{};
    verifier.width = 3;
    verifier.verify_rows = verifier.width;
    verifier.top_k = 8;
    verifier.stride = 72;
    verifier.vocab = 64;
    verifier.leaves = 2;
    verifier.proposal.mode = 1;
    common_batch view(ctx);
    auto * proposal = verifier.proposal.request(3, 8, 2, 64, 1.0, 0.0, 3, 1, 2, 0);
    GGML_ASSERT(proposal);
    for (int i = 0; i < 3; ++i) {
        view.add(3+i, 1+i, 0, true);
        proposal->tree[i] = {3+i, i-1, i, 0, 0, 1, 3+i};
    }
    proposal->submitted = true;
    proposal->count = 3;
    GGML_ASSERT(proposal->valid());
    verifier.render(ctx, ctx, view);
    GGML_ASSERT(!verifier.active() && !proposal->count);
    for (bool released : { false, true }) {
        if (released) {
            verifier.release(ctx); // a branched failure clears its temporary sequences
        }
        verifier.render(ctx, ctx, view);
        GGML_ASSERT(!verifier.active() && view.size() == 3);
        for (int i = 0; i < 3; ++i) {
            GGML_ASSERT(view.tokens[i].id == 3+i && view.tokens[i].pos[0] == 1+i);
        }
    }
}

// Verify the same physical draft by host sampling and by following the
// device plan on the CPU. The output cap must not turn an interior EOG
// into a replay's trailing EOG, which can have a bonus prediction.
static void test_bounded_linear(llama_model * model, llama_context * ctx, common_params_sampling p) {
    const auto * vocab = llama_model_get_vocab(model);
    const llama_token end = llama_vocab_eos(vocab);
    GGML_ASSERT(end == 2 && llama_vocab_is_eog(vocab, end));
    auto test = [&](const llama_tokens & draft, const llama_tokens & predictions, const llama_tokens & expected) {
        common_batch batch(ctx);
        batch.add(3, 0, 0, true);
        std::vector<int> indices{0};
        for (llama_token t : draft) {
            const int i = int(indices.size());
            indices.push_back(i);
            batch.add(t, i, 0, true);
        }
        for (int limit : {-1, 0, 1, 2, 3, 4}) {
            const size_t n = limit < 0 ? expected.size() : std::min(size_t(limit), expected.size());
            common_sampler_ptr host(common_sampler_init(model, p));
            common_sampler_ptr other(common_sampler_init(model, p));
            for (auto * s : {host.get(), other.get()}) common_sampler_accept(s, 3, true);

            int calls = 0;
            const auto select = [&](int row) {
                GGML_ASSERT(row == calls);
                ++calls;
                return predictions.at(row);
            };
            const auto actual = common_sampler_accept_draft(host.get(), vocab, indices, draft, select, limit);
            GGML_ASSERT(actual == llama_tokens(expected.begin(), expected.begin()+n) && size_t(calls) == n);

            server_greedy_path device{};
            device.mode = 1;
            auto * path = device.prepare(ctx, other.get(), batch, draft, indices, {}, limit);
            if (limit == 0) {
                GGML_ASSERT(!path);
            } else {
                GGML_ASSERT(path);
                for (int i = 0; i < path->rows; ++i) {
                    if (i && (path->parent[i] < 0 || path->token[i] != predictions[i-1])) break;
                    path->accepted[path->count++] = { i, predictions.at(i) };
                }
                GGML_ASSERT(device.accept_linear(ctx, other.get(), draft, limit) == actual);
            }
            GGML_ASSERT(common_sampler_last(host.get()) == (n ? expected[n-1] : 3));
            GGML_ASSERT(common_sampler_prev_str(host.get(), ctx, 8) == common_sampler_prev_str(other.get(), ctx, 8));
        }
    };
    test({end, 5}, {end, 5, 6}, {end});
    test({4, end, 5}, {4, end, 5, 6}, {4, end});
    test({end}, {end, 6}, {end, 6});
    test({4, end}, {4, end, 6}, {4, end, 6});
    test({4, 5}, {end, 5, 6}, {end});
    test({4, 5}, {4, 7, 6}, {4, 7});
    test({4, 5}, {4, 5, 6}, {4, 5, 6});
    test({}, {4}, {4});
}

// Use a real CPU context and control one output row without loading a model file.
static void test_sampler_state() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", 64);
    gguf_set_val_u32(meta.get(), "llama.context_length", 256);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 64);
    gguf_set_val_u32(meta.get(), "llama.block_count", 1);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    // Give the synthetic model a real end token for linear verification.
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "test");
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.eos_token_id", 2);
    std::vector<std::string> names(64);
    std::vector<const char *> pieces(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        names[i] = i == 2 ? "</s>" : "token" + std::to_string(i);
        pieces[i] = names[i].c_str();
    }
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", pieces.data(), pieces.size());
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = devices;
    auto zero = [](ggml_tensor * tensor, void *) {
        // A metadata-only model also instantiates the optional RoPE
        // divisors. Zero factors would poison the tiny decoder with NaNs.
        if (std::strstr(tensor->name, "rope_freqs")) {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            std::vector<float> factors(ggml_nelements(tensor), 1.f);
            ggml_backend_tensor_set(tensor, factors.data(), 0, ggml_nbytes(tensor));
            return;
        }
        ggml_backend_tensor_memset(tensor, 0, 0, ggml_nbytes(tensor));
    };
    llama_model_ptr model(llama_model_init_from_user(meta.get(), zero, nullptr, mp));
    GGML_ASSERT(model && llama_vocab_n_tokens(llama_model_get_vocab(model.get())) == 64);

    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    auto batch = common_batch_get_one(ctx.get(), llama_tokens{3});
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    auto * logits = llama_get_logits_ith(ctx.get(), 0);
    GGML_ASSERT(logits);
    std::fill_n(logits, 64, -8.0f);
    logits[4] = 3.0f;
    logits[8] = 2.8f;
    logits[10] = 2.6f;

    common_params_sampling p;
    p.temp = 0.0f;
    p.seed = 72;
    test_bounded_linear(model.get(), ctx.get(), p);
    common_sampler_ptr greedy(common_sampler_init(model.get(), p));
    GGML_ASSERT(common_sampler_can_unique_greedy(greedy.get(), ctx.get()));
    const auto chosen = common_sampler_try_unique_greedy(greedy.get(), ctx.get(), 0);
    GGML_ASSERT(chosen == 4);
    {
        server_greedy_path server{};
        server.mode = 2;
        common_batch view(ctx.get());
        view.add(3, 1, 0, true);
        view.add(4, 2, 0, true);
        view.add(3, 3, 0, true);
        GGML_ASSERT(!server.prepare(ctx.get(), greedy.get(), view, {4,3}, {0,2,1}, {}));
        GGML_ASSERT(!server.prepare(ctx.get(), greedy.get(), view, {4,5}, {0,1,2}, {}));
        auto * path = server.prepare(ctx.get(), greedy.get(), view, {4,3}, {0,1,2}, {});
        GGML_ASSERT(path && path->check && !path->gather && path->parent[2] == 1);
        dflash_tree::plan tree;
        tree.rows = { {3,-1,0,0,0,0}, {4,0,1,0,0,0}, {3,0,1,1,1,0} };
        path = server.prepare(ctx.get(), greedy.get(), view, {4,5}, {0,1,2}, tree);
        GGML_ASSERT(path && path->gather && path->parent[2] == 0 && path->token[2] == 3);
        // A budget limits depth, not row index. Both children may still
        // match at depth one. One remaining output only uses the root.
        for (int budget : {1, 2, 3, -1}) {
            path = server.prepare(ctx.get(), greedy.get(), view, {4,5}, {0,1,2}, tree, budget);
            GGML_ASSERT(path && path->gather && path->rows == 3);
            GGML_ASSERT(path->parent[1] == (budget == 1 ? -1 : 0));
            GGML_ASSERT(path->parent[2] == path->parent[1]);
            path = server.prepare(ctx.get(), greedy.get(), view, {4,3}, {0,1,2}, {}, budget);
            GGML_ASSERT(path && !path->gather && path->rows == 3);
            GGML_ASSERT(path->parent[1] == (budget == 1 ? -1 : 0));
            GGML_ASSERT(path->parent[2] == (budget == 1 || budget == 2 ? -1 : 1));
        }
        // Only a tree can verify fewer rows than the original draft.
        GGML_ASSERT(!server.prepare(ctx.get(), greedy.get(), view, {4,5,6}, {0,1,2,3}, {}));
        path = server.prepare(ctx.get(), greedy.get(), view, {4,5,6}, {0,1,2,3}, tree);
        GGML_ASSERT(path && path->gather && path->rows == 3);
        view.set_output(1, false);
        GGML_ASSERT(!server.prepare(ctx.get(), greedy.get(), view, {4,3}, {0,1,2}, tree));
        common_batch single(ctx.get());
        single.add(3, 1, 0, true);
        for (int i : {3, 4, 5, 6, 1, 2}) {
            server.mode = i;
            path = server.prepare(ctx.get(), greedy.get(), single, {}, {}, {});
            GGML_ASSERT(path && path->check == (i % 2 == 0));
            GGML_ASSERT(path->defer_cap == (i >= 3) && path->cooperative == (i >= 5));
        }
        GGML_ASSERT(path && !path->gather && path->rows == 1 && path->parent[0] == -1);
        path->count = 1;
        path->accepted[0] = {0, 4};
        common_sampler_ptr oracle(common_sampler_init(model.get(), p));
        GGML_ASSERT(server.choice(ctx.get(), oracle.get(), 0) == 4);
        GGML_ASSERT(common_sampler_get_candidates(oracle.get(), false)->size);
        path->check = false;
        GGML_ASSERT(server.choice(ctx.get(), oracle.get(), 0) == 4);
        GGML_ASSERT(common_sampler_get_candidates(oracle.get(), false)->size == 0);
    }
    common_sampler_accept(greedy.get(), chosen, true);
    const auto * empty = common_sampler_get_candidates(greedy.get(), true);
    GGML_ASSERT(empty->data == nullptr && empty->size == 0 && empty->selected == -1 && empty->sorted);

    // Compare prefix acceptance, mismatch and bonus rows with a unique maximum.
    for (const auto & draft : {llama_tokens{}, llama_tokens{4, 4}, llama_tokens{3, 4}, llama_tokens{4, 3}}) {
        const std::vector<int> idxs(draft.size()+1, 0);
        common_sampler_ptr fast(common_sampler_init(model.get(), p));
        common_sampler_ptr plain(common_sampler_init(model.get(), p));
        size_t calls = 0;
        const auto result = common_sampler_accept_draft(fast.get(), llama_model_get_vocab(model.get()), idxs, draft,
                [&](int idx) {
                    ++calls;
                    return common_sampler_try_unique_greedy(fast.get(), ctx.get(), idx);
                });
        const size_t expected = std::find(draft.begin(), draft.end(), 3) - draft.begin() + 1;
        GGML_ASSERT(calls == expected && result == llama_tokens(expected, 4));
        GGML_ASSERT(result == common_sampler_sample_and_accept_n(plain.get(), ctx.get(), idxs, draft));
        GGML_ASSERT(common_sampler_last(fast.get()) == 4);
    }

    logits[8] = logits[4];
    GGML_ASSERT(common_sampler_try_unique_greedy(greedy.get(), ctx.get(), 0) == LLAMA_TOKEN_NULL);
    GGML_ASSERT(common_sampler_last(greedy.get()) == chosen);
    const auto tie = common_sampler_sample(greedy.get(), ctx.get(), 0);
    GGML_ASSERT(tie == 4 || tie == 8);
    const auto * candidates = common_sampler_get_candidates(greedy.get(), true);
    GGML_ASSERT(candidates->selected >= 0 && candidates->data[candidates->selected].id == tie);
    logits[8] = 2.8f;

    p.penalty_repeat = 2.0f;
    common_sampler_ptr penalized(common_sampler_init(model.get(), p));
    GGML_ASSERT(!common_sampler_can_unique_greedy(penalized.get(), ctx.get()));
    common_sampler_accept(penalized.get(), 4, true);
    GGML_ASSERT(common_sampler_try_unique_greedy(penalized.get(), ctx.get(), 0) == LLAMA_TOKEN_NULL);
    GGML_ASSERT(common_sampler_sample(penalized.get(), ctx.get(), 0) == 8);

    // XTC removes token 4 by advancing the candidate pointer, leaving
    // tokens 8 and 10. Snapshot this view before the next sampling call.
    p.penalty_repeat = 1.0f;
    p.xtc_probability = 1.0f;
    p.xtc_threshold = 0.3f;
    common_sampler_ptr source(common_sampler_init(model.get(), p));
    GGML_ASSERT(common_sampler_try_unique_greedy(source.get(), ctx.get(), 0) == LLAMA_TOKEN_NULL);
    const auto filtered = common_sampler_sample(source.get(), ctx.get(), 0);
    GGML_ASSERT(filtered == 8);
    common_sampler_accept(source.get(), filtered, true);
    const auto * view = common_sampler_get_candidates(source.get(), false);
    GGML_ASSERT(view->size == 2 && view->selected >= 0);
    const auto selected = view->selected;
    common_sampler_ptr cloned(common_sampler_clone(source.get()));
    common_sampler_ptr copied(common_sampler_init(model.get(), p));
    common_sampler_copy(source.get(), copied.get());
    for (auto * sampler : { cloned.get(), copied.get() }) {
        GGML_ASSERT(common_sampler_get_candidates(sampler, false)->data != view->data);
    }
    logits[4] = 1.9f;
    GGML_ASSERT(common_sampler_sample(source.get(), ctx.get(), 0) != filtered);
    source.reset();
    for (auto * sampler : { cloned.get(), copied.get() }) {
        const auto * saved = common_sampler_get_candidates(sampler, false);
        GGML_ASSERT(common_sampler_last(sampler) == filtered);
        GGML_ASSERT(saved->size == 2 && saved->selected == selected);
        GGML_ASSERT(saved->data[selected].id == filtered && saved->data[1].id == 10);
    }

    // The optional procedure is absent on the CPU. Reusing a request
    // must clear old decisions and preserve ordinary output rows.
    llama_greedy_path path{};
    path.rows = 2;
    path.parent[0] = -1;
    path.parent[1] = 0;
    path.token[1] = 4;
    path.count = 2;
    path.submitted = true;
    common_batch next(ctx.get());
    next.add(3, 1, 0, true);
    next.add(4, 2, 0, true);
    GGML_ASSERT(llama_decode_greedy_path_v2(ctx.get(), next.get(), &path) == 0);
    GGML_ASSERT(!path.submitted && path.count == 0);
    for (int i = 0; i < 2; ++i) {
        const float * scores = llama_get_logits_ith(ctx.get(), i);
        GGML_ASSERT(scores && std::all_of(scores, scores+64, [](float s) { return s == 0.f; }));
    }
    // A later normal decode must use the same public output API.
    next.clear();
    next.add(5, 3, 0, true);
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, next.get()) == 0);
    GGML_ASSERT(llama_get_logits_ith(ctx.get(), 0));
    test_compact_retry(ctx.get());
}

static void test_draft_table() {
    llama_draft_proposal d{};
    d.rows = 4;
    d.k = 16;
    d.start = 32;
    d.anchor = 3;
    d.vocab = 100;
    d.leaves = 2;
    const llama_token ids[] = { 3, 7, 7, 7 };
    const llama_pos positions[] = { 32, 33, 34, 35 };
    const int32_t order[] = { 0, 1, 2, 3 };
    const int32_t reverse[] = { 0, 2, 1, 3 };
    GGML_ASSERT(d.matches(4, ids, positions, order, 7));
    GGML_ASSERT(!d.matches(3, ids, positions, order, 7));
    GGML_ASSERT(!d.matches(4, ids, positions, reverse, 7));
    GGML_ASSERT(!d.matches(4, ids, positions, order, LLAMA_TOKEN_NULL));
    const llama_token wrong_noise[] = { 3, 7, 7, 9 };
    GGML_ASSERT(!d.matches(4, wrong_noise, positions, order, 7));
    ++d.start;
    GGML_ASSERT(!d.matches(4, ids, positions, order, 7));
    --d.start;
    d.tree[0] = {3,-1,0,0,0,3,3};
    d.tree[1] = {5, 0,1,2,0,1,5};
    d.tree[2] = {9, 0,1,3,1,2,6};
    d.tree[3] = {6, 1,2,1,0,1,7};
    GGML_ASSERT(d.valid());

    server_draft_proposal pending{};
    common_batch view;
    for (int i = 0; i < d.rows; ++i) {
        view.add(d.tree[i].linear, d.start+i, 0, true);
    }
    auto request = [&](float temp, int budget) {
        return pending.request(4, 16, 2, 100, 1.0, 0.0, d.anchor, d.start, budget, temp);
    };
    GGML_ASSERT(!request(0, 3));
    pending.mode = 1;
    GGML_ASSERT(!request(0, 2));
    GGML_ASSERT(!request(0.7f, 3));
    auto * p = request(0, 3);
    GGML_ASSERT(p && !p->check);
    d.count = 4;
    d.submitted = true;
    *p = d;
    auto ref = pending.take(view, nullptr);
    GGML_ASSERT(ref.leaves == 2 && ref.child(1, 6) == 3 && ref.rows[2].mask == 2);
    GGML_ASSERT(pending.take(view, nullptr).rows.empty());
    pending.mode = 2;
    GGML_ASSERT(request(0, 3)->check);
    d.check = true;
    pending.result = d;
    GGML_ASSERT(pending.take(view, &ref).leaves == 2);
    GGML_ASSERT(pending.checked == 1 && pending.completed == 2);
    auto stale = [&](auto change) {
        pending.result = d;
        change(pending.result);
        bool failed = false;
        try {
            pending.take(view, &ref);
        } catch (const std::runtime_error &) {
            failed = true;
        }
        GGML_ASSERT(failed && !pending.result.count);
    };
    stale([](auto & v) { ++v.start; });
    stale([](auto & v) { ++v.tree[2].candidate; });
    stale([](auto & v) { ++v.tree[1].linear; });
    stale([](auto & v) { ++v.tree[3].rank; });
    stale([](auto & v) { ++v.tree[1].mask; });
    pending.clear();
    GGML_ASSERT(!pending.attempted && !pending.completed && !pending.checked && pending.mode == 2);

    auto reject = [&](auto change) {
        auto other = d;
        change(other);
        GGML_ASSERT(!other.valid());
    };
    reject([](auto & v) { v.tree[0].mask = 0; });
    reject([](auto & v) { v.tree[1].mask = 3; });
    reject([](auto & v) { v.tree[1].parent = 1; });
    reject([](auto & v) { v.tree[1].depth = INT32_MAX; });
    reject([](auto & v) { v.tree[2].parent = -1; });
    reject([](auto & v) { v.tree[3].linear = -1; });
    reject([](auto & v) { v.tree[3].id = v.vocab; });
    reject([](auto & v) { v.tree[3].rank = v.k; });
    reject([](auto & v) { v.tree[3].candidate = v.k; });
    reject([](auto & v) { v.leaves = 1; });
    reject([](auto & v) { v.anchor = 4; });
    reject([](auto & v) { v.budget = 3; });
    reject([](auto & v) { v.budget = 65; });

    // The fifth query belongs to position three. There is no fifth
    // position to read from the original batch or the linear proposal.
    auto e = d;
    e.budget = e.count = 5;
    e.tree[4] = {7, 3, 3, 0, 0, 1, -1};
    GGML_ASSERT(e.valid());
    e.check = false;
    pending.budget = 5;
    pending.result = e;
    const auto wide = pending.take(view, nullptr);
    GGML_ASSERT(wide.rows.size() == 5 && wide.child(3,7) == 4);
    e.budget = 6;
    e.tree[5] = {8, 4, 4, 0, 0, 1, -1};
    GGML_ASSERT(!e.valid());
}

static void test_path() {
    llama_greedy_path wide{};
    wide.rows = 64;
    wide.check = true;
    for (int i = 0; i < wide.rows; ++i) {
        wide.accepted[i] = {-1, -1};
        wide.parent[i] = -1;
    }
    wide.parent[32] = 0;
    wide.token[32] = 7;
    wide.parent[63] = 32;
    wide.token[63] = 8;
    wide.accepted[0] = {0, 7};
    wide.accepted[1] = {32, 8};
    wide.accepted[2] = {63, 9};
    wide.count = 3;
    GGML_ASSERT(wide.valid(64));
    wide.parent[30] = 0;
    wide.token[30] = 7;
    GGML_ASSERT(!wide.valid(64));
    wide.rows = 65;
    GGML_ASSERT(!wide.valid(64));

    llama_greedy_path path{};
    path.rows = 4;
    path.parent[0] = -1;
    path.parent[1] = 0;
    path.parent[2] = 0;
    path.parent[3] = 2;
    path.token[1] = 3;
    path.token[2] = 4;
    path.token[3] = 5;
    const llama_token input[] = { 33, 3, 4, 5 };
    const int32_t ordered[] = { 0, 1, 2, 3 };
    const int32_t reordered[] = { 0, 2, 1, 3 };
    GGML_ASSERT(path.matches(4, input, ordered));
    GGML_ASSERT(!path.matches(3, input, ordered));
    GGML_ASSERT(!path.matches(4, input, reordered));
    GGML_ASSERT(!path.matches(4, nullptr, ordered));
    path.token[2] = 7;
    GGML_ASSERT(!path.matches(4, input, ordered));
    path.parent[2] = -1;
    GGML_ASSERT(path.matches(4, input, ordered));
    path.token[2] = 4;
    for (int p : { -2, 2, 3 }) {
        path.parent[2] = p;
        GGML_ASSERT(!path.matches(4, input, ordered));
    }
    path.parent[2] = 0;
    path.check = true;
    for (auto & step : path.accepted) {
        step = { -1, -1 };
    }
    GGML_ASSERT(path.valid(64));
    path.count = 3;
    path.accepted[0] = { 0, 4 };
    path.accepted[1] = { 2, 5 };
    path.accepted[2] = { 3, 63 };
    GGML_ASSERT(path.valid(64));
    GGML_ASSERT(!path.valid(63));
    path.token[1] = 4;
    GGML_ASSERT(!path.valid(64)); // skipped the first matching child
    path.token[1] = 3;
    auto truncated = path;
    truncated.count = 2;
    truncated.accepted[2] = { -1, -1 };
    GGML_ASSERT(!truncated.valid(64));
    path.parent[3] = -1;
    GGML_ASSERT(!path.valid(64));
    path.count = 2;
    GGML_ASSERT(!path.valid(64)); // stale tail
    path.accepted[2] = { -1, -1 };
    GGML_ASSERT(path.valid(64));
    for (int r : {-1, 0, 1, 3, 4}) {
        path.accepted[1].row = r;
        GGML_ASSERT(!path.valid(64));
    }
}

int main(void) {
    test_feature_indices();
    test_draft_table();
    test_path();
    test_unique_choice();
    llama_backend_init();
    test_sampler_state();
    llama_backend_free();
    std::mt19937 rng(72);
    std::uniform_real_distribution<float> logits(-24.0f, 18.0f);
    int hits = 0;
    auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 0));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 0));
    llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(0.0f, 0.0f, 1.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    for (int cols : {47, 256, 1025, 202048}) {
        std::vector<float> scores(cols);
        std::vector<llama_token_data> candidates(cols);
        for (int trial = 0; trial < 24; ++trial) {
            for (int i = 0; i < cols; ++i) {
                scores[i] = logits(rng);
                candidates[i] = {i, scores[i], 0.0f};
            }
            llama_token_data_array cur{candidates.data(), candidates.size(), -1, false};
            const auto fast = common_greedy::unique_max(scores.data(), cols);
            llama_sampler_apply(chain, &cur);
            GGML_ASSERT(cur.selected >= 0);
            if (fast != LLAMA_TOKEN_NULL) {
                GGML_ASSERT(cur.data[cur.selected].id == fast);
                ++hits;
            }
        }
    }
    GGML_ASSERT(hits >= 80);
    llama_sampler_free(chain);
    return 0;
}
