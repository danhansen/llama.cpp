// Optional single-client DFlash2 tree verification. The existing server
// still owns the prompt, sampler, and accepted tokens. Temporary sequences
// describe the paths of a single verifier pass in a unified KV cache.
#pragma once

#include "dflash-tree.h"
#include "common.h"
#include "sampling.h"
#include "sampling-unique.h"
#include "server-greedy-path.h"
#include "server-draft-proposal.h"
#include "speculative.h"

#include <cstdlib>
#include <limits>
#include <string>

struct server_dflash_tree {
    int leaves = 0;
    int width = 0;       // fixed number of draft positions including the anchor
    int verify_rows = 0; // target queries, including alternate prefixes
    bool reuse = false;
    bool full_tail = false;
    bool shared_prefix = false;
    bool media = false;
    int high = 1;
    int rounds = 0;
    int greedy_mode = 0;
    int64_t greedy_hits = 0;
    int64_t greedy_misses = 0;
    int64_t greedy_us = 0;
    int forks = 0;
    int alternates = 0;
    int stride = 0;
    int top_k = 0;
    int vocab = 0;
    double temperature = 1.0;
    double bias = 0.0;
    llama_pos start = 0;
    dflash_tree::plan plan;
    server_draft_proposal proposal;

    static double option(const char * key, double fallback, double lower, double upper) {
        const char * value = std::getenv(key);
        if (!value) return fallback;
        char * end = nullptr;
        const double x = std::strtod(value, &end);
        if (end == value || *end || !(lower <= x && x <= upper)) {
            throw std::invalid_argument(std::string("invalid ") + key);
        }
        return x;
    }

    // Temporary sequence IDs are extra paths in the target context, never
    // extra server slots. The ordinary drafter still sees just one sequence.
    void configure(const common_params & p) {
        *this = server_dflash_tree{};
        const double value = option("LLAMA_DFLASH_TREE", 0, 0, 16);
        const int count = int(value);
        if (count != value) throw std::invalid_argument("LLAMA_DFLASH_TREE must be an integer");
        const char * shared = std::getenv("LLAMA_SWA_SHARED_PREFIX");
        shared_prefix = shared && std::string(shared) == "1";
        if (shared_prefix && (count < 2 || p.ctx_shift || p.swa_full || !p.mmproj.path.empty())) {
            throw std::invalid_argument("LLAMA_SWA_SHARED_PREFIX requires a text tree with a fixed, rolling window");
        }
        if (count < 2) return;
        const auto & s = p.speculative;
        const auto & d = s.draft;
        const char * dev = std::getenv("LLAMA_DFLASH_DEV");
        // --spec-type appends to a list initialized with NONE.
        int dflash2 = 0;
        for (auto mode : s.types) {
            if (mode == COMMON_SPECULATIVE_TYPE_NONE) continue;
            if (mode != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
                throw std::invalid_argument("LLAMA_DFLASH_TREE cannot combine draft strategies");
            }
            ++dflash2;
        }
        // Image embeddings are consumed by the ordinary DFlash2 prefill
        // callback. Tree verification only ever sees generated text tokens.
        media = !p.mmproj.path.empty();
        if (p.n_parallel != 1 || (media && p.ctx_shift) || p.embedding ||
            dflash2 != 1 ||
            d.probabilistic || d.p_min > 0 || d.n_max < 2 || d.n_max >= 32 || s.has_synth() ||
            d.n_max + 1 > p.n_ubatch || (dev && !std::atoi(dev))) {
            throw std::invalid_argument("LLAMA_DFLASH_TREE needs one generation slot with DFlash2, "
                                        "device features, p-min 0, non-probabilistic drafts and "
                                        "no context shift with a projector");
        }
        const double greedy = option("LLAMA_DFLASH_TREE_GREEDY", 0, 0, 2);
        greedy_mode = int(greedy);
        if (greedy_mode != greedy) throw std::invalid_argument("LLAMA_DFLASH_TREE_GREEDY must be an integer");
        const double mode = option("LLAMA_DFLASH_PROPOSAL", 0, 0, 2);
        if (mode != int(mode)) throw std::invalid_argument("LLAMA_DFLASH_PROPOSAL must be an integer");
        proposal.mode = int(mode);
        leaves = count;
        reuse = !p.ctx_shift;
        width = d.n_max + 1;
        const double budget = option("LLAMA_DFLASH_VERIFY_ROWS", width, std::min(width, 8), dflash_tree::max_rows);
        verify_rows = int(budget);
        const double tail = option("LLAMA_DFLASH_TAIL", 0, 0, 1);
        if (tail != int(tail) || (tail && (!reuse || media || budget != width))) {
            throw std::invalid_argument("LLAMA_DFLASH_TAIL needs a fixed text tree with the original row budget");
        }
        full_tail = tail == 1;
        if (budget != width && (budget != verify_rows || width != 16 ||
                verify_rows % 4 || (verify_rows > 32 && verify_rows % width) ||
                verify_rows > p.n_ubatch || verify_rows > p.n_batch || !reuse || media)) {
            throw std::invalid_argument("resized DFlash2 verification needs a fixed text context, a 16-position "
                                        "draft and 8 to 32 target rows in steps of four, or 48 or 64 rows");
        }
        // A shorter tree would always take the linear fallback.
        if (verify_rows > dflash_tree::row_bound(width, leaves)) {
            throw std::invalid_argument("LLAMA_DFLASH_TREE is too small for LLAMA_DFLASH_VERIFY_ROWS");
        }
        // The device returns the linear fallback in the first width nodes.
        // Keep that contract, then take the prefix of the best-first tree.
        proposal.budget = std::max(width, verify_rows);
        temperature = option("LLAMA_DFLASH_TREE_TEMP", 1.0, 0.05, 10.0);
        bias = option("LLAMA_DFLASH_TREE_BIAS", 0.0, -2.0, 2.0);
    }

    void check(llama_context * target, llama_context * draft) {
        if (media) {
            // render() uses one absolute scalar position per generated token.
            const auto rope = llama_model_rope_type(llama_get_model(target));
            if (rope != LLAMA_ROPE_TYPE_NORM && rope != LLAMA_ROPE_TYPE_NEOX) {
                throw std::invalid_argument("DFlash2 tree requires scalar text positions with a projector");
            }
        }
        const auto * m = llama_get_model(draft);
        const auto * ids = llama_model_target_layer_ids(m);
        const auto count = llama_model_target_layer_ids_n(m);
        top_k = llama_model_dflash_selector_top_k(m);
        stride = llama_model_n_embd(m);
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(target)));
        char buf[64] = {};
        if (llama_model_dflash_variant(m) != LLAMA_DFLASH_VARIANT_DFLASH2 ||
            llama_model_meta_val_str(m, "dflash.block_size", buf, sizeof(buf)) < 0 ||
            std::atoi(buf) != width || top_k <= 0 || top_k > 128 || top_k * (top_k + 1) > stride ||
            (verify_rows > width && top_k == 1) ||
            llama_n_seq_max(target) < uint32_t(leaves) ||
            llama_n_batch(target) < uint32_t(proposal.budget) || llama_n_ubatch(target) < uint32_t(proposal.budget) ||
            llama_n_ubatch(draft) < uint32_t(width) ||
            !llama_supports_embd_row(draft) || !ids || !count ||
            std::adjacent_find(ids, ids + count, [](int a, int b) { return a >= b; }) != ids + count) {
            throw std::invalid_argument("incompatible DFlash2 draft or batch size for tree verification");
        }
    }

    bool active() const { return !plan.rows.empty(); }

    void render(llama_context * target, llama_context * draft, common_batch & view) {
        const auto & root = view.tokens.front();
        start = root.pos[0];
        // The slot checks logical positions, but every alternate prefix
        // also needs its own KV cell in this fixed, single-client context.
        if (verify_rows > width && (start < 0 || int64_t(start) + verify_rows > llama_n_ctx(target))) {
            proposal.result.count = 0;
            plan = {};
            return;
        }
        const bool device = proposal.result.count > 0;
        if (!device || proposal.result.check) {
            const auto * scores = llama_get_embeddings_nextn(draft);
            if (!scores && !device && proposal.mode == 1) {
                // A KV retry can still fit the whole block after consuming
                // a compact proposal. The original linear draft is intact
                // in view, but no host lattice was transferred for this hit.
                plan = {};
                return;
            }
            plan = dflash_tree::propose(scores, stride, top_k, width, proposal.budget, root.id, vocab,
                                       leaves, temperature, bias);
        }
        if (device) {
            plan = proposal.take(view, proposal.result.check ? &plan : nullptr);
        }
        if (verify_rows < width && int(plan.rows.size()) >= verify_rows) {
            plan.rows.resize(verify_rows);
            plan.assign();
        }
        if (int(plan.rows.size()) != verify_rows || (plan.leaves == 1 && verify_rows >= width)) {
            plan = {};
            return;
        }
        view.clear();
        for (const auto & row : plan.rows) {
            std::vector<llama_seq_id> seqs;
            for (int i = 0; i < plan.leaves; ++i) {
                if ((row.mask >> i) & 1u) seqs.push_back(i);
            }
            view.add(row.id, start + row.depth, seqs, true);
        }
        high = std::max(high, plan.leaves);
        extend_prefix(llama_get_memory(target), shared_prefix ? high : plan.leaves, start);
    }

    // A shared rolling cache can reuse an old cell only after every
    // sequence referring to it has advanced. Include temporarily inactive
    // branches even during ordinary generation between tree passes.
    void refresh_idle(llama_memory_t mem) const {
        if (!shared_prefix || high == 1 || active()) return;
        const llama_pos last = llama_memory_seq_pos_max(mem, 0);
        if (last == std::numeric_limits<llama_pos>::max()) {
            throw std::runtime_error("DFlash2 prefix position overflow");
        }
        extend_prefix(mem, high, last + 1);
    }

    // Copies within the unified store change membership without copying K/V.
    static void extend_prefix(llama_memory_t mem, int count, llama_pos end) {
        for (int i = 1; i < count; ++i) {
            const llama_pos last = llama_memory_seq_pos_max(mem, i);
            if (last >= end) throw std::runtime_error("stale DFlash2 alias");
            if (last + 1 < end) llama_memory_seq_cp(mem, 0, i, last + 1, end);
        }
    }

    // In a fixed window the prefix is immutable for this request. Leave
    // its sequence membership in place, extending it by accepted rows
    // on the next use. Never carry an alias across a request or KV shift.
    void release(llama_context * target, bool finish = true) {
        const auto mem = llama_get_memory(target);
        const bool clear = finish || !reuse;
        const int count = clear ? high : plan.leaves;
        for (int i = 1; i < count; ++i) {
            if (!llama_memory_seq_rm(mem, i, clear ? -1 : start, -1)) {
                throw std::runtime_error("failed to release a verifier sequence");
            }
        }
        if (clear) high = 1;
        if (finish) {
            rounds = forks = alternates = 0;
            proposal.clear();
            greedy_hits = greedy_misses = greedy_us = 0;
        }
        plan = {};
    }

    // Status 1 means KV preparation failed before any rows were committed.
    // Keep the existing aliases and round counters. The server re-renders
    // the original linear draft, which fits in one batch of exactly width.
    bool retry_linear(llama_context * target, int status, int32_t & n_batch) {
        if (status != 1 || verify_rows <= width || !active()) return false;
        release(target, false);
        n_batch = width;
        return true;
    }

    llama_token select_target(llama_context * target, common_sampler * sampler, int idx) {
        llama_token id = LLAMA_TOKEN_NULL;
        if (greedy_mode) {
            llama_synchronize(target);
            const auto then = ggml_time_us();
            id = common_sampler_try_unique_greedy(sampler, target, idx);
            greedy_us += ggml_time_us() - then;
            if (id == LLAMA_TOKEN_NULL) {
                ++greedy_misses;
            } else {
                ++greedy_hits;
            }
        }
        if (id == LLAMA_TOKEN_NULL || greedy_mode == 2) {
            const auto reference = common_sampler_sample(sampler, target, idx);
            if (id != LLAMA_TOKEN_NULL && id != reference) {
                throw std::runtime_error("DFlash2 greedy choice differs from sampler");
            }
            id = reference;
        }
        return id;
    }

    // A device hit has already compacted the path and filled the remaining
    // target rows with the root. Consecutive indices let the draft use a view.
    // Short trees must repeat the root beyond the last initialized row.
    void add_path_features(common_batch & inj, const std::vector<int> & path, const server_greedy_path & device) const {
        const int ordered_rows = device.ready() && device.result.gather ? device.result.rows : 0;
        for (int i = 0; i < width; ++i) {
            const llama_pos pos = start + i;
            const llama_pos p[4] = { pos, pos, pos, 0 };
            const int row = i < ordered_rows ? i : (i < int(path.size()) ? path[i] : 0);
            inj.add_embd_row(row, p, 0, false);
        }
    }

    llama_tokens accept(llama_context * target, llama_context * draft, common_sampler * sampler,
                        std::vector<int> & indices, const server_greedy_path & device, int output_limit = -1) {
        // A tree replaces one complete, ordered, all-output target batch.
        // Keep the server's draft bookkeeping at the original block length.
        GGML_ASSERT(int(indices.size()) == width && int(plan.rows.size()) == verify_rows);
        for (int i = 0; i < width; ++i) GGML_ASSERT(indices[i] == i);
        const auto * dict = llama_model_get_vocab(llama_get_model(target));
        llama_tokens result;
        std::vector<int> path;
        if (device.ready()) {
            const auto & accepted = device.result;
            for (int i = 0; i < accepted.count; ++i) {
                const int row = accepted.accepted[i].row;
                const llama_token id = device.choice(target, sampler, i);
                if (accepted.check) {
                    const int next = i+1 == output_limit || llama_vocab_is_eog(dict, id) ? -1 : plan.child(row, id);
                    if (next != (i+1 < accepted.count ? accepted.accepted[i+1].row : -1)) {
                        throw std::runtime_error("device followed a different draft branch");
                    }
                }
                path.push_back(row);
                common_sampler_accept(sampler, id, true);
                result.push_back(id);
            }
        } else {
            int row = 0;
            while (row >= 0) {
                path.push_back(row);
                const llama_token id = select_target(target, sampler, row);
                common_sampler_accept(sampler, id, true);
                result.push_back(id);
                if (int(result.size()) == output_limit || llama_vocab_is_eog(dict, id)) break;
                row = plan.child(row, id);
            }
        }
        GGML_ASSERT(!path.empty() && int(path.size()) <= width);
        for (int row : path) {
            if (plan.rows[row].rank > 0) ++alternates;
        }
        const llama_pos end = start + int(path.size());
        const auto mask = plan.rows[path.back()].mask;
        int selected = 0;
        while (((mask >> selected) & 1u) == 0) ++selected;
        const auto mem = llama_get_memory(target);
        if (!llama_memory_seq_rm(mem, 0, selected == 0 ? end : start, -1)) {
            throw std::runtime_error("failed to discard rejected verifier rows");
        }
        if (selected != 0) llama_memory_seq_cp(mem, selected, 0, start, end);
        ++rounds;
        forks += plan.leaves;
        release(target, false);

        // DFlash2 must consume the target features *in path order*. Padding
        // preserves the fixed graph shape. The caller trims both caches to
        // the committed prefix immediately after processing the draft.
        common_batch inj(draft);
        add_path_features(inj, path, device);
        if (llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, inj.get()) != 0) {
            throw std::runtime_error("DFlash2 accepted path injection failed");
        }
        for (size_t i = 0; i < path.size(); ++i) {
            indices[i] = path[i];
        }
        return result;
    }
};
