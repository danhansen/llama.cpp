// The device chooses token IDs and feature order. Prompt and KV ownership
// stay with the ordinary server. Only one complete, eligible batch can use
// this path, so a partial batch or a different slot cannot see old results.
#pragma once

#include "../../src/llama-greedy.h"
#include "dflash-tree.h"
#include "common.h"
#include "sampling-unique.h"

#include <stdexcept>

struct server_greedy_path {
    int mode = 0;
    int attempts = 0;
    int submitted = 0;
    int completed = 0;
    int tokens = 0;
    int gathered = 0;

    llama_greedy_path result{};

    void reset_stats() {
        attempts = submitted = completed = tokens = gathered = 0;
    }

    llama_greedy_path * prepare(llama_context * target, common_sampler * sampler, const common_batch & batch,
            const llama_tokens & draft, const std::vector<int> & indices, const dflash_tree::plan & tree,
            int output_limit = -1) {
        const int n = batch.size();
        const bool branching = !tree.rows.empty();
        const int positions = int(draft.size()) + 1;
        if (!mode || !sampler || output_limit == 0 || !batch.has_token() || batch.has_embd() || n < 1 || n > result.limit ||
                (!branching && n != positions) || (n > 1 && positions != int(indices.size())) ||
                (branching && n != int(tree.rows.size())) ||
                !common_sampler_can_unique_greedy(sampler, target)) {
            return nullptr;
        }
        const auto * vocab = llama_model_get_vocab(llama_get_model(target));
        result.rows = n;
        result.gather = branching;
        // Odd modes return compact decisions. Even modes additionally
        // compare every selected token with the full sampler.
        result.check = mode % 2 == 0;
        result.defer_cap = mode >= 3;
        result.cooperative = mode >= 5;
        for (int i = 0; i < n; ++i) {
            const auto & row = batch.tokens[i];
            if (!row.output || (n > 1 && i < positions && indices[i] != i) ||
                    (branching ? row.id != tree.rows[i].id : (i && row.id != draft[i-1]))) {
                return nullptr;
            }
            // As in common_sampler_accept_draft, keep the bonus prediction
            // after the last linear draft token. Trees stop on every EOG.
            // A row consumes its input and predicts the *next* token.
            // Cut outgoing edges at the last allowed prediction before
            // compacting any features. Keep the physical batch unchanged.
            const int depth = branching ? tree.rows[i].depth : i;
            const bool terminal = (output_limit > 0 && depth >= output_limit) ||
                                  (i && (branching || i+1 < n) && llama_vocab_is_eog(vocab, row.id));
            result.parent[i] = terminal ? -1 : (branching ? tree.rows[i].parent : i-1);
            result.token[i] = row.id;
        }
        ++attempts;
        return &result;
    }

    void record() {
        submitted += result.submitted;
        completed += result.count > 0;
        tokens += result.count;
        gathered += result.count > 0 && result.gather;
    }

    bool ready() const { return result.count > 0; }

    llama_token choice(llama_context * ctx, common_sampler * sampler, int i) const {
        GGML_ASSERT(i >= 0 && i < result.count);
        const auto & step = result.accepted[i];
        if (result.check) {
            if (common_sampler_sample(sampler, ctx, step.row) != step.id) {
                throw std::runtime_error("device choice differs from the sampler");
            }
        } else {
            common_sampler_clear_candidates(sampler);
        }
        return step.id;
    }

    llama_tokens accept_linear(llama_context * ctx, common_sampler * sampler, const llama_tokens & draft,
                               int output_limit = -1) const {
        llama_tokens ids;
        ids.reserve(result.count);
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        for (int i = 0; i < result.count; ++i) {
            if (result.accepted[i].row != i) {
                throw std::runtime_error("unexpected row in a linear verification");
            }
            const llama_token id = choice(ctx, sampler, i);
            if (result.check) {
                const bool last = i+1 == output_limit || i == int(draft.size()) || draft[i] != id ||
                        (i+1 < int(draft.size()) && llama_vocab_is_eog(vocab, id));
                if (last != (i+1 == result.count)) {
                    throw std::runtime_error("device stopped at a different linear position");
                }
            }
            common_sampler_accept(sampler, id, true);
            ids.push_back(id);
        }
        return ids;
    }
};
