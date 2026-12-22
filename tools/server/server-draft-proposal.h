// Per-slot handoff between the DFlash2 draft batch and target batch.
// A table is valid only for the newly proposed chain with this anchor.
#pragma once

#include "../../src/llama-greedy.h"
#include "common.h"
#include "dflash-tree.h"

#include <stdexcept>

struct server_draft_proposal {
    llama_draft_proposal result{};
    int mode = 0;
    int budget = 0;
    int attempted = 0;
    int submitted = 0;
    int completed = 0;
    int checked = 0;

    void clear() {
        result = {};
        attempted = submitted = completed = checked = 0;
    }

    llama_draft_proposal * request(int width, int k, int leaves, int vocab, double temperature, double bias,
                                    llama_token anchor, llama_pos start, int max_draft, float temp) {
        result = {};
        if (!mode || !(temp <= 0) || (k != 8 && k != 16) || width < 2 || width > result.limit ||
                leaves < 2 || leaves > result.limit || (max_draft >= 0 && max_draft < width-1)) {
            return nullptr;
        }
        result.rows = width;
        result.budget = budget;
        result.k = k;
        result.leaves = leaves;
        result.vocab = vocab;
        result.start = start;
        result.anchor = anchor;
        result.temperature = temperature;
        result.bias = bias;
        result.check = mode == 2;
        ++attempted;
        return &result;
    }

    // Only the prefix structure is used after selection. Probability scores
    // are temporary priority-queue keys and never cross the device boundary.
    dflash_tree::plan take(const common_batch & batch, const dflash_tree::plan * reference) {
        dflash_tree::plan plan;
        if (!result.count) {
            return plan;
        }
        const int count = result.count;
        result.count = 0;
        if (result.rows < 2 || result.rows > result.limit || count < result.rows || count > result.max_nodes ||
                count != result.nodes() || result.rows != batch.size() || !result.submitted ||
                result.check != bool(reference) || (reference && int(reference->rows.size()) != count)) {
            throw std::runtime_error("inconsistent DFlash2 device proposal");
        }
        plan.rows.reserve(count);
        for (int i = 0; i < count; ++i) {
            const auto & src = result.tree[i];
            if (i < result.rows) {
                const auto & token = batch.tokens[i];
                if (token.id != src.linear || token.pos[0] != int64_t(result.start)+i) {
                    throw std::runtime_error("stale DFlash2 device proposal");
                }
            }
            if (reference) {
                const auto & ref = reference->rows[i];
                if (ref.id != src.id || ref.parent != src.parent || ref.depth != src.depth ||
                        ref.candidate != src.candidate || ref.rank != src.rank || ref.mask != uint32_t(src.mask)) {
                    throw std::runtime_error("DFlash2 device proposal differs from host tree");
                }
            }
            plan.rows.push_back({src.id, src.parent, src.depth, src.candidate, src.rank, 0.0, uint32_t(src.mask)});
        }
        for (unsigned mask = plan.rows[0].mask; mask; mask >>= 1) {
            ++plan.leaves;
        }
        if (reference && plan.leaves != reference->leaves) {
            throw std::runtime_error("DFlash2 proposal leaf count mismatch");
        }
        ++completed;
        checked += reference != nullptr;
        return plan;
    }
};
