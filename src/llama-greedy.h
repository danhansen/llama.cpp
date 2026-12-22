#pragma once

#include "llama.h"

// Internal token-only decode for a caller that has already validated its
// sampler. The topology describes one complete, ordered, all-output batch.
// With count == 0 normal logits are available. A successful compact decode
// has no host logits unless the caller explicitly requested a comparison.
struct llama_greedy_path {
    static constexpr int limit = 64;

    struct step {
        int32_t row;
        llama_token id;
    };

    int32_t rows = 0;
    int32_t parent[limit] = {};
    llama_token token[limit] = {};
    bool gather = false; // consume the device features in accepted order
    bool check = false;  // retain the complete scores for the reference sampler

    bool defer_cap = false;    // fuse an eligible terminal cap into the score scan
    bool cooperative = false;  // prefer a grid barrier when the whole grid can reside

    bool submitted = false;
    int32_t count = 0;
    step accepted[limit] = {};

    // A plan is valid for one ordered batch only. Disabled edges can
    // carry sentinel IDs, but every enabled child must be its input token.
    bool matches(uint32_t n, const llama_token * input, const int32_t * indices) const {
        if (rows < 1 || rows > limit || uint32_t(rows) != n || !input || !indices) {
            return false;
        }
        for (int i = 0; i < rows; ++i) {
            if (indices[i] != i || parent[i] < -1 || parent[i] >= i ||
                    (parent[i] >= 0 && token[i] != input[i])) {
                return false;
            }
        }
        return true;
    }

    // Check structural integrity at the transfer boundary. A disabled edge
    // terminates before the matching token can become the next input row.
    bool valid(int32_t vocab) const {
        if (rows <= 0 || rows > limit || count < 0 || count > rows) {
            return false;
        }
        int expected = 0;
        for (int i = 0; i < rows; ++i) {
            const auto & current = accepted[i];
            if (i >= count) {
                if (current.row != -1 || current.id != -1) {
                    return false;
                }
            } else {
                if (current.row < 0 || current.row >= rows || current.id < 0 || current.id >= vocab) {
                    return false;
                }
                if (i == 0 ? current.row != 0 :
                        current.row <= accepted[i-1].row || parent[current.row] != accepted[i-1].row ||
                        token[current.row] != accepted[i-1].id) {
                    return false;
                }
                if (check) {
                    // Only comparison mode walks the tree on the host.
                    // Require the first matching child and a complete path.
                    if (current.row != expected) {
                        return false;
                    }
                    for (++expected; expected < rows; ++expected) {
                        if (parent[expected] == current.row && token[expected] == current.id) {
                            break;
                        }
                    }
                }
            }
        }
        return !check || count == 0 || expected == rows;
    }
};

// Completes the decode before returning, including the normal fallback.
// Version the private entry point when the in-memory plan size changes.
extern "C" LLAMA_API int32_t llama_decode_greedy_path_v2(llama_context * ctx, const llama_batch_ext * batch, llama_greedy_path * path);

// One complete deterministic draft block. The compact table contains both
// the tree and the ordinary greedy chain. Its rows never outlive the caller.
struct llama_draft_proposal {
    static constexpr int limit = 16;
    static constexpr int max_nodes = 64;
    struct node {
        llama_token id;
        int32_t parent;
        int32_t depth;
        int32_t candidate;
        int32_t rank;
        int32_t mask;
        llama_token linear;
    };

    int32_t rows = 0;
    int32_t budget = 0;
    int32_t k = 0;
    int32_t leaves = 0;
    int32_t vocab = 0;
    llama_pos start = -1;
    llama_token anchor = LLAMA_TOKEN_NULL;
    double temperature = 1.0;
    double bias = 0.0;
    bool check = false;

    bool submitted = false;
    int count = 0;
    node tree[max_nodes] = {};

    int nodes() const { return budget ? budget : rows; }

    // Only the anchor followed by the model's noise tokens may replace
    // the selector lattice with a compact deterministic proposal.
    bool matches(uint32_t n, const llama_token * tokens, const llama_pos * positions,
                 const int32_t * order, llama_token mask) const {
        if (rows < 2 || rows > limit || n != uint32_t(rows) || (k != 8 && k != 16) ||
                nodes() < rows || nodes() > max_nodes ||
                leaves < 1 || leaves > limit || vocab < k || vocab > (1 << 24) ||
                !tokens || !positions || !order || start < 0 || anchor < 0 || anchor >= vocab ||
                mask < 0 || mask >= vocab ||
                !(temperature >= 0.05 && temperature <= 10) || !(bias >= -2 && bias <= 2)) {
            return false;
        }
        for (int i = 0; i < rows; ++i) {
            if (order[i] != i || positions[i] != int64_t(start) + i || tokens[i] != (i ? mask : anchor)) {
                return false;
            }
        }
        return true;
    }

    // Check bounds and prefix membership before passing sequence IDs to
    // memory management. The host never evaluates candidate scores here.
    bool valid() const {
        if (rows < 2 || rows > limit || nodes() < rows || nodes() > max_nodes || leaves < 1 || leaves > limit ||
                tree[0].id != anchor || tree[0].linear != anchor || tree[0].parent != -1 ||
                tree[0].depth != 0 || tree[0].candidate != 0 || tree[0].rank != 0) {
            return false;
        }
        int masks[max_nodes] = {};
        int next = 0;
        for (int i = nodes()-1; i >= 0; --i) {
            const auto & v = tree[i];
            if (v.id < 0 || v.id >= vocab || (i < rows && (v.linear < 0 || v.linear >= vocab)) ||
                    v.candidate < 0 || v.candidate >= k || v.rank < 0 || v.rank >= k) {
                return false;
            }
            if (!masks[i]) {
                if (next >= leaves) return false;
                masks[i] = 1 << next++;
            }
            if (v.mask != masks[i]) {
                return false;
            }
            if (i) {
                if (v.parent < 0 || v.parent >= i || v.depth < 1 || v.depth >= rows || v.depth > i ||
                        tree[v.parent].depth != v.depth - 1) {
                    return false;
                }
                masks[v.parent] |= v.mask;
            }
        }
        return next <= leaves;
    }
};

// A hit without check mode returns the compact proposal only. An unsupported
// batch or a miss leaves the ordinary selector output available.
extern "C" LLAMA_API int32_t llama_decode_draft_proposal_v2(llama_context * ctx, const llama_batch_ext * batch,
                                                         llama_draft_proposal * draft);
