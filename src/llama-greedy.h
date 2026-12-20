#pragma once

#include "llama.h"

// Internal token-only decode for a caller that has already validated its
// sampler. The topology describes one complete, ordered, all-output batch.
// With count == 0 normal logits are available. A successful compact decode
// has no host logits unless the caller explicitly requested a comparison.
struct llama_greedy_path {
    static constexpr int limit = 32;

    struct step {
        int32_t row;
        llama_token id;
    };

    int32_t rows = 0;
    int32_t parent[limit] = {};
    llama_token token[limit] = {};
    bool gather = false; // consume the device features in accepted order
    bool check = false;  // retain the complete scores for the reference sampler

    bool submitted = false;
    int32_t count = 0;
    step accepted[limit] = {};

    // Check structural integrity at the transfer boundary. A disabled edge
    // terminates before the matching token can become the next input row.
    bool valid(int32_t vocab) const {
        if (rows <= 0 || rows > limit || count < 0 || count > rows) {
            return false;
        }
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
            }
        }
        return true;
    }
};

// Completes the decode before returning, including the normal fallback.
// Keep a stable lookup name for optional callers when swapping libraries.
extern "C" LLAMA_API int32_t llama_decode_greedy_path(llama_context * ctx, const llama_batch_ext * batch, llama_greedy_path * path);
