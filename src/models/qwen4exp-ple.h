#pragma once

#include "llama-hparams.h"

// History contains ple_ngram_size - 1 tokens, oldest first. Only a
// predecessor can cut the history. EOS at the current position hashes normally.
inline void qwen4exp_ple_rows(const llama_hparams & hp, llama_token token, const llama_token * history, int32_t * rows) {
    uint64_t mixed = uint64_t(token)*hp.ple_layer_multipliers[0];
    uint32_t head = 0;
    bool cut = false;
    for (uint32_t n = 1; n < hp.ple_ngram_size; ++n) {
        const llama_token prev = history[hp.ple_ngram_size - 1 - n];
        cut = cut || prev < 0 || uint32_t(prev) == hp.ple_eos_token_id;
        const uint64_t value = cut ? hp.ple_eos_token_id : uint32_t(prev);
        mixed ^= value*hp.ple_layer_multipliers[n];

        for (uint32_t i = 0; i < hp.ple_heads_per_ngram; ++i, ++head) {
            rows[head] = int32_t(mixed % hp.ple_head_vocab_sizes[head] + hp.ple_head_offsets[head]);
        }
    }
}
