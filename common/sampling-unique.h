#pragma once

#include "sampling.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace common_greedy {

// Only rank-preserving stages are allowed. A custom chain, grammar,
// reasoning budget or model suppression needs the original sampler.
inline bool eligible(const common_params_sampling & p) {
    if (p.n_probs != 0 || p.backend_sampling || p.ignore_eos || !p.logit_bias.empty() ||
        p.mirostat != 0 || p.temp != 0.0f || p.dynatemp_range != 0.0f ||
        p.samplers.empty() || p.samplers.back() != COMMON_SAMPLER_TYPE_TEMPERATURE ||
        p.min_keep != 0 || p.penalty_repeat != 1.0f || p.penalty_freq != 0.0f ||
        p.penalty_present != 0.0f || p.dry_multiplier != 0.0f || p.xtc_probability != 0.0f ||
        p.top_n_sigma != -1.0f || p.typ_p != 1.0f || !(p.top_p > 0.0f && p.top_p <= 1.0f) ||
        !(p.min_p >= 0.0f && p.min_p <= 1.0f) || p.top_k < 1 || p.top_k > 128) {
        return false;
    }
    static const std::vector<common_sampler_type> supported = {
        COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_DRY, COMMON_SAMPLER_TYPE_TOP_N_SIGMA,
        COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TYPICAL_P, COMMON_SAMPLER_TYPE_TOP_P,
        COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_XTC, COMMON_SAMPLER_TYPE_TEMPERATURE,
    };
    return p.samplers == supported;
}

// Rank finite scores in blocks, then look for duplicate winners only in
// the winning block. The first pass orders nonnegative scores exactly and
// places every negative score below them. With only negative scores, use
// the reverse bit ordering in a second pass. Neither pass needs fast math.
template<bool Negative>
inline llama_token block_max(const float * logits, int32_t n) {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    constexpr int32_t block = 1024;
    uint32_t peak = 0, magnitude = 0;
    int32_t winner = -1;
    for (int32_t lo = 0; lo < n; ) {
        const int32_t hi = lo + std::min(n - lo, block);
        uint32_t local = 0, max_abs = 0;
        for (int32_t i = lo; i < hi; ++i) {
            uint32_t bits;
            memcpy(&bits, logits+i, sizeof(bits));
            local = std::max(local, Negative ? ~bits : bits ^ 0x80000000u);
            max_abs = std::max(max_abs, bits & 0x7fffffffu);
        }
        magnitude = std::max(magnitude, max_abs);
        if (local >= peak) {
            winner = local == peak ? -1 : lo;
            peak = local;
        }
        lo = hi;
    }
    if (magnitude >= 0x7f800000u) {
        return LLAMA_TOKEN_NULL;
    }
    if constexpr (!Negative) {
        if (peak < 0x80000000u) {
            return block_max<true>(logits, n);
        }
    }
    const uint32_t best = Negative ? ~peak : peak ^ 0x80000000u;
    if (winner < 0 || (best & 0x7f800000u) == 0) {
        return LLAMA_TOKEN_NULL; // cross-block tie, signed zero or denormal
    }
    uint32_t count = 0, chosen = 0;
    const int32_t end = winner + std::min(n - winner, block);
    for (int32_t i = winner; i < end; ++i) {
        uint32_t bits;
        memcpy(&bits, logits+i, sizeof(bits));
        const bool hit = bits == best;
        count += hit;
        chosen |= hit ? uint32_t(i) : 0;
    }
    return count == 1 ? llama_token(chosen) : LLAMA_TOKEN_NULL;
}

inline llama_token unique_max(const float * logits, int32_t n) {
    return block_max<false>(logits, n);
}

} // namespace common_greedy

// A token-only path may skip the CPU sampler only when none of its
// configured stages can change the winning token. The decoding context
// separately excludes active backend samplers.
bool common_sampler_can_unique_greedy(const common_sampler * smpl, const llama_context * ctx);
void common_sampler_clear_candidates(common_sampler * smpl);

// Token only. No candidate array is populated. On a miss, run the regular
// sampler. In either case the caller must accept the chosen token once.
llama_token common_sampler_try_unique_greedy(common_sampler * smpl, llama_context * ctx, int idx);
