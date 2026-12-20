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

// A rectangular reduction over raw logits is vectorizable without fast
// floating-point math. Float order is encoded by reversing negatives
// and flipping the sign bit on nonnegatives. Normalize both signed zeros.
// A tie must be resolved by the actual sampler's partial sort.
inline uint32_t rank_key(uint32_t bits) {
    if ((bits << 1) == 0) {
        bits = 0;
    }
    return bits ^ (0x80000000u | (0u - (bits >> 31)));
}

inline llama_token unique_max(const float * logits, int32_t n) {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    uint32_t peak = 0;
    uint32_t magnitude = 0;
    for (int32_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, logits+i, sizeof(bits));
        peak = std::max(peak, rank_key(bits));
        magnitude = std::max(magnitude, bits & 0x7fffffffu);
    }
    if (magnitude >= 0x7f800000u) {
        return LLAMA_TOKEN_NULL;
    }
    // Compare the original bits to avoid repeating the key transformation.
    const uint32_t best = peak ^ (peak >> 31 ? 0x80000000u : 0xffffffffu);
    if ((best & 0x7f800000u) == 0) {
        return LLAMA_TOKEN_NULL; // honor the sampler's denormal and signed-zero handling
    }
    uint32_t count = 0;
    uint32_t chosen = 0;
    for (int32_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, logits+i, sizeof(bits));
        const bool hit = bits == best;
        count += hit;
        chosen |= hit ? uint32_t(i) : 0;
    }
    return count == 1 ? llama_token(chosen) : LLAMA_TOKEN_NULL;
}

} // namespace common_greedy

// Token only. No candidate array is populated. On a miss, run the regular
// sampler. In either case the caller must accept the chosen token once.
llama_token common_sampler_try_unique_greedy(common_sampler * smpl, llama_context * ctx, int idx);
