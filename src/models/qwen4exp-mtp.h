#pragma once

#include "llama.h"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <vector>

// These ranges describe one tokenizer. A different vocabulary needs its
// own language coverage measurements before shortening the proposal head.
// The target always sees the whole vocabulary.
namespace qwen4exp_mtp {

constexpr int vocab = 248320;
constexpr int ordinary_end = 248000;
constexpr int history = 48;
constexpr int first_band = 94208;
constexpr int second_band = 131072;

inline int parse(const char * value) {
    if (!value) {
        return 0;
    }
    int rows = 0;
    const char * end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, rows);
    return result.ec == std::errc() && result.ptr == end && rows >= 4096 && rows < vocab && rows % 256 == 0 ? rows : 0;
}

inline bool eligible(const ggml_tensor * output, const ggml_tensor * input, bool adapted, bool transformed) {
    if (adapted || transformed || !output || !input || output->ne[0] != input->ne[0] ||
        output->ne[1] != vocab || input->ne[1] != 1 || !ggml_is_matrix(input) || !ggml_is_matrix(output) ||
        !ggml_is_contiguous(output)) {
        return false;
    }
    switch (output->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q4_K:
            return true;
        default:
            return false;
    }
}

inline int select(const std::vector<llama_token> & previous, int requested) {
    int outside = 0;
    int high = 0;
    int seen = 0;
    for (llama_token id : previous) {
        if (id < 0 || id >= ordinary_end) {
            continue;
        }
        ++seen;
        outside += id >= first_band;
        high += id >= second_band;
    }
    if (seen < 8 || high >= 3) {
        return vocab;
    }
    return outside >= 4 ? std::max(requested, second_band) : requested;
}

} // namespace qwen4exp_mtp
