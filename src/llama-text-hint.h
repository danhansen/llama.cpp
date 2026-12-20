#pragma once

#include "llama.h"

// Internal optional hooks. The server must also run with a library that
// provides only the original hint or neither entry point.
constexpr int llama_text_hint_history = 32;
constexpr int llama_text_hint_batch_max = 4096;

extern "C" {
    LLAMA_API bool sm72_can_hint_text(const llama_model * model) noexcept;
    LLAMA_API int sm72_hint_text(const llama_model * model, const llama_token * tokens, int size, int first) noexcept;
}
