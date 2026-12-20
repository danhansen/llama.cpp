#pragma once

#include <cstdlib>

// Keep presence-only switches distinct from numeric flags. Cache the result
// at the call site when a setting is fixed for the lifetime of the process.
static inline bool ggml_cuda_env_set(const char * name) {
    return std::getenv(name) != nullptr;
}

static inline int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = std::getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static inline bool ggml_cuda_env_flag(const char * name) {
    return ggml_cuda_env_int(name, 0) != 0;
}
