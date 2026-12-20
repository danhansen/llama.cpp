#pragma once

#include "common-arch.cuh"

// An SM70 cubin or PTX image can run on Xavier but it does not contain
// the specialized kernels guarded by __CUDA_ARCH__ == 720.
static inline bool sm72_compiled(int cc) {
#if defined(__CUDA_ARCH_LIST__)
    return cc == 720 && ggml_cuda_has_arch(720);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}
