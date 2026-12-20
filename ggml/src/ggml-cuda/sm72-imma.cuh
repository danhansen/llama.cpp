#pragma once

#include "common-arch.cuh"

// An SM70 cubin or PTX image can run on Xavier but it does not contain
// the specialized SM72 tensor core kernels.
static inline bool sm72_imma_compiled(int cc) {
#if defined(__CUDA_ARCH_LIST__)
    return cc == 720 && ggml_cuda_has_arch(720);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <mma.h>

static __device__ __forceinline__ float sm72_amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// The first sample occupies the low byte. Both dense and routed packers use round-to-nearest-even.
static __device__ __forceinline__ unsigned sm72_pack4_rn(float4 v, float inv) {
    const int x = __float2int_rn(v.x*inv);
    const int y = __float2int_rn(v.y*inv);
    const int z = __float2int_rn(v.z*inv);
    const int w = __float2int_rn(v.w*inv);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    unsigned r;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;"  : "=r"(r) : "r"(w), "r"(z));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %0;" : "+r"(r) : "r"(y), "r"(x));
    return r;
#else
    return (x & 255u) | (y & 255u) << 8 | (z & 255u) << 16 | (w & 255u) << 24;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
using sm72_acc8 = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int>;

// One lane supplies two four-byte words per operand in the Xavier fragment layout.
static __device__ __forceinline__ void sm72_imma_k16(
        sm72_acc8 & acc, unsigned w0, unsigned w1, unsigned x0, unsigned x1) {
    using namespace nvcuda::wmma;
    fragment<matrix_a, 16, 16, 16, signed char, row_major> a;
    fragment<matrix_b, 16, 16, 16, signed char, col_major> b;
    static_assert(a.num_elements == 8 && b.num_elements == 8 && sm72_acc8::num_elements == 8);
    memcpy(a.x,     &w0, 4);
    memcpy(a.x + 4, &w1, 4);
    memcpy(b.x,     &x0, 4);
    memcpy(b.x + 4, &x1, 4);
    mma_sync(acc, a, b, acc);
}
#endif
#endif
