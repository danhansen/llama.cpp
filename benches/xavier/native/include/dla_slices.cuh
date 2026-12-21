#pragma once

#include "dla_reset.cuh"

#include <cuda_runtime.h>

// NVDLA INT8 surfaces use CHW32. Each input partition has a separate
// per-token activation peak. One warp group packs a partition and folds
// in the reset of the dependency images prepared for the two engines.
namespace xavier_dla {

static __device__ __forceinline__ unsigned sm72_pack4_rn(float4 a, float inv) {
    const int x = __float2int_rn(a.x * inv), y = __float2int_rn(a.y * inv);
    const int z = __float2int_rn(a.z * inv), w = __float2int_rn(a.w * inv);
    unsigned  p;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(p) : "r"(w), "r"(z));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %0;" : "+r"(p) : "r"(y), "r"(x));
#else
    p = (x & 255u) | (y & 255u) << 8 | (z & 255u) << 16 | (w & 255u) << 24;
#endif
    return p;
}

static __device__ inline float warp_max(float v) {
#pragma unroll
    for (int i = 16; i > 0; i /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, i));
    }
    return v;
}

static __device__ __forceinline__ float4 times(float4 x, float4 y) {
    return make_float4(x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w);
}

static __device__ __forceinline__ float vmax(float4 x) {
    return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
}

// Split controls whether both engines share a single packed input (two
// projections) or each engine consumes its own half of K (one projection).
// A scaled input uses the inverse channel gains baked into the weights.
template <int K, int Parts, bool Split, bool Scaled>
static __global__ void pack_slices(const float4 * x,
                                   const float4 * inv,
                                   int2 *         first,
                                   int2 *         second,
                                   float *        peaks,
                                   dlaResetView   left,
                                   dlaResetView   right) {
    static_assert(K % 64 == 0 && K <= 2048 && Parts > 0 && (!Split || Parts % 2 == 0));
    const int      t = blockIdx.x, j = blockIdx.y, u = threadIdx.x, c = u * 8, n = gridDim.x;
    const unsigned at = (t + j * n) * blockDim.x + u;
    dlaResetAt(left, at);
    dlaResetAt(right, at);
    constexpr int    nw = (K + 255) / 256;
    __shared__ float mx[nw];
    float4           a = {}, b = {};
    if (c < K) {
        const int f = (j * K + c) / 4, i = t * (K * Parts / 4) + f;
        a = x[i];
        b = x[i + 1];
        if constexpr (Scaled) {
            a = times(a, __ldg(inv + f));
            b = times(b, __ldg(inv + f + 1));
        }
    }
    float v = warp_max(fmaxf(vmax(a), vmax(b)));
    if (!(u % 32)) {
        mx[u / 32] = v;
    }
    __syncthreads();
    const float peak = warp_max(u % 32 < nw ? mx[u % 32] : 0.f);
    if (!u) {
        peaks[t * Parts + j] = peak;
    }
    if (c < K) {
        constexpr int tiles                = Split ? Parts / 2 : Parts;
        const float   f                    = peak > 0 ? 127.f / peak : 0.f;
        const int     i                    = ((c / 32) * n + t) * 4 + (c % 32) / 8;
        int2 *        dst                  = Split && j >= tiles ? second : first;
        dst[(j % tiles) * (n * K / 8) + i] = make_int2(sm72_pack4_rn(a, f), sm72_pack4_rn(b, f));
    }
}

// The four output fragments and scales are described by disjoint slices.
// Their peak values occupy one float4 per token.
struct Codes {
    static constexpr int slices = 4;
    const char4 *        x[slices];
    const float4 *       s[slices];
};

static __device__ __forceinline__ float4 dot(Codes a, int col, int pos, float4 peak) {
    const float p[] = { peak.x, peak.y, peak.z, peak.w };
    float4      q   = {};
#pragma unroll
    for (int j = 0; j < Codes::slices; j++) {
        auto v = a.x[j][pos];
        auto f = a.s[j][col];
        q.x += v.x * f.x * p[j];
        q.y += v.y * f.y * p[j];
        q.z += v.z * f.z * p[j];
        q.w += v.w * f.w * p[j];
    }
    return q;
}

}  // namespace xavier_dla
