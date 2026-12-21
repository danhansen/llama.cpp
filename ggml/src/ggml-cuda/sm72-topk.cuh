#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Exact selection for very wide, contiguous float rows with small K.
// The low word of every key breaks ties in favor of the lower column.
// This matches the membership rule of the radix path, including signed
// zero and the ordering of nonfinite bit patterns. Output order may differ.
namespace sm72_topk {

using key_t = unsigned long long;

static __device__ __forceinline__ unsigned ordered(float x) {
    const unsigned bits = __float_as_uint(x);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

static __device__ __forceinline__ key_t key(unsigned score, unsigned col) {
    // Even a score of zero outranks the padding sentinel for every int column.
    return (static_cast<key_t>(score) << 32) | ~col;
}

template<typename T>
static __device__ __forceinline__ T warp_max(T x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const T y = __shfl_down_sync(0xffffffffu, x, d);
        x = x > y ? x : y;
    }
    return x;
}

// Every excluded group is dominated by the winning column in each of
// K distinct groups. Ranking the groups needs their scores only. Equal
// maxima are ordered by group number because the groups are contiguous.
template<int G>
static __global__ void top_k_peak_groups(const float * __restrict__ src, unsigned * __restrict__ peaks,
                                         int width, int ng) {
    const int lane  = threadIdx.x % 32;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= ng) {
        return;
    }
    const float * row = src + size_t(blockIdx.y) * width;
    unsigned best = 0;
#pragma unroll
    for (int i = 0; i < G; i += 32) {
        const int col = group * G + i + lane;
        best = max(best, col < width ? ordered(row[col]) : 0u);
    }
    best = warp_max(best);
    if (lane == 0) {
        peaks[size_t(blockIdx.y) * ng + group] = best;
    }
}

// Reduce register-resident candidates. Publish one winner per warp,
// then one per block. Only the owner removes the elected key.
template<int K, int T, int N>
static __device__ __forceinline__ void select(key_t (&local)[N], key_t * scratch, int * indices) {
    constexpr int warps = T / 32;
    static_assert(T % 32 == 0 && warps <= 32);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
#pragma unroll 1
    for (int rank = 0; rank < K; ++rank) {
        key_t best = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            best = best > local[i] ? best : local[i];
        }
        best = warp_max(best);
        if (lane == 0) {
            scratch[warp] = best;
        }
        __syncthreads();
        if (warp == 0) {
            best = warp_max(lane < warps ? scratch[lane] : 0ull);
            if (lane == 0) {
                indices[rank] = static_cast<int>(~static_cast<unsigned>(best));
                scratch[warps] = best;
            }
        }
        __syncthreads();
        const key_t winner = scratch[warps];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            local[i] = local[i] == winner ? 0ull : local[i];
        }
    }
}

// The elected groups and final indices use separate space because
// not every warp finishes loading its candidates at the same time.
template<int K, int G, int T, int Limit>
static __global__ void top_k_select_groups(const float * __restrict__ src, const unsigned * __restrict__ peaks,
                                           int * __restrict__ dst, int width, int ng) {
    constexpr int groups_per_thread = (Limit / G + T - 1) / T;
    constexpr int candidates_per_thread = (K * G + T - 1) / T;
    static_assert(Limit % G == 0 && G % 32 == 0 && K >= 1 && K <= T);
    __shared__ key_t scratch[T / 32 + 1];
    __shared__ int groups[K];
    __shared__ int result[K];
    key_t maxima[groups_per_thread];
#pragma unroll
    for (int i = 0; i < groups_per_thread; ++i) {
        const int g = i * T + threadIdx.x;
        maxima[i] = g < ng ? key(peaks[size_t(blockIdx.x) * ng + g], g) : 0ull;
    }
    select<K, T>(maxima, scratch, groups);

    const float * row = src + size_t(blockIdx.x) * width;
    key_t candidates[candidates_per_thread];
#pragma unroll
    for (int i = 0; i < candidates_per_thread; ++i) {
        const int slot = i * T + threadIdx.x;
        const int col = slot < K * G ? groups[slot / G] * G + slot % G : width;
        candidates[i] = col < width ? key(ordered(row[col]), col) : 0ull;
    }
    select<K, T>(candidates, scratch, result);
    if (threadIdx.x < K) {
        dst[size_t(blockIdx.x) * K + threadIdx.x] = result[threadIdx.x];
    }
}

constexpr int limit = 262144;

// The caller provides ceil(width / G) unsigned scores per row on the
// same stream. At least K real groups are required for the first election.
template<int K, int G = 128, int T = 512>
static void launch(const float * src, int * dst, unsigned * peaks, int width, int rows, cudaStream_t stream) {
    const int ng = (width + G - 1) / G;
    top_k_peak_groups<G><<<dim3((ng + 7) / 8, rows), 256, 0, stream>>>(src, peaks, width, ng);
    top_k_select_groups<K, G, T, limit><<<rows, T, 0, stream>>>(src, peaks, dst, width, ng);
}

} // namespace sm72_topk
