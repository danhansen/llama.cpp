// One row per target prediction. Each increasing path begins at row zero.
// Scores can always be reread by the original sampler on an ambiguous maximum.
#pragma once

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace sm72_choice {

constexpr int max_rows = 64;
constexpr unsigned full = 0xffffffffu;

// The second pass reads one decision column per lane. Striped summaries
// keep the reads contiguous. Paired lanes split the column when it fits.
enum class mapping { rows, striped, paired };

struct tree {
    int rows;
    int parent[max_rows]; // smaller row, or -1 to disable an edge (including EOS)
    int token[max_rows];
};

struct transform {
    float multiplier;
    float inverse_cap;
    float cap;
};

struct pick {
    uint32_t key;
    int      id;
};

__device__ __forceinline__ pick merge(pick a, pick b) {
    // Equal maxima invalidate the result even across warp and block boundaries.
    // A later, strictly higher score can still replace a tie.
    const int id = b.key > a.key ? b.id : a.id;
    return { max(a.key, b.key), a.key == b.key ? -1 : id };
}

__device__ __forceinline__ float capped(float value, transform op) {
    // Keep the two rounding points of SCALE -> SCALE -> TANH -> SCALE.
    const float scaled = __fmaf_rn(op.multiplier, value, 0.0f);
    return tanhf(op.inverse_cap * scaled) * op.cap;
}

// The projection is private. Only a comparison or an ambiguous path needs
// ordinary scores. The fast path never writes this matrix back to memory.
static __global__ void choice_materialize(float * logits, int n, transform op) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(n)) {
        logits[i] = capped(logits[i], op);
    }
}

template<bool ApplyCap>
__device__ __forceinline__ pick rank(float value, int id, transform op) {
    if constexpr (ApplyCap) {
        value = capped(value, op);
    }
    const unsigned u = __float_as_uint(value);
    const unsigned exponent = u & 0x7f800000u;
    const unsigned ordered = u ^ ((0u - (u >> 31)) | 0x80000000u);
    // Poison any non-finite row, even when the bad score would not have won.
    // A zero or a subnormal is ambiguous only if it is the maximum.
    const bool bad = exponent == 0x7f800000u;
    return { bad ? full : ordered, bad || exponent == 0 ? -1 : id };
}

__device__ __forceinline__ pick warp_reduce(pick p) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const pick q = { __shfl_down_sync(full, p.key, d), __shfl_down_sync(full, p.id, d) };
        p = merge(p, q);
    }
    return p;
}

template<bool ApplyCap, int Threads, mapping Order>
__device__ __forceinline__ void scan(const float * logits, int cols, int groups, transform op, pick * summary) {
    static_assert(Threads >= 32 && Threads <= 1024 && Threads % 32 == 0);
    __shared__ pick winners[Threads / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int row  = blockIdx.y;
    const int from = blockIdx.x * Threads + tid;
    const int step = groups * Threads;
    const float * values = logits + size_t(row) * cols;
    pick best = { 0, -1 };
    // Prefer aligned loads but accept any row length and stride.
    if ((reinterpret_cast<uintptr_t>(values) & 15u) == 0) {
        for (int j = from; j < cols / 4; j += step) {
            const float4 v = reinterpret_cast<const float4 *>(values)[j];
            const pick a = merge(rank<ApplyCap>(v.x, 4*j,   op), rank<ApplyCap>(v.y, 4*j+1, op));
            const pick b = merge(rank<ApplyCap>(v.z, 4*j+2, op), rank<ApplyCap>(v.w, 4*j+3, op));
            best = merge(best, merge(a, b));
        }
        const int tail = (cols & ~3) + from;
        if (tail < cols) {
            best = merge(best, rank<ApplyCap>(values[tail], tail, op));
        }
    } else {
        for (int j = from; j < cols; j += step) {
            best = merge(best, rank<ApplyCap>(values[j], j, op));
        }
    }
    best = warp_reduce(best);
    if (!lane) {
        winners[tid >> 5] = best;
    }
    __syncthreads();
    if (tid < 32) {
        best = warp_reduce(lane < Threads / 32 ? winners[lane] : pick{ 0, -1 });
        if (!lane) {
            const int dst = Order == mapping::rows ? row * groups + blockIdx.x : blockIdx.x * gridDim.y + row;
            summary[dst] = best;
        }
    }
}

template<bool ApplyCap, int Threads, mapping Order = mapping::rows>
static __global__ void choice_scan(const float * logits, int cols, transform op, pick * summary) {
    scan<ApplyCap, Threads, Order>(logits, cols, gridDim.x, op, summary);
}

// The first warp reduces the small table and traverses the tree. Each lane
// owns one output position. A miss anywhere on the chosen path cancels the
// entire operation before either features or sampler state can be changed.
template<mapping Order>
__device__ __forceinline__ int2 walk(const pick * summary, int groups, const tree & plan) {
    const int lane = threadIdx.x;
    const bool live = lane < plan.rows;
    pick best = { 0, -1 };
    const bool paired = Order == mapping::paired && plan.rows <= 16;
    const int row_lane = paired ? lane & 15 : lane;
    if (row_lane < plan.rows) {
        for (int i = paired ? lane >> 4 : 0; i < groups; i += paired ? 2 : 1) {
            const int slot = Order == mapping::rows ? row_lane * groups + i : i * plan.rows + row_lane;
            best = merge(best, summary[slot]);
        }
    }
    if (paired) {
        const pick other = { __shfl_xor_sync(full, best.key, 16), __shfl_xor_sync(full, best.id, 16) };
        best = merge(best, other);
    }
    const int parent = plan.parent[lane];
    const int edge   = plan.token[lane];
    int2 item = make_int2(-1, -1);
    int row = 0;
    for (int i = 0; row >= 0; ++i) {
        const int next = __shfl_sync(full, best.id, row);
        if (next < 0) {
            return make_int2(-1, -1);
        }
        if (i == lane) {
            item = make_int2(row, next);
        }
        const unsigned children = __ballot_sync(full, live && lane > row && parent == row && edge == next);
        row = __ffs(children) - 1; // first matching child, or leave the tree
    }
    return item;
}

// For a second warp's worth of rows, keep both decisions in the same
// lane. All lanes visit the same row. The lower ballot wins duplicate
// edges, including when the match in the upper half has a lower lane ID.
__device__ __forceinline__ void walk_wide(const pick * summary, int groups, const tree & plan, int2 (&items)[2]) {
    const int lane = threadIdx.x;
    int id[2], parent[2], edge[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int index = 32*half + lane;
        pick p{0, -1};
        if (index < plan.rows) {
            for (int j = 0; j < groups; ++j) p = merge(p, summary[index*groups + j]);
        }
        id[half] = p.id;
        parent[half] = index < plan.rows ? plan.parent[index] : -1;
        edge[half] = plan.token[index];
        items[half] = make_int2(-1, -1);
    }
    int row = 0;
    for (int i = 0; row >= 0; ++i) {
        const int next = __shfl_sync(full, row < 32 ? id[0] : id[1], row & 31);
        if (next < 0) {
            items[0] = items[1] = make_int2(-1, -1);
            return;
        }
        if (lane == i)      items[0] = make_int2(row, next);
        if (lane + 32 == i) items[1] = make_int2(row, next);
        const unsigned lo = __ballot_sync(full, parent[0] == row && edge[0] == next);
        const unsigned hi = __ballot_sync(full, parent[1] == row && edge[1] == next);
        row = lo ? __ffs(lo) - 1 : (hi ? __ffs(hi) + 31 : -1);
    }
}

template<int Threads, mapping Order, bool Wide = false>
__device__ __forceinline__ void finish(const pick * summary, int groups, const tree & plan, int2 * result,
                                      const float * src, float * dst, int width) {
    static_assert(!Wide || Order == mapping::rows);
    __shared__ int path[Wide ? 64 : 32];
    const int block = blockIdx.y * gridDim.x + blockIdx.x;
    if (threadIdx.x < 32) {
        int2 items[2];
        if constexpr (Wide) {
            walk_wide(summary, groups, plan, items);
        } else {
            items[0] = walk<Order>(summary, groups, plan);
        }
#pragma unroll
        for (int h = 0; h < (Wide ? 2 : 1); ++h) {
            const int idx = threadIdx.x + h*32;
            if (block == 0 && idx < plan.rows) result[idx] = items[h];
            path[idx] = items[h].x;
        }
    }
    if (width == 0) {
        return;
    }
    __syncthreads();
    if (path[0] < 0) {
        return;
    }
    // Own complete columns. Paths are strictly increasing, so overwriting
    // earlier rows cannot disturb a later read. Padding always uses the root.
    for (int j = block * Threads + threadIdx.x; j < width; j += gridDim.x * gridDim.y * Threads) {
        for (int i = 0; i < plan.rows; ++i) {
            const int row = max(path[i], 0);
            if (src != dst || row != i) {
                dst[i * width + j] = src[row * width + j];
            }
        }
    }
}

// Ordinary kernel boundary instead of a grid barrier. Optionally gather
// features in the same launch as path selection, with no upload of row IDs.
template<int Threads, mapping Order = mapping::rows, bool Wide = false>
static __global__ void choice_finish(const pick * summary, int groups, tree plan, int2 * result,
                                     const float * src, float * dst, int width) {
    finish<Threads, Order, Wide>(summary, groups, plan, result, src, dst, width);
}

// Launch only after checking cooperative launch support and occupancy for
// this specialization. There are no software spin barriers.
template<bool ApplyCap, int Threads, mapping Order = mapping::rows>
static __global__ void choice_cooperative(const float * logits, int cols, transform op, pick * summary,
                                          tree plan, int2 * result, const float * src, float * dst, int width) {
    scan<ApplyCap, Threads, Order>(logits, cols, gridDim.x, op, summary);
    cooperative_groups::this_grid().sync();
    finish<Threads, Order>(summary, gridDim.x, plan, result, src, dst, width);
}

} // namespace sm72_choice
