// Select a best-first prefix tree and a greedy chain from a transition lattice.
// Each candidate lives in one thread until it is selected or its parent is
// closed by the leaf budget. No host queue or intermediate copy is needed.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace sm72_proposal {

struct row {
    int id;
    int parent;
    int depth;
    int candidate;
    int rank;
    int mask;
    int linear;
};

struct winner {
    double score;
    int index;
};

constexpr unsigned full = 0xffffffffu;
constexpr double empty = -1.0e300;

// Flattened index orders ties by parent and then candidate, just as the
// reference priority queue. The reduction is replicated in every lane.
template<int Size = 32>
__device__ __forceinline__ winner best(winner x, unsigned mask = full) {
#pragma unroll
    for (int d = Size / 2; d; d >>= 1) {
        const winner other{__shfl_xor_sync(mask, x.score, d, Size), __shfl_xor_sync(mask, x.index, d, Size)};
        if (other.score > x.score || (other.score == x.score && other.index < x.index)) {
            x = other;
        }
    }
    return x;
}

__device__ __forceinline__ bool valid_id(float x, int vocab) {
    return x >= 0 && x < vocab && x == truncf(x);
}

// Launch exactly K * MaxRows threads. Position zero is the anchor. All
// subsequent rows contain K token IDs and K predecessor-conditioned groups
// of K scores. A zero root mask requests ordinary host selection.
template<int K, int MaxRows>
static __global__ void proposal_select(const float * lattice, int stride, int rows, int anchor, int vocab,
                                       int limit, double temperature, double bias, row * output) {
    static_assert((K == 8 || K == 16) && MaxRows == 16);
    constexpr int warps = K * MaxRows / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = tid / K;
    const int candidate = tid % K;
    const unsigned mask = ((1u << K)-1u) << (lane - candidate);
    __shared__ row nodes[MaxRows];
    __shared__ double prefix[MaxRows];
    __shared__ winner partial[warps];
    __shared__ unsigned expanded;
    __shared__ int leaves;
    __shared__ int consumed;

    if (tid < rows) {
        output[tid] = {};
    }
    if (tid == 0) {
        nodes[0] = {anchor, -1, 0, 0, 0, 0, anchor};
        prefix[0] = 0;
        expanded = 0;
        leaves = 1;
        consumed = -1;
    }
    __syncthreads();

    double score = empty;
    for (int i = 0; i < rows-1; ++i) {
        bool invalid = false;
        if (group == i) {
            const row prev = nodes[i];
            const float * next = lattice + size_t(prev.depth + 1)*stride;
            const float s = next[(1 + prev.candidate)*K + candidate];
            invalid = !isfinite(s) || !valid_id(next[candidate], vocab);
            const auto mx = best<K>({s, candidate}, mask);
            const double value = (double(s) - mx.score) / temperature;
            const double weight = exp(value);
            // Keep the CPU accumulation order. A different reduction tree
            // can change which near-tied sibling is admitted to the budget.
            double sum = 0.0;
#pragma unroll
            for (int j = 0; j < K; ++j) {
                sum += __shfl_sync(mask, weight, j, K);
            }
            score = prefix[i] + value - log(sum) + bias;
            invalid |= !isfinite(score);
            if (limit == 1 && candidate != mx.index) {
                score = empty;
            }
        }
        if (consumed == tid || (leaves >= limit && (expanded & (1u << group)))) {
            score = empty;
        }
        const winner local = best({score, tid});
        if (lane == 0) {
            partial[tid/32] = local;
        }
        if (__syncthreads_or(invalid)) {
            return;
        }

        if (tid < 32) {
            const winner next = best(lane < warps ? partial[lane] : winner{empty, 0});
            const int parent = next.index / K;
            const int j = next.index % K;
            const row prev = nodes[parent];
            const float * ids = lattice + size_t(prev.depth + 1)*stride;
            const float * s = ids + (1 + prev.candidate)*K;
            const bool ahead = lane < K && (s[lane] > s[j] || (s[lane] == s[j] && lane < j));
            const int rank = __popc(__ballot_sync(full, ahead));
            if (lane == 0) {
                nodes[i+1] = {int(ids[j]), parent, prev.depth+1, j, rank, 0, 0};
                prefix[i+1] = next.score;
                consumed = next.index;
                leaves += (expanded >> parent) & 1u;
                expanded |= 1u << parent;
            }
        }
        __syncthreads();
    }

    // The server also consumes the linear proposal if only one prefix is
    // active. That chain can extend past the deepest admitted branch.
    if (tid < 32) {
        int pred = 0;
        for (int i = 1; i < rows; ++i) {
            const float * ids = lattice + size_t(i)*stride;
            const float s = lane < K ? ids[(pred+1)*K+lane] : 0.0f;
            if (__any_sync(full, lane < K && (!isfinite(s) || !valid_id(ids[lane], vocab)))) {
                return;
            }
            pred = best({lane < K ? double(s) : empty, lane}).index;
            if (lane == 0) {
                nodes[i].linear = int(ids[pred]);
            }
        }
        if (lane == 0) {
            int next = 0;
            for (int i = rows-1; i > 0; --i) {
                if (!nodes[i].mask) {
                    nodes[i].mask = 1 << next++;
                }
                nodes[nodes[i].parent].mask |= nodes[i].mask;
            }
        }
        __syncwarp();
        if (lane < rows) {
            output[lane] = nodes[lane];
        }
    }
}

} // namespace sm72_proposal
