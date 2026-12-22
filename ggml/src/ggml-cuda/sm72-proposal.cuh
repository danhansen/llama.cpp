// Select a best-first prefix tree and a greedy chain from a transition lattice.
// Compute distributions independently, then let one warp maintain the
// prefix queue. No intermediate host copy or host queue is needed.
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

// Precompute the independent distributions for every (depth, predecessor)
// before the dependent tree walk. Keep the two terms separate to preserve
// the rounding of prefix + delta - log(sum) + bias.
struct alignas(16) transition {
    double delta;
    int id;
    int rank;
};

struct alignas(16) normalizer {
    double log_sum;
    int greedy;
    int token;
};

// K threads per predecessor, K predecessors per position. The grid covers
// positions 1 through rows-1. All partial input rows are checked in full.
template<int K>
static __global__ void proposal_prepare(const float * lattice, int stride, int rows, int vocab, double temperature,
                                         transition * choices, normalizer * norms) {
    static_assert(K == 8 || K == 16);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = tid / K;
    const int depth = index/K+1;
    if (depth >= rows) {
        return;
    }
    const unsigned mask = ((1u << K)-1u) << ((tid & 31) & ~(K-1));
    const int c = tid % K;
    const float * ids = lattice + size_t(depth)*stride;
    const float s = ids[(index%K+1)*K+c];
    const bool invalid = __any_sync(mask, !isfinite(s) || !valid_id(ids[c], vocab));
    const auto mx = best<K>({s,c}, mask);
    const double delta = (double(s)-mx.score) / temperature;
    const double w = exp(delta);
    int rank = 0;
    double sum = 0.0;
#pragma unroll
    for (int j=0; j<K; ++j) {
        const float other = __shfl_sync(mask, s, j, K);
        rank += other > s || (other == s && j < c);
        sum += __shfl_sync(mask, w, j, K);
    }
    choices[tid] = { delta, invalid ? -1 : int(ids[c]), rank };
    if (c == 0) {
        norms[index] = { log(sum), mx.index, invalid ? -1 : int(ids[mx.index]) };
    }
}

// Only the denominator and the argmax need to survive between kernels.
// Each dependent step can load its operands from a shared-memory copy
// of the compact lattice instead of fetching two distributions from DRAM.
struct alignas(16) summary {
    double log_sum;
    float maximum;
    int greedy;
};

template<int K>
static __global__ void proposal_terms(const float * lattice, int stride, int rows, int vocab, double temperature,
                                       summary * sums) {
    static_assert(K == 8 || K == 16);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = tid / K;
    const int depth = index/K+1;
    if (depth >= rows) {
        return;
    }
    const int lane = tid & 31;
    const int c = tid % K;
    const unsigned mask = ((1u << K)-1u) << (lane-c);
    const float * ids = lattice + size_t(depth)*stride;
    const float s = ids[(index%K+1)*K+c];
    const bool invalid = __any_sync(mask, !isfinite(s) || !valid_id(ids[c], vocab));
    float mx = s;
#pragma unroll
    for (int d=K/2; d; d>>=1) {
        mx = fmaxf(mx,__shfl_xor_sync(mask,mx,d,K));
    }
    const int greedy = __ffs(__ballot_sync(mask, s==mx) & mask) - 1 - (lane-c);
    const double delta = double(s) - mx;
    const double w = exp(temperature == 1.0 ? delta : delta/temperature);
    double sum = 0.0;
#pragma unroll
    for (int j=0; j<K; ++j) {
        sum += __shfl_sync(mask,w,j,K);
    }
    if (c == 0) {
        sums[index] = {log(sum), mx, invalid ? -1 : greedy};
    }
}

// Lane i retains the best unconsumed child of prefix i. In each round only
// two parents change: the new node and the previous winner. The two halves
// of the warp can therefore refresh the whole queue without a block barrier.
template<int K, bool Staged>
static __device__ __forceinline__ void walk(const transition * choices, const normalizer * norms,
        const float * data, const summary * sums, int rows, int anchor, int limit,
        double temperature, double bias, row * output) {
    static_assert(K == 8 || K == 16);
    const int lane = threadIdx.x;
    const int slot = lane & 15;
    row mine = {anchor, -1, 0, 0, 0, 0, anchor};
    unsigned used = 0;
    double prefix = 0;
    int last = -1;
    int leaves = 1;
    int linear = 0;
    winner pending{empty, 0};
    int payload = 0;

    for (int i=0; i<rows-1; ++i) {
        // Predecessor IDs are the candidate indices at the previous depth.
        const int parent = lane < 16 ? i : max(0, last);
        const int set = __shfl_sync(full, mine.depth*K + mine.candidate, parent);
        const int line = i*K+linear;
        int chain_token;
        int id;
        int rank;
        double log_sum;
        double delta;
        float raw = 0;
        bool primary;
        if constexpr (Staged) {
            const auto norm = sums[set];
            linear = sums[line].greedy;
            if (__any_sync(full, norm.greedy < 0 || linear < 0)) {
                if (lane < rows) {
                    output[lane] = {};
                }
                return;
            }
            constexpr int pitch = K*(K+1);
            const float * ids = data + (set/K)*pitch;
            raw = ids[(set%K+1)*K+slot%K];
            const double diff = double(raw)-norm.maximum;
            delta = temperature == 1.0 ? diff : diff/temperature;
            log_sum = norm.log_sum;
            id = int(ids[slot%K]);
            chain_token = int(data[i*pitch + linear]);
            primary = norm.greedy==slot;
            rank = 0; // compute just the winning rank below
        } else {
            const auto norm = norms[set];
            const auto chain = norms[line];
            const auto t = choices[set*K + slot%K];
            if (__any_sync(full, norm.token < 0 || chain.token < 0)) {
                if (lane < rows) {
                    output[lane] = {};
                }
                return;
            }
            linear = chain.greedy;
            chain_token = chain.token;
            delta = t.delta;
            id = t.id;
            rank = t.rank;
            primary = rank == 0;
            log_sum = norm.log_sum;
        }
        const double base = __shfl_sync(full, prefix, parent);
        const unsigned skip = __shfl_sync(full, used, parent);
        const bool live = slot < K && !(skip & (1u << slot)) && (limit > 1 || primary);
        const double score = base + delta - log_sum + bias;
        const winner group = best<16>({live ? score : empty, slot});
        if constexpr (Staged) {
            const float v = __shfl_sync(full, raw, group.index, 16);
            const bool ahead = slot < K && (raw > v || (raw == v && slot < group.index));
            rank = __popc((__ballot_sync(full,ahead) >> (lane & 16)) & 0xffff);
        }
        const int meta = __shfl_sync(full, id | (rank << 24), group.index, 16);
        const int old_meta = __shfl_sync(full, meta, 16);
        const double old_score = __shfl_sync(full, group.score, 16);
        const int old_index = __shfl_sync(full, group.index, 16);
        if (lane == i || lane == last) {
            payload = lane == i ? meta : old_meta;
            pending.score = lane == i ? group.score : old_score;
            pending.index = lane*K + (lane == i ? group.index : old_index);
        }
        if (used && leaves >= limit) {
            pending.score = empty;
        }

        // Every new prefix has at least one child and depth <= i. There
        // is always a valid candidate until the requested budget is full.
        const winner next = best(pending);
        last = next.index / K;
        const int id_rank = __shfl_sync(full, payload, last);
        const int depth = __shfl_sync(full, mine.depth, last) + 1;
        leaves += __shfl_sync(full, used, last) != 0;
        if (lane == last) {
            used |= 1u << (next.index % K);
        }
        if (lane == i+1) {
            mine = {id_rank & 0xffffff, last, depth, next.index % K, id_rank >> 24, 0, chain_token};
            prefix = next.score;
        }
    }

    // Descending leaf indices and the union of child sequence masks are
    // the exact membership policy of the reference verifier.
    const unsigned leaf = __ballot_sync(full, lane < rows && !used);
    mine.mask = (leaf & (1u << lane)) ? 1 << __popc((leaf >> lane) >> 1) : 0;
    for (int child=rows-1; child>0; --child) {
        const int id = __shfl_sync(full, mine.parent, child);
        const int bits = __shfl_sync(full, mine.mask, child);
        if (lane == id) {
            mine.mask |= bits;
        }
    }
    if (lane < rows) {
        output[lane] = mine;
    }
}

template<int K>
static __global__ void proposal_walk(const transition * choices, const normalizer * norms, int rows, int anchor,
                                      int limit, double bias, row * output) {
    walk<K,false>(choices, norms, nullptr, nullptr, rows, anchor, limit, 1.0, bias, output);
}

// Two banks of 32 parents. Each half-warp refreshes one distribution,
// the new node or the previous winner. Depth is bounded by the lattice,
// independently of the number of prefixes in the queue.
template<int K>
static __global__ void proposal_wide(const transition * choices, const normalizer * norms, int rows, int anchor,
                                    int limit, double bias, int budget, row * output) {
    constexpr int capacity = 64;
    __shared__ row nodes[capacity];
    __shared__ double prefix[capacity];
    __shared__ unsigned used[capacity];
    const int lane = threadIdx.x, slot = lane & 15;
    winner pending[2] = {{empty,0}, {empty,0}};
    used[lane] = used[lane+32] = 0;
    if (!lane) {
        nodes[0] = {anchor,-1,0,0,0,0,anchor};
        prefix[0] = 0;
    }
    __syncwarp();
    int leaves = 1, last = -1, linear = 0;
    bool valid = true;
    for (int i = 0; i < budget-1; ++i) {
        const int parent = lane < 16 ? i : max(last,0);
        const int depth = nodes[parent].depth;
        const bool live = depth+1 < rows && (lane < 16 || last >= 0);
        const int set = live ? depth*K + nodes[parent].candidate : 0;
        const auto norm = norms[set];
        const auto t = choices[set*K + slot%K];
        const auto chain = norms[i+1 < rows ? i*K + linear : 0];
        if (__any_sync(full, (live && norm.token < 0) || (i+1 < rows && chain.token < 0))) {
            valid = false;
            break;
        }
        linear = chain.greedy;
        const bool available = live && slot < K && !(used[parent] & (1u << slot)) && (limit > 1 || !t.rank);
        const auto offer = best<16>({available ? prefix[parent] + t.delta - norm.log_sum + bias : empty, slot});
        const winner fresh{__shfl_sync(full, offer.score, 0), i*K + __shfl_sync(full, offer.index, 0)};
        const winner prior{__shfl_sync(full, offer.score,16), last*K + __shfl_sync(full, offer.index,16)};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = lane + h*32;
            if (r == i)    pending[h] = fresh;
            if (r == last) pending[h] = prior;
            if (used[r] && leaves >= limit) pending[h].score = empty;
        }
        const auto next = best(pending[1].score > pending[0].score ? pending[1] : pending[0]);
        if (next.score == empty) {
            // A finite lattice with a leaf cap can run out of children.
            // Request the ordinary lattice fallback, never use stale rows.
            valid = false;
            break;
        }
        last = next.index / K;
        const int index = next.index % K;
        leaves += used[last] != 0;
        __syncwarp();
        if (!lane) {
            const int which = nodes[last].depth*K + nodes[last].candidate;
            const auto pick = choices[which*K+index];
            used[last] |= 1u << index;
            nodes[i+1] = {pick.id, last, nodes[last].depth+1, index, pick.rank, 0, i+1 < rows ? chain.token : anchor};
            prefix[i+1] = next.score;
        }
        __syncwarp();
    }
    if (!lane && valid) {
        int bit = 0;
        for (int i = budget-1; i > 0; --i) {
            if (!nodes[i].mask) nodes[i].mask = 1 << bit++;
            nodes[nodes[i].parent].mask |= nodes[i].mask;
        }
    }
    __syncwarp();
    for (int i = lane; i < budget; i += 32) output[i] = valid ? nodes[i] : row{};
}

template<int K>
static __global__ void proposal_shared(const float * lattice, int stride, const summary * sums, int rows,
                                        int anchor, int limit, double temperature, double bias, row * output) {
    constexpr int pitch = K*(K+1);
    __shared__ float data[15*pitch];
    __shared__ summary terms[15*K];
    for (int i = threadIdx.x; i < (rows-1)*K; i += blockDim.x) {
        terms[i] = sums[i];
    }
    for (int i = threadIdx.x; i < (rows-1)*pitch; i += blockDim.x) {
        data[i] = lattice[size_t(1+i/pitch)*stride + i%pitch];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        walk<K,true>(nullptr, nullptr, data, terms, rows, anchor, limit, temperature, bias, output);
    }
}

} // namespace sm72_proposal
