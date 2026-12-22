// Verification microbenchmarks for the 16-column Q4_K path. One CTA
// computes several output tiles from a common activation panel. Keep the
// production dot products, affine correction and element order unchanged.
#pragma once

namespace verification_routes {

template<int Warps, int Slots, int Matrices, int Ahead, bool L1>
struct panel_reader {
    const sm72_dense_inputs * source;
    compact_inputs<16> * panels;
    const uint4 * tables[Matrices];
    int tile;
    int blocks;

    __device__ __forceinline__ decltype(auto) operator[](int j) const {
        if constexpr (Ahead > 0) {
            // Four 32-byte sectors span the eight float4 coefficients.
            // The table begins on a 128-byte boundary. No prefetch may
            // cross into a different row tile or beyond the allocation.
            if (j + Ahead < blocks) {
                const int offset = (tile*blocks + j + Ahead)*sm72_t_size<15>::words;
#pragma unroll
                for (int s = 0; s < Matrices; ++s) {
                    const uint4 * ptr = tables[s] + offset + 128 + 2*(threadIdx.x & 3);
                    if constexpr (L1) {
                        asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
                    } else {
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
                    }
                }
            }
        }
        if constexpr (Slots == 0) {
            return (source[j]);
        } else {
            // With two buffers the barrier at j+1 retires every read
            // from j before that buffer is reused at j+2.
            if constexpr (Slots == 1) {
                if (j) __syncthreads();
            }
            auto & out = panels[j % Slots];
            const auto & in = source[j];
            const int tid = threadIdx.y*32 + threadIdx.x;
            // Skip the unused per-group sum array from the ordinary pack.
#pragma unroll
            for (int t = tid; t < 256; t += Warps*32) {
                out.x[t/32][t%32] = in.x[t/32][t%32];
            }
            if (tid < 32) out.scale[tid/4][tid%4] = in.scale[tid/4][tid%4];
            if (tid < 4) out.sum_block[tid] = in.sum_block[tid];
            __syncthreads();
            return static_cast<const compact_inputs<16> &>(out);
        }
    }
};

template<bool Pair, int Warps, int Active, bool Siblings, int Slots, int Ahead, bool L1, int Policy>
static __global__ void __launch_bounds__(32*Warps, Active/Warps)
project(const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m) {
    static_assert(!Siblings || (Pair && Warps % 2 == 0));
    static_assert(Slots >= 0 && Slots <= 2);
    static_assert(Active % Warps == 0 && Warps > 0);
    constexpr int sides = Pair && !Siblings ? 2 : 1;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tile = (blockIdx.x*Warps + warp)/(Siblings ? 2 : 1);
    const uint4 * table[sides];
    table[0] = Siblings && (warp & 1) ? b : a;
    if constexpr (sides == 2) table[1] = b;
    panel_reader<Warps,Slots,sides,Ahead,L1> read;
    read.source = x;
    read.panels = nullptr;
    if constexpr (Slots > 0) {
        __shared__ compact_inputs<16> staged[Slots];
        read.panels = staged;
    }
    read.tile = tile;
    read.blocks = blocks;
#pragma unroll
    for (int i = 0; i < sides; ++i) read.tables[i] = table[i];

    float acc[sides][8] = {};
    sm72_q4_accumulate<sides>(table,read,tile,blocks,acc,weight_reader<Policy,0>{});
    if constexpr (Siblings) {
        __shared__ float handoff[Warps/2][8][32];
        if (!(warp & 1)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) handoff[warp/2][i][lane] = acc[0][i];
        }
        __syncthreads();
        if (!(warp & 1)) return;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[0][i] = ggml_cuda_op_silu_single(acc[0][i]) * handoff[warp/2][i][lane];
        }
    } else if constexpr (Pair) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[0][i] = ggml_cuda_op_silu_single(acc[1][i]) * acc[0][i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = 2*(lane%4) + 8*(i/4) + i%2;
        const int row = 16*tile + lane/4 + 8*((i/2)%2);
        y[col*m + row] = acc[0][i];
    }
}

template<bool Pair, int Warps, int Active, bool Siblings = false, int Slots = 0,
         int Ahead = 0, bool L1 = false, int Policy = 0>
static void trial(shape & a, shape * b, const std::string & label) {
    constexpr int rows = 16*Warps/(Siblings ? 2 : 1);
    check(a.n == 16 && a.m % rows == 0 && a.nb > 0, "activation route geometry");
    const auto * gate = Pair ? b->table : nullptr;
    auto fn = project<Pair,Warps,Active,Siblings,Slots,Ahead,L1,Policy>;
    resources(label+a.suffix,fn,Warps);
    auto launch = [&] {
        sm72_dense_pack<32><<<dim3(a.nb,4),dim3(32,4)>>>(static_cast<const float4 *>(a.r.b),a.act,a.nb,16);
        fn<<<a.m/rows,dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m);
    };
    a.poison();
    launch();
    a.validate(label);
    constexpr int sides = Pair ? 2 : 1;
    a.r.measure(label+a.suffix,a.m,a.k,16,a.work*sides,double(a.m)*a.nb*136*sides,launch);
    a.validate(label);
}

template<bool Pair>
static int sweep(shape & a, shape * b, bool reverse) {
    constexpr int w = Pair ? 2 : 4;
    constexpr int active = Pair ? 12 : 20;
    struct entry {
        const char * tag;
        void (*fn)(shape &, shape *, const std::string &);
    };
    std::vector<entry> tests = {
        {"matched",   trial<Pair,w,active>},
        {"stream",    trial<Pair,w,active,false,0,0,false,2>},
        {"coeffL2x1", trial<Pair,w,active,false,0,1>},
        {"coeffL2x2", trial<Pair,w,active,false,0,2>},
        {"coeffL2x4", trial<Pair,w,active,false,0,4>},
        {"coeffL1x1", trial<Pair,w,active,false,0,1,true>},
        {"coeffL1x2", trial<Pair,w,active,false,0,2,true>},
        {"streamL2",  trial<Pair,w,active,false,0,1,false,2>},
        {"onePanel",  trial<Pair,4,active,false,1>},
        {"twoPanels", trial<Pair,4,active,false,2>},
    };
    if constexpr (Pair) {
        tests.insert(tests.end(), {
            {"siblings4",   trial<true,4,20,true>},
            {"siblings8",   trial<true,8,16,true>},
            {"siblings4s1", trial<true,4,20,true,1>},
            {"siblings4s2", trial<true,4,20,true,2>},
            {"siblings8s1", trial<true,8,16,true,1>},
            {"siblings8s2", trial<true,8,16,true,2>},
        });
    }
    if (reverse) std::reverse(tests.begin(),tests.end());
    for (const auto & t : tests) t.fn(a,b,t.tag);
    return int(tests.size());
}
} // namespace verification_routes
