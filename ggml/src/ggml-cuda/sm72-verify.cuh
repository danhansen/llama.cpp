// Warp-level schedules for a complete Q4_K operand table. Include after
// the group-32 input, packed table and integer fragment helpers.
#pragma once

// A kernel cannot specify a launch bound and a register cap together.
// Keep production launch bounds and capped experiments as separate entry
// points. Force-inline the same arithmetic into both for the comparison.
// Wide grids add independent 16-row query tiles along the second dimension.
template<int Warps, int Bits, int Convert, int Stripe, int Order, int Preload,
         bool ApplyGate, bool Single, bool Wide, bool Streaming>
static __device__ __forceinline__ void sm72_tile_q4_body(
        const block_q4_K * __restrict__ w, const uint4 * __restrict__ table,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks,int m,int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int lane=threadIdx.x,g=lane/4,p=lane%4;
    if constexpr (Wide) {
        x += blockIdx.y*blocks;
        y += blockIdx.y*16*m;
        n -= int(blockIdx.y)*16;
    }
    if constexpr (Single) {
        n = 1;
    }
    const int tile=blockIdx.x*Warps+threadIdx.y, row=tile*16;
    if(row>=m) return;
    constexpr int size=sm72_t_size<Bits>::words;
    float result[8]={};
#pragma unroll 1
    for (int j=0;j<blocks;++j) {
        const int index=sm72_t_index<Stripe>(tile,j,blocks);
        const auto * base=table+index*size;
        const auto * codes=Order==2?table+index*(size-8):base+(Order==1?8:0);
        const auto * coef=reinterpret_cast<const float4 *>(Order==2?
                table+(m/16)*blocks*(size-8)+index*8 : base+(Order==1?0:size-8));
        const auto * a=reinterpret_cast<const unsigned *>(w[(row+g)*blocks+j].qs)+2*p;
        const auto * b=reinterpret_cast<const unsigned *>(w[(row+g+8)*blocks+j].qs)+2*p;
        const auto & inp=x[j];
        float partial[8]={};
        int offset=0;
        float4 dm;
        if constexpr (Preload>0) dm=coef[g];
        constexpr int step=Preload<0?-Preload:Preload;
#pragma unroll
        for (int z=0;z<4;z+=step) {
            uint4 raw[step];
#pragma unroll
            for (int t=0;t<step;++t) {
                if (Bits&(1<<(z+t))) {
                    // Keep the indexed load in the default path. On sm_72,
                    // hoisting pcode across both branches changes register use
                    // and instruction selection even when streaming is off.
                    if constexpr (Streaming) {
                        const auto * pcode = codes+(offset++)*32+lane;
                        raw[t] = __ldcs(pcode);
                    } else {
                        raw[t] = codes[(offset++)*32+lane];
                    }
                } else {
                    raw[t]=sm72_dense_words(a,b,z+t);
                }
            }
#pragma unroll
            for (int t=0;t<step;++t) {
                const int d=2*(z+t);
                sm72_v_group<0,Convert>(raw[t],inp.x[d][lane],inp.scale[d][p],partial);
                sm72_v_group<4,Convert>(raw[t],inp.x[d+1][lane],inp.scale[d+1][p],partial);
            }
        }
        if constexpr (Preload<0) dm=coef[g];
        const float4 sum=inp.sum_block[p];
#pragma unroll
        for (int i=0;i<8;++i) {
            const float d=(i&2)?dm.z:dm.x, t=(i&2)?dm.w:dm.y;
            result[i]+=d*partial[i]-t*sm72_dense_lane(sum,2*(i/4)+i%2);
        }
    }
    // Stage the whole up fragment before any in-place writes. Otherwise
    // aliasing serializes eight load/activation/store chains on SM72.
    float up[8];
    if constexpr (ApplyGate) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = 2*p + 8*(i/4) + i%2;
            const int out = col*m + row + g + 8*((i/2)%2);
            up[i] = col < n ? y[out] : 0.0f;
        }
    }
#pragma unroll
    for (int i=0;i<8;++i) {
        const int col=2*p+8*(i/4)+i%2;
        if (col < n) {
            const int out = col*m + row + g + 8*((i/2)%2);
            if constexpr (ApplyGate) {
                y[out] = ggml_cuda_op_silu_single(result[i]) * up[i];
            } else {
                y[out] = result[i];
            }
        }
    }
#endif
}

template<int Warps,int Residency,int Bits,int Convert,int Stripe,int Order,int Preload, bool ApplyGate = false,
         bool Single = false, bool Wide = false, bool Streaming = false>
static __global__ void __launch_bounds__(32*Warps,Residency) sm72_tile_q4(
        const block_q4_K * __restrict__ w, const uint4 * __restrict__ table,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks,int m,int n) {
    sm72_tile_q4_body<Warps,Bits,Convert,Stripe,Order,Preload,ApplyGate,Single,Wide,Streaming>(w,table,x,y,blocks,m,n);
}

// K and V can have only a few 16-row output tiles. Distribute the
// quantization blocks of each tile across a CTA. Retire the contributions
// in their original order, including when the last round is incomplete.
template<int Warps, int Residency, int Preload, bool Single = false, bool Wide = false>
static __global__ void __launch_bounds__(Warps*32, Residency) sm72_split_q4(
        const uint4 * __restrict__ table, const sm72_dense_inputs * __restrict__ x,
        float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Warps >= 1 && Warps <= 16 && (Preload == 1 || Preload == 2 || Preload == 4));
    if constexpr (Wide) {
        x += blockIdx.y*blocks;
        y += blockIdx.y*16*m;
        n -= int(blockIdx.y)*16;
    }
    const int lane = threadIdx.x, warp = threadIdx.y, g = lane/4, p = lane%4;
    const int tile = blockIdx.x;
    extern __shared__ float sums[];
    for (int j = warp; j < blocks; j += Warps) {
        const uint4 * codes = table + (tile*blocks+j)*sm72_t_size<15>::words;
        const auto & inp = x[j];
        float partial[8] = {};
#pragma unroll
        for (int z = 0; z < 4; z += Preload) {
            uint4 raw[Preload];
#pragma unroll
            for (int t = 0; t < Preload; ++t) {
                raw[t] = codes[(z+t)*32+lane];
            }
#pragma unroll
            for (int t = 0; t < Preload; ++t) {
                const int d = 2*(z+t);
                sm72_v_group<0,1>(raw[t], inp.x[d][lane], inp.scale[d][p], partial);
                sm72_v_group<4,1>(raw[t], inp.x[d+1][lane], inp.scale[d+1][p], partial);
            }
        }
        const float4 dm = reinterpret_cast<const float4 *>(codes + 128)[g];
        const float4 sum = inp.sum_block[p];
        if constexpr (Single) {
            // Every lane participates in IMMA. Only p=0 holds column 0,
            // in fragment elements 0 and 2 for rows g and g+8.
            if (p == 0) {
                sums[16*j + g]     = dm.x*partial[0] - dm.y*sum.x;
                sums[16*j + g + 8] = dm.z*partial[2] - dm.w*sum.x;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float d = (i&2) ? dm.z : dm.x;
                const float t = (i&2) ? dm.w : dm.y;
                sums[(j*8+i)*32+lane] = d*partial[i] - t*sm72_dense_lane(sum, 2*(i/4)+i%2);
            }
        }
    }
    __syncthreads();
    if constexpr (Single) {
        if (warp == 0 && lane < 16) {
            float acc = 0.0f;
#pragma unroll 4
            for (int j = 0; j < blocks; ++j) {
                acc += sums[16*j+lane];
            }
            y[tile*16+lane] = acc;
        }
    } else {
        for (int i = warp; i < 8; i += Warps) {
            const int col = 2*p + 8*(i/4) + i%2;
            if (col < n) {
                float acc = 0.0f;
#pragma unroll 4
                for (int j = 0; j < blocks; ++j) {
                    acc += sums[(j*8+i)*32+lane];
                }
                y[col*m + tile*16 + g + 8*((i/2)%2)] = acc;
            }
        }
    }
#endif
}

struct sm72_verify_read {
    __device__ __forceinline__ uint4 operator()(const uint4 * p, int) const { return *p; }
};

// A complete table has four groups of 32 packed words followed by eight
// float4 coefficients. Share each read across whole 16-column WMMA tiles,
// preserving the order of every integer dot product and FP32 correction.
template<int Tiles, bool Pair>
static __device__ __forceinline__ void sm72_multi_q4_body(
        const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Tiles >= 2 && Tiles <= 4);
    const int lane = threadIdx.x, g = lane/4, p = lane%4;
    const int tile = (blockIdx.x*4 + threadIdx.y)/(Pair ? 2 : 1);
    const bool gate = Pair && (threadIdx.y & 1);
    const auto * table = gate ? b : a;
    float result[Tiles][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const auto * codes = table + (tile*blocks+j)*sm72_t_size<15>::words;
        float partial[Tiles][8] = {};
#pragma unroll 1
        for (int z = 0; z < 4; ++z) {
            const uint4 raw = codes[32*z+lane];
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const auto & inp = x[t*blocks+j];
                sm72_v_group<0,1>(raw, inp.x[2*z  ][lane], inp.scale[2*z  ][p], partial[t]);
                sm72_v_group<4,1>(raw, inp.x[2*z+1][lane], inp.scale[2*z+1][p], partial[t]);
            }
        }
        const float4 dm = reinterpret_cast<const float4 *>(codes + 128)[g];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const float4 sum = x[t*blocks+j].sum_block[p];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float d = (i&2) ? dm.z : dm.x, u = (i&2) ? dm.w : dm.y;
                result[t][i] += d*partial[t][i] - u*sm72_dense_lane(sum, 2*(i/4)+i%2);
            }
        }
    }
    if constexpr (Pair) {
        // Keep one accumulator per projection in sibling warps. The up
        // warp hands off its result once, after the complete K reduction.
        __shared__ float up[2][Tiles][8][32];
        const int pair = threadIdx.y/2;
        if (!gate) {
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) up[pair][t][i][lane] = result[t][i];
            }
        }
        __syncthreads();
        if (!gate) return;
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) result[t][i] = ggml_cuda_op_silu_single(result[t][i]) * up[pair][t][i][lane];
        }
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = 16*t + 2*p + 8*(i/4) + i%2;
            // Only a two-tile request may have a partial final tile.
            if (Tiles != 2 || t == 0 || col < n) {
                y[col*m + tile*16 + g + 8*((i/2)%2)] = result[t][i];
            }
        }
    }
#endif
}

template<int Tiles, bool Pair>
static __global__ void __launch_bounds__(128, Tiles < 4 ? 3 : 2) sm72_multi_q4(
        const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m, int n) {
    sm72_multi_q4_body<Tiles,Pair>(a,b,x,y,blocks,m,n);
}

// Consume one or two complete 16-row tables in a warp. No barrier is
// needed inside a tile. A caller reusing the inputs within one grid must
// establish producer visibility before entering this function.
template<int Matrices, bool Interleave = false, typename Read = sm72_verify_read, typename Inputs = const sm72_dense_inputs *>
static __device__ __forceinline__ void sm72_q4_accumulate(
        const uint4 * const (&src)[Matrices], Inputs x,
        int tile, int blocks, float (&result)[Matrices][8], Read read = {}) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Matrices == 1 || Matrices == 2);
    static_assert(!Interleave || Matrices == 2);
    const int lane = threadIdx.x, g = lane/4, p = lane%4;
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const int index = (tile*blocks + j)*sm72_t_size<15>::words;
        const auto & inp = x[j];
        float partial[Matrices][8] = {};
#pragma unroll
        for (int s = 0; s < 4*Matrices; ++s) {
            const int side = Interleave ? s%2 : s/4;
            const int z = Interleave ? s/2 : s%4;
            const uint4 raw = read(&src[side][index + z*32 + lane], blocks - j);
            sm72_v_group<0,1>(raw, inp.x[2*z  ][lane], inp.scale[2*z  ][p], partial[side]);
            sm72_v_group<4,1>(raw, inp.x[2*z+1][lane], inp.scale[2*z+1][p], partial[side]);
        }
        const float4 sum = inp.sum_block[p];
#pragma unroll
        for (int side = 0; side < Matrices; ++side) {
            const float4 dm = reinterpret_cast<const float4 *>(src[side] + index + 128)[g];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float d = (i&2) ? dm.z : dm.x, t = (i&2) ? dm.w : dm.y;
                result[side][i] += d*partial[side][i] - t*sm72_dense_lane(sum, 2*(i/4)+i%2);
            }
        }
    }
#endif
}

// Mode 0 accumulates one table at a time within a block of 256 weights.
// Mode 1 alternates operands. Mode 2 uses two sibling warps per tile.
template<int Warps, int Mode, bool Single, bool Wide>
static __device__ __forceinline__ void sm72_pair_q4_body(
        const uint4 * __restrict__ up, const uint4 * __restrict__ gate,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y,
        int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Warps % 2 == 0 && Mode >= 0 && Mode <= 2);
    if constexpr (Wide) {
        x += blockIdx.y*blocks;
        y += blockIdx.y*16*m;
        n -= int(blockIdx.y)*16;
    }
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int g = lane/4, p = lane%4;
    if constexpr (Single) {
        n = 1;
    }
    constexpr bool siblings = Mode == 2;
    constexpr int matrices = siblings ? 1 : 2;
    const int tile = (blockIdx.x*Warps + warp)/(siblings ? 2 : 1);
    const uint4 * src[matrices];
    src[0] = siblings && (warp&1) ? gate : up;
    if constexpr (!siblings) {
        src[1] = gate;
    }
    float result[matrices][8] = {};
    sm72_q4_accumulate<matrices, Mode == 1>(src, x, tile, blocks, result);
    if constexpr (siblings) {
        __shared__ float fragment[Warps/2][8][32];
        if (!(warp&1)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                fragment[warp/2][i][lane] = result[0][i];
            }
        }
        __syncthreads();
        if (!(warp&1)) {
            return;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            result[0][i] = ggml_cuda_op_silu_single(result[0][i]) * fragment[warp/2][i][lane];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            result[0][i] = ggml_cuda_op_silu_single(result[1][i]) * result[0][i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = 2*p + 8*(i/4) + i%2;
        if (col < n) {
            y[col*m + tile*16 + g + 8*((i/2)%2)] = result[0][i];
        }
    }
#endif
}

template<int Warps, int Residency, int Mode, bool Single = false, bool Wide = false>
static __global__ void __launch_bounds__(32*Warps, Residency) sm72_pair_q4(
        const uint4 * __restrict__ up, const uint4 * __restrict__ gate,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y,
        int blocks, int m, int n) {
    sm72_pair_q4_body<Warps,Mode,Single,Wide>(up,gate,x,y,blocks,m,n);
}
