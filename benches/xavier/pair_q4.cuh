// Benchmark fully prepared Q4_K tables for two same-input projections.
// Mode 0 accumulates one table at a time within a block of 256 weights.
// Mode 1 alternates operands. Mode 2 assigns the two tables to sibling warps.
#pragma once

__device__ __forceinline__ float pair_swiglu(float gate, float up) {
    return (gate / (1.0f + expf(-gate))) * up;
}

static __global__ void pair_reference(float * up, const float * gate, int count) {
    const int i = 256*blockIdx.x + threadIdx.x;
    if (i < count) {
        up[i] = pair_swiglu(gate[i], up[i]);
    }
}

template<int Warps, int Residency, int Mode>
static __global__ void __launch_bounds__(32*Warps, Residency) sm72_pair_q4(
        const uint4 * __restrict__ up, const uint4 * __restrict__ gate,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y,
        int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Warps % 2 == 0 && Mode >= 0 && Mode <= 2);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int g = lane/4, p = lane%4;
    constexpr bool siblings = Mode == 2;
    constexpr int matrices = siblings ? 1 : 2;
    const int tile = (blockIdx.x*Warps + warp)/(siblings ? 2 : 1);
    const uint4 * src[matrices];
    src[0] = siblings && (warp&1) ? gate : up;
    if constexpr (!siblings) {
        src[1] = gate;
    }
    float result[matrices][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const int index = (tile*blocks + j)*sm72_t_size<15>::words;
        const auto & inp = x[j];
        float partial[matrices][8] = {};
#pragma unroll
        for (int s = 0; s < 4*matrices; ++s) {
            const int side = Mode == 1 ? s%2 : s/4;
            const int z = Mode == 1 ? s/2 : s%4;
            const uint4 raw = src[side][index + z*32 + lane];
            sm72_v_group<0,1>(raw, inp.x[2*z  ][lane], inp.scale[2*z  ][p], partial[side]);
            sm72_v_group<4,1>(raw, inp.x[2*z+1][lane], inp.scale[2*z+1][p], partial[side]);
        }
        const float4 sum = inp.sum_block[p];
#pragma unroll
        for (int side = 0; side < matrices; ++side) {
            const float4 dm = reinterpret_cast<const float4 *>(src[side] + index + 128)[g];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float d = (i&2) ? dm.z : dm.x, t = (i&2) ? dm.w : dm.y;
                result[side][i] += d*partial[side][i] - t*sm72_dense_lane(sum, 2*(i/4)+i%2);
            }
        }
    }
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
            result[0][i] = pair_swiglu(result[0][i], fragment[warp/2][i][lane]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            result[0][i] = pair_swiglu(result[1][i], result[0][i]);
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
