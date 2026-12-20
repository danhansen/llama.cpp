// Warp-level schedules for a complete Q4_K operand table. Include after
// the group-32 input, packed table and integer fragment helpers.
#pragma once

// K and V can have only a few 16-row output tiles. Distribute the
// quantization blocks of each tile across a CTA. Retire the contributions
// in their original order, including when the last round is incomplete.
template<int Warps, int Residency, int Preload>
static __global__ void __launch_bounds__(Warps*32, Residency) sm72_split_q4(
        const uint4 * __restrict__ table, const sm72_dense_inputs * __restrict__ x,
        float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Warps >= 1 && Warps <= 16 && (Preload == 1 || Preload == 2 || Preload == 4));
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
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d = (i&2) ? dm.z : dm.x;
            const float t = (i&2) ? dm.w : dm.y;
            sums[(j*8+i)*32+lane] = d*partial[i] - t*sm72_dense_lane(sum, 2*(i/4)+i%2);
        }
    }
    __syncthreads();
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
#endif
}
