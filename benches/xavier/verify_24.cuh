// Standalone SM72 trial. Each warp reuses a pair of 16-channel Q4_K
// tables for three 8-token IMMA operations. Verify register layout and
// rounding against the existing 16-column kernels before timing.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
template<int Shift>
static __device__ __forceinline__ void sm72_eight_group(
        const uint4 a, const uint4 b, const uint2 x, const float2 scale, float (&out)[8]) {
    using namespace nvcuda::wmma;
    fragment<matrix_a,32,8,16,signed char,row_major> w;
    fragment<matrix_b,32,8,16,signed char,col_major> v;
    fragment<accumulator,32,8,16,int> acc;
    static_assert(w.num_elements == 16 && v.num_elements == 4 && acc.num_elements == 8);
    fill_fragment(acc,int(sm72_v_bias));
    constexpr unsigned mask = 0x0f0f0f0f;
#pragma unroll
    for (int half_k = 0; half_k < 2; ++half_k) {
        const uint4 q = half_k ? make_uint4(a.y,a.w,b.y,b.w) : make_uint4(a.x,a.z,b.x,b.z);
        const uint4 raw = make_uint4((q.x>>Shift)&mask, (q.y>>Shift)&mask, (q.z>>Shift)&mask, (q.w>>Shift)&mask);
        const unsigned acts = half_k ? x.y : x.x;
        memcpy(w.x,&raw,sizeof(raw));
        memcpy(v.x,&acts,sizeof(acts));
        mma_sync(acc,w,v,acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] += sm72_v_float<1>(acc.x[i]) * (i%2 ? scale.y : scale.x);
    }
}
#endif

template<bool Pair, int Warps>
static __global__ void __launch_bounds__(32*Warps, 12/Warps) sm72_verify_24(
        const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Warps == 2 || Warps == 4);
    const int lane = threadIdx.x, g = lane/4, p = lane%4, warp = threadIdx.y;
    const int tile = (blockIdx.x*Warps+warp)/(Pair ? 2 : 1);
    if (tile*32 >= m) return;
    const bool gate = Pair && (warp&1);
    const uint4 * table = gate ? b : a;
    constexpr int size = sm72_t_size<15>::words;
    float result[3][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const auto * first = table + (2*tile*blocks+j)*size;
        const auto * next = first + blocks*size;
        float partial[3][8] = {};
#pragma unroll 1
        for (int z = 0; z < 4; ++z) {
            const uint4 lo = first[z*32+lane], hi = next[z*32+lane];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int d = 2*z+h;
                const uint4 values = x[j].x[d][lane];
                const float4 s = x[j].scale[d][p];
                const auto & tail = x[j+blocks];
                if (h) {
                    sm72_eight_group<4>(lo,hi,make_uint2(values.x,values.y),make_float2(s.x,s.y),partial[0]);
                    sm72_eight_group<4>(lo,hi,make_uint2(values.z,values.w),make_float2(s.z,s.w),partial[1]);
                    sm72_eight_group<4>(lo,hi,*reinterpret_cast<const uint2 *>(&tail.x[d][lane]),
                            *reinterpret_cast<const float2 *>(&tail.scale[d][p]),partial[2]);
                } else {
                    sm72_eight_group<0>(lo,hi,make_uint2(values.x,values.y),make_float2(s.x,s.y),partial[0]);
                    sm72_eight_group<0>(lo,hi,make_uint2(values.z,values.w),make_float2(s.z,s.w),partial[1]);
                    sm72_eight_group<0>(lo,hi,*reinterpret_cast<const uint2 *>(&tail.x[d][lane]),
                            *reinterpret_cast<const float2 *>(&tail.scale[d][p]),partial[2]);
                }
            }
        }
        const float4 dm[2] = { reinterpret_cast<const float4 *>(first + 128)[g],
                               reinterpret_cast<const float4 *>(next + 128)[g] };
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float4 sum = x[(t/2)*blocks+j].sum_block[p];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 z = dm[i/4];
                const float d = (i&2) ? z.z : z.x, u = (i&2) ? z.w : z.y;
                result[t][i] += d*partial[t][i] - u*sm72_dense_lane(sum, 2*(t%2)+i%2);
            }
        }
    }
    if constexpr (Pair) {
        __shared__ float up[Warps/2][3][8][32];
        if (!gate) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) up[warp/2][t][i][lane] = result[t][i];
            }
        }
        __syncthreads();
        if (!gate) return;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) result[t][i] = ggml_cuda_op_silu_single(result[t][i]) * up[warp/2][t][i][lane];
        }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = 8*t + 2*p + i%2;
            if (t != 2 || col < n) y[col*m + tile*32 + g + 8*(i/2)] = result[t][i];
        }
    }
#endif
}
