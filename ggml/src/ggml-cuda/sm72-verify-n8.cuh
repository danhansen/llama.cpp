// SM72 INT8 verification for groups of eight input tokens. Each warp reads
// the same two 16-channel Q4_K tables once for all of its token groups.
// Include after the complete-table and activation fragment helpers.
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

template<int Groups, bool Pair, int Warps, int MinWarps = Groups == 1 ? 20 : Groups == 2 ? 16 : Groups == 3 ? 12 : 8>
static __global__ void __launch_bounds__(32*Warps, MinWarps/Warps) sm72_n8_q4(
        const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Groups >= 1 && Groups <= 4);
    static_assert((Warps == 2 || Warps == 4) && MinWarps % Warps == 0);
    const int lane = threadIdx.x, g = lane/4, p = lane%4, warp = threadIdx.y;
    const int tile = (blockIdx.x*Warps+warp)/(Pair ? 2 : 1);
    if (tile*32 >= m) return;
    const bool gate = Pair && (warp&1);
    const uint4 * table = gate ? b : a;
    constexpr int size = sm72_t_size<15>::words;
    float result[Groups][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const auto * first = table + (2*tile*blocks+j)*size;
        const auto * next = first + blocks*size;
        float partial[Groups][8] = {};
#pragma unroll 1
        for (int z = 0; z < 4; ++z) {
            const uint4 lo = first[z*32+lane], hi = next[z*32+lane];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int d = 2*z+h;
#pragma unroll
                for (int t = 0; t < Groups; ++t) {
                    const auto & input = x[(t/2)*blocks+j];
                    const uint4 v = input.x[d][lane];
                    const float4 s = input.scale[d][p];
                    const uint2 codes = t%2 ? make_uint2(v.z,v.w) : make_uint2(v.x,v.y);
                    const float2 scale = t%2 ? make_float2(s.z,s.w) : make_float2(s.x,s.y);
                    if (h) sm72_eight_group<4>(lo,hi,codes,scale,partial[t]);
                    else   sm72_eight_group<0>(lo,hi,codes,scale,partial[t]);
                }
            }
        }
        const float4 dm[2] = { reinterpret_cast<const float4 *>(first + 128)[g],
                               reinterpret_cast<const float4 *>(next + 128)[g] };
#pragma unroll
        for (int t = 0; t < Groups; ++t) {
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
        __shared__ float up[Warps/2][Groups][8][32];
        if (!gate) {
#pragma unroll
            for (int t = 0; t < Groups; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) up[warp/2][t][i][lane] = result[t][i];
            }
        }
        __syncthreads();
        if (!gate) return;
#pragma unroll
        for (int t = 0; t < Groups; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) result[t][i] = ggml_cuda_op_silu_single(result[t][i]) * up[warp/2][t][i][lane];
        }
    }
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = 8*t + 2*p + i%2;
            if (t+1 < Groups || col < n) y[col*m + tile*32 + g + 8*(i/2)] = result[t][i];
        }
    }
#endif
}
