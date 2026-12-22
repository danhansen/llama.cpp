// Measure the third SM72 WMMA INT8 shape using the same validated table
// and group-32 activation pack. The weight half selects eight of the
// sixteen channels. The second operand spans two adjacent input panels.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
template<int Shift>
__device__ __forceinline__ void m8_dot(const uint2 codes, const uint4 lo, const uint4 hi,
        const float4 l, const float4 h, float (&out)[8]) {
    using namespace nvcuda::wmma;
    fragment<matrix_a,8,32,16,signed char,row_major> a;
    fragment<matrix_b,8,32,16,signed char,col_major> b;
    fragment<accumulator,8,32,16,int> c;
    static_assert(a.num_elements == 4 && b.num_elements == 16 && c.num_elements == 8);
    fill_fragment(c,int(sm72_v_bias));
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const unsigned raw = ((k ? codes.y : codes.x) >> Shift) & 0x0f0f0f0fu;
        const uint4 input = k ? make_uint4(lo.y,lo.w,hi.y,hi.w) : make_uint4(lo.x,lo.z,hi.x,hi.z);
        memcpy(a.x,&raw,sizeof(raw));
        memcpy(b.x,&input,sizeof(input));
        mma_sync(c,a,b,c);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] += sm72_v_float<1>(c.x[i]) * sm72_dense_lane(i < 4 ? l : h,i%4);
    }
}
#endif

template<int Groups, bool Pair, int Halves, int Warps, int Target>
__global__ void __launch_bounds__(32*Warps,Target/Warps)
m8_projection(const uint4 * __restrict__ a, const uint4 * __restrict__ b,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert((Halves == 1 || Halves == 2) && (Groups == 1 || Groups == 2));
    static_assert(Warps%2 == 0 && Target%Warps == 0);
    const int lane = threadIdx.x, g = lane/4, p = lane%4, warp = threadIdx.y;
    const int base = (blockIdx.x*Warps+warp)/(Pair ? 2 : 1);
    const int tile = base/(2/Halves);
    const int half0 = Halves == 1 ? base%2 : 0;
    const bool gate = Pair && (warp&1);
    const uint4 * table = gate ? b : a;
    float result[Groups][Halves][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const uint4 * words = table+(tile*blocks+j)*sm72_t_size<15>::words;
        float partial[Groups][Halves][8] = {};
#pragma unroll 1
        for (int z = 0; z < 4; ++z) {
            const auto * src = &words[32*z+lane];
            uint2 codes[Halves];
            if constexpr (Halves == 2) {
                const uint4 q = *src;
                codes[0] = make_uint2(q.x,q.y);
                codes[1] = make_uint2(q.z,q.w);
            } else {
                codes[0] = reinterpret_cast<const uint2 *>(src)[half0];
            }
#pragma unroll
            for (int t = 0; t < Groups; ++t) {
                const auto & l = x[2*t*blocks+j];
                const auto & r = x[(2*t+1)*blocks+j];
#pragma unroll
                for (int side = 0; side < Halves; ++side) {
                    m8_dot<0>(codes[side],l.x[2*z][lane],r.x[2*z][lane],
                               l.scale[2*z][p],r.scale[2*z][p],partial[t][side]);
                    m8_dot<4>(codes[side],l.x[2*z+1][lane],r.x[2*z+1][lane],
                               l.scale[2*z+1][p],r.scale[2*z+1][p],partial[t][side]);
                }
            }
        }
        const float4 dm = reinterpret_cast<const float4 *>(words+128)[g];
#pragma unroll
        for (int t = 0; t < Groups; ++t) {
#pragma unroll
            for (int side = 0; side < Halves; ++side) {
                const float d = side+half0 ? dm.z : dm.x;
                const float u = side+half0 ? dm.w : dm.y;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 sum = x[(2*t+i/4)*blocks+j].sum_block[p];
                    result[t][side][i] += d*partial[t][side][i] - u*sm72_dense_lane(sum,i%4);
                }
            }
        }
    }
    if constexpr (Pair) {
        __shared__ float up[Warps/2][Groups][Halves][8][32];
        if (!gate) {
#pragma unroll
            for (int t = 0; t < Groups; ++t) {
#pragma unroll
                for (int side = 0; side < Halves; ++side) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) up[warp/2][t][side][i][lane] = result[t][side][i];
                }
            }
        }
        __syncthreads();
        if (!gate) return;
#pragma unroll
        for (int t = 0; t < Groups; ++t) {
#pragma unroll
            for (int side = 0; side < Halves; ++side) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    result[t][side][i] = ggml_cuda_op_silu_single(result[t][side][i]) * up[warp/2][t][side][i][lane];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
#pragma unroll
        for (int side = 0; side < Halves; ++side) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = 32*t + 8*(i/2) + 2*p + i%2;
                y[col*m + tile*16 + (half0+side)*8 + g] = result[t][side][i];
            }
        }
    }
#endif
}

template<int Groups, bool Pair, int Halves, int Warps, int Target>
void m8_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    constexpr int stride = 8*Halves*Warps/(Pair ? 2 : 1);
    check(n == 32*Groups && a.m%stride == 0, "8x32 projection");
    auto fn = m8_projection<Groups,Pair,Halves,Warps,Target>;
    if (describe) return resources(label,fn,Warps);
    fn<<<a.m/stride,dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m);
}
