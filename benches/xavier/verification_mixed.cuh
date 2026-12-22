// Hybrid WMMA experiments only. For 20/24 rows, compute the first 16
// columns with two square fragments and the remaining eight with one
// 32x8 fragment. For 48 rows, use two 8x32 fragments and a square tail.
#pragma once

// Express the accumulator layout once. The column used for the Q4 minimum
// correction must select the same activation as the final store. In an
// 8x32 fragment each lane has four different columns in each 16-row panel.
struct mixed_element {
    int row;
    int col;
};

template<int Columns>
__host__ __device__ constexpr mixed_element mixed_offset(int t, int i) {
    const int square_row = 8*((i/2)%2);
    const int square_col = 8*(i/4) + i%2;
    if constexpr (Columns == 24) {
        if (t == 2) return {8*(i/2),16+i%2};
        return {16*t + square_row,square_col};
    } else {
        static_assert(Columns == 48);
        if (t == 2) return {square_row,32+square_col};
        return {8*t,8*(i/2)+i%2};
    }
}

template<int Columns, bool Pair, int Warps, int Target>
static __global__ void __launch_bounds__(32*Warps,Target/Warps)
mixed_projection(const uint4 * __restrict__ a, const uint4 * __restrict__ b, const sm72_dense_inputs * __restrict__ x,
                 float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr bool short_tile = Columns == 24;
    static_assert(short_tile || Columns == 48);
    static_assert(Warps%2 == 0 && Target%Warps == 0);
    const int lane = threadIdx.x, g = lane/4, p = lane%4, warp = threadIdx.y;
    const int base = (blockIdx.x*Warps+warp)/(Pair ? 2 : 1);
    const int tile = short_tile ? 2*base : base;
    const bool gate = Pair && (warp&1);
    const uint4 * table = gate ? b : a;
    constexpr int stride = sm72_t_size<15>::words;
    float result[3][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const uint4 * table0 = table + (tile*blocks+j)*stride;
        const auto & l = x[j];
        const auto & r = x[blocks+j];
        float partial[3][8] = {};
#pragma unroll 1
        for (int z = 0; z < 4; ++z) {
            const auto * src = table0+32*z+lane;
            const uint4 lo = *src;
            if constexpr (short_tile) {
                const uint4 hi = src[blocks*stride];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int d = 2*z+h;
                    const uint4 input = l.x[d][lane];
                    const float4 scale = l.scale[d][p];
                    const uint4 tail = r.x[d][lane];
                    const float4 gain = r.scale[d][p];
                    if (h) {
                        sm72_v_group<4,1>(lo,input,scale,partial[0]);
                        sm72_v_group<4,1>(hi,input,scale,partial[1]);
                        sm72_eight_group<4>(lo,hi,make_uint2(tail.x,tail.y),make_float2(gain.x,gain.y),partial[2]);
                    } else {
                        sm72_v_group<0,1>(lo,input,scale,partial[0]);
                        sm72_v_group<0,1>(hi,input,scale,partial[1]);
                        sm72_eight_group<0>(lo,hi,make_uint2(tail.x,tail.y),make_float2(gain.x,gain.y),partial[2]);
                    }
                }
            } else {
                const auto & tail = x[2*blocks+j];
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    const uint2 w = side ? make_uint2(lo.z,lo.w) : make_uint2(lo.x,lo.y);
                    sm72_m8_dot<0>(w,l.x[2*z][lane],r.x[2*z][lane],
                                  l.scale[2*z][p],r.scale[2*z][p],partial[side]);
                    sm72_m8_dot<4>(w,l.x[2*z+1][lane],r.x[2*z+1][lane],
                                  l.scale[2*z+1][p],r.scale[2*z+1][p],partial[side]);
                }
                sm72_v_group<0,1>(lo,tail.x[2*z][lane],tail.scale[2*z][p],partial[2]);
                sm72_v_group<4,1>(lo,tail.x[2*z+1][lane],tail.scale[2*z+1][p],partial[2]);
            }
        }
        const float4 coeff0 = reinterpret_cast<const float4 *>(table0+128)[g];
        const float4 coeff1 = short_tile ? reinterpret_cast<const float4 *>(table0+blocks*stride+128)[g] : coeff0;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto pos = mixed_offset<Columns>(t,i);
                const float4 dm = pos.row >= 16 ? coeff1 : coeff0;
                const bool high = (pos.row&8) != 0;
                const float d = high ? dm.z : dm.x, u = high ? dm.w : dm.y;
                const int panel = pos.col/16;
                const int col = 2*((pos.col/8)%2) + pos.col%2;
                const float sum = sm72_dense_lane(x[panel*blocks+j].sum_block[p],col);
                result[t][i] += d*partial[t][i] - u*sum;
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
            const auto pos = mixed_offset<Columns>(t,i);
            const int col = pos.col + 2*p;
            if (!short_tile || col < n) y[col*m+tile*16+pos.row+g] = result[t][i];
        }
    }
#endif
}

template<int Columns, bool Pair, int Warps, int Target>
void mixed_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    constexpr int stride = (Columns == 24 ? 32 : 16)*Warps/(Pair ? 2 : 1);
    check((n == Columns || (Columns == 24 && n == 20)) && a.m%stride == 0, "mixed projection");
    auto fn = mixed_projection<Columns,Pair,Warps,Target>;
    if (describe) return resources(label,fn,Warps);
    fn<<<a.m/stride,dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m,n);
}

template<int Warps,int Blocks,int Mode>
void pair_trial(shape & a, const uint4 * gate, int n, const std::string & label, bool describe) {
    auto fn = sm72_pair_q4<Warps,Blocks,Mode>;
    check(n == 16 && gate && a.m%(16*Warps)==0,"single tile pairing");
    if (describe) return resources(label,fn,Warps);
    fn<<<a.m/(16*Warps),dim3(32,Warps)>>>(a.table,gate,a.act,a.y,a.nb,a.m,n);
}
