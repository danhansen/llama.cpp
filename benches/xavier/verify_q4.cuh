// SM72 verification, one 16-column WMMA tile. Same dot and per-32
// activation gains as the original width 4-16 path.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
// Signed dot magnitude <= 32*15*128. Every integer in this interval,
// including the partials, is exactly representable around 1.5 * 2^23.
static constexpr int sm72_v_bias = 0x4b400000;
template<int Convert>
static __device__ __forceinline__ float sm72_v_float(int v) {
    if constexpr (Convert==1) return __fsub_rn(__int_as_float(v),12582912.f);
    if constexpr (Convert==2) return __fsub_rn(__int_as_float(v+sm72_v_bias),12582912.f);
    return float(v);
}

template<int Move>
static __device__ __forceinline__ uint4 sm72_v_read(
        const unsigned * a, const unsigned * b, int pair, int lane) {
    if constexpr (Move==1) {
        const uint2 l=__ldcg(reinterpret_cast<const uint2 *>(a+8*pair));
        const uint2 r=__ldcg(reinterpret_cast<const uint2 *>(b+8*pair));
        return make_uint4(l.x,l.y,r.x,r.y);
    } else if constexpr (Move==2) {
        // Odd lanes read the second row. Each group of four lanes
        // issues one vector load per lane, then exchanges two words.
        const bool odd=lane&1;
        const uint4 t=*reinterpret_cast<const uint4 *>((odd ? b-2 : a)+8*pair);
        const unsigned x=__shfl_xor_sync(0xffffffffu,odd?t.x:t.z,1);
        const unsigned y=__shfl_xor_sync(0xffffffffu,odd?t.y:t.w,1);
        return odd ? make_uint4(x,y,t.z,t.w) : make_uint4(t.x,t.y,x,y);
    } else if constexpr (Move==3) {
        const uint2 l=__ldg(reinterpret_cast<const uint2 *>(a+8*pair));
        const uint2 r=__ldg(reinterpret_cast<const uint2 *>(b+8*pair));
        return make_uint4(l.x,l.y,r.x,r.y);
    }
    return sm72_dense_words(a,b,pair);
}

template<int Shift,int Convert>
static __device__ __forceinline__ void sm72_v_group(
        const uint4 raw, const uint4 codes, const float4 scale, float * partial) {
    sm72_dense_acc acc;
    nvcuda::wmma::fill_fragment(acc,Convert==1 ? sm72_v_bias : 0);
    sm72_dense_32<Shift>(acc,raw,codes);
#pragma unroll
    for (int i=0;i<8;++i) {
        const int token=(i/4)*2+i%2;
        partial[i]+=sm72_v_float<Convert>(acc.x[i])*sm72_dense_lane(scale,token);
    }
}
#endif

template<int Warps,int Residency,int Convert,int Move,int Preload,bool Validated,int Hint=0,int Count=0>
static __global__ void __launch_bounds__(32*Warps,Residency) sm72_v16_q4(
        const block_q4_K * __restrict__ w, const sm72_dense_inputs * __restrict__ x,
        float * __restrict__ y, int nb, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int blocks=Count?Count:nb;
    const int lane=threadIdx.x, g=lane/4, p=lane%4;
    const int row=(blockIdx.x*Warps+threadIdx.y)*16;
    if (row>=m) return;
    const auto * left=w+(row+g)*blocks;
    float result[8]={};
#pragma unroll 1
    for (int j=0; j<blocks; ++j) {
        const auto & u=left[j], & v=left[8*blocks+j];
        const auto * a=reinterpret_cast<const unsigned *>(u.qs)+2*p;
        const auto * b=reinterpret_cast<const unsigned *>(v.qs)+2*p;
        const uint4 lh=*reinterpret_cast<const uint4 *>(&u);
        const uint4 rh=*reinterpret_cast<const uint4 *>(&v);
        if constexpr (Hint) {
            if (j+Hint<blocks) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char *>(&u+Hint)+32*p));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char *>(&v+Hint)+32*p));
            }
        }
        const auto & inp=x[j];
        if (Validated || __all_sync(0xffffffffu,sm72_dense_shared(lh) && sm72_dense_shared(rh))) {
            float partial[8]={};
            if constexpr (Preload==-1) {
                // Carry one pair across the loop, already issued.
                uint4 raw=sm72_v_read<Move>(a,b,0,lane);
#pragma unroll
                for (int i=0;i<4;++i) {
                    uint4 next{};
                    if (i<3) next=sm72_v_read<Move>(a,b,i+1,lane);
                    sm72_v_group<0,Convert>(raw,inp.x[2*i][lane],inp.scale[2*i][p],partial);
                    sm72_v_group<4,Convert>(raw,inp.x[2*i+1][lane],inp.scale[2*i+1][p],partial);
                    raw=next;
                }
            } else {
                constexpr int step=Preload>0 ? Preload : 1;
#pragma unroll
                for (int i=0;i<4;i+=step) {
                    uint4 raw[step];
#pragma unroll
                    for (int t=0;t<step;++t) raw[t]=sm72_v_read<Move>(a,b,i+t,lane);
#pragma unroll
                    for (int t=0;t<step;++t) {
                        const int d=2*(i+t);
                        sm72_v_group<0,Convert>(raw[t],inp.x[d][lane],inp.scale[d][p],partial);
                        sm72_v_group<4,Convert>(raw[t],inp.x[d+1][lane],inp.scale[d+1][p],partial);
                    }
                }
            }
            const float2 d0=sm72_dense_dm(lh,0), d1=sm72_dense_dm(rh,0);
            const float4 total=inp.sum_block[p];
#pragma unroll
            for (int i=0;i<8;++i) {
                const auto dm=(i&2)?d1:d0;
                result[i]+=dm.x*partial[i]-dm.y*sm72_dense_lane(total,2*(i/4)+i%2);
            }
        } else {
#pragma unroll 1
            for (int d=0;d<8;++d) {
                const float2 d0=sm72_dense_dm(lh,d), d1=sm72_dense_dm(rh,d);
                const uint4 raw=sm72_dense_words(a,b,d/2);
                const float4 dx=inp.scale[d][p],sum=inp.sum[d][p];
                const uint4 codes=inp.x[d][lane];
                sm72_dense_acc acc;
                nvcuda::wmma::fill_fragment(acc,0);
                if (d&1) sm72_dense_32<4>(acc,raw,codes);
                else     sm72_dense_32<0>(acc,raw,codes);
#pragma unroll
                for (int i=0;i<8;++i) {
                    const float2 dm=(i&2)?d1:d0;
                    const int token=2*(i/4)+i%2;
                    result[i]+=dm.x*float(acc.x[i])*sm72_dense_lane(dx,token)-dm.y*sm72_dense_lane(sum,token);
                }
            }
        }
    }
#pragma unroll
    for (int i=0;i<8;++i) {
        const int col=2*p+8*(i/4)+i%2;
        if (col<n) y[col*m+row+g+8*((i/2)%2)]=result[i];
    }
#endif
}
