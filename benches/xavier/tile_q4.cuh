// Q4_K experiments. Save the per-block coefficients and optionally some
// 32-byte groups of codes in SM72 operand order. Packing rejects a matrix
// if any of its 256-element blocks needs more than one affine transform.
#pragma once

template<int Bits> struct sm72_t_size {
    static constexpr int pairs = (Bits&1)+((Bits>>1)&1)+((Bits>>2)&1)+((Bits>>3)&1);
    static constexpr int words = pairs*32+8;
};

template<int Stripe> static __device__ __forceinline__ int sm72_t_index(int tile,int j,int blocks) {
    return (tile/Stripe*blocks+j)*Stripe+tile%Stripe;
}

template<int Bits,int Stripe,int Order>
static __global__ void sm72_t_prepare(const block_q4_K * __restrict__ w, uint4 * __restrict__ table,
                                      int blocks, int * rejected) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int lane=threadIdx.x,p=lane%4,g=lane/4;
    const int tile=blockIdx.x*4+threadIdx.y, j=blockIdx.y;
    const int row=tile*16;
    const auto & u=w[(row+g)*blocks+j], & v=w[(row+g+8)*blocks+j];
    const uint4 lh=*reinterpret_cast<const uint4 *>(&u);
    const uint4 rh=*reinterpret_cast<const uint4 *>(&v);
    if (!__all_sync(0xffffffffu,sm72_dense_shared(lh) && sm72_dense_shared(rh))) {
        if (!lane) atomicExch(rejected,1);
        return;
    }
    constexpr int size=sm72_t_size<Bits>::words;
    const int index=sm72_t_index<Stripe>(tile,j,blocks);
    uint4 * const base=table+index*size;
    uint4 * const codes=Order==2 ? table+index*(size-8) : base+(Order==1?8:0);
    float4 * const coef=reinterpret_cast<float4 *>(Order==2 ?
            table+gridDim.x*4*blocks*(size-8)+index*8 : base+(Order==1?0:size-8));
    const unsigned * a=reinterpret_cast<const unsigned *>(u.qs)+2*p;
    const unsigned * b=reinterpret_cast<const unsigned *>(v.qs)+2*p;
    int word=0;
#pragma unroll
    for(int t=0;t<4;++t) {
        if(Bits&(1<<t)) {
            codes[(word++)*32+lane]=sm72_dense_words(a,b,t);
        }
    }
    if(!p) {
        float2 dl=sm72_dense_dm(lh,0),dr=sm72_dense_dm(rh,0);
        coef[g]=make_float4(dl.x,dl.y,dr.x,dr.y);
    }
#endif
}

template<int Warps,int Residency,int Bits,int Convert,int Stripe,int Order,int Preload,bool Single=false>
static __global__ void __launch_bounds__(32*Warps,Residency) sm72_tile_q4(
        const block_q4_K * __restrict__ w, const uint4 * __restrict__ table,
        const sm72_dense_inputs * __restrict__ x, float * __restrict__ y, int blocks,int m,int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int lane=threadIdx.x,g=lane/4,p=lane%4;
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
                if (Bits&(1<<(z+t))) raw[t]=codes[(offset++)*32+lane];
                else raw[t]=sm72_dense_words(a,b,z+t);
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
#pragma unroll
    for (int i=0;i<8;++i) {
        const int col=2*p+8*(i/4)+i%2;
        if (col<n) y[col*m+row+g+8*((i/2)%2)]=result[i];
    }
#endif
}
