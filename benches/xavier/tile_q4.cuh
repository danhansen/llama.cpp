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
