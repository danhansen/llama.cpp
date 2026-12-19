// Lossless SM72 Q4_K layout experiments. Reject all inputs except unit
// subscales and equal group minima before consuming any packed record.
#pragma once
static __host__ __device__ __forceinline__ int sm72_tight_bytes(int mode) {
    return mode==0 ? 144 : mode==2 || mode==8 ? 133 : 136;
}

// 0: unmodified Q4_K (validation only)
// 1: lane-grouped uint2 | uint2
// 2: lane-grouped uint2 | d,dmin | uint8
// 3: original code order | uint2
// 4: 16 blocks of uint2 followed by their headers
// 5: 128 code bytes followed by 8 bytes inline
// 6: two consecutive planes of 32-bit words | uint2
// 7/8: gate and up interleaved, 16-byte lane records | headers
static __global__ void sm72_tight_pack(const block_q4_K * __restrict__ up,
        const block_q4_K * __restrict__ gate, unsigned char * __restrict__ dst, int nb, int mode, int * invalid) {
    const int b = (blockIdx.x*blockDim.x + threadIdx.x)/16;
    const int lane = threadIdx.x%16;
    if (b >= nb) return;
    const bool pair = gate != nullptr;
    const int index = blockIdx.y;
    const auto & w = (index ? gate : up)[b];
    const uint4 h = *reinterpret_cast<const uint4 *>(&w);
    const unsigned t = h.z & 63u;
    const bool valid = h.y == 0x01010101u && h.z == (t | ((t>>4)<<6))*0x01010101u &&
                       h.w == (1u | ((t&15u)<<4))*0x01010101u;
    if (!lane && !valid) atomicExch(invalid,1);
    if (!mode) return;
    const int * q = reinterpret_cast<const int *>(w.qs);
    const int p = (lane/4)*8 + lane%4;
    const uint2 v = make_uint2(q[p], q[p+4]);
    const uint2 meta = make_uint2(h.x,t);
    if (mode >= 7) {
        const int ofs = 2*b+index;
        reinterpret_cast<uint2 *>(dst)[32*b+2*lane+index] = v;
        if (lane) return;
        auto * headers = dst + 256*nb;
        if (mode==7) reinterpret_cast<uint2 *>(headers)[ofs] = meta;
        else {
            reinterpret_cast<unsigned *>(headers)[ofs] = h.x;
            headers[8*nb+ofs] = t;
        }
        return;
    }
    if (pair && index) dst+=sm72_tight_bytes(mode)*nb;
    if (mode==4) {
        auto * words = reinterpret_cast<uint2 *>(dst) + (b/16)*272;
        words[16*(b%16)+lane] = v;
        if (!lane) words[256+(b%16)] = meta;
        return;
    }
    if (mode==5) {
        auto * words = reinterpret_cast<uint2 *>(dst) + b*17;
        words[lane] = v;
        if (!lane) words[16] = meta;
        return;
    }
    if (mode==3) reinterpret_cast<uint2 *>(dst)[b*16+lane]=reinterpret_cast<const uint2 *>(q)[lane];
    else if (mode==6) {
        reinterpret_cast<unsigned *>(dst)[b*16+lane]=v.x;
        reinterpret_cast<unsigned *>(dst)[nb*16+b*16+lane]=v.y;
    } else reinterpret_cast<uint2 *>(dst)[b*16+lane]=v;
    if (lane) return;
    auto * headers = dst + 128*nb;
    if (mode==2) {
        reinterpret_cast<unsigned *>(headers)[b] = h.x;
        headers[4*nb+b] = t;
    } else reinterpret_cast<uint2 *>(headers)[b] = meta;
}

struct sm72_tight_w { uint2 h; int l,r; };

template<int Mode>
static __device__ __forceinline__ sm72_tight_w sm72_tight_get(
        const unsigned char * __restrict__ ptr, int i, int nb, int lane) {
    const int p = (lane/4)%4*8 + lane%4;
    uint2 v,h;
    const uint2 * words = reinterpret_cast<const uint2 *>(ptr);
    if constexpr (Mode==0) {
        const block_q4_K & w = reinterpret_cast<const block_q4_K *>(ptr)[i];
        const auto head = *reinterpret_cast<const uint4 *>(&w);
        const int * codes = reinterpret_cast<const int *>(w.qs);
        v = make_uint2(codes[p],codes[p+4]);
        h = make_uint2(head.x,head.z & 63);
    } else if constexpr (Mode==4) {
        words += (i/16)*272;
        v = words[(i%16)*16 + lane%16];
        h = words[256+i%16];
    } else if constexpr (Mode==5) {
        words += 17*i;
        v = words[lane%16];
        h = words[16];
    } else {
        if constexpr (Mode==3) {
            const auto * codes = reinterpret_cast<const int *>(ptr) + 32*i;
            v = make_uint2(codes[p],codes[p+4]);
        } else if constexpr (Mode==6) {
            const auto * codes = reinterpret_cast<const unsigned *>(ptr) + 16*i + lane%16;
            v = make_uint2(codes[0],codes[16*nb]);
        } else v = words[i*16+lane%16];
        if constexpr (Mode==2) {
            h = make_uint2(reinterpret_cast<const unsigned *>(ptr)[32*nb+i],ptr[132*nb+i]);
        } else h = words[16*nb+i];
    }
    return {h,int(v.x),int(v.y)};
}

struct sm72_tight_pair { sm72_tight_w u,g; };

template<bool Pair,int Mode>
static __device__ __forceinline__ sm72_tight_pair sm72_tight_load(
        const unsigned char * ptr,int i,int nb,int lane) {
    sm72_tight_pair res{};
    if constexpr (Mode>=7) {
        static_assert(Pair);
        const uint4 v = reinterpret_cast<const uint4 *>(ptr)[i*16+lane%16];
        const unsigned char * headers = ptr + 256*nb;
        uint2 u,g;
        if constexpr (Mode==7) {
            const uint4 h = reinterpret_cast<const uint4 *>(headers)[i];
            u = make_uint2(h.x,h.y);
            g = make_uint2(h.z,h.w);
        } else {
            const uint2 h = reinterpret_cast<const uint2 *>(headers)[i];
            const unsigned s = reinterpret_cast<const unsigned short *>(headers+8*nb)[i];
            u=make_uint2(h.x,s&63u);
            g=make_uint2(h.y,s>>8);
        }
        res.u = {u,int(v.x),int(v.y)};
        res.g = {g,int(v.z),int(v.w)};
    } else {
        res.u = sm72_tight_get<Mode>(ptr,i,nb,lane);
        if constexpr (Pair) res.g = sm72_tight_get<Mode>(ptr+sm72_tight_bytes(Mode)*nb,i,nb,lane);
    }
    return res;
}

static __device__ __forceinline__ float sm72_tight_dot(sm72_tight_w w, const sm72_stream_act & x) {
    constexpr int mask = 0x0f0f0f0f;
    const int lo = __dp4a(w.r & mask,x.v.y,__dp4a(w.l & mask,x.v.x,0));
    const int hi = __dp4a((w.r>>4) & mask,x.v.w,__dp4a((w.l>>4) & mask,x.v.z,0));
    const int m = int(w.h.y);
    const float sd = __fmaf_rn(x.d.y,float(hi),__fmul_rn(x.d.x,float(lo)));
    const float sm = __fmaf_rn(x.d.y,float(x.sums.y*m),__fmul_rn(x.d.x,float(x.sums.x*m)));
    half2 dm;
    memcpy(&dm,&w.h.x,sizeof(dm));
    const float2 gain = __half22float2(dm);
    return __fmaf_rn(gain.x,sd,-__fmul_rn(gain.y,sm));
}

template<bool Pair, int Mode, int Pack, int Pipeline, int Rows, int Count>
static __global__ void __launch_bounds__(64*Rows) sm72_tight_q4(
        const unsigned char * __restrict__ ptr, const block_q8_1 * __restrict__ x,
        const int4 * __restrict__ act, float * __restrict__ dst, int nb, int n) {
    const int blocks = Count ? Count : nb;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = Rows*blockIdx.x + threadIdx.z;
    const int initial = 2*warp+lane/16;
    const int offset = row*blocks;
    float u=0.f,g=0.f;
    if constexpr (Pipeline==1) {
        int b=initial;
        auto w = sm72_tight_load<Pair,Mode>(ptr,offset+b,n,lane);
        for (;;) {
            const auto a = sm72_stream_get<Pack>(x,act,b,lane,blocks);
            const int next=b+4;
            sm72_tight_pair pending{};
            if (next<blocks) pending=sm72_tight_load<Pair,Mode>(ptr,offset+next,n,lane);
            u+=sm72_tight_dot(w.u,a);
            if constexpr (Pair) g+=sm72_tight_dot(w.g,a);
            if (next>=blocks) break;
            b=next;
            w=pending;
        }
    } else if constexpr (Pipeline==2) {
        int b=initial;
#pragma unroll 1
        for (;b+4<blocks;b+=8) {
            const auto w = sm72_tight_load<Pair,Mode>(ptr,offset+b,n,lane);
            const auto v = sm72_tight_load<Pair,Mode>(ptr,offset+b+4,n,lane);
            const auto a = sm72_stream_get<Pack>(x,act,b,lane,blocks);
            const auto c = sm72_stream_get<Pack>(x,act,b+4,lane,blocks);
            u+=sm72_tight_dot(w.u,a);
            u+=sm72_tight_dot(v.u,c);
            if constexpr (Pair) {
                g+=sm72_tight_dot(w.g,a);
                g+=sm72_tight_dot(v.g,c);
            }
        }
        if (b<blocks) {
            const auto w = sm72_tight_load<Pair,Mode>(ptr,offset+b,n,lane);
            const auto a = sm72_stream_get<Pack>(x,act,b,lane,blocks);
            u+=sm72_tight_dot(w.u,a);
            if constexpr (Pair) g+=sm72_tight_dot(w.g,a);
        }
    } else {
#pragma unroll 1
        for (int b=initial;b<blocks;b+=4) {
            const auto w = sm72_tight_load<Pair,Mode>(ptr,offset+b,n,lane);
            const auto a = sm72_stream_get<Pack>(x,act,b,lane,blocks);
            u+=sm72_tight_dot(w.u,a);
            if constexpr (Pair) g+=sm72_tight_dot(w.g,a);
        }
    }
    __shared__ float partial[Rows][Pair ? 2 : 1][32];
    if (warp) {
        partial[threadIdx.z][0][lane] = u;
        if constexpr (Pair) partial[threadIdx.z][1][lane] = g;
    }
    __syncthreads();
    if (warp) return;
    u = warp_reduce_sum<32,true>(u+partial[threadIdx.z][0][lane]);
    if constexpr (Pair) g = warp_reduce_sum<32,true>(g+partial[threadIdx.z][1][lane]);
    if (!lane) dst[row] = Pair ? u*ggml_cuda_op_silu_single(g) : u;
}
