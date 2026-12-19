// SM72 single-vector Q4_K. Preserve the ggml partial sums including the
// order of each rounded product. Prefetch changes issue order only.
#pragma once

struct sm72_stream_act {
    int4 v;
    float2 d;
    int2 sums;
};

struct sm72_stream_w {
    uint4 h;
    int lo, hi;
};

// The Q8_1 vector is shared by all output rows. A prepacked variant
// reads two aligned records per lane in place of six scattered fields.
static __device__ __forceinline__ sm72_stream_act sm72_stream_input(
        const block_q8_1 * __restrict__ src, int b, int lane) {
    const int group = (lane/4)%4, p = lane%4;
    const auto * x = src + 8*b + 2*group;
    const int * lo = reinterpret_cast<const int *>(x[0].qs);
    const int * hi = reinterpret_cast<const int *>(x[1].qs);
    const int4 v = make_int4(lo[p], lo[p+4], hi[p], hi[p+4]);
    const float2 d = make_float2(__low2float(x[0].ds), __low2float(x[1].ds));
    const int2 sum = make_int2(
            __dp4a(0x01010101, v.y, __dp4a(0x01010101, v.x, 0)),
            __dp4a(0x01010101, v.w, __dp4a(0x01010101, v.z, 0)));
    return {v,d,sum};
}

static __global__ void sm72_stream_pack(
        const block_q8_1 * __restrict__ src, int4 * __restrict__ packed, int blocks) {
    const int lane = threadIdx.x;
    const int b = 2*(blockIdx.x*4 + threadIdx.y) + lane/16;
    if (b >= blocks) return;
    const auto x = sm72_stream_input(src,b,lane);
    const int idx = 16*b + lane%16;
    packed[idx] = x.v;
    packed[idx+16*blocks] = make_int4(__float_as_int(x.d.x),__float_as_int(x.d.y),x.sums.x,x.sums.y);
}

template<bool Packed>
static __device__ __forceinline__ sm72_stream_act sm72_stream_get(
        const block_q8_1 * src, const int4 * packed, int b, int lane, int blocks) {
    if constexpr (Packed) {
        const int idx = 16*b + lane%16;
        const int4 m = packed[idx+16*blocks];
        return {packed[idx], make_float2(__int_as_float(m.x),__int_as_float(m.y)), make_int2(m.z,m.w)};
    } else {
        return sm72_stream_input(src,b,lane);
    }
}

template<int Load>
static __device__ __forceinline__ sm72_stream_w sm72_stream_load(
        const block_q4_K & w, int lane) {
    const int group = (lane/4)%4, p = lane%4;
    const int * q = reinterpret_cast<const int *>(w.qs) + group*8;
    const auto * h = reinterpret_cast<const uint4 *>(&w);
    if constexpr (Load == 1) {
        // Adjacent lanes issue one contiguous 64-bit load each, then
        // exchange one register to restore the original lane ownership.
        const int2 words = *reinterpret_cast<const int2 *>(q + (p&1)*4 + (p&2));
        const int swap = __shfl_xor_sync(0xffffffffu,(p&1) ? words.x : words.y,1);
        return {*h, (p&1) ? swap : words.x, (p&1) ? words.y : swap};
    } else if constexpr (Load == 2) {
        const uint4 hdr = __ldcg(h);
        return {hdr, __ldcg(q+p), __ldcg(q+p+4)};
    } else if constexpr (Load == 3) {
        return {__ldg(h), __ldg(q+p), __ldg(q+p+4)};
    } else {
        return {*h, q[p], q[p+4]};
    }
}

// The integer part uses the same signed DP4A lane order for regular and
// repeated scales. The min correction must be rounded before subtraction.
template<bool CheckUniform>
static __device__ __forceinline__ float sm72_stream_dot(
        sm72_stream_w w, const sm72_stream_act & x, int lane) {
    constexpr int mask = 0x0f0f0f0f;
    const int lo = __dp4a(w.hi & mask,x.v.y,__dp4a(w.lo & mask,x.v.x,0));
    const int hi = __dp4a((w.hi>>4) & mask,x.v.w,__dp4a((w.lo>>4) & mask,x.v.z,0));
    const uint4 h = w.h;
    const int group = (lane/4)%4, shift = (group&1)*16;
    const unsigned a=h.y>>shift, b=h.z>>shift, c=h.w>>shift;
    const int scales = group<2 ? a&0x3f3f : (c&0x0f0f)|((a&0xc0c0)>>2);
    const int mins = group<2 ? b&0x3f3f : ((c>>4)&0x0f0f)|((b&0xc0c0)>>2);
    int u,v,m,n;
    if constexpr (CheckUniform) {
        const unsigned t = h.z & 63u;
        const bool same = h.y == 0x01010101u && h.z == (t | ((t>>4)<<6))*0x01010101u &&
                          h.w == (1u | ((t&15u)<<4))*0x01010101u;
        if (__all_sync(0xffffffffu,same)) {
            u=lo; v=hi; m=t; n=t;
        } else {
            u=lo*(scales&63); v=hi*(scales>>8); m=mins&63; n=mins>>8;
        }
    } else {
        u=lo*(scales&63); v=hi*(scales>>8); m=mins&63; n=mins>>8;
    }
    const float sd = __fmaf_rn(x.d.y,float(v),__fmul_rn(x.d.x,float(u)));
    const float sm = __fmaf_rn(x.d.y,float(x.sums.y*n),__fmul_rn(x.d.x,float(x.sums.x*m)));
    half2 dm;
    memcpy(&dm,&h.x,sizeof(dm));
    const float2 gain = __half22float2(dm);
    return __fmaf_rn(gain.x,sd,-__fmul_rn(gain.y,sm));
}

template<int Ahead>
static __device__ __forceinline__ void sm72_stream_hint(const block_q4_K * w, int b, int nb, int lane) {
    if constexpr (Ahead>0) {
        if (b+4*Ahead<nb && !(lane&3)) {
            const char * addr=reinterpret_cast<const char *>(w+b+4*Ahead);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr+32*((lane/4)%4)));
        }
    }
}

template<bool Gate, int Load, int Pack, int Unroll, int Hint, int Rows, bool Uniform, int Count>
static __global__ void __launch_bounds__(64*Rows) sm72_stream_q4(
        const block_q4_K * __restrict__ up, const block_q4_K * __restrict__ gate,
        const block_q8_1 * __restrict__ src, const int4 * __restrict__ packed,
        float * __restrict__ out, int nb) {
    const int blocks = Count ? Count : nb;
    const int row = Rows*blockIdx.x + threadIdx.z;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int initial = warp*2 + lane/16;
    up += row*blocks;
    if constexpr (Gate) gate += row*blocks;
    float u=0.f, g=0.f;
    if constexpr (Unroll == -1) {
        // Ping-pong registers. Have the next load in flight while using
        // the weights that were issued on the preceding iteration.
        int b=initial;
        auto a=sm72_stream_load<Load>(up[b],lane);
        sm72_stream_w c{};
        if constexpr (Gate) c=sm72_stream_load<Load>(gate[b],lane);
        for (;;) {
            const auto x=sm72_stream_get<Pack>(src,packed,b,lane,blocks);
            const int next=b+4;
            sm72_stream_w an{},cn{};
            if (next<blocks) {
                an=sm72_stream_load<Load>(up[next],lane);
                if constexpr (Gate) cn=sm72_stream_load<Load>(gate[next],lane);
            }
            u+=sm72_stream_dot<Uniform>(a,x,lane);
            if constexpr (Gate) g+=sm72_stream_dot<Uniform>(c,x,lane);
            if (next>=blocks) break;
            a=an;
            if constexpr (Gate) c=cn;
            b=next;
        }
    } else {
        constexpr int Step = Unroll;
        int b=initial;
#pragma unroll 1
        for (; b+4*(Step-1)<blocks; b+=4*Step) {
            sm72_stream_w a[Step], c[Step];
            sm72_stream_act x[Step];
#pragma unroll
            for (int i=0; i<Step; ++i) {
                const int j=b+4*i;
                sm72_stream_hint<Hint>(up,j,blocks,lane);
                if constexpr (Gate) sm72_stream_hint<Hint>(gate,j,blocks,lane);
                a[i]=sm72_stream_load<Load>(up[j],lane);
                if constexpr (Gate) c[i]=sm72_stream_load<Load>(gate[j],lane);
                x[i]=sm72_stream_get<Pack>(src,packed,j,lane,blocks);
            }
#pragma unroll
            for (int i=0; i<Step; ++i) {
                u+=sm72_stream_dot<Uniform>(a[i],x[i],lane);
                if constexpr (Gate) g+=sm72_stream_dot<Uniform>(c[i],x[i],lane);
            }
        }
        if constexpr (Step>1) {
#pragma unroll 1
            for (; b<blocks; b+=4) {
                const auto x=sm72_stream_get<Pack>(src,packed,b,lane,blocks);
                u+=sm72_stream_dot<Uniform>(sm72_stream_load<Load>(up[b],lane),x,lane);
                if constexpr (Gate) g+=sm72_stream_dot<Uniform>(sm72_stream_load<Load>(gate[b],lane),x,lane);
            }
        }
    }
    __shared__ float partial[Rows][Gate ? 2 : 1][32];
    if (warp) {
        partial[threadIdx.z][0][lane] = u;
        if constexpr (Gate) partial[threadIdx.z][1][lane] = g;
    }
    __syncthreads();
    if (warp) return;
    u = warp_reduce_sum<32,true>(u+partial[threadIdx.z][0][lane]);
    if constexpr (Gate) g = warp_reduce_sum<32,true>(g+partial[threadIdx.z][1][lane]);
    if (lane==0) out[row] = Gate ? u*ggml_cuda_op_silu_single(g) : u;
}
