#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-env.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "sm72-moe.cuh"
#include "sm72-imma.cuh"
#include "unary.cuh"
#include <cstdlib>

#include <climits>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Xavier prompt path. Keep GGUF weights packed until they reach registers.
// A half-warp pair covers eight rows. Each group of four lanes handles four
// adjacent K values, and the four m8n8k4 products are combined at the end.
static __device__ __forceinline__ unsigned sm72_half_bits(half2 x) {
    unsigned v;
    memcpy(&v, &x, sizeof(v));
    return v;
}

static __device__ __forceinline__ half2 sm72_half2(unsigned x) {
    half2 v;
    memcpy(&v, &x, sizeof(v));
    return v;
}

static __device__ __forceinline__ unsigned sm72_load4(const uint8_t *p) {
    const uint16_t *s = reinterpret_cast<const uint16_t *>(p);
    return unsigned(s[0]) | unsigned(s[1]) << 16;
}

static __device__ __forceinline__ uint2 sm72_decode4(const block_q6_K &w, int h, int g) {
    const int s = (h/2) % 4;
    const int offset = (h%2)*16 + 4*g;
    const unsigned lo = sm72_load4(w.ql + (h/8)*64 + (s%2)*32 + offset);
    const unsigned hi = sm72_load4(w.qh + (h/8)*32 + offset);
    const unsigned q = ((lo >> (4*(s/2))) & 0x0f0f0f0fU) | (((hi >> (2*s)) & 0x03030303U) << 4);
    const half2 d = __half2half2(__hmul(w.d, __int2half_rn(int(w.scales[h]))));
    // 0x6400 + q is 1024+q in IEEE half. Remove the common offset and zero point.
    const half2 offset2 = __float2half2_rn(1056.0f);
    const half2 a = sm72_half2(__byte_perm(q,0x64,0x4140));
    const half2 b = sm72_half2(__byte_perm(q,0x64,0x4342));
    return make_uint2(sm72_half_bits(__hmul2(__hsub2(a,offset2),d)),
                      sm72_half_bits(__hmul2(__hsub2(b,offset2),d)));
}

static __device__ __forceinline__ uint2 sm72_decode4(const block_q5_K &w, int h, int g) {
    const int s = h/2;
    const int offset = (h%2)*16 + 4*g;
    const unsigned lo = sm72_load4(w.qs + (s/2)*32 + offset);
    const unsigned hi = sm72_load4(w.qh + offset);
    const unsigned q = ((lo >> (4*(s%2))) & 0x0f0f0f0fU) | (((hi >> s) & 0x01010101U) << 4);
    const int scale = s < 4 ? w.scales[s] & 63 : (w.scales[s+4] & 15) | ((w.scales[s-4] >> 6) << 4);
    const int bias  = s < 4 ? w.scales[s+4] & 63 : (w.scales[s+4] >> 4) | ((w.scales[s] >> 6) << 4);
    const half2 d = __half2half2(__hmul(__low2half(w.dm), __int2half_rn(scale)));
    const half2 m = __half2half2(__hmul(__high2half(w.dm), __int2half_rn(-bias)));
    const half2 offset2 = __float2half2_rn(1024.0f);
    const half2 a = sm72_half2(__byte_perm(q,0x64,0x4140));
    const half2 b = sm72_half2(__byte_perm(q,0x64,0x4342));
    return make_uint2(sm72_half_bits(__hfma2(__hsub2(a,offset2),d,m)),
                      sm72_half_bits(__hfma2(__hsub2(b,offset2),d,m)));
}

static __device__ __forceinline__ void sm72_mma4(float *d, const uint2 a, const uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#endif
}

// Pack the original gate/up activations just once per token. The down
// projection has a distinct input for each route and uses sorted columns.
// The map's unused tail is zeroed by the caller for skipped experts.
static __global__ void sm72_pack_mma(const float4 * __restrict__ src, const int * __restrict__ ids,
        uint2 * __restrict__ out, int k, int n) {
    const int col = blockIdx.y*16 + threadIdx.y;
    if (col >= n) return;
    const int x = blockIdx.x*32 + threadIdx.x;
    const float4 v = src[(ids ? ids[col] : col)*(k/4) + x];
    out[(x/4*n + col)*4 + x%4] = make_uint2(sm72_half_bits(__floats2half2_rn(v.x,v.y)),
                                            sm72_half_bits(__floats2half2_rn(v.z,v.w)));
}

// The four independent m8n8k4 products hold interleaved partial sums.
// Reduce-scatter four values per lane with three shuffles. The split-K
// addition order stays the same, but all lanes participate in the stores.
static __device__ __forceinline__ float sm72_scatter4(float a, float b, float c, float d, int group) {
    const bool odd = group & 1;
    const float x = (odd ? b : a) + __shfl_xor_sync(0xffffffffU,odd ? a : b,4);
    const float y = (odd ? d : c) + __shfl_xor_sync(0xffffffffU,odd ? c : d,4);
    return (group < 2 ? x : y) + __shfl_xor_sync(0xffffffffU,group < 2 ? y : x,8);
}

template<typename W, int J, bool Pair>
static __global__ void __launch_bounds__(128, 3) sm72_merged_mma(
        const W * __restrict__ weights, const W * __restrict__ gate, const uint2 * __restrict__ y,
        const int * __restrict__ src_ids,
        const int * __restrict__ dst_ids, const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
        float * __restrict__ dst, int k, int m, int n) {
    const auto spec = tiles[blockIdx.y];
    if (spec.col_low >= spec.col_high) return;
    const int count = spec.col_high-spec.col_low;
    const int lane = threadIdx.x;
    const int group = (lane/4)%4;
    const int local = lane%4 + (lane/16)*4;
    constexpr int Rows = 2;
    const int row0 = (blockIdx.x*4 + threadIdx.y)*(Pair?8:16);
    const int blocks = k/256;
    const int base = (spec.expert*m + row0 + local)*blocks;
    constexpr int Cols = J/8;
    float acc[Rows][Cols][8] = {};
    int b[Cols];
#pragma unroll
    for (int j=0; j<Cols; ++j) {
        const int i = spec.col_low + min(local + j*8,count-1);
        b[j] = (Pair ? src_ids[i] : i)*4 + group;
    }
    for (int ib=0; ib<blocks; ++ib) {
#pragma unroll
        for (int h=0; h<16; h++) {
            uint2 a[Rows];
#pragma unroll
            for (int i=0; i<Rows; i++) {
                if constexpr (Pair) {
                    a[i] = sm72_decode4((i==0 ? weights : gate)[base+ib], h, group);
                } else {
                    a[i] = sm72_decode4(weights[base+i*8*blocks+ib], h, group);
                }
            }
#pragma unroll
            for (int j=0; j<Cols; ++j) {
                const uint2 v = y[(ib*16+h)*n*4 + b[j]];
#pragma unroll
                for (int i=0; i<Rows; ++i) sm72_mma4(acc[i][j], a[i], v);
            }
        }
    }
#pragma unroll
    for (int j=0; j<Cols; ++j) {
#pragma unroll
        for (int l=0; l<8; l+=4) {
            const int c = j*8 + (lane & 2) + l + (group & 1);
            const int r = row0 + (local & ~2) + (group & 2);
            float v[2];
#pragma unroll
            for (int i=0; i<2; ++i) {
                const float * p = &acc[i][j][l];
                v[i] = sm72_scatter4(p[0],p[1],p[2],p[3],group);
            }
            if (c<count) {
                float * out = dst + dst_ids[spec.col_low+c]*m + r;
                if constexpr (Pair) {
                    out[0] = v[0]*ggml_cuda_op_silu_single(v[1]);
                } else {
                    out[0] = v[0];
                    out[8] = v[1];
                }
            }
        }
    }
}
#endif

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One group of 8 lanes quantizes one 32-value block. Coalesce two
// successive 16-wide fragments into one uint2 load per lane. Q5 needs
// both d and d*sum(q), Q6 only d. Scales remain F32.
template<bool Offset>
static __global__ void sm72_imma_token(
        const float4 * __restrict__ x, const int * __restrict__ src_map,
        uint2 * __restrict__ values, float2 * __restrict__ scales, int k, int n) {
    const int i=blockIdx.x*128+threadIdx.x;
    const int col=blockIdx.y*4+threadIdx.y;
    if (col>=n) return;
    const int source=src_map?src_map[col]:col;
    const float4 v=x[source*(k/4)+i];
    float a=sm72_amax4(v);
#pragma unroll
    for(int l=4;l>=1;l/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,l,8));
    const unsigned b=sm72_pack4_rn(v,a==0.f?0.f:__fdiv_rn(127.f,a));
    const unsigned c=__shfl_xor_sync(0xffffffffu,b,4);
    const int target=col*(k/32)+i/8;
    if constexpr (Offset) {
        const unsigned adj=__shfl_xor_sync(0xffffffffu,b,1);
        if ((i&1)==0) values[target*4+((i%8)/2)]=make_uint2(b,adj);
    } else if ((i&4)==0) values[target*4+(i%4)]=make_uint2(b,c);
    int sum=0;
    if constexpr (Offset) {
        sum=__dp4a(int(b),0x01010101,0);
        sum=__dp4a(int(c),0x01010101,sum);
        sum+=__shfl_xor_sync(0xffffffffu,sum,2);
        sum+=__shfl_xor_sync(0xffffffffu,sum,1);
    }
    if (i%8==0) {
        const float d=a*(1.f/127.f);
        scales[target]=make_float2(d,sum*d);
    }
}

// Quantize the real H columns once. Gather packed values for the
// selected experts instead of rereading each float activation per route.
template<bool Offset, int FixedGroups>
static __global__ void sm72_imma_gather(
        const uint2 * __restrict__ raw,const float2 * __restrict__ coeff,
        const int * __restrict__ src_map,const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
        uint4 * __restrict__ y,float * __restrict__ scales,int parts) {
    const int groups = FixedGroups ? FixedGroups : int(gridDim.x)*4;
    const auto spec=tiles[blockIdx.y/parts];
    if (spec.col_low>=spec.col_high) return;
    if (parts==2 && (blockIdx.y%2) && spec.col_high-spec.col_low<=16) return;
    const int lane=threadIdx.x,row=lane/4;
    const int k=blockIdx.x*4+threadIdx.y;
    const int first=spec.col_low+(blockIdx.y%parts)*16+row;
    const int a=src_map[min(first,spec.col_high-1)]*groups+k;
    const int b=src_map[min(first+8,spec.col_high-1)]*groups+k;
    const uint2 p=raw[a*4+lane%4],q=raw[b*4+lane%4];
    const int pos=blockIdx.y*groups+k;
    y[pos*32+lane]=make_uint4(p.x,p.y,q.x,q.y);
    if ((lane&3)==0) {
        const int idx=pos*(Offset?32:16)+4*(row/2)+row%2;
        const float2 f=coeff[a],h=coeff[b];
        scales[idx]=f.x;scales[idx+2]=h.x;
        if constexpr(Offset) {scales[idx+16]=f.y;scales[idx+18]=h.y;}
    }
}

// Specialize the frequent 2K gather. Other widths reuse the same MMA
// kernels and derive the number of 32-value groups from the launch grid.
static void sm72_prepare_experts(const float4 * x, const int * map, const ggml_cuda_mm_id_tile_spec * tiles,
                                 uint4 * data, float * factors, uint2 * raw, float2 * meta,
                                 int k, int n, int parts, int ntiles, bool affine, cudaStream_t stream) {
    auto prepare = [&](auto kind) {
        constexpr bool Offset = decltype(kind)::value;
        sm72_imma_token<Offset><<<dim3(k/512,(n+3)/4),dim3(128,4),0,stream>>>(
            x,nullptr,raw,meta,k,n);
        const dim3 grid(k/128,ntiles*parts);
        if (k == 2048) {
            sm72_imma_gather<Offset,64><<<grid,dim3(32,4),0,stream>>>(
                raw,meta,map,tiles,data,factors,parts);
        } else {
            sm72_imma_gather<Offset,0><<<grid,dim3(32,4),0,stream>>>(
                raw,meta,map,tiles,data,factors,parts);
        }
    };
    if (affine) prepare(std::true_type{}); else prepare(std::false_type{});
}

// Fuse the route gather, quantization and the Tensor Core lane layout.
// One CTA prepares [K=32, N=16]. Rows separated by eight columns go
// in the same 16-byte word. A warp later reads a contiguous 512 bytes.
// Duplicating a token across its selected experts trades extra writes
// here for eliminating indirect reads over all output rows.
template<bool Offset>
static __global__ void sm72_imma_quantize(
        const float4 * __restrict__ x, const int * __restrict__ src_map,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
        uint4 * __restrict__ values, float * __restrict__ scales, int k, int parts) {
    const auto spec=tiles[blockIdx.y/parts];
    if (spec.col_low>=spec.col_high) return;
    const int lane=threadIdx.x;
    if (parts==2 && (blockIdx.y%2) && spec.col_high-spec.col_low<=16) return;
    const int pair=2*threadIdx.y+lane/16;
    const int high=(lane>>3)&1;
    const int col=pair+high*8+16*(blockIdx.y%parts);
    const int source=src_map[min(spec.col_low+col,spec.col_high-1)];
    const float4 v=x[source*(k/4)+blockIdx.x*8+lane%8];
    float a=sm72_amax4(v);
#pragma unroll
    for(int l=4;l>=1;l/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,l,8));
    const unsigned b=sm72_pack4_rn(v,a==0.f?0.f:__fdiv_rn(127.f,a));
    const unsigned c=__shfl_xor_sync(0xffffffffu,b,4);
    const unsigned h=__shfl_xor_sync(0xffffffffu,b,8);
    const unsigned g=__shfl_xor_sync(0xffffffffu,c,8);
    const int pos=blockIdx.y*(k/32)+blockIdx.x;
    if ((lane&12)==0) values[pos*32+pair*4+(lane%4)]=make_uint4(b,c,h,g);
    int sum=0;
    if constexpr (Offset) {
        sum=__dp4a(int(b),0x01010101,0);
        sum=__dp4a(int(c),0x01010101,sum);
        sum+=__shfl_xor_sync(0xffffffffu,sum,2);
        sum+=__shfl_xor_sync(0xffffffffu,sum,1);
    }
    if (lane%8==0) {
        const float d=a*(1.f/127.f);
        const int idx=pos*(Offset?32:16)+4*threadIdx.y+2*high+lane/16;
        scales[idx]=d;
        if constexpr (Offset) scales[idx+16]=sum*d;
    }
}

// Two adjacent signed scales cover the two K=16 products of this group.
static __device__ __forceinline__ int2 sm72_q6_coefficients(const block_q6_K & w, int s) {
    static_assert(alignof(block_q6_K) >= alignof(char2) && offsetof(block_q6_K, scales) % sizeof(char2) == 0);
    const char2 pair = __ldg(reinterpret_cast<const char2 *>(w.scales + 2*s));
    return make_int2(static_cast<int8_t>(pair.x), static_cast<int8_t>(pair.y));
}

static __device__ __forceinline__ unsigned sm72_s8s(const block_q6_K &w, int s, int p) {
    const unsigned lo=sm72_load4(w.ql+(s/4)*64+(s%2)*32+p);
    const unsigned hi=sm72_load4(w.qh+(s/4)*32+p);
    const unsigned q=((lo>>(4*((s/2)%2)))&0x0f0f0f0fu)|(((hi>>(2*(s%4)))&0x03030303u)<<4);
    // Every byte is at most 63, so adding 128 - 32 cannot carry.
    // Flipping the high bit then gives signed q - 32 in each lane.
    return (q + 0x60606060u) ^ 0x80808080u;
}
static __device__ __forceinline__ unsigned sm72_s8s(const block_q5_K &w, int s, int p) {
    static_assert(sizeof(block_q5_K)==176 && offsetof(block_q5_K,qs)%4==0 && offsetof(block_q5_K,qh)%4==0);
    const unsigned lo=*(const unsigned *)(w.qs+(s/2)*32+p);
    const unsigned hi=*(const unsigned *)(w.qh+p);
    return ((lo>>(4*(s%2)))&0x0f0f0f0fu)|(((hi>>s)&0x01010101u)<<4);
}
// Group consecutive pairs of words within each Q5 K=32 subblock.
// Q6 has two different weight coefficients and keeps the usual order.
static __device__ __forceinline__ uint2 sm72_q5_words8(const block_q5_K &w,int s,int p) {
    const uint2 lo=*(const uint2 *)(w.qs+(s/2)*32+p);
    const uint2 hi=*(const uint2 *)(w.qh+p);
    return make_uint2(((lo.x>>(4*(s%2)))&0x0f0f0f0fu)|(((hi.x>>s)&0x01010101u)<<4),
                      ((lo.y>>(4*(s%2)))&0x0f0f0f0fu)|(((hi.y>>s)&0x01010101u)<<4));
}
// Q4_K and Q5_K store the same 6-bit affine scale and minimum
// metadata. Q4_K needs no extra high-bit plane and feeds unsigned
// values 0..15 directly into the signed byte WMMA fragments.
static __device__ __forceinline__ unsigned sm72_s8s(const block_q4_K &w,int s,int p) {
    static_assert(sizeof(block_q4_K)==144 && offsetof(block_q4_K,qs)%8==0);
    const unsigned lo=*(const unsigned *)(w.qs+(s/2)*32+p);
    return (lo>>(4*(s%2)))&0x0f0f0f0fu;
}
static __device__ __forceinline__ uint2 sm72_q5_words8(const block_q4_K &w,int s,int p) {
    const uint2 lo=*(const uint2 *)(w.qs+(s/2)*32+p);
    return make_uint2((lo.x>>(4*(s%2)))&0x0f0f0f0fu,(lo.y>>(4*(s%2)))&0x0f0f0f0fu);
}
// Q4_K and Q5_K both have 16-byte headers. Extract four scale
// bytes at once. A single LDG.128 also supplies the two outer scales.
struct sm72_meta {
    unsigned d0,d1,m0,m1;
    float d,m;
    __device__ __forceinline__ int2 factors(int ix) const {
        const int s=8*(ix%4);
        return make_int2(((ix<4?d0:d1)>>s)&63u,((ix<4?m0:m1)>>s)&63u);
    }
};
template<class W>
static __device__ __forceinline__ sm72_meta sm72_unpack_meta(const W &b) {
    static_assert(sizeof(W)%16==0 && offsetof(W,scales)==4);
    const uint4 u=*(const uint4 *)&b;
    const unsigned d=(u.w&0x0f0f0f0fu)|((u.y&0xc0c0c0c0u)>>2);
    const unsigned m=((u.w>>4)&0x0f0f0f0fu)|((u.z&0xc0c0c0c0u)>>2);
    return {u.y,d,u.z,m,__half2float(__ushort_as_half(u.x&0xffffu)),
                        __half2float(__ushort_as_half(u.x>>16))};
}

// Keep the original input slot in each compact descriptor. Gather and
// hidden-state addresses are unchanged even if the work order changes.
struct sm72_packed_tile {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;
    int32_t source;
};

constexpr int sm72_split_threads = 256;

// A stable partition keeps consecutive tiles for each expert adjacent.
// Each warp ranks its live tiles with ballots, then adds the earlier
// warps' counts. Unused slots never dereference the packed activations.
static __global__ void sm72_split_tiles(
        const ggml_cuda_mm_id_tile_spec * __restrict__ src, sm72_packed_tile * __restrict__ dst,
        int count, int narrow, int wide) {
    constexpr int warps = sm72_split_threads/32;
    __shared__ int2 sizes[warps];
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    for (int i = tid; i < narrow + wide; i += sm72_split_threads) {
        dst[i] = {};
    }
    __syncthreads();

    int2 base = make_int2(0, narrow);
    for (int i = 0; i < count; i += sm72_split_threads) {
        const int tile = i + tid;
        const auto item = tile < count ? src[tile] : ggml_cuda_mm_id_tile_spec{};
        const int n = item.col_high - item.col_low;
        const unsigned small = __ballot_sync(0xffffffffu, n > 0 && n <= 16);
        const unsigned large = __ballot_sync(0xffffffffu, n > 16);
        if (lane == 0) {
            sizes[warp] = make_int2(__popc(small), __popc(large));
        }
        __syncthreads();
        int pos = n <= 16 ? base.x : base.y;
#pragma unroll
        for (int j = 0; j < warps; ++j) {
            const int2 delta = sizes[j];
            base.x += delta.x;
            base.y += delta.y;
            if (j < warp) {
                pos += n <= 16 ? delta.x : delta.y;
            }
        }
        __syncthreads();
        if (n > 0) {
            pos += __popc((n <= 16 ? small : large) & ((1u << lane) - 1));
            dst[pos] = { item.expert, item.col_low, item.col_high, tile };
        }
    }
}

template<typename W, int J, bool Pair, bool QuantOut = false, bool NextOffset = false,
         typename Tile = ggml_cuda_mm_id_tile_spec>
static __global__ void __launch_bounds__(128,3) sm72_imma_moe(
        const W * __restrict__ w, const W * __restrict__ gate,
        const uint4 * __restrict__ y, const float4 * __restrict__ scales,
        const int * __restrict__ dst_ids,
        const Tile * __restrict__ tiles, float * __restrict__ dst,
        int k, int m, int tile_parts, unsigned *next=nullptr, float *next_d=nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr bool compact = std::is_same_v<Tile, sm72_packed_tile>;
    const int slot = compact ? blockIdx.z*gridDim.x + blockIdx.x : blockIdx.y;
    const int row_group = compact ? blockIdx.y : blockIdx.x;
    const auto spec = tiles[slot];
    const int count = spec.col_high - spec.col_low;
    if (count <= 0) {
        return;
    }
    int tile = slot;
    if constexpr (compact) {
        tile = spec.source;
    } else if ((J == 32) != (count > 16)) {
        // The original list is shared by both launches.
        return;
    }
    constexpr int Parts=J/16;
    constexpr bool q6=std::is_same_v<std::remove_cv_t<W>,block_q6_K>;
    static_assert(J==16 || J==32);
    const int lane=threadIdx.x, p=(lane%4)*4;
    const int row=(row_group*4+threadIdx.y)*(Pair?8:16)+lane/4;
    const int blocks=k/256, base=(spec.expert*m+row)*blocks;
    const W *x0=w+base, *x1=Pair?gate+base:w+base+8*blocks;
    float result[Parts][2][4]={};
    for(int ib=0;ib<blocks;++ib) {
        const W &a=x0[ib],&b=x1[ib];
        sm72_meta meta[2];
        if constexpr (!q6) {
            meta[0]=sm72_unpack_meta(a);
            meta[1]=sm72_unpack_meta(b);
        }
        float dot[Parts][2][4]={},bias[Parts][2][4]={};
#pragma unroll 8
        for(int s=0;s<8;++s) {
            unsigned lo0,lo1,hi0,hi1;
            if constexpr (!q6 && Pair) {
                const auto u=sm72_q5_words8(a,s,2*p);
                const auto v=sm72_q5_words8(b,s,2*p);
                lo0=u.x;lo1=v.x;hi0=u.y;hi1=v.y;
            } else {
                lo0=sm72_s8s(a,s,p);lo1=sm72_s8s(b,s,p);
                hi0=sm72_s8s(a,s,16+p);hi1=sm72_s8s(b,s,16+p);
            }
            int2 coeff[2];
            if constexpr (q6) {
                coeff[0] = sm72_q6_coefficients(a, s);
                coeff[1] = sm72_q6_coefficients(b, s);
            } else {
                coeff[0]=meta[0].factors(s);
                coeff[1]=meta[1].factors(s);
            }
            const int pos=ib*8+s;
#pragma unroll
            for(int j=0;j<Parts;++j) {
                const int index=(tile*tile_parts+j)*(k/32)+pos;
                const uint4 data=y[index*32+lane];
                const int offset=index*(q6?4:8)+lane%4;
                const float4 factors=scales[offset];
                const float ds[4]={factors.x,factors.y,factors.z,factors.w};
                float4 sums={};
                if constexpr (!q6) sums=scales[offset+4];
                const float ss[4]={sums.x,sums.y,sums.z,sums.w};
                sm72_acc8 v,u;
                nvcuda::wmma::fill_fragment(v,0);
                sm72_imma_k16(v,lo0,lo1,data.x,data.z);
                if constexpr (q6) {
                    nvcuda::wmma::fill_fragment(u,0);
                    sm72_imma_k16(u,hi0,hi1,data.y,data.w);
                } else {
                    sm72_imma_k16(v,hi0,hi1,data.y,data.w);
                }
#pragma unroll
                for(int c=0;c<4;++c) {
#pragma unroll
                    for(int r=0;r<2;++r) {
                        const int e=(c/2)*4+2*r+c%2;
                        int val=v.x[e]*coeff[r].x;
                        if constexpr (q6) val+=u.x[e]*coeff[r].y;
                        else bias[j][r][c]+=ss[c]*coeff[r].y;
                        dot[j][r][c]+=ds[c]*val;
                    }
                }
            }
        }
#pragma unroll
        for(int r=0;r<2;++r) {
            const W &wt=r?b:a;
#pragma unroll
            for(int j=0;j<Parts;++j) {
#pragma unroll
                for(int c=0;c<4;++c) {
                    if constexpr (q6) result[j][r][c]+=__half2float(wt.d)*dot[j][r][c];
                    else result[j][r][c]+=meta[r].d*dot[j][r][c]-meta[r].m*bias[j][r][c];
                }
            }
        }
    }
    if constexpr (QuantOut) {
        // Each four-warp block covers exactly one Q8 activation block.
        // Combine eight row maxima locally, then the four warp maxima.
        // The down kernel reads the same expert and tile order directly.
        static_assert(Pair);
        __shared__ float peak[Parts][4][16];
        // Q4_K and Q5_K down projections use affine levels. Prepare
        // one quantized input sum for each 32-element activation group
        // as part of the SwiGLU pack. Keep Q6_K on the original path.
        __shared__ int partial[NextOffset?Parts:1][4][16];
        const int g=lane%4;
#pragma unroll
        for (int j=0;j<Parts;++j) {
#pragma unroll
            for (int c=0;c<4;++c) {
                result[j][0][c]*=ggml_cuda_op_silu_single(result[j][1][c]);
                float a=fabsf(result[j][0][c]);
#pragma unroll
                for(int l=16;l>=4;l/=2) a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,l));
                if(lane<4) peak[j][threadIdx.y][4*g+c]=a;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j=0;j<Parts;++j) {
            const int pos=(tile*tile_parts+j)*(m/32)+row_group;
            float v[4];
#pragma unroll
            for(int c=0;c<4;++c) {
                const int idx=4*g+c;
                const float a=fmaxf(fmaxf(peak[j][0][idx],peak[j][1][idx]),fmaxf(peak[j][2][idx],peak[j][3][idx]));
                if (threadIdx.y==0 && lane<4) next_d[pos*(NextOffset?32:16)+idx]=a*(1.f/127.f);
                v[c]=result[j][0][c]*(a==0?0.f:__fdiv_rn(127.f,a));
            }
            const unsigned per_row=sm72_pack4_rn(make_float4(v[0],v[1],v[2],v[3]),1.f);
            // Transpose the four bytes from four rows into one word
            // per output column for the subsequent signed IMMA.
            const int base=(lane&16)+g;
            const unsigned a=__shfl_sync(0xffffffffu,per_row,base);
            const unsigned b=__shfl_sync(0xffffffffu,per_row,base+4);
            const unsigned c=__shfl_sync(0xffffffffu,per_row,base+8);
            const unsigned d=__shfl_sync(0xffffffffu,per_row,base+12);
            const int column=(lane/4)%4;
            const unsigned perm=0x40u+0x11u*column;
            const unsigned word=__byte_perm(__byte_perm(a,b,perm),__byte_perm(c,d,perm),0x5410);
            const int col=2*g+column%2;
            const int chunk=2*threadIdx.y+lane/16;
            const int out=(pos*32+col*4+chunk%4)*4+chunk/4+2*(column/2);
            next[out]=word;
            if constexpr (NextOffset) {
                // The other half warp holds four more bytes from the
                // same column. Sum both, then combine the four warps.
                int sum=__dp4a(int(word),0x01010101,0);
                sum+=__shfl_xor_sync(0xffffffffu,sum,16);
                if(lane<16) partial[j][threadIdx.y][4*g+column]=sum;
            }
        }
        if constexpr (NextOffset) {
            __syncthreads();
            if(threadIdx.y==0 && lane<16) {
#pragma unroll
                for(int j=0;j<Parts;++j) {
                    const int idx=((tile*tile_parts+j)*(m/32)+row_group)*32+lane;
                    int sum=0;
#pragma unroll
                    for(int r=0;r<4;r++)sum+=partial[j][r][lane];
                    next_d[idx+16]=next_d[idx]*float(sum);
                }
            }
        }
    } else {
#pragma unroll
        for(int j=0;j<Parts;++j) {
#pragma unroll
            for(int c=0;c<4;++c) {
                const int col=j*16+(c/2)*8+2*(lane%4)+c%2;
                if (col<count) {
                    float *out=dst+dst_ids[spec.col_low+col]*m+row;
                    if constexpr (Pair) out[0]=result[j][0][c]*ggml_cuda_op_silu_single(result[j][1][c]);
                    else { out[0]=result[j][0][c]; out[8]=result[j][1][c]; }
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}
#endif

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template<class F>
static void sm72_dispatch_k_quant(const ggml_tensor * w, F run) {
    switch (w->type) {
        case GGML_TYPE_Q4_K: run(static_cast<const block_q4_K *>(w->data)); return;
        case GGML_TYPE_Q5_K: run(static_cast<const block_q5_K *>(w->data)); return;
        case GGML_TYPE_Q6_K: run(static_cast<const block_q6_K *>(w->data)); return;
        default: GGML_ABORT("unsupported expert weight type");
    }
}

// The structural and liveness checks are in sm72_can_chain and ggml_can_fuse_subgraph_ext.
bool sm72_try_routed_chain(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
                           const ggml_tensor * gate, ggml_tensor * down) {
    const auto & policy = sm72_moe_options();
    const auto * w = up->src[0], * x = up->src[1], * d = down->src[0], * ids = up->src[2];
    const auto first = policy.select(w, x, gate->src[0]);
    const auto second = policy.select(d, down->src[1]);
    if (!policy.chain || !first.int8 || !second.int8 || first.columns != second.columns ||
            !sm72_imma_compiled(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const int n = x->ne[2], hidden_dim = w->ne[0], inner = w->ne[1];
    const int experts = w->ne[2], routes = ids->ne[0], J = first.columns;
    const bool affine = w->type != GGML_TYPE_Q6_K;
    const bool offset_down = d->type != GGML_TYPE_Q6_K;
    const int ntiles=ggml_cuda_mm_ids_n_tiles(experts,n*routes,J);
    const int parts=J/16;
    cudaStream_t stream=ctx.stream();
    ggml_cuda_pool_alloc<int32_t> srcmap(ctx.pool(),n*routes), dstmap(ctx.pool(),n*routes);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(),ntiles);
    const size_t cols=size_t(ntiles)*J;
    ggml_cuda_pool_alloc<uint4> input(ctx.pool(),cols*hidden_dim/16);
    ggml_cuda_pool_alloc<float> factors(ctx.pool(),cols*hidden_dim/32*(affine?2:1));
    ggml_cuda_pool_alloc<uint4> hidden(ctx.pool(),cols*inner/16);
    ggml_cuda_pool_alloc<float> hscales(ctx.pool(),cols*inner/32*(offset_down?2:1));
    ggml_cuda_launch_mm_ids_helper((const int32_t *)ids->data,srcmap.get(),dstmap.get(),tiles.get(),
            experts,n,routes,1,J,ids->nb[1]/sizeof(int),1,false,down->data,
            hidden_dim,hidden_dim,routes*hidden_dim,GGML_TYPE_F32,stream);
    ggml_cuda_pool_alloc<uint2> raw(ctx.pool(),size_t(n)*hidden_dim/8);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(),size_t(n)*hidden_dim/32);
    sm72_prepare_experts((const float4 *)x->data,srcmap.get(),tiles.get(),input.get(),factors.get(),
                         raw.get(),meta.get(),hidden_dim,n,parts,ntiles,affine,stream);
    static const int group = ggml_cuda_env_int("GGML_CUDA_SM72_MOE_ORDER", 0);
    const auto split = sm72_moe_split::make(experts, n*routes, J, group);
    ggml_cuda_pool_alloc<sm72_packed_tile> compact(ctx.pool());
    if (split.group) {
        compact.alloc(split.narrow + split.wide);
        sm72_split_tiles<<<1, sm72_split_threads, 0, stream>>>(
            tiles.get(), compact.get(), ntiles, split.narrow, split.wide);
    }

    const auto launch = [&](auto width, const auto * list, int count, int span) {
        using Tile = std::remove_cv_t<std::remove_pointer_t<decltype(list)>>;
        constexpr int Width = decltype(width)::value;
        const auto grid = [=](int rows) {
            if constexpr (std::is_same_v<Tile, sm72_packed_tile>) {
                return dim3(span, rows, count/span);
            }
            return dim3(rows, count);
        };
        const dim3 block(32, 4);
        sm72_dispatch_k_quant(w, [&](const auto * weights) {
            using T = std::remove_pointer_t<decltype(weights)>;
            const auto pair = [&](auto kind) {
                constexpr bool Offset = decltype(kind)::value;
                sm72_imma_moe<T, Width, true, true, Offset><<<grid(inner/32), block, 0, stream>>>(
                    weights, static_cast<const T *>(gate->src[0]->data), input.get(),
                    reinterpret_cast<const float4 *>(factors.get()), nullptr, list, nullptr, hidden_dim, inner,
                    parts, reinterpret_cast<unsigned *>(hidden.get()), hscales.get());
            };
            if (offset_down) {
                pair(std::true_type{});
            } else {
                pair(std::false_type{});
            }
        });
        sm72_dispatch_k_quant(d, [&](const auto * weights) {
            using T = std::remove_pointer_t<decltype(weights)>;
            sm72_imma_moe<T, Width, false><<<grid(hidden_dim/64), block, 0, stream>>>(
                weights, nullptr, hidden.get(), reinterpret_cast<const float4 *>(hscales.get()),
                dstmap.get(), list, static_cast<float *>(down->data), inner, hidden_dim, parts);
        });
    };
    constexpr std::integral_constant<int, 16> narrow{};
    constexpr std::integral_constant<int, 32> wide{};
    if (split.group) {
        launch(narrow, compact.get(), split.narrow, 1);
        launch(wide, compact.get() + split.narrow, split.wide, split.group);
    } else {
        launch(narrow, tiles.get(), ntiles, 1);
        if (J == 32) {
            launch(wide, tiles.get(), ntiles, 1);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const auto & policy = sm72_moe_options();
    const bool expert_72 = ids && sm72_imma_compiled(cc) && policy.accepts_input(src1) &&
            (!fusion || (gate && ne11 == 1 && fusion->glu_op == GGML_GLU_OP_SWIGLU &&
                         !fusion->x_scale && !fusion->gate_scale)) &&
            sm72_moe_shape::matches(src0, src1, ids, dst);
    const auto plan = expert_72 ? policy.select(src0, src1, gate) : sm72_moe_plan{};
    if (plan.columns) {
        const int J = plan.columns;
        const bool int8_path = plan.int8;
        const int n = ne12*ne1;
        const int ntiles = ggml_cuda_mm_ids_n_tiles(ne02,n,J);
        ggml_cuda_pool_alloc<int32_t> src_map(ctx.pool(),n), dst_map(ctx.pool(),n);
        ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(),ntiles);
        const int n_pack = gate ? int(ne12) : n;
        ggml_cuda_pool_alloc<uint2> packed(ctx.pool(),int8_path ? size_t(ntiles)*J*ne00/8 : size_t(n_pack)*ne00/4);
        if (!gate && !int8_path) CUDA_CHECK(cudaMemsetAsync(src_map.get(),0,n*sizeof(int),stream));
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data,src_map.get(),dst_map.get(),tiles.get(),
            ne02,ne12,ne1,ne11,J,ids->nb[1]/sizeof(int),ne11,false,dst_d,ne0,s1,s2,dst->type,stream);
        if (int8_path) {
            const int parts=J/16;
            const bool affine=src0->type!=GGML_TYPE_Q6_K;
            ggml_cuda_pool_alloc<float> factors(ctx.pool(),size_t(ntiles)*J*ne00/32*(affine?2:1));
            const dim3 quant_grid(ne00/32,ntiles*parts), quant_block(32,4);
            const auto *input=(const float4 *)src1->data;
            auto *codes=(uint4 *)packed.get();
            if (gate) {
                ggml_cuda_pool_alloc<uint2> raw(ctx.pool(),size_t(ne12)*ne00/8);
                ggml_cuda_pool_alloc<float2> meta(ctx.pool(),size_t(ne12)*ne00/32);
                sm72_prepare_experts(input,src_map.get(),tiles.get(),codes,factors.get(),
                                     raw.get(),meta.get(),ne00,ne12,parts,ntiles,affine,stream);
            } else if (affine) {
                sm72_imma_quantize<true><<<quant_grid,quant_block,0,stream>>>(
                    input,src_map.get(),tiles.get(),codes,factors.get(),ne00,parts);
            } else {
                sm72_imma_quantize<false><<<quant_grid,quant_block,0,stream>>>(
                    input,src_map.get(),tiles.get(),codes,factors.get(),ne00,parts);
            }
            const auto run8 = [&](auto *weights, auto width) {
                constexpr int W=decltype(width)::value;
                using Data=std::remove_pointer_t<decltype(weights)>;
                if (gate) {
                    sm72_imma_moe<Data,W,true><<<dim3(ne01/32,ntiles),dim3(32,4),0,stream>>>(
                        weights,(const Data *)gate->data,codes,(const float4 *)factors.get(),
                        dst_map.get(),tiles.get(),(float *)dst_d,ne00,ne01,parts);
                } else {
                    sm72_imma_moe<Data,W,false><<<dim3(ne01/64,ntiles),dim3(32,4),0,stream>>>(
                        weights,nullptr,codes,(const float4 *)factors.get(),
                        dst_map.get(),tiles.get(),(float *)dst_d,ne00,ne01,parts);
                }
            };
            const auto run_type = [&](auto *weights) {
                run8(weights,std::integral_constant<int,16>{});
                if (J==32) run8(weights,std::integral_constant<int,32>{});
            };
            sm72_dispatch_k_quant(src0, run_type);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        sm72_pack_mma<<<dim3(ne00/128,(n_pack+15)/16),dim3(32,16),0,stream>>>(
            (const float4 *) src1->data,gate ? nullptr : src_map.get(),packed.get(),ne00,n_pack);
        const auto launch = [&](auto *weights, auto width) {
            constexpr int W = decltype(width)::value;
            using Data = std::remove_pointer_t<decltype(weights)>;
            if (gate) {
                sm72_merged_mma<Data,W,true><<<dim3(ne01/32,ntiles),dim3(32,4),0,stream>>>(
                    weights,(const Data *) gate->data,packed.get(),src_map.get(),dst_map.get(),
                    tiles.get(),(float *) dst_d,ne00,ne01,n_pack);
            } else {
                sm72_merged_mma<Data,W,false><<<dim3(ne01/64,ntiles),dim3(32,4),0,stream>>>(
                    weights,nullptr,packed.get(),nullptr,dst_map.get(),tiles.get(),(float *) dst_d,ne00,ne01,n_pack);
            }
        };
        const auto dispatch = [&](auto *weights) {
            switch (J) {
                case 8: launch(weights,std::integral_constant<int,8>{}); break;
                case 16: launch(weights,std::integral_constant<int,16>{}); break;
                case 32: launch(weights,std::integral_constant<int,32>{}); break;
            }
        };
        if (src0->type == GGML_TYPE_Q5_K) dispatch((const block_q5_K *) src0_d);
        else dispatch((const block_q6_K *) src0_d);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // WIDTH also permits a controlled comparison against ordinary MMQ.
    // Ignore unsupported overrides without changing the chosen block size.
    if (expert_72 && policy.width >= 8 && policy.width <= 128 && policy.width % 8 == 0) {
        int threads = 0;
        const int tile = ggml_cuda_mmq_get_J_best(src0->type, policy.width, fallback, cc, smpbo, prec_src1, &threads);
        if (tile == policy.width) {
            J_best = tile;
            nthreads_best = threads;
        }
    }
#endif

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
