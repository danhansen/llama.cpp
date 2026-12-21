// One Muse Glimmer target pass on Xavier. Keep the device stages shared
// between the graph and the single cooperative grid so the same arithmetic,
// buffers and attention boundaries are compared at every depth.
#pragma once

namespace mega {

constexpr int layers = 52;
constexpr int hidden = 6656;
constexpr int expanded = 19968;
constexpr int head_dim = 128;
constexpr int heads = 32;
constexpr int kv_heads = 2;
constexpr int channels = heads * head_dim;
constexpr int kv = kv_heads * head_dim;
constexpr int vocab = 202048;
constexpr int width = 16;
constexpr int window = 2048;
#ifndef XAVIER_MEGA_STRIPES
#    define XAVIER_MEGA_STRIPES 0
#endif
constexpr int stripes = XAVIER_MEGA_STRIPES;
constexpr int slices = 48;
static_assert(stripes == 0 || stripes == 1 || stripes == 2 || stripes == 4 || stripes == 8);

struct layer {
    const uint4 * q;
    const uint4 * k;
    const uint4 * v;
    const uint4 * gate;
    const uint4 * out;
    const uint4 * up;
    const uint4 * ffn_gate;
    const uint4 * down;
    const float * pre_a;
    const float * post_a;
    const float * pre_f;
    const float * post_f;
    const float * q_norm;
    const float * k_norm;
};

struct model {
    const block_q4_K * embedding;
    const layer * weights;
    const uint4 * output;
    const float * final_norm;
    const float * freq;
    float scale;
    float cap;
    float eps;
};

struct alignas(32) scratch {
    float residual[width*hidden];
    float projected[width*hidden];
    float norm[width*hidden];
    float q[width*channels];
    float k[width*kv];
    float v[width*kv];
    float gate[width*channels];
    float attention[width*channels];
    float ff[width*expanded];
    sm72_dense_inputs packed[expanded/256];
    float logits[width*vocab];
    int best[width];
    alignas(32) half query[width*channels];
    alignas(32) float partials[slices*channels];
    float2 statistics[slices*heads];
};

// Optional single-sequence greedy feedback. Only the final winner writes
// count. The next pass observes it through stream order, including when
// the same graph is launched repeatedly with no intervening host read.
constexpr int rollout_steps = 32;
struct feedback {
    int count;
    int ids[rollout_steps+1];
};

struct pass {
    model net;
    scratch * tmp;
    half * cache;            // [layer, K or V, capacity, kv_head, head_dim]
    const int * ids;         // one input ID per active row
    int position;            // committed prefix length
    int capacity;
    int rows;
    ulonglong2 * trace = nullptr;
    feedback * output = nullptr;
};

enum stage {
    embed, prepare_qkv, project_qkv, write_kv, attend, pack_attention, project_out,
    prepare_ffn, swiglu, pack_ffn, project_down, prepare_head, project_head, choose,
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720

static __device__ __forceinline__ int lane_id() { return threadIdx.x; }
static __device__ __forceinline__ int warp_id() { return blockIdx.x*blockDim.y + threadIdx.y; }
static __device__ __forceinline__ int warps()   { return gridDim.x*blockDim.y; }
static __device__ __forceinline__ int tid()     { return threadIdx.y*32 + lane_id(); }

static __device__ __forceinline__ float sum_warp(float s) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, d);
    }
    return s;
}

// The CTA owns one row until all threads have consumed the reduction.
// Always use the same number of threads for graph and persistent RMS.
template<int W>
static __device__ __forceinline__ float finish_rms(float s, float eps) {
    __shared__ float partial[W];
    s = sum_warp(s);
    if (!lane_id()) {
        partial[threadIdx.y] = s;
    }
    __syncthreads();
    s = sum_warp(lane_id() < W ? partial[lane_id()] : 0.0f);
    __syncthreads();
    return rsqrtf(s*(1.f/hidden) + eps);
}

template<int W>
static __device__ __forceinline__ float rms(const float * x, float eps) {
    float s = 0.0f;
    for (int i = tid(); i < hidden; i += W*32) {
        const float v = x[i];
        s = fmaf(v, v, s);
    }
    return finish_rms<W>(s,eps);
}

// The GGUF loader accepts only Q4_K blocks with a uniform affine transform.
template<int W>
static __device__ __forceinline__ void load_embedding(pass p) {
    for (int r = blockIdx.x; r < p.rows; r += gridDim.x) {
        // All-invalid scores can return the sentinel vocab. Keep the
        // embedding read in range until the ID check rejects the rollout.
        const auto * src = p.net.embedding + min(p.ids[r],vocab-1)*(hidden/256);
        float * x = p.tmp->residual + r*hidden;
        for (int i = tid(); i < hidden; i += W*32) {
            const auto & b = src[i/256];
            const auto h = *reinterpret_cast<const uint4 *>(&b);
            const float2 dm = sm72_dense_dm(h,0);
            const unsigned c = b.qs[(i%256)/64*32 + i%32];
            const int code = (c >> (4*((i/32)&1))) & 15;
            x[i] = dm.x*code - dm.y;
        }
        __syncthreads();
        const float inv = rms<W>(x,p.net.eps);
        for (int i = tid(); i < hidden; i += W*32) {
            x[i] *= inv;
        }
        __syncthreads();
    }
}

// A layer adds its attention and FFN results after post-normalizing them,
// then pre-normalizes for the next product. The first layer has no FFN predecessor.
template<int W, stage S>
static __device__ __forceinline__ void prepare(pass p, int il) {
    const auto * w = p.net.weights;
    const float * pre = S == prepare_head ? p.net.final_norm :
                        S == prepare_ffn ? w[il].pre_f : w[il].pre_a;
    const float * post = S == prepare_ffn ? w[il].post_a : il ? w[il-1].post_f : nullptr;
    for (int r = blockIdx.x; r < p.rows; r += gridDim.x) {
        constexpr int threads = W*32;
        static_assert(hidden%threads == 0);
        constexpr int count = hidden/threads;
        float values[count];
        const float * z = p.tmp->projected + r*hidden;
        float * x = p.tmp->residual + r*hidden;
        float sum = 0.f;
        if (post) {
            // Hold the projected row across the first reduction. FMA order
            // matches the separate RMS pass, including per-thread order.
#pragma unroll
            for (int j = 0; j < count; ++j) {
                const float v = z[j*threads+tid()];
                values[j] = v;
                sum = fmaf(v,v,sum);
            }
            const float scale = finish_rms<W>(sum,1e-8f);
            sum = 0.f;
#pragma unroll
            for (int j = 0; j < count; ++j) {
                const int i = j*threads+tid();
                const float v = x[i] + __fmul_rn(values[j]*scale,post[i]);
                x[i] = v;
                values[j] = v;
                sum = fmaf(v,v,sum);
            }
        } else {
#pragma unroll
            for (int j = 0; j < count; ++j) {
                const float v = x[j*threads+tid()];
                values[j] = v;
                sum = fmaf(v,v,sum);
            }
        }
        const float inv = finish_rms<W>(sum,p.net.eps);
#pragma unroll
        for (int j = 0; j < count; ++j) {
            const int i = j*threads+tid();
            p.tmp->norm[r*hidden+i] = (values[j]*inv)*pre[i];
        }
        __syncthreads();
        for (int j = threadIdx.y; j < hidden/256; j += W) {
            sm72_pack_warp<32,false>(reinterpret_cast<const float4 *>(p.tmp->norm),
                                     p.tmp->packed,hidden/256,p.rows,j,r);
        }
        __syncthreads();
    }
}

#endif

// One warp owns sixteen GQA heads for one row and a contiguous slice of
// the key history. The local FP32 numerator, maximum and denominator are
// merged by the activation packer. No assumption about the accumulator
// layout is required: a scale fragment is loaded via the same WMMA API.
static __host__ __device__ __forceinline__ int parts(int n) { return slices/n; }

struct alignas(32) tile_space {
    float score[16*16];
    half weight[16*16];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
template<int W>
static __device__ __forceinline__ void tile_attention(pass p, int il) {
    using namespace nvcuda::wmma;
    using acc = fragment<accumulator,16,16,16,float>;
    using Q = fragment<matrix_a,16,16,16,half,row_major>;
    using K = fragment<matrix_b,16,16,16,half,col_major>;
    using P = fragment<matrix_a,16,16,16,half,col_major>;
    using V = fragment<matrix_b,16,16,16,half,row_major>;
    static_assert(heads == kv_heads*16 && head_dim == 128);
    __shared__ tile_space tiles[W];
    auto & sm = tiles[threadIdx.y];
    auto * t = p.tmp;
    const int count = parts(p.rows);
    const int lane = lane_id();
    const int row = lane%16;
    for (int id = warp_id(); id < p.rows*kv_heads*count; id += warps()) {
        const int r = id%p.rows;
        const int group = id/p.rows%kv_heads;
        const int slice = id/(p.rows*kv_heads);
        const int pos = p.position+r;
        const int first = il%4 == 3 ? 0 : max(0,pos-window+1);
        const int chunks = pos/16 - first/16 + 1;
        const int begin = first/16 + chunks*slice/count;
        const int end = first/16 + chunks*(slice+1)/count;
        const int qbase = (r*heads+16*group)*head_dim;
        const half * q = t->query+qbase;
        const half * bk = p.cache+il*2*p.capacity*kv+group*head_dim;
        const half * bv = bk+p.capacity*kv;
        acc numerator[8];
#pragma unroll
        for (int z = 0; z < 8; ++z) {
            fill_fragment(numerator[z],0.f);
        }
        float m = -FLT_MAX;
        float l = 0.f;
#pragma unroll 1
        for (int tile = begin; tile < end; ++tile) {
            acc product;
            fill_fragment(product,0.f);
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                Q qv;
                K k;
                load_matrix_sync(qv,q+16*z,head_dim);
                load_matrix_sync(k,bk+tile*16*kv+16*z,kv);
                mma_sync(product,qv,k,product);
            }
            store_matrix_sync(sm.score,product,16,mem_col_major);
            __syncwarp();
            float logits[8];
            float peak = m;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int index = 16*tile + 2*z + lane/16;
                logits[z] = index >= first && index <= pos ?
                        sm.score[lane+32*z]*0.08838834764831845f : -CUDART_INF_F;
                peak = fmaxf(peak,logits[z]);
            }
            peak = fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,16));
            const float rescale = expf(m-peak);
            float sum = 0.f;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                const float u = expf(logits[z]-peak);
                sm.weight[lane+32*z] = __float2half_rn(u);
                sum += u;
                sm.score[lane+32*z] = rescale;
            }
            sum += __shfl_xor_sync(0xffffffffu,sum,16);
            l = l*rescale + sum;
            m = peak;
            __syncwarp();
            P probs;
            acc factor;
            load_matrix_sync(probs,sm.weight,16);
            load_matrix_sync(factor,sm.score,16,mem_col_major);
            __syncwarp();
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                V values;
                load_matrix_sync(values,bv+tile*16*kv+16*z,kv);
#pragma unroll
                for (int j = 0; j < acc::num_elements; ++j) {
                    numerator[z].x[j] *= factor.x[j];
                }
                mma_sync(numerator[z],probs,values,numerator[z]);
            }
        }

        const int index = (slice*p.rows+r)*heads+16*group;
        if (lane < 16) {
            t->statistics[index+row] = make_float2(m,l);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
            store_matrix_sync(t->partials+index*head_dim+16*z,numerator[z],head_dim,mem_row_major);
        }
    }
}

// One warp merges the partial results for two adjacent heads. Its lane
// handles the exact channels that sm72_pack_warp reads back.
static __device__ __forceinline__ void merge_attention(pass p, int id) {
    constexpr int blocks = channels/256;
    const int r = id/blocks;
    auto * t = p.tmp;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = (id%blocks)*2+h;
        const int index = r*heads+head;
        const int i = index*head_dim + 4*lane_id();
        float hi = -FLT_MAX;
        float z = 0.f;
        float4 a = make_float4(0,0,0,0);
        for (int j = 0; j < parts(p.rows); ++j) {
            const int offset = j*p.rows*heads;
            const float2 meta = t->statistics[offset+index];
            if (meta.y > 0) {
                const float4 u = *reinterpret_cast<const float4 *>(t->partials+offset*head_dim+i);
                const float peak = fmaxf(hi,meta.x);
                const float old = expf(hi-peak);
                const float now = expf(meta.x-peak);
                a.x = a.x*old + u.x*now;
                a.y = a.y*old + u.y*now;
                a.z = a.z*old + u.z*now;
                a.w = a.w*old + u.w*now;
                z = z*old + meta.y*now;
                hi = peak;
            }
        }
        const float4 g = *reinterpret_cast<const float4 *>(t->gate+i);
        *reinterpret_cast<float4 *>(t->attention+i) = make_float4(
                (a.x/z)/(1.f+expf(-g.x)),(a.y/z)/(1.f+expf(-g.y)),
                (a.z/z)/(1.f+expf(-g.z)),(a.w/z)/(1.f+expf(-g.w)));
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
template<stage S>
static __device__ __forceinline__ void pack(pass p) {
    constexpr int blocks = (S == pack_ffn ? expanded : channels)/256;
    const auto * x = reinterpret_cast<const float4 *>(S == pack_ffn ? p.tmp->ff : p.tmp->attention);
    for (int i = warp_id(); i < blocks*p.rows; i += warps()) {
        if constexpr (S == pack_attention && stripes == 0) {
            merge_attention(p,i);
        }
        sm72_pack_warp<32,false>(x,p.tmp->packed,blocks,p.rows,i%blocks,i/blocks);
    }
}

template<stage S>
static __device__ __forceinline__ void project(pass p, int il) {
    constexpr int m = S == project_qkv ? 2*(channels+kv) :
                      S == project_head ? vocab : S == swiglu ? expanded : hidden;
    constexpr int k = S == project_out ? channels : S == project_down ? expanded : hidden;
    constexpr int sides = S == swiglu ? 2 : 1;
    auto * t = p.tmp;
    const int lane = lane_id();
    for (int id = warp_id(); id < m/16; id += warps()) {
        int tile = id;
        int stride = m;
        float * y;
        const uint4 * table[sides];
        if constexpr (S == project_head) {
            table[0] = p.net.output;
            y = t->logits;
        } else {
            const auto & w = p.net.weights[il];
            if constexpr (S == project_qkv) {
                if (id < 2*channels/16) {
                    const bool gate = id >= channels/16;
                    table[0] = gate ? w.gate : w.q;
                    y = gate ? t->gate : t->q;
                    stride = channels;
                    tile -= gate ? channels/16 : 0;
                } else {
                    const bool value = id >= (2*channels+kv)/16;
                    table[0] = value ? w.v : w.k;
                    y = value ? t->v : t->k;
                    stride = kv;
                    tile -= (2*channels+(value ? kv : 0))/16;
                }
            } else if constexpr (S == swiglu) {
                table[0] = w.up;
                table[1] = w.ffn_gate;
                y = t->ff;
            } else {
                table[0] = S == project_out ? w.out : w.down;
                y = t->projected;
            }
        }
        float a[sides][8] = {};
        sm72_q4_accumulate<sides>(table,t->packed,tile,k/256,a);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = 2*(lane%4) + 8*(i/4) + i%2;
            if (col < p.rows) {
                float result = a[0][i];
                if constexpr (S == swiglu) {
                    result *= ggml_cuda_op_silu_single(a[1][i]);
                }
                if constexpr (S == project_head) {
                    result = p.net.cap*tanhf((result*p.net.scale)*(1.f/p.net.cap));
                }
                y[col*stride+tile*16+lane/4+8*((i/2)%2)] = result;
            }
        }
    }
}

// One warp normalizes each Q or K head. The three rolling layers in each
// group of four use adjacent-pair RoPE. The global layer has no rotation.
static __device__ __forceinline__ void rotate_and_store(pass p, int il) {
    const int lane = lane_id();
    const auto & w = p.net.weights[il];
    for (int id = warp_id(); id < p.rows*(heads+kv_heads); id += warps()) {
        const int r = id/(heads+kv_heads);
        const int h = id%(heads+kv_heads);
        const bool key = h >= heads;
        const int offset = r*kv + (h-heads)*head_dim;
        const int pos = p.position+r;
        float * x = key ? p.tmp->k+offset : p.tmp->q+(r*heads+h)*head_dim;
        const float * gain = key ? w.k_norm : w.q_norm;
        const int i = lane*4;
        float4 u = reinterpret_cast<const float4 *>(x)[lane];
        const float inv = rsqrtf(sum_warp((u.x*u.x+u.y*u.y)+(u.z*u.z+u.w*u.w))/head_dim + p.net.eps);
        u.x = (u.x*inv)*gain[i];
        u.y = (u.y*inv)*gain[i+1];
        u.z = (u.z*inv)*gain[i+2];
        u.w = (u.w*inv)*gain[i+3];
        if (il%4 != 3) {
            float s0,c0,s1,c1;
            sincosf(pos*p.net.freq[2*lane], &s0,&c0);
            sincosf(pos*p.net.freq[2*lane+1], &s1,&c1);
            u = make_float4(u.x*c0-u.y*s0,u.x*s0+u.y*c0,u.z*c1-u.w*s1,u.z*s1+u.w*c1);
        }
        if (key) {
            const float4 v = reinterpret_cast<const float4 *>(p.tmp->v+offset)[lane];
            half * base = p.cache + ((2*il)*p.capacity+pos)*kv + (h-heads)*head_dim+i;
            reinterpret_cast<half2 *>(base)[0] = __floats2half2_rn(u.x,u.y);
            reinterpret_cast<half2 *>(base)[1] = __floats2half2_rn(u.z,u.w);
            base += p.capacity*kv;
            reinterpret_cast<half2 *>(base)[0] = __floats2half2_rn(v.x,v.y);
            reinterpret_cast<half2 *>(base)[1] = __floats2half2_rn(v.z,v.w);
        } else {
            reinterpret_cast<float4 *>(x)[lane] = u;
            if constexpr (stripes == 0) {
                auto * y = reinterpret_cast<half2 *>(p.tmp->query+(r*heads+h)*head_dim+i);
                y[0] = __floats2half2_rn(u.x,u.y);
                y[1] = __floats2half2_rn(u.z,u.w);
            }
        }
    }
}

// Streaming FP32 softmax over the true causal prefix. One warp owns a
// query. Each lane takes four consecutive channels. Fuse the sigmoid
// attention gate into the store that feeds the output projection.
static __device__ __forceinline__ void attention(pass p, int il) {
    const int i = lane_id()*4;
    for (int id = warp_id(); id < p.rows*heads; id += warps()) {
        const int head = (id%heads)/(heads/kv_heads);
        const int pos = p.position+id/heads;
        const int start = il%4 == 3 ? 0 : max(0,pos-window+1);
        const int qi = id*head_dim + i;
        const float4 q = *reinterpret_cast<const float4 *>(p.tmp->q+qi);
        float4 a = make_float4(0,0,0,0);
        float hi = -CUDART_INF_F;
        float z = 0;
        for (int j = start; j <= pos; ++j) {
            const half * k = p.cache + (il*2*p.capacity+j)*kv + head*head_dim+i;
            const half * v = k + p.capacity*kv;
            const float2 k0 = __half22float2(reinterpret_cast<const half2 *>(k)[0]);
            const float2 k1 = __half22float2(reinterpret_cast<const half2 *>(k)[1]);
            const float2 v0 = __half22float2(reinterpret_cast<const half2 *>(v)[0]);
            const float2 v1 = __half22float2(reinterpret_cast<const half2 *>(v)[1]);
            const float dot = (q.x*k0.x+q.y*k0.y)+(q.z*k1.x+q.w*k1.y);
            const float score = sum_warp(dot)*0.08838834764831845f;  // 1/sqrt(128)
            const float next = fmaxf(hi,score);
            const float before = expf(hi-next);
            const float now = expf(score-next);
            a.x = a.x*before + v0.x*now;
            a.y = a.y*before + v0.y*now;
            a.z = a.z*before + v1.x*now;
            a.w = a.w*before + v1.y*now;
            z = z*before + now;
            hi = next;
        }
        const float4 gate = *reinterpret_cast<const float4 *>(p.tmp->gate+qi);
        *reinterpret_cast<float4 *>(p.tmp->attention+qi) = make_float4(
                (a.x/z)/(1.f+expf(-gate.x)),(a.y/z)/(1.f+expf(-gate.y)),
                (a.z/z)/(1.f+expf(-gate.z)),(a.w/z)/(1.f+expf(-gate.w)));
    }
}

// Keep several independent online softmaxes for each query, one per
// subgroup. Reduce their maxima, denominators and numerators in FP32.
// All lanes reach every shuffle, even on the last partial set of keys.
template<int P>
static __device__ __forceinline__ void striped_attention(pass p, int il) {
    static_assert(P == 2 || P == 4 || P == 8);
    constexpr int group = 32/P;
    constexpr int values = head_dim/group;
    const int stripe = lane_id()/group;
    const int i = lane_id()%group*values;
    for (int id = warp_id(); id < p.rows*heads; id += warps()) {
        const int head = (id%heads)/(heads/kv_heads);
        const int pos = p.position+id/heads;
        const int start = il%4 == 3 ? 0 : max(0,pos-window+1);
        const int qi = id*head_dim+i;
        float q[values];
        float a[values] = {};
#pragma unroll
        for (int j = 0; j < values; ++j) {
            q[j] = p.tmp->q[qi+j];
        }
        float hi = -CUDART_INF_F;
        float z = 0;
        for (int tile = start; tile <= pos; tile += P) {
            const int j = min(tile+stripe,pos);
            const half * k = p.cache + (il*2*p.capacity+j)*kv + head*head_dim+i;
            const half * v = k + p.capacity*kv;
            uint4 keys[values/8], vals[values/8];
#pragma unroll
            for (int t = 0; t < values/8; ++t) {
                keys[t] = reinterpret_cast<const uint4 *>(k)[t];
                vals[t] = reinterpret_cast<const uint4 *>(v)[t];
            }
            float dot = 0.f;
#pragma unroll
            for (int t = 0; t < values/2; ++t) {
                half2 b;
                memcpy(&b,reinterpret_cast<const char *>(keys)+4*t,4);
                const float2 x = __half22float2(b);
                dot += q[2*t]*x.x + q[2*t+1]*x.y;
            }
#pragma unroll
            for (int d = group/2; d; d >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu,dot,d);
            }
            if (tile+stripe <= pos) {
                const float score = dot*0.08838834764831845f;
                const float next = fmaxf(hi,score);
                const float old = expf(hi-next), now = expf(score-next);
#pragma unroll
                for (int t = 0; t < values/2; ++t) {
                    half2 b;
                    memcpy(&b,reinterpret_cast<const char *>(vals)+4*t,4);
                    const float2 x = __half22float2(b);
                    a[2*t]   = a[2*t]*old + x.x*now;
                    a[2*t+1] = a[2*t+1]*old + x.y*now;
                }
                z = z*old + now;
                hi = next;
            }
        }
        float peak = hi;
#pragma unroll
        for (int d = group; d < 32; d <<= 1) {
            peak = fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
        }
        const float factor = expf(hi-peak);
        z *= factor;
#pragma unroll
        for (int t = 0; t < values; ++t) {
            a[t] *= factor;
        }
#pragma unroll
        for (int d = group; d < 32; d <<= 1) {
            z += __shfl_xor_sync(0xffffffffu,z,d);
#pragma unroll
            for (int t = 0; t < values; ++t) {
                a[t] += __shfl_xor_sync(0xffffffffu,a[t],d);
            }
        }
        // The reduction is replicated in each stripe. Partition the
        // output channels so every component is written just once.
#pragma unroll
        for (int t = 0; t < values; ++t) {
            if (t/4 == stripe) {
                const float g = p.tmp->gate[qi+t];
                p.tmp->attention[qi+t] = (a[t]/z)/(1.f+expf(-g));
            }
        }
    }
}

static __device__ __forceinline__ void combine(float & score, int & id, float x, int j) {
    if (x > score || (x == score && j < id)) {
        score = x;
        id = j;
    }
}

static __device__ __forceinline__ void reduce(float & score, int & id) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        combine(score,id,__shfl_down_sync(0xffffffffu,score,d),__shfl_down_sync(0xffffffffu,id,d));
    }
}

template<int W>
static __device__ __forceinline__ void greedy(pass p) {
    __shared__ float scores[W];
    __shared__ int ids[W];
    for (int r = blockIdx.x; r < p.rows; r += gridDim.x) {
        float value = -CUDART_INF_F;
        int id = vocab;
        for (int j = tid(); j < vocab; j += 32*W) {
            combine(value,id,p.tmp->logits[r*vocab+j],j);
        }
        reduce(value,id);
        if (!lane_id()) {
            scores[threadIdx.y] = value;
            ids[threadIdx.y] = id;
        }
        __syncthreads();
        if (!threadIdx.y) {
            value = lane_id() < W ? scores[lane_id()] : -CUDART_INF_F;
            id = lane_id() < W ? ids[lane_id()] : vocab;
            reduce(value,id);
            if (!lane_id()) {
                p.tmp->best[r] = id;
                if (p.output) {
                    const int n = p.output->count+1;
                    p.output->ids[n] = id;
                    p.output->count = n;
                }
            }
        }
        __syncthreads();
    }
}

template<int W, stage S>
static __device__ __forceinline__ void execute(pass p, int il) {
    if constexpr (S == write_kv || S == attend) {
        if (p.output) {
            p.position += p.output->count;
        }
    }
    if constexpr (S == embed) {
        if (p.output) {
            p.ids = p.output->ids + p.output->count;
        }
        load_embedding<W>(p);
    } else if constexpr (S == prepare_qkv || S == prepare_ffn || S == prepare_head) {
        prepare<W,S>(p,il);
    } else if constexpr (S == write_kv) {
        rotate_and_store(p,il);
    } else if constexpr (S == attend) {
        if constexpr (stripes == 0) {
            tile_attention<W>(p,il);
        } else if constexpr (stripes == 1) {
            attention(p,il);
        } else {
            striped_attention<stripes>(p,il);
        }
    } else if constexpr (S == pack_attention || S == pack_ffn) {
        pack<S>(p);
    } else if constexpr (S == choose) {
        greedy<W>(p);
    } else {
        project<S>(p,il);
    }
}
#endif

template<int W, stage S>
static __global__ void mega_stage(pass p, int il) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    execute<W,S>(p,il);
#endif
}

template<int W, stage S>
static inline void submit(pass p, int il, cudaStream_t stream, int grid = 0) {
    // Graph baseline. Independent warps get an unrestricted grid. Use the
    // same per-row thread count and reduction order as the persistent grid.
    const int work = S == project_qkv ? 2*(channels+kv)/16 :
                     S == project_out || S == project_down ? hidden/16 :
                     S == swiglu ? expanded/16 :
                     S == project_head ? vocab/16 :
                     S == write_kv ? p.rows*(heads+kv_heads) :
                     S == attend ? p.rows*(stripes == 0 ? kv_heads*parts(p.rows) : heads) :
                     S == pack_attention ? p.rows*(channels/256) :
                     S == pack_ffn ? p.rows*(expanded/256) : p.rows*W;
    mega_stage<W,S><<<grid ? grid : (work+W-1)/W, dim3(32,W), 0, stream>>>(p,il);
}

template<int W>
static inline void forward(pass p, cudaStream_t stream, int grid = 0) {
    submit<W,embed>(p,0,stream,grid);
    for (int i = 0; i < layers; ++i) {
        submit<W,prepare_qkv>(p,i,stream,grid);
        submit<W,project_qkv>(p,i,stream,grid);
        submit<W,write_kv>(p,i,stream,grid);
        submit<W,attend>(p,i,stream,grid);
        submit<W,pack_attention>(p,i,stream,grid);
        submit<W,project_out>(p,i,stream,grid);
        submit<W,prepare_ffn>(p,i,stream,grid);
        submit<W,swiglu>(p,i,stream,grid);
        submit<W,pack_ffn>(p,i,stream,grid);
        submit<W,project_down>(p,i,stream,grid);
    }
    submit<W,prepare_head>(p,layers,stream,grid);
    submit<W,project_head>(p,layers,stream,grid);
    submit<W,choose>(p,layers,stream,grid);
}

template<int W, bool Trace, stage S>
static __device__ __forceinline__ void step(pass p, int il) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr int slot = S >= prepare_head ? layers*10+int(S)-10 : int(S);
    const int index = (slot + ((S > embed && S < prepare_head) ? il*10 : 0))*warps() + warp_id();
    unsigned long long begin;
    if constexpr (Trace) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin) :: "memory");
    }
    execute<W,S>(p,il);
    if constexpr (Trace) {
        unsigned long long end;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end) :: "memory");
        if (!lane_id()) {
            p.trace[index] = make_ulonglong2(begin,end);
        }
    }
    if constexpr (S != choose) {
        cooperative_groups::this_grid().sync();
    }
#endif
}

template<int W, int R, bool Trace = false, bool Single = false>
static __global__ void __launch_bounds__(32*W,R) mega_forward(pass p) {
    // A direct pass needs only the two accumulator elements associated
    // with the first column in each of its participating lanes.
    if constexpr (Single) {
        p.rows = 1;
    }
    step<W,Trace,embed>(p,0);
#pragma unroll 1
    for (int i = 0; i < layers; ++i) {
        step<W,Trace,prepare_qkv>(p,i);
        step<W,Trace,project_qkv>(p,i);
        step<W,Trace,write_kv>(p,i);
        step<W,Trace,attend>(p,i);
        step<W,Trace,pack_attention>(p,i);
        step<W,Trace,project_out>(p,i);
        step<W,Trace,prepare_ffn>(p,i);
        step<W,Trace,swiglu>(p,i);
        step<W,Trace,pack_ffn>(p,i);
        step<W,Trace,project_down>(p,i);
    }
    step<W,Trace,prepare_head>(p,layers);
    step<W,Trace,project_head>(p,layers);
    step<W,Trace,choose>(p,layers);
}

} // namespace mega
