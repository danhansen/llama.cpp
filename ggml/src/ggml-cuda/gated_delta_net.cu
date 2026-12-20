#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// Versioned together with the CUDA registry probe and llama-replay.h.
// Pending tensors hold keys, value corrections and scalar decays.
constexpr int32_t sm72_history_tag = 0x52534d31;

// The eight lanes owning one column gather the same elements in the
// same order as the default kernel. Store consecutive per-lane groups
// as float4 so each replay needs four vector loads in place of 16 scalars.
static __device__ __forceinline__ void sm72_replay_load(float * reg, const float * ptr, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = reinterpret_cast<const float4 *>(ptr)[8*i+lane];
        reg[4*i] = v.x;
        reg[4*i+1] = v.y;
        reg[4*i+2] = v.z;
        reg[4*i+3] = v.w;
    }
}

static __device__ __forceinline__ void sm72_replay_store(float * ptr, const float * reg, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        reinterpret_cast<float4 *>(ptr)[8*i+lane] = make_float4(reg[4*i],reg[4*i+1],reg[4*i+2],reg[4*i+3]);
    }
}

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}


#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Output-only evaluation of a scalar-decay GDN step (ReplaySSM, Eqs. 10
// and 11). Each CTA owns complete columns and shares all key inner
// products across them. Only overflow reconstructs the committed state.
template<int N, int Warps, bool Normalize>
static __global__ void __launch_bounds__(32*Warps, 2) sm72_replay_output(
        const float * q, const float * k, const float * v, const float * g, const float * b,
        const float * state, float * output, float * checkpoint, int heads, int key_heads,
        int sq1, int sq2, int sq3, int sv1, int sv2, int sv3, int sb1, int sb2, int sb3,
        float scale, gdn_replay_args rep) {
    static_assert(N > 0 && N <= 3 && Warps >= N && 32 % Warps == 0);
    constexpr int Columns = 4*Warps;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int head = blockIdx.x, seq = blockIdx.y, key_head = head % key_heads;
    const int start = blockIdx.z*Columns;
    const int local = warp*4 + lane/8, col = start + local, sub = lane%8;
    const int offset = ((seq*heads+head)*128+col)*128;
    const int cursor = rep.n_rep[seq];
    const int count = cursor & 255, bank = (cursor >> 8)&1, limit = rep.n_pend/2;
    const int base = bank*limit;
    const bool flush = count+N > limit;
    const int h = flush ? 0 : count;
    const int next = flush ? (1-bank)*limit : base+count;
    const float * pk = rep.pk + seq*rep.sk3 + key_head*rep.sk1 + base*rep.sk2;
    const float * pv = rep.pv + seq*rep.sv3 + head*rep.sv1 + base*rep.sv2;
    const float * pa = rep.pgb + seq*rep.sg3 + head*rep.sg1 + base*rep.sg2;

    __shared__ float4 keys[N][32], queries[N][32];
    __shared__ float alpha[N], beta[N], suffix[33];
    __shared__ float2 coefficients[N][32+N];
    __shared__ float correction[32][Columns];

    float s[16];
    sm72_replay_load(s, state+offset, sub);
    if (warp < N) {
        const int t = warp;
        const int pos = seq*sq3 + t*sq2 + key_head*sq1;
        const float * qt = q + pos, * kt = k + pos;
        float qscale = 1, kscale = 1;
        if constexpr (Normalize) {
            qscale = gdn_rms_norm_scale(qt,lane,rep.eps);
            kscale = gdn_rms_norm_scale(kt,lane,rep.eps);
        }
        float uq[4], uk[4];
#pragma unroll
        for (int i=0; i<4; ++i) {
            const int x = lane/8*32 + lane%8 + i*8;
            uq[i] = Normalize ? (qt[x]*qscale)*rep.qk_scale : qt[x];
            uk[i] = Normalize ? (kt[x]*kscale)*rep.qk_scale : kt[x];
        }
        const float4 packed = make_float4(uk[0],uk[1],uk[2],uk[3]);
        keys[t][lane] = packed;
        queries[t][lane] = make_float4(uq[0],uq[1],uq[2],uq[3]);
        if (start == 0 && head < key_heads) {
            float * row = rep.st[0] + seq*rep.sk3 + (next+t)*rep.sk2 + head*rep.sk1;
            reinterpret_cast<float4 *>(row)[lane] = packed;
        }
        if (lane==0) {
            const int i = seq*sb3+t*sb2+head*sb1;
            float decay=g[i], rate=b[i];
            if constexpr (Normalize) {
                const float z=decay+rep.dt[head];
                decay=(z>20.f ? z : log1pf(expf(z)))*rep.a[head];
                rate=1.f/(1.f+expf(-rate));
            }
            beta[t]=rate;
            alpha[t]=expf(decay);
            if (start==0) rep.st[2][seq*rep.sg3+(next+t)*rep.sg2+head*rep.sg1]=alpha[t];
        }
    }
    if (warp==N) {
        float x=lane<h ? pa[lane*rep.sg2] : 1.f;
#pragma unroll
        for (int i=1; i<32; i*=2) {
            const float t=__shfl_down_sync(0xffffffffu,x,i);
            if (lane+i<32) x*=t;
        }
        const float after=__shfl_down_sync(0xffffffffu,x,1);
        suffix[lane]=lane==31?1.f:after;
        if (lane==0) suffix[32]=x;
    }
    for (int j=warp; j<h; j+=Warps) {
        for (int c=lane; c<Columns; c+=32) correction[j][c]=pv[j*rep.sv2+start+c];
    }

    if (flush) {
        for (int j=0; j<count; ++j) {
            float key[16];
            sm72_replay_load(key,pk+j*rep.sk2,sub);
            const float u=pv[j*rep.sv2+col], a=pa[j*rep.sg2];
#pragma unroll
            for (int i=0; i<16; ++i) s[i]=a*s[i]+u*key[i];
        }
    }
    if (flush || state!=checkpoint) sm72_replay_store(checkpoint+offset,s,sub);
    __syncthreads();

    // Each key contributes to later corrections and to the readout of
    // the current and later queries. Never divide by a cumulative decay.
    for (int j=warp; j<h+N; j+=Warps) {
        const float4 w=j<h ? reinterpret_cast<const float4 *>(pk+j*rep.sk2)[lane] : keys[j-h][lane];
        float product=j<h ? suffix[j] : 1.f;
#pragma unroll
        for (int t=0; t<N; ++t) {
            if (j<h+t) product*=alpha[t];
            const float4 kt=keys[t][lane], qt=queries[t][lane];
            const float wk=warp_reduce_sum<32>(w.x*kt.x+w.y*kt.y+w.z*kt.z+w.w*kt.w);
            const float wq=warp_reduce_sum<32>(w.x*qt.x+w.y*qt.y+w.z*qt.z+w.w*qt.w);
            if (lane==0) coefficients[t][j]=make_float2(product*wk,product*wq);
        }
    }
    __syncthreads();
    float u[N], product=suffix[32];
#pragma unroll
    for (int t=0; t<N; ++t) {
        float dk=0.f, dq=0.f;
        product*=alpha[t];
#pragma unroll
        for (int r=0; r<4; ++r) {
            const float4 a=keys[t][8*r+sub], z=queries[t][8*r+sub];
            dk+=s[4*r]*a.x;
            dk+=s[4*r+1]*a.y;
            dk+=s[4*r+2]*a.z;
            dk+=s[4*r+3]*a.w;
            dq+=s[4*r]*z.x;
            dq+=s[4*r+1]*z.y;
            dq+=s[4*r+2]*z.z;
            dq+=s[4*r+3]*z.w;
        }
        dk*=product;
        dq*=product;
        for (int j=sub; j<h; j+=8) {
            const float2 weight=coefficients[t][j];
            const float value=correction[j][local];
            dk+=weight.x*value;
            dq+=weight.y*value;
        }
        dk=warp_reduce_sum<8>(dk);
        dq=warp_reduce_sum<8>(dq);
#pragma unroll
        for (int j=0; j<t; ++j) {
            const float2 weight=coefficients[t][h+j];
            dk+=weight.x*u[j];
            dq+=weight.y*u[j];
        }
        u[t]=beta[t]*(v[seq*sv3+t*sv2+head*sv1+col]-dk);
        if (sub==0) {
            rep.st[1][seq*rep.sv3+(next+t)*rep.sv2+head*rep.sv1+col]=u[t];
            output[((seq*N+t)*heads+head)*128+col]=(dq+coefficients[t][h+t].y*u[t])*scale;
        }
    }
}
#endif

// T: type of q, k and v
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// On Xavier the normal GDN prologue repeats both RMS reductions for
// every group of four state columns. Compute each only once per K/Q row
// during prompt processing. Store four successive values of each of the
// eight reductions together so a lane can read a float4 at a time.
static __global__ void sm72_recurrent_inputs(
        const float * q, const float * k, const float * alpha, const float * beta,
        const float * dt, const float * a, float * Q, float * K, float * G, float * B,
        int heads, int64_t sq1, int64_t sq2, int64_t sb1, int64_t sb2,
        float eps, float factor) {
    const int lane=threadIdx.x, h=4*blockIdx.y+threadIdx.y, t=blockIdx.x;
    if (h==0) {
        const int64_t i=t*sb2+lane*sb1;
        const float x=alpha[i]+dt[lane];
        G[t*32+lane]=(x>20.f ? x : log1pf(expf(x)))*a[lane];
        B[t*32+lane]=1.f/(1.f+expf(-beta[i]));
    }
    const int64_t pos=t*sq2+h*sq1;
    const float *u=q+pos, *v=k+pos;
    const float sq=gdn_rms_norm_scale(u,lane,eps);
    const float sk=gdn_rms_norm_scale(v,lane,eps);
    const int idx=(lane/8)*32 + lane%8;
    float q4[4],k4[4];
#pragma unroll
    for (int l=0;l<4;l++) {
        q4[l]=(u[idx+8*l]*sq)*factor;
        k4[l]=(v[idx+8*l]*sk)*factor;
    }
    const int dest=(t*heads+h)*32+lane;
    ((float4 *) Q)[dest]=make_float4(q4[0],q4[1],q4[2],q4[3]);
    ((float4 *) K)[dest]=make_float4(k4[0],k4[1],k4[2],k4[3]);
}
#endif

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false, bool packed_qk = false, bool history = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
    if constexpr (history) {
        static_assert(lanes_per_col == 8 && rows_per_lane == 16);
        sm72_replay_load(s_shard, curr_state, lane_in_col);
    } else {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[r]  = curr_state[i];
        }
    }

    int write_base = 0;
    if constexpr (history) {
        static_assert(replay && !KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>);
        const int cursor = rep.n_rep[sequence];
        const int count = cursor & 255;
        const int bank = (cursor >> 8) & 1;
        const int limit = rep.n_pend/2;
        const bool flush = count + n_tokens > limit;
        const int base = bank*limit;
        write_base = flush ? (1-bank)*limit : base + count;
        // A copied state needs the unchanged checkpoint in the output
        // tail. The in-place fast path avoids this store until overflow.
        if (rep.keep && !flush && curr_state != state + col*S_v) {
            sm72_replay_store(state+col*S_v, s_shard, lane_in_col);
        }
        for (int t = base; t < base + count; ++t) {
            float key[16];
            sm72_replay_load(key, rep.pk + sequence*rep.sk3 + t*rep.sk2 + iq1*rep.sk1, lane_in_col);
            const float correction = rep.pv[sequence*rep.sv3 + t*rep.sv2 + h_idx*rep.sv1 + col];
            const float decay = rep.pgb[sequence*rep.sg3 + t*rep.sg2 + h_idx*rep.sg1];
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                s_shard[r] = decay*s_shard[r] + key[r]*correction;
            }
        }
        if (rep.keep && flush) {
            sm72_replay_store(state+col*S_v, s_shard, lane_in_col);
        }
    } else if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        if constexpr (packed_qk) {
            static_assert(S_v == 128 && rows_per_lane == 16 && !KDA && !keep_rs_t &&
                          !prologue && std::is_same_v<T,float>);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float4 x=((const float4 *) k_t)[8*r+lane_in_col];
                float4 y=((const float4 *) q_t)[8*r+lane_in_col];
                k_reg[4*r+0]=x.x; k_reg[4*r+1]=x.y; k_reg[4*r+2]=x.z; k_reg[4*r+3]=x.w;
                q_reg[4*r+0]=y.x; q_reg[4*r+1]=y.y; q_reg[4*r+2]=y.z; q_reg[4*r+3]=y.w;
            }
        } else {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
                q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
            }
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA && !history) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            if constexpr (history) {
                if (rep.keep) {
                    const int slot = write_base + t;
                    const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                    if (first && h_idx < neqk1_magic.z) {
                        float * out_k = rep.st[0] + sequence*rep.sk3 + slot*rep.sk2 + h_idx*rep.sk1;
                        sm72_replay_store(out_k, k_reg, lane_in_col);
                    }
                    if (lane_in_col == 0) {
                        rep.st[1][sequence*rep.sv3+slot*rep.sv2+h_idx*rep.sv1+col] = delta_col;
                        if (first) rep.st[2][sequence*rep.sg3+slot*rep.sg2+h_idx*rep.sg1] = g_val;
                    }
                }
            }

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        if constexpr (history) {
            sm72_replay_store(state + col*S_v, s_shard, lane_in_col);
        } else {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i          = r * lanes_per_col + lane_in_col;
                state[col * S_v + i] = s_shard[r];
            }
        }
    }
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr || ggml_get_op_params_i32(dst, 3) == sm72_history_tag;
    }
    ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const T *     q_d = (const T *) src_q->data;
    const T *     k_d = (const T *) src_k->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    if constexpr (std::is_same_v<T, float>) {
        // with a prologue the kernel reads what the q, k, g and beta nodes read
        if (pro) {
            q_d = pro->q;
            k_d = pro->k;
            g_d = pro->alpha;
            b_d = pro->beta;
        }
    } else {
        GGML_ASSERT(pro == nullptr);
    }

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(T);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(T);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (src_pend && ggml_get_op_params_i32(dst, 3) == sm72_history_tag) {
        GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == 720 && n_seqs > 0 && rq3 == 1 &&
                    !kda && !keep_rs && S_v == 128 && rep.n_pend >= 6 && rep.n_pend <= 64 &&
                    rep.n_pend % 2 == 0 && (!rep.keep || n_tokens <= 3));
        if constexpr (std::is_same_v<T, float>) {
            rep.st[0] = (float *) dst->src[6]->data;
            rep.st[1] = (float *) dst->src[7]->data;
            rep.st[2] = (float *) dst->src[8]->data;
            if (pro) {
                rep.eps = pro->eps;
                rep.qk_scale = pro->qk_scale;
                rep.dt = pro->dt;
                rep.a = pro->a;
            }

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (rep.keep) {
                const auto dispatch = [&](auto size, auto normalize) {
                    constexpr int N = decltype(size)::value;
                    constexpr int Warps = 8;
                    constexpr bool Norm = decltype(normalize)::value;
                    sm72_replay_output<N,Warps,Norm><<<dim3(H,n_seqs,32/Warps),dim3(32,Warps),0,stream>>>(
                        q_d,k_d,v_d,g_d,b_d,s_d,dst_d,state_d,H,neqk1,sq1,sq2,sq3,sv1,sv2,sv3,sb1,sb2,sb3,scale,rep);
                };
                const auto run_output = [&](auto norm) {
                    if (n_tokens == 1) dispatch(std::integral_constant<int,1>{},norm);
                    if (n_tokens == 2) dispatch(std::integral_constant<int,2>{},norm);
                    if (n_tokens == 3) dispatch(std::integral_constant<int,3>{},norm);
                };
                if (pro) run_output(std::true_type{}); else run_output(std::false_type{});
                CUDA_CHECK(cudaGetLastError());
                return;
            }
#endif
            const dim3 grid(H,n_seqs,8), block(32,4);
            const auto run = [&](auto mode) {
                constexpr bool normalize = decltype(mode)::value;
                gated_delta_net_cuda<float,128,false,false,true,4,normalize,false,true><<<grid,block,0,stream>>>(
                    q_d,k_d,v_d,g_d,b_d,s_d,dst_d,state_d,H,n_tokens,n_seqs,sq1,sq2,sq3,sv1,sv2,sv3,
                    sb1,sb2,sb3,init_fastdiv_values(neqk1),init_fastdiv_values(1),scale,state_slot_stride,K,rep);
            };
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (pro && n_seqs == 1 && n_tokens >= 32 && n_tokens <= 2048 && H == 32 &&
                (neqk1 == 8 || neqk1 == 16 || neqk1 == 32)) {
                const int elems=128*neqk1*n_tokens;
                ggml_cuda_pool_alloc<float> scratch(ctx.pool(),2*elems+2*H*n_tokens);
                float *Q=scratch.get(), *K0=Q+elems, *G=K0+elems, *B=G+H*n_tokens;
                sm72_recurrent_inputs<<<dim3(n_tokens,neqk1/4),dim3(32,4),0,stream>>>(
                    q_d,k_d,g_d,b_d,rep.dt,rep.a,Q,K0,G,B,neqk1,sq1,sq2,sb1,sb2,rep.eps,rep.qk_scale);
                gated_delta_net_cuda<float,128,false,false,true,4,false,true,true><<<grid,block,0,stream>>>(
                    Q,K0,v_d,G,B,s_d,dst_d,state_d,H,n_tokens,1,128,128*neqk1,elems,sv1,sv2,sv3,
                    1,H,H*n_tokens,init_fastdiv_values(neqk1),init_fastdiv_values(1),scale,state_slot_stride,K,rep);
            } else
#endif
            if (pro) run(std::true_type{}); else run(std::false_type{});
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        GGML_ABORT("SM72 replay requires F32 input");
    }

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (std::is_same_v<T, float>) {
            if (ggml_cuda_info().devices[ctx.device].cc == 720 && S_v == 128 && H == 32 &&
                    (neqk1==8 || neqk1==16 || neqk1==32) && n_seqs==1 && n_tokens>=32 &&
                    n_tokens<=2048 && !kda && !keep_rs && rq3==1) {
                const int elems=128*neqk1*n_tokens;
                ggml_cuda_pool_alloc<float> scratch(ctx.pool(),2*elems+2*H*n_tokens);
                float *Q=scratch.get(), *K0=Q+elems, *G=K0+elems, *B=G+H*n_tokens;
                sm72_recurrent_inputs<<<dim3(n_tokens,neqk1/4),dim3(32,4),0,stream>>>(
                    q_d,k_d,g_d,b_d,rep.dt,rep.a,Q,K0,G,B,neqk1,sq1,sq2,sb1,sb2,rep.eps,rep.qk_scale);
                const dim3 grid(H,1,8), block(32,4);
                const auto run = [&](auto replay) {
                    constexpr bool R=decltype(replay)::value;
                    gated_delta_net_cuda<float,128,false,false,R,4,false,true><<<grid,block,0,stream>>>(
                        Q,K0,v_d,G,B,s_d,dst_d,state_d,H,n_tokens,1,128,128*neqk1,elems,sv1,sv2,sv3,
                        1,H,H*n_tokens,init_fastdiv_values(neqk1),init_fastdiv_values(1),scale,state_slot_stride,K,rep);
                };
                if (src_pend) run(std::true_type{});
                else run(std::false_type{});
                return;
            }
        }
#endif
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
