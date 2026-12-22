#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-env.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "sm72-arch.cuh"
#include "sm72-verify-policy.cuh"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720 && defined(__CUDACC__)
#define VOLTA_MMA_AVAILABLE
#define SM72_LOCAL_VOLTA_MMA
#endif
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#if defined(SM72_LOCAL_VOLTA_MMA)
#undef VOLTA_MMA_AVAILABLE
#undef SM72_LOCAL_VOLTA_MMA
#endif
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, neither is an indexed bias
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !ggml_flash_attn_ext_bias_is_indexed(dst);
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // A separate V and one query per KV head need no head grouping.
            // Preserve the GQA and indexed paths below for other layouts.
            if (cc == 720 && gqa_ratio == 1 && !kv_rows && !dst->src[4] && !ggml_flash_attn_ext_has_bias(dst) &&
                Q->ne[0] == 192 && V->ne[0] == 128 && K->ne[2] == V->ne[2] && K->ne[1] == V->ne[1] &&
                Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 && !V_is_K_view &&
                K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && Q->type == GGML_TYPE_F32 &&
                mask && mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && mask->ne[1] >= Q->ne[1] &&
                mask->ne[2] == 1 && mask->ne[3] == 1 && max_bias == 0.0f &&
                n_kv % FATTN_KQ_STRIDE == 0 && ggml_get_op_params_f32(dst, 2) == 0.0f) {
                for (const ggml_tensor * t : {Q, K, V, mask}) {
                    if (t->nb[0] != ggml_type_size(t->type) || (t->nb[1] | t->nb[2] | t->nb[3]) % 16 != 0) {
                        return BEST_FATTN_KERNEL_NONE;
                    }
                }
                return BEST_FATTN_KERNEL_TILE;
            }
#endif
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // without Q head grouping tensor cores are only faster for sufficiently large matrices
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1] >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    if (kv_rows) {
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        // Xavier Qwen4. One list per decode token, or the union of a
        // small prompt group. The mask filters the union per query.
        if (cc == 720 && gqa_opt_applies && gqa_ratio == 8 && Q->ne[2] == 16 &&
                (Q->ne[1] == 1 || Q->ne[1] == 2 || Q->ne[1] == 4 || Q->ne[1] == 8) &&
                Q->ne[0] == 256 && K->ne[0] == 256 &&
                Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
                mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && !dst->src[4] &&
                logit_softcap == 0.f && !bias_indexed && kv_rows->type == GGML_TYPE_I32 &&
                ggml_is_contiguous(kv_rows) && K->ne[3] == 1 && V->ne[3] == 1) {
            return BEST_FATTN_KERNEL_TILE;
        }
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Single CTA per output tile. The row contract requires a -inf mask at
// every negative index. Scan just the row list and round to 32 cells,
// including the last partial pool. No auxiliary grid or global scratch.
static __global__ void __launch_bounds__(128,2) flash_attn_ext_f16_locality(
        const float2 *__restrict__ q,const half2 *__restrict__ k,const half2 *__restrict__ v,
        const half *__restrict__ mask,const int *__restrict__ indices,float2 *__restrict__ out,
        uint3 ne01,int slices,int ncols,int sq1,int sq2,int sq3,int sk1,int sk2,
        int sv1,int sv2,int sm1,int sm3,float scale,int policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__==720
    const int x=blockIdx.x;
    // Policy 0 groups consecutive requests for a KV head in the launch.
    // Bit 2 alternates heads, bit 3 retains 256-row rounding as controls.
    const int head=(policy&4)?(x&1):int(x>=slices);
    const int seq=(policy&4)?(x>>1):x-head*slices;
    const int *rows=indices+seq*ncols;
    const int lane=threadIdx.x, warp=threadIdx.y;
    int end=0;
    for(int pos=4*(32*warp+lane);pos<ncols;pos+=512) {
        const int4 a=*(const int4*)(rows+pos);
        if((a.x&a.y&a.z&a.w)>=0) end=pos+4;
    }
#pragma unroll
    for(int d=16;d;d>>=1)end=max(end,__shfl_xor_sync(0xffffffffu,end,d));
    __shared__ int high[4];
    if(!lane)high[warp]=end;
    __syncthreads();
    end=max(max(high[0],high[1]),max(high[2],high[3]));
    const int valid=max(1,(policy&8)?((end+255)/256)*8:((end+31)>>5));
    // Keep query scaling, reductions and the original ordered online softmax.
    flash_attn_ext_f16_process_tile<256,256,4,8,4,false,false,false,false,false,false,half2,half2>(
        q+seq*sq3+head*8*sq2, k+head*sk2, v+head*sv2, mask+seq*sm3, rows, nullptr,
        out+((seq*4*16+head*8)*128), nullptr, scale,1.f,0.f,ne01,16,8,ncols,
        sq1,sq2,sk1,sv1,sm1,fattn_bias_indexed{},0,0,0,valid,ncols/32);
#endif
}
#endif

// F16 grouped-query attention with 128-wide heads. The ordinary tile
// dispatch is retained for single queries, split contexts and bias modes.
#if defined(__CUDACC__) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HIP)
// Each warp records a bit for each eight-key span. Size the longer
// specialization for the SM72 per-block shared memory budget. The last
// word is also valid when the verification split cuts through a word.
// Each lane reads four bytes of one Q4_1 block. Their low and high
// nibbles belong to channels 16 apart. Interleave bytes with 0x64 to
// form exact FP16 values 1024+n, then remove the bias in packed pairs.
template<int Select>
static __device__ __forceinline__ half2 sm72_q4_pair(uint32_t bytes, half2 scale, half2 minimum) {
    const uint32_t bits = __byte_perm(bytes, 0x64646464u, Select);
    half2 values;
    memcpy(&values, &bits, sizeof(bits));
    return __hfma2(__hsub2(values, __float2half2_rn(1024.f)), scale, minimum);
}

template<int Warps, int Stride, bool Check, bool Indirect>
struct flash_attn_load_tile_impl<32, Warps, 64, 128, Stride, false, Check, false, Indirect, false, block_q4_1, half2> {
    static __device__ __forceinline__ void load(
            const block_q4_1 * __restrict__ kv, half2 * __restrict__ tile, int d2, int stride,
            int first, int count, const int32_t * __restrict__ indices, int col = 0) {
        static_assert(Stride >= 64 && Stride % 2 == 0 && QK4_1 == 32);
        static_assert(Warps == 4 || Warps == 8);
        // On SM72 K and V each occupy one complete 128-channel strip.
        GGML_UNUSED_VARS(d2, col);
        const int lane = threadIdx.x % 16;
        const int chunk = lane % 4;
#pragma unroll
        for (int i = 2*threadIdx.y + threadIdx.x/16; i < 64; i += 2*Warps) {
            // Keep each four-channel store a distinct aligned unit.
            // With a subrange of a half2 array CUDA 12.6 for SM72 can
            // drop the last pair from the second eight-byte copy.
            struct alignas(8) quartet { half2 first, second; };
            static_assert(sizeof(quartet) == 8);
            quartet low = {}, high = {};
            if (!Check || i < count) {
                const int row = Indirect && indices ? max(indices[first+i], 0) : first+i;
                const block_q4_1 & block = kv[int64_t(row)*stride + lane/4];
                const half2 dm = block.dm;
                const half2 d = __low2half2(dm);
                const half2 m = __high2half2(dm);
                uint32_t word;
                ggml_cuda_memcpy_1<4>(&word, block.qs + 4*chunk);
                const uint32_t lo = word & 0x0f0f0f0fu;
                const uint32_t hi = (word >> 4) & 0x0f0f0f0fu;
                low.first  = sm72_q4_pair<0x4140>(lo, d, m);
                low.second = sm72_q4_pair<0x4342>(lo, d, m);
                high.first = sm72_q4_pair<0x4140>(hi, d, m);
                high.second = sm72_q4_pair<0x4342>(hi, d, m);
            }
            half2 * dst = tile + i*Stride + (lane/4)*16 + chunk*2;
            ggml_cuda_memcpy_1<8>(dst,     &low);
            ggml_cuda_memcpy_1<8>(dst + 8, &high);
        }
    }
};

static constexpr int sm72_window_prefill_kv = 32768;
static constexpr int sm72_window_verify_kv  = 65536;
static constexpr int sm72_window_long_kv    = 409600;
static constexpr size_t sm72_window_scratch = 4*32*(64+4)*sizeof(half2);
static_assert(sm72_window_long_kv % 256 == 0);
// Simultaneous K and V storage occupies the existing combination workspace.
// The four padded mask rows follow both tiles.
static constexpr size_t sm72_window_pair_scratch = 2*64*68*sizeof(half2) + 4*72*sizeof(half);
static_assert(sm72_window_pair_scratch >= sm72_window_scratch);
static_assert(sm72_window_pair_scratch + 2*(sm72_window_long_kv/256)*sizeof(uint32_t) + 4*sizeof(int2) <= 48*1024);

// Each CTA processes four adjacent queries and the 16 heads that share
// a KV head. Alternate short and long causal tiles to balance the last wave.
template<int MaxKV, bool StageKV, typename T>
static __global__ void __launch_bounds__(128, 2) flash_attn_ext_f16_window(
        const float2 * __restrict__ q, const T * __restrict__ k, const T * __restrict__ v,
        const half * __restrict__ mask, float2 * __restrict__ out, uint3 nq, int heads, int kv,
        int sq1, int sq2, int sk1, int sk2, int sv1, int sv2, int sm1, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int tile = blockIdx.x;
    const int jt = (tile & 1) ? int(gridDim.x) - 1 - tile/2 : tile/2;
    const int group = blockIdx.y;
    const int head = group*16;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    // The mask may be circular or contain a finite bias. Skip a block
    // only if every entry in all valid rows is exactly FP16 minus infinity.
    __shared__ uint32_t live[MaxKV / 256];
    // A live tile still needs masking if any entry has a nonzero bit
    // pattern. This preserves finite biases as well as partial windows.
    __shared__ uint32_t nonzero[MaxKV / 256];
    __shared__ int2 extent[4];
    int lo = kv/64;
    int hi = -1;
    for (int b = warp; b < kv/256; b += 4) {
        unsigned any = 0, change = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = min(jt*4+r, int(nq.z)-1);
            const uint4 m = reinterpret_cast<const uint4 *>(mask + int64_t(row)*sm1)[b*32+lane];
            constexpr unsigned neg = 0xfc00fc00u;
            change |= m.x | m.y | m.z | m.w;
            any |= (m.x ^ neg) | (m.y ^ neg) | (m.z ^ neg) | (m.w ^ neg);
        }
        const unsigned bits = __ballot_sync(0xffffffffu, any != 0);
        const unsigned has_bias = __ballot_sync(0xffffffffu, change != 0);
        if (lane == 0) {
            nonzero[b] = has_bias;
            live[b] = bits;
            if (bits) {
                lo = min(lo, 4*b + (__ffs(bits)-1)/8);
                hi = 4*b + (31-__clz(bits))/8;
            }
        }
    }
    if (lane == 0) {
        extent[warp] = make_int2(lo, hi);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo = min(lo, extent[i].x);
        hi = max(hi, extent[i].y);
    }
    const bool empty = hi < lo;
    flash_attn_ext_f16_process_tile<128, 128, 4, 16, 4, false, false, false, false, false, false, T, T, StageKV>(
        q + head*sq2, k + group*sk2, v + group*sv2, mask, nullptr, nullptr, out + head*64, nullptr,
        scale, 1.f, 0.f, nq, heads, 16, kv, sq1, sq2, sk1, sv1, sm1, fattn_bias_indexed{}, jt, 0,
        empty ? 0 : lo, empty ? kv/64 : hi+1, kv/64, empty ? nullptr : live, empty ? nullptr : nonzero);
#endif
}

// Match the two stream-K metadata regions and numerator layouts. The
// last partition writes the real output, so clip its final query tile.
template<int Rows>
static __device__ __forceinline__ void sm72_empty_partial(
        float2 * out, float2 * meta, int slot, int jt, int rows, int head, int heads, bool last) {
    constexpr int columns = Rows*16;
    constexpr int pairs = 128/2;
    const int tid = 32*threadIdx.y + threadIdx.x;
    if (tid < columns) {
        meta[((last ? 0 : gridDim.x) + slot)*columns + tid] = make_float2(-FLT_MAX/2.0f, 0.0f);
    }
    float2 * partial = meta + (2*gridDim.x + slot*pairs)*columns;
#pragma unroll 1
    for (int c = tid/pairs; c < columns; c += 32*Rows/pairs) {
        const int row = Rows*jt + c/16;
        if (last && row >= rows) {
            break;
        }
        float2 * dest = last ? out + (row*heads + head + c%16)*pairs : partial + c*pairs;
        dest[tid%pairs] = make_float2(0.0f, 0.0f);
    }
}

// The original 16-query path keeps its two equal stream-K halves. When
// explicitly requested, reuse the same tile for bounded key partitions
// and an arbitrary number of query tiles and KV heads.
template<int MaxKV, bool StageKV, bool Bounded, int Rows, typename T>
static __global__ void __launch_bounds__(32*Rows, 8/Rows) flash_attn_ext_f16_verify(
        const float2 * __restrict__ q, const T * __restrict__ k, const T * __restrict__ v,
        const half * __restrict__ mask, float2 * __restrict__ out, float2 * __restrict__ meta, uint3 nq, int kv,
        int sq1, int sq2, int sk1, int sk2, int sv1, int sv2, int sm1, float scale, int parts, int groups, bool split_major, bool skip_empty) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    static_assert(Rows == 4 || (Bounded && Rows == 8));
    const int splits = Bounded ? parts : 2;
    const int heads = Bounded ? groups*16 : 32;
    const int tiles = (int(nq.z) + Rows-1)/Rows;
    // Put neighbouring queries on the same range of keys to share K/V
    // cache lines. The metadata slot stays tile-major in either order.
    const bool transpose = Bounded && split_major;
    const int width = transpose ? tiles*groups : splits;
    const int outer = int(blockIdx.x)/width;
    const int inner = int(blockIdx.x)%width;
    const int tile = transpose ? inner : outer;
    const int split = transpose ? outer : inner;
    const int slot = transpose ? tile*splits + split : int(blockIdx.x);
    const int jt = tile % tiles;
    const int group = tile / tiles;
    const int head = 16*group;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    if constexpr (Bounded) {
        // Each partial sees a local, 256-aligned view. Split at whole
        // words so the mask table never exceeds MaxKV/256 entries.
        const int words = kv/256;
        const int first = (split*words/splits)*256;
        const int last = ((split+1)*words/splits)*256;
        k += int64_t(first)*sk1;
        v += int64_t(first)*sv1;
        mask += first;
        kv = last - first;
    }
    const int start = Bounded ? 0 : split*(kv/128);
    const int stop = Bounded ? kv/64 : start + kv/128;
    __shared__ uint32_t live[MaxKV / 256];
    __shared__ uint32_t nonzero[MaxKV / 256];
    unsigned int seen = 0;
    // The split can fall halfway through a group of four 64-key tiles.
    for (int b = start/4 + warp; b < (stop+3)/4; b += Rows) {
        unsigned any = 0, change = 0;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int row = Bounded ? min(jt*Rows+r, int(nq.z)-1) : jt*Rows+r;
            const uint4 m = reinterpret_cast<const uint4 *>(mask + int64_t(row)*sm1)[b*32+lane];
            constexpr unsigned neg = 0xfc00fc00u;
            change |= m.x | m.y | m.z | m.w;
            any |= (m.x ^ neg) | (m.y ^ neg) | (m.z ^ neg) | (m.w ^ neg);
        }
        const unsigned bits = __ballot_sync(0xffffffffu, any != 0);
        const unsigned has_bias = __ballot_sync(0xffffffffu, change != 0);
        seen |= bits;
        if (lane == 0) {
            live[b] = bits;
            nonzero[b] = has_bias;
        }
    }
    // The predicate is uniform across the block. Omit K and V reads
    // only when every entry of every valid row is exactly half -infinity.
    if (Bounded && skip_empty) {
        if (!__syncthreads_or(seen != 0)) {
            sm72_empty_partial<Rows>(out, meta, slot, jt, int(nq.z), head, heads, split+1 == splits);
            return;
        }
    } else {
        __syncthreads();
    }
    if (split+1 == splits) {
        flash_attn_ext_f16_process_tile<128, 128, Rows, 16, Rows, false, false, false, false, true, false, T, T, StageKV>(
            q + head*sq2, k + group*sk2, v + group*sv2, mask, nullptr, nullptr, out + head*64, meta,
            scale, 1.f, 0.f, nq, heads, 16, kv, sq1, sq2, sk1, sv1, sm1, fattn_bias_indexed{}, jt, 0,
            start, stop, kv/64, live, nonzero, slot);
    } else {
        flash_attn_ext_f16_process_tile<128, 128, Rows, 16, Rows, false, false, false, false, false, true, T, T, StageKV>(
            q + head*sq2, k + group*sk2, v + group*sv2, mask, nullptr, nullptr, out + head*64, meta,
            scale, 1.f, 0.f, nq, heads, 16, kv, sq1, sq2, sk1, sv1, sm1, fattn_bias_indexed{}, jt, 0,
            start, stop, kv/64, live, nonzero, slot);
    }
#endif
}

// Split the key axis at whole mask words. Keeping the numerator local to
// a short span avoids losing small contributions in long FP16 reductions.
// The existing stream-K fixup rescales both sums in FP32 before division.
static constexpr int sm72_partial_kv_max = 16384;

template<int Rows, typename T>
static bool sm72_fattn_partials(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int limit, bool stage_kv) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    if (limit < 1024 || limit > sm72_partial_kv_max || limit % 256 != 0 ||
        k->ne[1] <= limit || k->ne[1] % 256 != 0 || k->ne[2] <= 0 || k->ne[2] > 64 ||
        q->ne[1] <= 0 || q->ne[1] > 32768 || ggml_nbytes(q) > INT_MAX ||
        ggml_nbytes(k) > INT_MAX || ggml_nbytes(v) > INT_MAX || ggml_nbytes(mask)/sizeof(half) > INT_MAX) {
        return false;
    }

    static const bool skip_empty = ggml_cuda_env_flag("GGML_CUDA_SM72_SKIP_EMPTY_KV");
    static const bool split_major = ggml_cuda_env_flag("GGML_CUDA_SM72_SPLIT_MAJOR");
    const int rows = q->ne[1];
    const int groups = k->ne[2];
    const int kv = k->ne[1];
    const int splits = 1 + (kv - 1) / limit;
    // Each grouped output tile carries two metadata vectors and 128 floats per
    // query head and split. Reuse the workspace between query batches.
    constexpr size_t per_block = Rows*16*(2 + 128/2);
    constexpr size_t capacity = (96u << 20)/sizeof(float2);
    const int tiles = std::min<size_t>((rows + Rows-1)/Rows, capacity/(per_block*groups*splits));
    if (tiles == 0) {
        return false;
    }
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), per_block*tiles*groups*splits);
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    auto kernel = stage_kv ? flash_attn_ext_f16_verify<sm72_partial_kv_max, true, true, Rows, T> :
                             flash_attn_ext_f16_verify<sm72_partial_kv_max, false, true, Rows, T>;
    // Two warps per 32 query heads. With eight rows, combine the two
    // warp sums in strips of 32 half2 values to fit within 48 KiB.
    constexpr auto cfg = ggml_cuda_fattn_mma_get_config_volta(128, 128, Rows*16);
    static_assert(cfg.nthreads == Rows*32 && cfg.nbatch_fa == 64 && cfg.Q_in_reg);
    constexpr size_t combine = Rows*32*(cfg.nbatch_combine + 4)*sizeof(half2);
    constexpr size_t paired = 2*64*68*sizeof(half2) + Rows*72*sizeof(half);
    static_assert(std::max(combine, paired) + 2*(sm72_partial_kv_max/256)*sizeof(uint32_t) <= 48*1024);
    static_assert(combine >= 64*68*sizeof(half2) + Rows*72*sizeof(half));
    const size_t scratch = stage_kv ? std::max(combine, paired) : combine;
    for (int first = 0; first < rows; first += Rows*tiles) {
        const int count = std::min(rows - first, Rows*tiles);
        const int nq = (count + Rows-1)/Rows;
        const int outputs = nq*groups;
        const int blocks = outputs*splits;
        auto * out = static_cast<float2 *>(dst->data) + first*groups*16*64;
        kernel<<<blocks, dim3(32, Rows), scratch, ctx.stream()>>>(
            static_cast<const float2 *>(q->data) + first*(q->nb[1]/sizeof(float2)),
            static_cast<const T *>(k->data), static_cast<const T *>(v->data),
            static_cast<const half *>(mask->data) + first*(mask->nb[1]/sizeof(half)),
            out, meta.ptr, init_fastdiv_values(count), kv,
            q->nb[1]/sizeof(float2), q->nb[2]/sizeof(float2), k->nb[1]/sizeof(T), k->nb[2]/sizeof(T),
            v->nb[1]/sizeof(T), v->nb[2]/sizeof(T), mask->nb[1]/sizeof(half), scale, splits, groups, split_major, skip_empty);
        CUDA_CHECK(cudaGetLastError());
        flash_attn_stream_k_fixup_uniform<128, Rows, 16><<<dim3(outputs, Rows, 16), 128, 0, ctx.stream()>>>(
            reinterpret_cast<float *>(out), meta.ptr, count, 16*groups, groups, blocks, 16, splits,
            init_fastdiv_values(outputs), init_fastdiv_values(nq), init_fastdiv_values(nq));
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

// Use the Volta MMA path on SM72 for ungrouped vision attention.
template<int Columns>
static void sm72_mha96_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr auto cfg = ggml_cuda_fattn_mma_get_config_volta(96, 96, Columns);
    static_assert(cfg.nthreads == 128 && cfg.nbatch_fa == 64 && cfg.nbatch_K2 == 48 &&
                  cfg.nbatch_V2 == 48 && cfg.nbatch_combine == 48 && cfg.Q_in_reg);
    constexpr size_t scratch = 4*32*(48 + 4)*sizeof(half2);
    static_assert(scratch >= (64*52 + Columns*36)*sizeof(half2));
    static_assert(scratch >= Columns*52*sizeof(half2));
    fattn_kernel_t kernel = flash_attn_ext_f16<96,96,Columns,1,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16>;
    launch_fattn<96,Columns,1,half2,half2>(ctx, dst, kernel, 4, scratch, 64, true, true, true, false, 32, false);
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Dense self-attention for 96-wide vision heads. Per warp, two
// groups of eight queries and two groups of eight keys form a 16x16 tile.
// FP32 accumulators for both matrix products and online softmax.
// Only the matrix inputs are rounded to half.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace xavier_mha96 {
struct frag {
    float x[8];
};
static __device__ __forceinline__ void dot_qk(frag &v, uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(v.x[0]), "+f"(v.x[1]), "+f"(v.x[2]), "+f"(v.x[3]),
          "+f"(v.x[4]), "+f"(v.x[5]), "+f"(v.x[6]), "+f"(v.x[7])
        : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
#endif
}
static __device__ __forceinline__ void dot_pv(frag &v, uint2 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(v.x[0]), "+f"(v.x[1]), "+f"(v.x[2]), "+f"(v.x[3]),
          "+f"(v.x[4]), "+f"(v.x[5]), "+f"(v.x[6]), "+f"(v.x[7])
        : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
#endif
}

static __device__ __forceinline__ unsigned pair(float x,float y) {
    const half2 v=__floats2half2_rn(x,y);
    unsigned result;
    memcpy(&result,&v,sizeof(result));
    return result;
}
static __device__ __forceinline__ float exp2_sm(float v) {
    float r;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r): "f"(v));
    return r;
}

struct args {
    const float *q;
    const half *k,*v;
    float *out;
    int n,h; // self-attention, flattened [batch, token, head, channel]
    float scale;
    const half * mask;
    size_t mask_stride;
    int * tiles;
};

// Shared across all heads and batches. Skip a block only after checking
// every valid query and key for -inf. Keep finite additive biases.
static __global__ void classify96(const half * mask, size_t stride, int n, int * tiles) {
    const int first = blockIdx.x*32;
    const int qi = blockIdx.y*64 + threadIdx.x;
    int some = 0;
    if (qi < n) {
        const half * p = mask + size_t(qi)*stride + first;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (first+j < n && __half2float(p[j]) != -CUDART_INF_F) some = 1;
        }
    }
    const int any = __syncthreads_or(some);
    if (threadIdx.x == 0) tiles[blockIdx.y*gridDim.x+blockIdx.x] = any;
}

// Eight low columns of an MMA score tile are split across lanes by bit 1.
// Swap the middle two half2 values to obtain four columns on the same row.
static __device__ __forceinline__ uint2 transpose(unsigned x, unsigned y, int lane) {
    unsigned z=__shfl_xor_sync(0xffffffffu,(lane&2)?x:y,2);
    return (lane&2)?make_uint2(z,y):make_uint2(x,z);
}

template<int NW,int NK, bool Edge>
static __global__ void __launch_bounds__(NW*32) attend96(args a) {
    static_assert(!Edge || (NW == 4 && NK == 32), "mask tile extent");
    static_assert(NK==32 || NK==64,"key tile");
    constexpr int parts=NK/16, rows=16*NW;
    // Padded K rows avoid shared-bank conflicts in the column-major input.
    // V is permuted in 16-byte groups so four consecutive tokens at a fixed
    // output channel map to disjoint pairs of banks.
    __shared__ uint4 sm_k[NK][13];
    __shared__ uint4 sm_v[NK][12];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int stride=a.h*96;
    const int base=(blockIdx.z*a.n)*stride+blockIdx.y*96;
    const int q0=blockIdx.x*rows+warp*16;
    const int qin=(lane&3)+(lane&8)+((lane&16)>>2);
    const int qout=qin&~2;
    const int key=(lane&7)+((lane&16)>>1);
    const int outcol=(lane&4)*2+(lane&2);
    const int vcol=(lane&4)/4;
    const int dst4=(lane>>4)&1;
    const float logscale=(Edge && a.mask ? 1.f : a.scale)*1.4426950408889634f;
    // A warp owns sixteen full query vectors. Replicate across the two
    // four-lane groups processing distinct key columns.
    uint2 query[24];
#pragma unroll
    for(int j=0;j<24;j++){
        const auto p=Edge && q0+qin>=a.n ? make_float4(0,0,0,0) :
            reinterpret_cast<const float4 *>(a.q+base+(q0+qin)*stride)[j];
        query[j]=make_uint2(pair(p.x,p.y),pair(p.z,p.w));
    }
    frag out[6]={};
    float mx[2]={-CUDART_INF_F,-CUDART_INF_F}, sum[2]={0,0};
    for(int first=0;first<a.n;first+=NK){
        if constexpr (Edge) {
            if (a.tiles && !a.tiles[blockIdx.x*((a.n+NK-1)/NK)+first/NK]) continue;
        }
        __syncthreads();
#pragma unroll
        for(int j=0;j<(NK*12+32*NW-1)/(32*NW);++j){
            int r=threadIdx.x+j*32*NW;
            if(r<NK*12){
                int i=r/12,d=r%12;
                int pos=base+(first+i)*stride+d*8;
                uint4 k=Edge && first+i>=a.n ? make_uint4(0,0,0,0) : *reinterpret_cast<const uint4 *>(a.k+pos);
                uint4 v=Edge && first+i>=a.n ? make_uint4(0,0,0,0) : *reinterpret_cast<const uint4 *>(a.v+pos);
                sm_k[i][d]=k;
                sm_v[i][d^(i&2)]=v;
            }
        }
        __syncthreads();
        frag scores[parts]={};
#pragma unroll
        for(int k=0;k<12;++k){
#pragma unroll
            for(int j=0;j<parts;++j){
                auto t=sm_k[16*j+key][k];
                dot_qk(scores[j],query[2*k],make_uint2(t.x,t.y));
                dot_qk(scores[j],query[2*k+1],make_uint2(t.z,t.w));
            }
        }
        float next[2]={mx[0],mx[1]};
#pragma unroll
        for(int j=0;j<parts;++j){
#pragma unroll
            for(int i=0;i<8;++i){
                int row=(i&2)>>1;
                if constexpr (Edge) {
                    const int qi=q0+qout+2*row;
                    // Each key half is selected by accumulator bit 2.
                    // Within that half, bits 1 and 2 of the lane choose
                    // the pair. PV uses a different output mapping.
                    const int ki=first+16*j+2*(i&4)+(lane&6)+(i&1);
                    if (ki>=a.n || qi>=a.n) {
                        scores[j].x[i]=-CUDART_INF_F;
                    } else if (a.mask) {
                        scores[j].x[i]=scores[j].x[i]*a.scale+__half2float(a.mask[size_t(qi)*a.mask_stride+ki]);
                    }
                }
                next[row]=fmaxf(next[row],scores[j].x[i]);
            }
        }
        float fix[2];
#pragma unroll
        for(int i=0;i<2;i++){
            next[i]=fmaxf(next[i],__shfl_xor_sync(0xffffffffu,next[i],2));
            next[i]=fmaxf(next[i],__shfl_xor_sync(0xffffffffu,next[i],4));
            // A query can have no visible key in several early blocks.
            fix[i]=Edge && next[i]==-CUDART_INF_F ? 1.f : exp2_sm((mx[i]-next[i])*logscale);
            sum[i]*=fix[i];
            mx[i]=next[i];
        }
#pragma unroll
        for(int f=0;f<6;f++){
#pragma unroll
            for(int j=0;j<8;j++)out[f].x[j]*=fix[(j&2)>>1];
        }
#pragma unroll
        for(int j=0;j<parts;++j){
#pragma unroll
            for(int b=0;b<2;++b){
                float probs[4];
#pragma unroll
                for(int i=0;i<4;i++){
                    probs[i]=Edge && mx[i>>1]==-CUDART_INF_F ? 0.f :
                        exp2_sm((scores[j].x[4*b+i]-mx[i>>1])*logscale);
                    sum[i>>1]+=probs[i];
                }
                const auto own=transpose(pair(probs[0],probs[1]),pair(probs[2],probs[3]),lane);
#pragma unroll
                for(int bx=0;bx<2;++bx){
                    const int src=(lane&~4)|(bx<<2);
                    const uint2 rows4=make_uint2(__shfl_sync(0xffffffffu,own.x,src),__shfl_sync(0xffffffffu,own.y,src));
                    const int i=j*16+b*8+bx*4+(lane&3);
#pragma unroll
                    for(int f=0;f<6;++f){
                        const int d=(2*f+vcol)^(lane&2);
                        const uint2 v=reinterpret_cast<const uint2 *>(&sm_v[i][d])[dst4];
                        dot_pv(out[f],rows4,v);
                    }
                }
            }
        }
    }
#pragma unroll
    for(int i=0;i<2;++i){
        sum[i]+=__shfl_xor_sync(0xffffffffu,sum[i],2);
        sum[i]+=__shfl_xor_sync(0xffffffffu,sum[i],4);
        sum[i]=Edge && sum[i]==0.f ? 0.f : 1.f/sum[i];
    }
#pragma unroll
    for(int f=0;f<6;f++){
#pragma unroll
        for(int j=0;j<8;j+=2){
            const int r=(j&2)>>1;
            if (Edge && q0+qout+2*r>=a.n) continue;
            float *p=a.out+base+(q0+qout+2*r)*stride+16*f+outcol+(j&4);
            *reinterpret_cast<float2 *>(p)=make_float2(out[f].x[j]*sum[r],out[f].x[j+1]*sum[r]);
        }
    }
}

template<int NW,int NK>
static void launch(args a,int batch,cudaStream_t stream){
    attend96<NW,NK,false><<<dim3(a.n/(16*NW),a.h,batch),NW*32,0,stream>>>(a);
}
}
#endif

static bool sm72_mha96(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(__CUDA_ARCH_LIST__)
    static const int width = ggml_cuda_env_int("GGML_CUDA_SM72_MHA96", 0);
    if ((width != 32 && width != 64) || !sm72_compiled(ggml_cuda_info().devices[ctx.device].cc)) return false;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    if (q->ne[0] != 96 || !ggml_are_same_shape(q,k) || !ggml_are_same_shape(q,v) ||
            q->ne[1] < 64 || q->ne[1] > 16384 || q->ne[2] > 64 || q->ne[3] > 16 ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst) ||
            ggml_get_op_params_f32(dst,1) != 0.0f || ggml_get_op_params_f32(dst,2) != 0.0f) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] ||
            mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1)) return false;
    for (auto * t : {q,k,v}) {
        if (uintptr_t(t->data)%16) return false;
        for (int i = 1; i < 4; ++i) if (t->nb[i]%16) return false;
    }
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const int use_fp32 = ggml_cuda_env_int("GGML_CUDA_SM72_MHA96_ACC", 0);
    const bool edge = mask || q->ne[1] % 64 != 0;
    const bool mask_ok = !mask || (mask->nb[0] == sizeof(half) && mask->nb[1] >= sizeof(half)*size_t(mask->ne[0]) &&
                          !((uintptr_t(mask->data) | mask->nb[1]) & 1));
    if (((use_fp32 == 1 && !edge) || (use_fp32 == 2 && mask_ok)) && q->ne[1] > 0 && q->ne[2] > 0 && q->ne[3] > 0 &&
            dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            dst->ne[0] == 96 && dst->ne[1] == q->ne[2] && dst->ne[2] == q->ne[1] &&
            dst->ne[3] == q->ne[3] && uintptr_t(dst->data) % 16 == 0 &&
            ggml_get_op_params_f32(dst,0) > 0.0f && std::isfinite(ggml_get_op_params_f32(dst,0))) {
        // The output is dense [batch,token,head,96]. All three inputs are
        // contiguous in the same storage order before the head permutation.
        bool dense = true;
        for (const auto * t : {q, k, v}) {
            const size_t elem = ggml_type_size(t->type);
            dense = dense && t->nb[0] == elem && t->nb[2] == 96*elem &&
                    t->nb[1] == size_t(t->ne[2])*96*elem && t->nb[3] == size_t(t->ne[1])*t->nb[1];
        }
        if (dense) {
            xavier_mha96::args a{static_cast<const float *>(q->data),static_cast<const half *>(k->data),
                static_cast<const half *>(v->data),static_cast<float *>(dst->data),int(q->ne[1]),
                int(q->ne[2]),ggml_get_op_params_f32(dst,0),nullptr,0,nullptr};
            if (edge) {
                ggml_cuda_pool_alloc<int> tiles(ctx.pool());
                const int rows=(a.n+63)/64, cols=(a.n+31)/32;
                if (mask) {
                    a.mask=static_cast<const half *>(mask->data);
                    a.mask_stride=mask->nb[1]/sizeof(half);
                    a.tiles=tiles.alloc(rows*cols);
                    xavier_mha96::classify96<<<dim3(cols,rows),64,0,ctx.stream()>>>(a.mask,a.mask_stride,a.n,a.tiles);
                    CUDA_CHECK(cudaGetLastError());
                }
                xavier_mha96::attend96<4,32,true><<<dim3(rows,a.h,q->ne[3]),128,0,ctx.stream()>>>(a);
            } else {
                xavier_mha96::launch<4,32>(a,int(q->ne[3]),ctx.stream());
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
#endif
    if (mask && ((uintptr_t(mask->data) | mask->nb[1] | mask->nb[2] | mask->nb[3]) & 15)) return false;
    if (width == 32) sm72_mha96_launch<32>(ctx, dst);
    else             sm72_mha96_launch<64>(ctx, dst);
    return true;
#else
    GGML_UNUSED_VARS(ctx,dst);
    return false;
#endif
}

template<int Queries,int Heads>
static void sm72_gqa_launch(ggml_backend_cuda_context & ctx,ggml_tensor * dst) {
    constexpr auto cfg=ggml_cuda_fattn_mma_get_config_volta(128,128,Queries*Heads);
    static_assert(cfg.nthreads==128 && cfg.nbatch_fa==64 && cfg.nbatch_K2==64 &&
                  cfg.nbatch_V2==64 && cfg.nbatch_combine==64 && cfg.Q_in_reg);
    // Xavier does not use the asynchronous two-stage copy or swizzled tiles.
    constexpr size_t scratch=4*32*(64+4)*sizeof(half2);
    static_assert(scratch>=((64*68+Queries*36)*sizeof(half2)));
    static_assert(scratch>=(Queries*Heads*68*sizeof(half2)));
    fattn_kernel_t kernel=flash_attn_ext_f16<128,128,Queries,Heads,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16>;
    launch_fattn<128,Queries,Heads,half2,half2>(ctx,dst,kernel,4,scratch,64,true,true,true,false,32,false);
}

template<typename T>
static bool sm72_gqa128_compute(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int tile) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    static const bool window = ggml_cuda_env_flag("GGML_CUDA_SM72_WINDOW");
    static const bool verify_window = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_WINDOW");
    static const bool extended = ggml_cuda_env_flag("GGML_CUDA_SM72_LONG_WINDOW");
    static const int partial_kv = ggml_cuda_env_int("GGML_CUDA_SM72_PARTIAL_KV", 0);
    static const bool stage_verify = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_STAGE_KV");
    static const bool short_verify = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_SMALL");
    const bool verifying = q->ne[1] == 16 || sm72_wide_verify(q->ne[1]) ||
                           (short_verify && (q->ne[1] == 8 || q->ne[1] == 12));
    static const bool stage_kv = ggml_cuda_env_flag("GGML_CUDA_SM72_STAGE_KV");
    if (tile == 4 && partial_kv > 0) {
        static const bool wide_batch = ggml_cuda_env_flag("GGML_CUDA_SM72_WIDE_BATCH_KV");
        static const bool wide_verify = ggml_cuda_env_flag("GGML_CUDA_SM72_WIDE_VERIFY_KV");
        const bool wide = verifying ? wide_verify : wide_batch && q->ne[1] >= 8;
        const bool stage = verifying ? stage_verify : stage_kv;
        if (wide && sm72_fattn_partials<8, T>(ctx, dst, partial_kv, stage)) {
            return true;
        }
        if (sm72_fattn_partials<4, T>(ctx, dst, partial_kv, stage)) {
            return true;
        }
    }
    if (tile == 4 && verify_window && verifying && k->ne[2] == 2 &&
        ggml_cuda_info().devices[ctx.device].nsm == 8 &&
        k->ne[1] > 0 && k->ne[1] <= (extended ? sm72_window_long_kv : sm72_window_verify_kv) && k->ne[1] % 256 == 0 &&
        ggml_nbytes(q) <= INT_MAX && ggml_nbytes(k) <= INT_MAX && ggml_nbytes(v) <= INT_MAX &&
        ggml_nbytes(mask) / sizeof(half) <= INT_MAX) {
        const int rows = int(q->ne[1]), tiles = rows/4, outputs = tiles*2, blocks = outputs*2;
        ggml_cuda_pool_alloc<float2> meta(ctx.pool(), blocks*64*(2+128/2));
        float scale;
        memcpy(&scale, dst->op_params, sizeof(scale));
        auto kernel = k->ne[1] <= sm72_window_verify_kv ?
            flash_attn_ext_f16_verify<sm72_window_verify_kv, false, false, 4, T> : flash_attn_ext_f16_verify<sm72_window_long_kv, false, false, 4, T>;
        if (stage_verify) {
            kernel = flash_attn_ext_f16_verify<sm72_window_long_kv, true, false, 4, T>;
        }
        const size_t scratch = stage_verify ? sm72_window_pair_scratch : sm72_window_scratch;
        kernel<<<blocks, dim3(32, 4), scratch, ctx.stream()>>>(
            static_cast<const float2 *>(q->data), static_cast<const T *>(k->data),
            static_cast<const T *>(v->data), static_cast<const half *>(mask->data),
            static_cast<float2 *>(dst->data), meta.ptr, init_fastdiv_values(rows), k->ne[1],
            q->nb[1]/sizeof(float2), q->nb[2]/sizeof(float2), k->nb[1]/sizeof(T), k->nb[2]/sizeof(T),
            v->nb[1]/sizeof(T), v->nb[2]/sizeof(T), mask->nb[1]/sizeof(half), scale, 2, 2, false, false);
        CUDA_CHECK(cudaGetLastError());
        flash_attn_stream_k_fixup_uniform<128, 4, 16><<<dim3(outputs, 4, 16), 128, 0, ctx.stream()>>>(
            static_cast<float *>(dst->data), meta.ptr, rows, 32, 2, blocks, 16, 2,
            init_fastdiv_values(outputs), init_fastdiv_values(tiles), init_fastdiv_values(tiles));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (tile == 4 && window && q->ne[1] >= 128 && k->ne[1] > 0 &&
        k->ne[1] <= (extended ? sm72_window_long_kv : sm72_window_prefill_kv) &&
        k->ne[1] % 256 == 0 && q->ne[1] <= 32768 && k->ne[2] <= 64 &&
        ggml_nbytes(q) <= INT_MAX && ggml_nbytes(k) <= INT_MAX && ggml_nbytes(v) <= INT_MAX &&
        ggml_nbytes(mask) / sizeof(half) <= INT_MAX) {
        constexpr auto cfg = ggml_cuda_fattn_mma_get_config_volta(128, 128, 64);
        static_assert(cfg.nthreads == 128 && cfg.nbatch_fa == 64 && cfg.nbatch_K2 == 64 &&
                      cfg.nbatch_V2 == 64 && cfg.nbatch_combine == 64 && cfg.Q_in_reg);
        float scale;
        memcpy(&scale, dst->op_params, sizeof(scale));
        auto kernel = k->ne[1] <= sm72_window_prefill_kv ?
            flash_attn_ext_f16_window<sm72_window_prefill_kv, false, T> : flash_attn_ext_f16_window<sm72_window_long_kv, false, T>;
        if (stage_kv) {
            kernel = flash_attn_ext_f16_window<sm72_window_long_kv, true, T>;
        }
        const size_t scratch = stage_kv ? sm72_window_pair_scratch : sm72_window_scratch;
        kernel<<<dim3((q->ne[1]+3)/4, k->ne[2]), dim3(32, 4), scratch, ctx.stream()>>>(
            static_cast<const float2 *>(q->data), static_cast<const T *>(k->data),
            static_cast<const T *>(v->data), static_cast<const half *>(mask->data),
            static_cast<float2 *>(dst->data), init_fastdiv_values(q->ne[1]), q->ne[2], k->ne[1],
            q->nb[1]/sizeof(float2), q->nb[2]/sizeof(float2), k->nb[1]/sizeof(T), k->nb[2]/sizeof(T),
            v->nb[1]/sizeof(T), v->nb[2]/sizeof(T), mask->nb[1]/sizeof(half), scale);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if constexpr (!std::is_same_v<T, half2>) {
        return false;
    }
    switch (tile) {
        case 1: sm72_gqa_launch<4,8>(ctx,dst); return true;
        case 2: sm72_gqa_launch<2,16>(ctx,dst); return true;
        case 3: sm72_gqa_launch<8,4>(ctx,dst); return true;
        case 4: sm72_gqa_launch<4,16>(ctx,dst); return true;
        case 5: sm72_gqa_launch<8,8>(ctx,dst); return true;
        case 6: sm72_gqa_launch<16,4>(ctx,dst); return true;
    }
    return false;
}

static bool sm72_gqa128(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool vector_path = false) {
#if defined(__CUDA_ARCH_LIST__)
    static const int tile = ggml_cuda_env_int("GGML_CUDA_SM72_GQA", 0);
    static const int limit = ggml_cuda_env_int("GGML_CUDA_SM72_GQA_MIN", 4);
    const ggml_tensor * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    const bool packed = k->type == GGML_TYPE_Q4_1 && v->type == GGML_TYPE_Q4_1;
    static const int route = ggml_cuda_env_int("GGML_CUDA_SM72_Q4_KV", 0);
    static const int short_kv = ggml_cuda_env_int("GGML_CUDA_SM72_Q4_SHORT_KV", 0);
    const bool short_request = packed && (route == 2 || route == 3) && q->ne[1] >= 1 && q->ne[1] < 16 &&
            short_kv >= 1024 && short_kv <= sm72_partial_kv_max && short_kv % 256 == 0 &&
            k->ne[1] >= 2048 && k->ne[1] % 256 == 0;
    if (vector_path && !short_request) {
        return false;
    }
    if (!tile || !sm72_compiled(ggml_cuda_info().devices[ctx.device].cc) ||
        (!short_request && q->ne[1]<limit) || q->ne[0]!=128 || k->ne[0]!=128 || v->ne[0]!=128 ||
        k->ne[2]!=v->ne[2] || k->ne[1]!=v->ne[1] || q->ne[2]!=16*k->ne[2] ||
        k->ne[3]!=1 || v->ne[3]!=1 || q->ne[3]!=1 || q->type!=GGML_TYPE_F32 ||
        (!packed && (k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16)) || !mask || mask->type!=GGML_TYPE_F16 ||
        mask->ne[2]!=1 || mask->ne[3]!=1 || mask->ne[1]<q->ne[1] || k->ne[1]%FATTN_KQ_STRIDE ||
        k->ne[1]!=mask->ne[0] || dst->type!=GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst) || ggml_get_op_params_f32(dst,1)!=0.f ||
        ggml_get_op_params_f32(dst,2)!=0.f) return false;
    for (const auto * t : {q,k,v,mask}) {
        if (t->nb[0]!=ggml_type_size(t->type) || ((uintptr_t(t->data)|t->nb[1]|t->nb[2]|t->nb[3])&15)) return false;
    }
    if (!packed) {
        return sm72_gqa128_compute<half2>(ctx, dst, tile);
    }

    // The native packed cache is [head dimension, KV heads, tokens].
    // Its attention view swaps the head and token axes. A prefix of a
    // bigger buffer is allowed. Do not assume other views are dense.
    if (route < 1 || route > 3 || tile != 4 || k->ne[1] <= 0 || k->ne[2] <= 0 ||
            k->ne[1] > sm72_window_long_kv || k->ne[2] > 64) {
        return false;
    }
    for (const auto * t : { k, v }) {
        if (t->nb[2] != 4*sizeof(block_q4_1) || t->nb[1] != t->nb[2]*t->ne[2]) {
            return false;
        }
    }

    if (short_request) {
        // At most half the history per split. VEC never reserves TILE's
        // expansion buffer, so a rejected split must resume native dispatch.
        static const bool stage = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_STAGE_KV");
        const int span = std::min(short_kv, int(k->ne[1]/512)*256);
        return sm72_fattn_partials<4, block_q4_1>(ctx, dst, span, stage);
    }

    // Read packed groups directly for all supported shapes, or only
    // for the small verify step where there is less reuse across tiles.
    if ((route == 2 || (route == 3 && q->ne[1] == 16)) &&
            sm72_gqa128_compute<block_q4_1>(ctx, dst, tile)) {
        return true;
    }

    const int64_t elements = ggml_nelements(k);
    const auto convert = ggml_get_to_fp16_cuda(GGML_TYPE_Q4_1);
    constexpr int64_t max_expansion = 512ll*1024*1024;
    if (!convert || elements > max_expansion/(2*int64_t(sizeof(half)))) {
        return false;
    }

    // The TILE allocator already reserves expansion space after the output.
    // Check the actual buffer type before reusing it. A destination view or
    // a different allocation policy still needs temporary stream storage.
    const auto extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    const bool shared = k->data == v->data; // identical strides checked above
    const bool reserved = dst->buffer && !dst->view_src && (extra.K != extra.V || shared) &&
            extra.end - uintptr_t(dst->data) <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<half> fallback;
    if (!reserved) {
        fallback.alloc(ctx.pool(), shared ? elements : 2*elements);
    }

    ggml_tensor view = *dst;
    ggml_tensor kv[2] = { *k, *v };
    for (int i = 0; i < 2; ++i) {
        auto & t = kv[i];
        const bool separate = i == 1 && !shared;
        half * decoded = reserved ? reinterpret_cast<half *>(separate ? extra.V : extra.K)
                                  : fallback.ptr + (separate ? elements : 0);
        if (i == 0 || separate) {
            convert(t.data, decoded, elements, ctx.stream());
            CUDA_CHECK(cudaGetLastError());
        }
        t.data = decoded;
        t.type = GGML_TYPE_F16;
        t.nb[0] = sizeof(half);
        t.nb[2] = t.ne[0]*t.nb[0];
        t.nb[1] = t.ne[2]*t.nb[2];
        t.nb[3] = t.ne[1]*t.nb[1];
        view.src[i+1] = &t;
    }
    return sm72_gqa128_compute<half2>(ctx, &view, tile);
#else
    GGML_UNUSED_VARS(ctx,dst,vector_path);
#endif
    return false;
}
#endif

// The SM70 specialization ignores indexed rows, and the locality kernel
// has no SM70 body. Fall back to the tile kernels without an SM72 image.
static bool sm72_attention_mma(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
#if defined(__CUDACC__) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HIP)
    const ggml_tensor *q=dst->src[0], *k=dst->src[1], *v=dst->src[2], *mask=dst->src[3], *rows=dst->src[5];
    static const int bits = ggml_cuda_env_int("GGML_CUDA_SM72_FLASH", 3);
    if (!(bits & (rows?2:1)) || !sm72_compiled(ggml_cuda_info().devices[ctx.device].cc) ||
            q->ne[1]<4 || q->ne[0]!=256 || q->ne[2]!=16 || k->ne[0]!=256 || v->ne[0]!=256 ||
            k->ne[2]!=2 || v->ne[2]!=2 || k->ne[3]!=1 || v->ne[3]!=1 || q->type!=GGML_TYPE_F32 ||
            k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 || !mask || mask->type!=GGML_TYPE_F16 ||
            mask->ne[2]!=1 || dst->src[4] || ggml_flash_attn_ext_has_bias(dst)) return false;
    const int64_t cols=rows?rows->ne[0]:k->ne[1];
    if (cols%FATTN_KQ_STRIDE || mask->ne[0]!=cols) return false;
    if (rows && (rows->type!=GGML_TYPE_I32 || !ggml_is_contiguous(rows))) return false;
    for (auto t : {q,k,v,mask}) {
        for(int i=1;i<4;i++) if(t->nb[i]%16!=0) return false;
    }
    float bias,cap;
    memcpy(&bias,(const float *)dst->op_params+1,sizeof(float));
    memcpy(&cap,(const float *)dst->op_params+2,sizeof(float));
    if (bias!=0 || cap!=0) return false;
    constexpr auto cfg=ggml_cuda_fattn_mma_get_config_volta(256,256,32);
    static_assert(cfg.nthreads==128 && cfg.nbatch_fa==32 && cfg.nbatch_K2==128 &&
                  cfg.nbatch_V2==128 && cfg.nbatch_combine==64 && !cfg.Q_in_reg && cfg.nstages_target==1);
    constexpr size_t scratch=4*32*(64+4)*sizeof(half2);
    static_assert(scratch >= (32*132+32*132+4*20)*sizeof(half2));
    if(rows && q->ne[1]==4 && q->ne[3]>1 && q->ne[3]<=1024 &&
            rows->ne[1]==q->ne[3] && ggml_is_matrix(rows) &&
            mask->ne[1]==4 && mask->ne[3]==q->ne[3] && cols>0 && cols<=9216 &&
            (uintptr_t(rows->data)&15)==0 && ggml_is_contiguous(dst) && dst->type==GGML_TYPE_F32) {
        for(const auto *p:{q,k,v,mask}) if(p->nb[3]>INT_MAX) return false;
        float scale=0.0f;
        memcpy(&scale,dst->op_params,sizeof(scale));
        flash_attn_ext_f16_locality<<<2*q->ne[3],dim3(32,4),scratch,ctx.stream()>>>(
            (const float2*)q->data,(const half2*)k->data,(const half2*)v->data,
            (const half*)mask->data,(const int*)rows->data,(float2*)dst->data,
            init_fastdiv_values(4),q->ne[3],cols,
            q->nb[1]/8,q->nb[2]/8,q->nb[3]/8,
            k->nb[1]/4,k->nb[2]/4,v->nb[1]/4,v->nb[2]/4,mask->nb[1]/2,mask->nb[3]/2,scale,bits);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    fattn_kernel_t fn=flash_attn_ext_f16<256,256,4,8,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16>;
    launch_fattn<256,4,8,half2,half2>(ctx,dst,fn,4,scratch,32,true,true,true,false,32,false);
    return true;
#else
    return false;
#endif
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            // Check both the dense and row-list MMA modes before the
            // single/dual-query indexed fallback consumes this request.
            if (sm72_attention_mma(ctx,dst)) break;
#if defined(__CUDACC__) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HIP)
            if (sm72_mha96(ctx,dst)) break;
            if (sm72_gqa128(ctx,dst)) break;
#endif
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (dst->src[1]->ne[0] == 192 && dst->src[0]->ne[2] == dst->src[1]->ne[2] &&
                ggml_cuda_info().devices[ctx.device].cc == 720) {
                launch_fattn_tile_switch_ncols1<192, 128, 1, false, GGML_TYPE_F16, GGML_TYPE_F16, false, false>(ctx, dst);
                break;
            }
#endif
            if (dst->src[5] && dst->src[0]->ne[0] == 256 && !ggml_flash_attn_ext_bias_is_indexed(dst) &&
                    ggml_cuda_info().devices[ctx.device].cc == 720) {
                launch_fattn_tile_switch_ncols1<256, 256, 8, false, GGML_TYPE_F16, GGML_TYPE_F16, false, true>(ctx, dst);
                break;
            }
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
#if defined(__CUDACC__) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HIP)
            if (sm72_gqa128(ctx, dst, true)) break;
#endif
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
