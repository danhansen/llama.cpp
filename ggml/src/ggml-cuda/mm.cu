#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-env.cuh"
#include "common-reduce.cuh"
#include "mm.cuh"
#include "sm72-dense.cuh"
#include "sm72-imma.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "unary.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"

#include <cctype>
#include <cstring>
#if defined(GGML_CUDA_SM72_PROVIDER)
#include <optional>
#endif

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

// Narrow Xavier override for the direct-output cuBLAS path. The
// operands are still converted to half. For Q8_0 prompt projections
// F32 accumulation can write the live F32 result, saving a round trip
// through a temporary half matrix and improving the dot-product error.
static bool sm72_dense32(const ggml_tensor *w,const ggml_tensor *x,const ggml_tensor *y,int cc) {
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cc == 720 && w->type == GGML_TYPE_Q4_K && x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
        ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(y) &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y) &&
        x->ne[1] >= 32 && x->ne[1] <= 2048 && w->ne[0] % 256 == 0 && w->ne[1] % 64 == 0 &&
        !ggml_get_src_scale(y,0) && !ggml_get_src_scale(y,1)) {
        static const int policy = ggml_cuda_env_int("GGML_CUDA_SM72_Q4_ACC", 0);
        return (policy & (w->ne[1] >= w->ne[0] ? 1 : 2)) != 0;
    }
    if (cc!=720 || w->type!=GGML_TYPE_Q8_0 || x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
            x->ne[1]<32 || x->ne[1]>2048 || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
            !ggml_is_matrix(y) || w->ne[0]!=x->ne[0] || w->ne[1]!=y->ne[0] || y->ne[1]!=x->ne[1] ||
            w->ne[0]%128 || w->ne[1]%128 ||
            ggml_get_src_scale(y,0) || !ggml_is_contiguous(w)) return false;
    static const int mode = ggml_cuda_env_int("GGML_CUDA_SM72_DENSE", 7);
    if (w->ne[1] > 12288 || w->ne[0] > 8192) {
        // Opt in to the same direct FP32 result for larger aligned
        // projections in either direction. Cap the converted FP16 matrix
        // at 256 MiB. A larger vocabulary matrix keeps the usual path.
        return (mode & 8) && w->ne[0] <= 20480 && w->ne[1] <= 20480 &&
               w->ne[0]*w->ne[1] <= (int64_t(128) << 20) &&
               !ggml_get_src_scale(y,1) && ggml_is_contiguous(x) && ggml_is_contiguous(y);
    }
    const int bit=w->ne[0]==2048 && w->ne[1]==12288 ? 1 : w->ne[0]>=2048 && w->ne[1]>=2048 ? 2 : 4;
    return (mode&bit)!=0;
#else
    GGML_UNUSED_VARS(w,x,y,cc);
    return false;
#endif
}

// returns true if the GEMM applied the weight scale of dst
template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return scale_alpha;
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ float sm72_exact_gelu(float v) {
    return 0.5f*v*(1.0f + erff(v*0.70710678118654752440084436210484f));
}

// Match ADD + GELU_ERF + the cuBLAS activation conversion. Never
// materialize the bias sum or the GELU tensor in global memory.
static __global__ void sm72_gelu_to_half(const float4 * __restrict__ x,
        const float4 * __restrict__ bias, half2 * __restrict__ out, int stride) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=stride) return;
    const int i=blockIdx.y*stride+col;
    const float4 a=x[i], b=bias[col];
    out[2*i  ]=__floats2half2_rn(sm72_exact_gelu(a.x+b.x),sm72_exact_gelu(a.y+b.y));
    out[2*i+1]=__floats2half2_rn(sm72_exact_gelu(a.z+b.z),sm72_exact_gelu(a.w+b.w));
}

// Optional split of the hidden channels of an unbatched vision FFN.
// The callback owns the omitted suffix. The GPU keeps a prefix of both
// matrices and the caller still applies the contraction bias once.
static thread_local sm72_split_cb sm72_vision_cb = nullptr;
extern "C" void sm72_vision_register(sm72_split_cb cb) {
    sm72_vision_cb = cb;
}

bool sm72_vision_split(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * add, ggml_tensor * act, ggml_tensor * dst) {
    if (!sm72_vision_cb || ggml_cuda_info().devices[ctx.device].cc != 720 || getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") ||
            ggml_prec_get_acc(up) != GGML_PREC_BF16 || ggml_prec_get_acc(dst) != GGML_PREC_BF16 ||
            add->src[0] != up || act->src[0] != add || dst->src[1] != act || ggml_get_unary_op(act) != GGML_UNARY_OP_GELU_ERF ||
            ggml_get_src_scale(up,0) || ggml_get_src_scale(up,1) || ggml_get_src_scale(dst,0) || ggml_get_src_scale(dst,1)) {
        return false;
    }
    const auto * x = up->src[1], * w = up->src[0], * b = add->src[1], * d = dst->src[0];
    if (!x || !b || !w || !d || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_Q4_1 || b->type != GGML_TYPE_F32 ||
            d->type != GGML_TYPE_Q8_0 || up->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            act->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_vector(b) ||
            !ggml_are_same_shape(up,add) || !ggml_are_same_shape(up,act) || !ggml_are_same_shape(x,dst) ||
            w->ne[0] != x->ne[0] || w->ne[1] != up->ne[0] || up->ne[0] != b->ne[0] || up->ne[1] != x->ne[1] ||
            d->ne[0] != up->ne[0] || d->ne[1] != x->ne[0] || x->ne[0] % 32 || up->ne[0] % 32 ||
            x->ne[0] > 16384 || up->ne[0] > 16384 || x->ne[1] > 16384 || x->ne[1] < 32) {
        return false;
    }
    for (const auto * t : {x,w,b,d,static_cast<const ggml_tensor *>(dst)}) {
        if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || uintptr_t(t->data)%16) return false;
    }
    if (!sm72_can_submit(ctx.stream())) {
        return false;
    }
    const int keep = sm72_vision_cb(ctx.stream(), SM72_SPLIT_QUERY, up, b, d, dst);
    if (!keep) return false;
    GGML_ASSERT(keep > 0 && keep < up->ne[0] && keep%128 == 0);

    auto resize = [](ggml_tensor t, int k, int m, ggml_type type, void * ptr) {
        t.type = type;
        t.ne[0] = k;
        t.ne[1] = m;
        t.nb[0] = ggml_type_size(type);
        t.nb[1] = ggml_row_size(type,k);
        t.nb[2] = t.nb[3] = t.nb[1]*m;
        t.data = ptr;
        return t;
    };
    const int rows = int(x->ne[1]);
    const int width = int(x->ne[0]);
    ggml_cuda_pool_alloc<float> pre(ctx.pool(), size_t(rows)*keep);
    auto win = resize(*w, width, keep, w->type, w->data);
    auto mid = resize(*up, keep, rows, GGML_TYPE_F32, pre.get());
    ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, &win, x, &mid);

    GGML_ASSERT(sm72_vision_cb(ctx.stream(), SM72_SPLIT_SUBMIT, up, b, d, dst) == keep);
    ggml_cuda_pool_alloc<half> input(ctx.pool(), size_t(rows)*keep);
    sm72_gelu_to_half<<<dim3((keep/4+127)/128,rows),128,0,ctx.stream()>>>(
        reinterpret_cast<const float4 *>(pre.get()), static_cast<const float4 *>(b->data),
        reinterpret_cast<half2 *>(input.get()), keep/4);
    CUDA_CHECK(cudaGetLastError());
    auto wout = *d;
    wout.ne[0] = keep;
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    if (ggml_cuda_env_int("GGML_CUDA_SM72_VISION_STRIDE", 0) != 1) {
        const size_t stride = ggml_row_size(d->type,keep);
        scratch.alloc(stride*width);
        CUDA_CHECK(cudaMemcpy2DAsync(scratch.get(), stride, d->data, d->nb[1], stride, width, cudaMemcpyDeviceToDevice, ctx.stream()));
        wout = resize(*d, keep, width, d->type, scratch.get());
    }
    // A prefix with the original pitch uses the Q8_0 strided conversion.
    auto hidden = resize(*act, keep, rows, GGML_TYPE_F16, input.get());
    ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, &wout, &hidden, dst);
    GGML_ASSERT(sm72_vision_cb(ctx.stream(), SM72_SPLIT_JOIN, up, b, d, dst) == keep);
    return true;
}

bool sm72_vision_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * act, ggml_tensor * dst) {
    static const int mode = ggml_cuda_env_int("GGML_CUDA_SM72_VISION_HALF", 0);
    if ((mode!=1 && mode!=2) || ggml_cuda_info().devices[ctx.device].cc!=720 ||
        getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") || ggml_prec_get_acc(dst)!=GGML_PREC_BF16 ||
        act->src[0]!=add || dst->src[1]!=act || ggml_get_unary_op(act)!=GGML_UNARY_OP_GELU_ERF ||
        ggml_get_src_scale(dst,0) || ggml_get_src_scale(dst,1)) return false;
    const auto * x=add->src[0], * bias=add->src[1], * w=dst->src[0];
    if (x->type!=GGML_TYPE_F32 || bias->type!=GGML_TYPE_F32 || add->type!=GGML_TYPE_F32 ||
        act->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 || w->type!=GGML_TYPE_Q8_0 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(dst) || !ggml_is_vector(bias) ||
        x->ne[0]!=bias->ne[0] || x->ne[0]!=w->ne[0] || x->ne[0]%32 || w->ne[1]%32 ||
        x->ne[0]>16384 || w->ne[1]>16384 || x->ne[1]<32 || x->ne[1]>16384 ||
        !ggml_are_same_shape(x,add) || !ggml_are_same_shape(x,act) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(bias) ||
        !ggml_is_contiguous(add) || !ggml_is_contiguous(act) || !ggml_is_contiguous(dst) ||
        (uintptr_t(x->data)|uintptr_t(bias->data))%16) return false;

    const int stride=int(x->ne[0]/4);
    ggml_cuda_pool_alloc<half> input(ctx.pool(),ggml_nelements(x));
    sm72_gelu_to_half<<<dim3((stride+127)/128,x->ne[1]),128,0,ctx.stream()>>>(
        static_cast<const float4 *>(x->data),static_cast<const float4 *>(bias->data),
        reinterpret_cast<half2 *>(input.get()),stride);
    CUDA_CHECK(cudaGetLastError());
    ggml_tensor tmp=*act;
    tmp.type=GGML_TYPE_F16;
    tmp.data=input.get();
    tmp.nb[0]=sizeof(half);
    for (int i=1;i<GGML_MAX_DIMS;++i) tmp.nb[i]=tmp.nb[i-1]*tmp.ne[i-1];
    ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx,w,&tmp,dst);
    return true;
}
#endif

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // A BF16 accumulation request protects the result from FP16 overflow.
    // On SM72 cuBLAS would expand both operands to FP32. For models known
    // to have half-representable operands, allow a tensor-core multiply
    // with full FP32 accumulation and a direct FP32 destination instead.
    static const int vision_half = ggml_cuda_env_int("GGML_CUDA_SM72_VISION_HALF", 0);
    if ((vision_half == 1 || vision_half == 2) && cc == 720 && prec == GGML_PREC_BF16 && !getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") &&
            (src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q8_0 ||
             (src0->type == GGML_TYPE_BF16 && vision_half == 1)) &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_matrix(dst) &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
            src0->ne[0]%32 == 0 && src0->ne[1]%32 == 0 &&
            src0->ne[0] <= 16384 && src0->ne[1] <= 16384 && src1->ne[1] <= 16384 &&
            !ggml_get_src_scale(dst, 0) && !ggml_get_src_scale(dst, 1)) {
        return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
    }
#endif
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    const ggml_type type_cublas = compute_type==GGML_TYPE_F16 && sm72_dense32(src0,src1,dst,cc)
        ? GGML_TYPE_F32 : ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Sixteen columns in SM72 WMMA order. For each 32-wide K group a lane
// receives the 4 bytes for the lower and upper token, twice, in one LDG.128.
// Only activations are staged. The weights remain in GGUF Q4_K order.
struct sm72_dense_inputs {
    uint4 x[8][32];
    float4 scale[8][4];
    float4 sum[8][4];
    float4 sum_block[4];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
// One warp supplies the two 128-value halves of a complete activation block.
template<int Group>
static __device__ __forceinline__ void sm72_pack_fragment(
        float4 a, float4 b, sm72_dense_inputs & out, int col, int lane) {
    float l = sm72_amax4(a), h = sm72_amax4(b);
    if constexpr (Group == 256) {
        l = fmaxf(l,h);
#pragma unroll
        for (int i=16; i>0; i>>=1) l = fmaxf(l,__shfl_xor_sync(0xffffffffu,l,i));
        h = l;
    } else {
#pragma unroll
        for (int i=4; i>0; i>>=1) {
            l = fmaxf(l,__shfl_xor_sync(0xffffffffu,l,i));
            h = fmaxf(h,__shfl_xor_sync(0xffffffffu,h,i));
        }
    }
    const unsigned low = sm72_pack4_rn(a,l ? __fdiv_rn(127.f,l) : 0.f);
    const unsigned high = sm72_pack4_rn(b,h ? __fdiv_rn(127.f,h) : 0.f);
    // Pair adjacent four-byte words inside each 32-value group. The
    // identical reordering on both sides leaves the integer dot product
    // unchanged and lets each lane read two weight words at a time.
    const unsigned low1 = __shfl_xor_sync(0xffffffffu,low,1);
    const unsigned high1 = __shfl_xor_sync(0xffffffffu,high,1);
    const int g = lane/8, idx = (col%8)*4 + lane%8/2;
    if ((lane & 1) == 0) {
        reinterpret_cast<uint2 *>(&out.x[g][idx])[col/8] = make_uint2(low,low1);
        reinterpret_cast<uint2 *>(&out.x[g+4][idx])[col/8] = make_uint2(high,high1);
    }
    int sl = __dp4a(int(low),0x01010101,0), sh = __dp4a(int(high),0x01010101,0);
#pragma unroll
    for (int i=4; i>0; i>>=1) {
        sl += __shfl_xor_sync(0xffffffffu,sl,i);
        sh += __shfl_xor_sync(0xffffffffu,sh,i);
    }
    const int z = (col%8)/2*4+col%2+(col/8)*2;
    const float dl = l*(1.f/127.f), dh = h*(1.f/127.f);
    if (lane%8 == 0) {
        reinterpret_cast<float *>(out.scale[g])[z] = dl;
        reinterpret_cast<float *>(out.scale[g+4])[z] = dh;
        reinterpret_cast<float *>(out.sum[g])[z] = dl*sl;
        reinterpret_cast<float *>(out.sum[g+4])[z] = dh*sh;
    }
    float s = dl*sl + dh*sh;
    s += __shfl_xor_sync(0xffffffffu,s,8);
    s += __shfl_xor_sync(0xffffffffu,s,16);
    if (lane == 0) reinterpret_cast<float *>(out.sum_block)[z] = s;
}
#endif

template<int Group>
static __global__ void sm72_dense_pack(
        const float4 * __restrict__ x, sm72_dense_inputs * __restrict__ tmp, int blocks, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int lane = threadIdx.x, t = blockIdx.y*4 + threadIdx.y;
    const int col = t%16;
    const int kb = blockIdx.x;
    auto & out = tmp[(t/16)*blocks+kb];
    const int base = (t*blocks+kb)*64+lane;
    const float4 zero = make_float4(0.f,0.f,0.f,0.f);
    const float4 a = t < n ? x[base] : zero;
    const float4 b = t < n ? x[base+32] : zero;
    sm72_pack_fragment<Group>(a,b,out,col,lane);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
static __device__ __forceinline__ float sm72_dense_lane(float4 f, int j) {
    return j==0 ? f.x : j==1 ? f.y : j==2 ? f.z : f.w;
}

// Detect a single weight scale and shared minimum from the actual block
// bytes, never from the model name or a matrix dimension.
static __device__ __forceinline__ bool sm72_dense_shared(uint4 h) {
    const unsigned m = h.z & 63u;
    return h.y == 0x01010101u && h.z == (m | ((m>>4)<<6))*0x01010101u &&
           h.w == (1u | ((m&15u)<<4))*0x01010101u;
}

static __device__ __forceinline__ float2 sm72_dense_dm(uint4 h, int g) {
    const int sh = 8*(g%4);
    const unsigned a=h.y>>sh, b=h.z>>sh, c=h.w>>sh;
    const int d = g<4 ? (a&63) : ((c&15)|((a>>2)&48));
    const int m = g<4 ? (b&63) : (((c>>4)&15)|((b>>2)&48));
    const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&h.x));
    return make_float2(d*dm.x,m*dm.y);
}

template<int Shift>
static __device__ __forceinline__ void sm72_dense_32(sm72_acc8 & acc, uint4 w, uint4 x) {
    constexpr unsigned mask = 0x0f0f0f0fu;
    sm72_imma_k16(acc,(w.x>>Shift)&mask,(w.z>>Shift)&mask,x.x,x.z);
    sm72_imma_k16(acc,(w.y>>Shift)&mask,(w.w>>Shift)&mask,x.y,x.w);
}

static __device__ __forceinline__ uint4 sm72_dense_words(const unsigned * a, const unsigned * b, int pair) {
    const uint2 first  = *reinterpret_cast<const uint2 *>(a + pair*8);
    const uint2 second = *reinterpret_cast<const uint2 *>(b + pair*8);
    return make_uint4(first.x,first.y,second.x,second.y);
}
#endif

// Reuse a block of Q4_K weights across several adjacent WMMA tiles.
// The scale and correction arithmetic is identical to the one-tile path.
template<int Group, int Tiles, int Resident>
static __global__ void __launch_bounds__(128,Resident) sm72_dense_imma(
        const block_q4_K * __restrict__ w, const sm72_dense_inputs * __restrict__ x,
        float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    const int lane = threadIdx.x, g = lane/4, p = lane%4;
    const int row = (blockIdx.x*4+threadIdx.y)*16, base = blockIdx.y*Tiles;
    if (row>=m) return;
    const block_q4_K * left = w+(row+g)*blocks;
    x += base*blocks;
    float result[Tiles][8] = {};
    for (int j=0; j<blocks; ++j) {
        const auto & u = left[j], & v = left[8*blocks+j];
        const auto a = reinterpret_cast<const unsigned *>(u.qs)+2*p;
        const auto b = reinterpret_cast<const unsigned *>(v.qs)+2*p;
        const uint4 lh = *reinterpret_cast<const uint4 *>(&u);
        const uint4 rh = *reinterpret_cast<const uint4 *>(&v);
        if (__all_sync(0xffffffffu,sm72_dense_shared(lh) && sm72_dense_shared(rh))) {
            // With one activation gain per 256 values, keep the dot
            // products in integer registers until the block is complete.
            float partial[Tiles][8] = {};
            sm72_acc8 acc[Tiles];
#pragma unroll
            for (int t=0; t<Tiles; ++t) {
                nvcuda::wmma::fill_fragment(acc[t],0);
            }
#pragma unroll
            for (int pair=0; pair<4; ++pair) {
                const uint4 raw = sm72_dense_words(a,b,pair);
#pragma unroll
                for (int hi=0; hi<2; ++hi) {
                    const int d = 2*pair+hi;
#pragma unroll
                    for (int t=0; t<Tiles; ++t) {
                        const auto & inp=x[t*blocks+j];
                        const uint4 codes=inp.x[d][lane];
                        if constexpr (Group==32) nvcuda::wmma::fill_fragment(acc[t],0);
                        if (hi) sm72_dense_32<4>(acc[t],raw,codes);
                        else    sm72_dense_32<0>(acc[t],raw,codes);
                        if constexpr (Group==32) {
                            const float4 dx=inp.scale[d][p];
#pragma unroll
                            for (int i=0; i<8; ++i) {
                                partial[t][i] += float(acc[t].x[i])*sm72_dense_lane(dx,2*(i/4)+i%2);
                            }
                        }
                    }
                }
            }
            const float2 d0 = sm72_dense_dm(lh,0), d1 = sm72_dense_dm(rh,0);
#pragma unroll
            for (int t=0; t<Tiles; ++t) {
                const float4 total = x[t*blocks+j].sum_block[p];
#pragma unroll
                for (int i=0; i<8; ++i) {
                    const float2 dm = (i&2) ? d1 : d0;
                    const int token = 2*(i/4)+i%2;
                    if constexpr (Group==256) {
                        const float4 dx=x[t*blocks+j].scale[0][p];
                        partial[t][i] = float(acc[t].x[i])*sm72_dense_lane(dx,token);
                    }
                    result[t][i] += dm.x*partial[t][i] - dm.y*sm72_dense_lane(total,token);
                }
            }
        } else {
            // Standard Q4_K can have distinct scale and minimum pairs in
            // every subblock. Also handle mixed tiles without requantizing.
#pragma unroll 1
            for (int d=0; d<8; ++d) {
                const float2 d0 = sm72_dense_dm(lh,d), d1 = sm72_dense_dm(rh,d);
                const uint4 raw=sm72_dense_words(a,b,d/2);
#pragma unroll
                for (int t=0; t<Tiles; ++t) {
                    const auto & inp=x[t*blocks+j];
                    const float4 dx=inp.scale[d][p], sum=inp.sum[d][p];
                    const uint4 codes=inp.x[d][lane];
                    sm72_acc8 acc;
                    nvcuda::wmma::fill_fragment(acc,0);
                    if (d&1) sm72_dense_32<4>(acc,raw,codes);
                    else     sm72_dense_32<0>(acc,raw,codes);
#pragma unroll
                    for (int i=0; i<8; ++i) {
                        const float2 dm = (i&2) ? d1 : d0;
                        const int token = 2*(i/4)+i%2;
                        result[t][i] += dm.x*float(acc.x[i])*sm72_dense_lane(dx,token) -
                                         dm.y*sm72_dense_lane(sum,token);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t=0; t<Tiles; ++t) {
#pragma unroll
        for (int i=0; i<8; ++i) {
            const int col = (base+t)*16 + 2*p + 8*(i/4)+i%2;
            if (col<n) y[col*m+row+g+8*((i/2)%2)] = result[t][i];
        }
    }
#endif
}

// Narrow BF16 projections on SM72. The operands of HMMA are half
// precision and the running sums remain in FP32. Convert the small
// input once per call and expand the weights entirely in registers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
static __device__ __forceinline__ void sm72_half_mma(float * d, uint2 a, uint2 b) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

template<int Shift>
static __device__ __forceinline__ unsigned sm72_bf_pair(unsigned pair) {
    const float gain = float(1 << Shift);
    const half2 h = __floats2half2_rn(__uint_as_float(pair<<16)*gain, __uint_as_float(pair & 0xffff0000u)*gain);
    unsigned bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// A finite BF16 operand can exceed the FP16 range, especially when
// scaled to preserve small weights. Recompute an affected 8 x 16 tile
// from the original operands, with no intermediate narrowing.
static __device__ __noinline__ void sm72_bf_redo(
        const uint16_t * w, const float * x, float * dst, int k, int m, int first) {
    for (int t = threadIdx.x; t < 8*16; t += 32) {
        const int row = first + t%8, col = t/8;
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum = fmaf(__uint_as_float(unsigned(w[size_t(row)*k+j]) << 16), x[col*k+j], sum);
        }
        dst[col*m+row] = sum;
    }
}
#endif

template<int Shift, int Unroll, bool Tail>
static __global__ void sm72_bf_decode(
        const uint4 * __restrict__ w, const uint4 * __restrict__ x,
        const float * __restrict__ src, float * __restrict__ dst, int blocks, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    // Four independent 8x8 products per warp. They compute partial sums
    // for the same eight output rows on adjacent K slices.
    const int lane = threadIdx.x, part = (lane/4)%4;
    const int first = blockIdx.x*8;
    const auto * original = reinterpret_cast<const uint16_t *>(w);
    const int sub = (lane/16)*4 + lane%4;
    w += (first + sub)*blocks;
    x += sub*blocks;
    float low[8] = {}, high[8] = {};
    float dl[8] = {}, dh[8] = {};
#pragma unroll Unroll
    for (int i = part; i < blocks; i += 4) {
        const uint4 raw = w[i], a = x[i], b = x[8*blocks+i];
        const uint2 u = make_uint2(sm72_bf_pair<Shift>(raw.x),sm72_bf_pair<Shift>(raw.y));
        const uint2 v = make_uint2(sm72_bf_pair<Shift>(raw.z),sm72_bf_pair<Shift>(raw.w));
        sm72_half_mma(low,  u, make_uint2(a.x,a.y));
        sm72_half_mma(low,  v, make_uint2(a.z,a.w));
        sm72_half_mma(high, u, make_uint2(b.x,b.y));
        sm72_half_mma(high, v, make_uint2(b.z,b.w));
        if constexpr (Tail) {
            const uint4 xr = x[16*blocks+i], yr = x[24*blocks+i];
            sm72_half_mma(dl, u, make_uint2(xr.x,xr.y));
            sm72_half_mma(dl, v, make_uint2(xr.z,xr.w));
            sm72_half_mma(dh, u, make_uint2(yr.x,yr.y));
            sm72_half_mma(dh, v, make_uint2(yr.z,yr.w));
        }
    }
    bool overflow = false;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = j<8 ? low[j%8] : high[j%8];
        if constexpr (Tail) v += (j<8 ? dl[j%8] : dh[j%8])*(1.f/4096);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        if (part == 0) {
            const int row = first + (lane/16)*4 + (lane&1) + (j&2);
            const int col = (lane&2) + (j&13);
            dst[col*m+row] = v * (1.f / float(1 << Shift));
            overflow |= !isfinite(v);
        }
    }
    if (__any_sync(0xffffffffu, overflow)) {
        __syncwarp();
        sm72_bf_redo(original, src, dst, blocks*8, m, first);
    }
#endif
}

static __global__ void sm72_bf_split(const float2 * src, half2 * half_in, int pairs) {
    const int i = blockDim.x*blockIdx.x+threadIdx.x;
    if (i < pairs) {
        const float2 x = src[i];
        const half2 hi = __float22half2_rn(x);
        const float2 f = __half22float2(hi);
        half_in[i] = hi;
        half_in[i+pairs] = __floats2half2_rn((x.x-f.x)*4096, (x.y-f.y)*4096);
    }
}

static bool sm72_try_bf(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                         const ggml_tensor * x, ggml_tensor * y, int cc) {
    static const int mode = ggml_cuda_env_int("GGML_CUDA_SM72_BF", 0);
    if (mode < 1 || mode > 3 || !sm72_imma_compiled(cc) || w->type!=GGML_TYPE_BF16 ||
            x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
            ggml_prec_get_acc(y)!=GGML_PREC_UNDEFINED ||
            !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(y) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
            w->ne[0]%256 || w->ne[1]%32 || w->ne[0]>65536 || w->ne[1]>32768 ||
            (uintptr_t(w->data)|uintptr_t(x->data))%16 || x->ne[1]!=16 ||
            ggml_get_src_scale(y,0) || ggml_get_src_scale(y,1)) return false;
    const int k = int(w->ne[0]), m = int(w->ne[1]);
    // The higher gain is useful for projections that compress a
    // feature vector. Keep expansion layers on the unscaled path.
    const bool scaled = mode >= 2 && k == 4*m;
    const bool split = mode == 3 && scaled;
    ggml_cuda_pool_alloc<half> act(ctx.pool(), (split ? 32 : 16)*k);
    if (split) {
        sm72_bf_split<<<(8*k+255)/256,256,0,ctx.stream()>>>(
            static_cast<const float2 *>(x->data),reinterpret_cast<half2 *>(act.get()),8*k);
    } else {
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data,act.get(),16*k,ctx.stream());
    }
    const auto * left = static_cast<const uint4 *>(w->data);
    const auto * right = reinterpret_cast<const uint4 *>(act.get());
    float * out = static_cast<float *>(y->data);
    const auto * src = static_cast<const float *>(x->data);
    if (split) {
        sm72_bf_decode<16,2,true><<<m/8,32,0,ctx.stream()>>>(left,right,src,out,k/8,m);
    } else if (scaled) {
        sm72_bf_decode<16,8,false><<<m/8,32,0,ctx.stream()>>>(left,right,src,out,k/8,m);
    } else {
        sm72_bf_decode<0,8,false><<<m/8,32,0,ctx.stream()>>>(left,right,src,out,k/8,m);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#if CUDART_VERSION >= 11080
// One 16-column IMMA tile. For a uniform Q4_K matrix store one
// coefficient pair per 256 values. Where memory allows, group the
// original nibbles by load instruction and warp as well.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
// Signed dot magnitude <= 32*15*128. Every integer in this interval,
// including the partials, is exactly representable around 1.5 * 2^23.
static constexpr int sm72_v_bias = 0x4b400000;
template<int Convert>
static __device__ __forceinline__ float sm72_v_float(int v) {
    if constexpr (Convert==1) return __fsub_rn(__int_as_float(v),12582912.f);
    if constexpr (Convert==2) return __fsub_rn(__int_as_float(v+sm72_v_bias),12582912.f);
    return float(v);
}

template<int Shift,int Convert>
static __device__ __forceinline__ void sm72_v_group(
        const uint4 raw, const uint4 codes, const float4 scale, float * partial) {
    sm72_acc8 acc;
    nvcuda::wmma::fill_fragment(acc,Convert==1 ? sm72_v_bias : 0);
    sm72_dense_32<Shift>(acc,raw,codes);
#pragma unroll
    for (int i=0;i<8;++i) {
        const int token=(i/4)*2+i%2;
        partial[i]+=sm72_v_float<Convert>(acc.x[i])*sm72_dense_lane(scale,token);
    }
}
#endif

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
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

// A partial prompt or follow-up can have 17..128 tokens. Consume the
// same resident codes as verification while preserving the wide path's
// integer sum over 256 activations and one floating-point correction.
template<int Tiles, int Residency>
static __global__ void __launch_bounds__(128, Residency) sm72_resident_batch(
        const uint4 * __restrict__ table, const sm72_dense_inputs * __restrict__ x,
        float * __restrict__ y, int blocks, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int lane = threadIdx.x, g = lane/4, p = lane%4;
    const int tile = blockIdx.x*4 + threadIdx.y, row = tile*16, base = blockIdx.y*Tiles;
    x += base*blocks;
    float result[Tiles][8] = {};
#pragma unroll 1
    for (int j = 0; j < blocks; ++j) {
        const uint4 * codes = table + (tile*blocks+j)*sm72_t_size<15>::words;
        sm72_acc8 acc[Tiles];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            nvcuda::wmma::fill_fragment(acc[t], 0);
        }
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const uint4 raw = codes[32*pair + lane];
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const auto & inp = x[t*blocks+j];
                sm72_dense_32<0>(acc[t], raw, inp.x[2*pair  ][lane]);
                sm72_dense_32<4>(acc[t], raw, inp.x[2*pair+1][lane]);
            }
        }
        const float4 dm = reinterpret_cast<const float4 *>(codes+128)[g];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const float4 total = x[t*blocks+j].sum_block[p];
            const float4 dx = x[t*blocks+j].scale[0][p];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = 2*(i/4)+i%2;
                const float d = (i&2) ? dm.z : dm.x, off = (i&2) ? dm.w : dm.y;
                const float partial = float(acc[t].x[i])*sm72_dense_lane(dx, token);
                result[t][i] += d*partial - off*sm72_dense_lane(total, token);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = (base+t)*16 + 2*p + 8*(i/4)+i%2;
            if (col < n) y[col*m+row+g+8*((i/2)%2)] = result[t][i];
        }
    }
#endif
}

#include "sm72-verify.cuh"
#include "sm72-verify-n8.cuh"
#include "sm72-verify-m8.cuh"
#include "sm72-verify-mixed.cuh"

void sm72_verify_prepare(const ggml_tensor * w, uint4 * dst, int * status, bool packed, cudaStream_t stream) {
    const int blocks=int(w->ne[0]/256), m=int(w->ne[1]);
    const auto * src=static_cast<const block_q4_K *>(w->data);
    const dim3 grid(m/64,blocks), threads(32,4);
    if (packed) {
        sm72_t_prepare<15,1,0><<<grid,threads,0,stream>>>(src,dst,blocks,status);
    } else {
        sm72_t_prepare<0,1,0><<<grid,threads,0,stream>>>(src,dst,blocks,status);
    }
}

bool sm72_direct_imma(int64_t rows) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_SM72_DIRECT_IMMA");
    return enabled && rows == 1;
}

// Issue exactly the number of 8-column WMMA fragments needed by n. Keep
// small split-K projections and tables without resident coefficient data
// on their original paths. The packer zeroes any remaining half-fragment.
template<bool Pair>
static bool sm72_verify_n8(const uint4 * a, const uint4 * b, const sm72_dense_inputs * x, float * y,
                           int blocks, int m, int n, cudaStream_t stream) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_N8");
    if (!enabled || m%64) return false;
    // The full 16x16 fragment won at 12 and 16 columns. At 8 and 32
    // columns only the larger single projections benefited. At 20 and
    // 24 the three-fragment schedule avoids computing a fourth fragment.
    constexpr int bytes_per_channel = sizeof(uint4)*sm72_t_size<15>::words/16;
    const bool large = int64_t(m)*blocks*bytes_per_channel >= (32 << 20);
    constexpr int channels = Pair ? 32 : 64;
    if (n == 8 && !Pair && large) {
        sm72_n8_q4<1,false,2,16><<<m/64,dim3(32,2),0,stream>>>(a,b,x,y,blocks,m,n);
    } else if (n == 20 || n == 24) {
        if (!Pair && large && m%128 == 0) {
            sm72_n8_q4<3,false,4,12><<<m/128,dim3(32,4),0,stream>>>(a,b,x,y,blocks,m,n);
        } else {
            sm72_n8_q4<3,Pair,2,12><<<m/channels,dim3(32,2),0,stream>>>(a,b,x,y,blocks,m,n);
        }
    } else if ((n == 28 || n == 32) && (Pair || large)) {
        sm72_n8_q4<4,Pair,2,8><<<m/channels,dim3(32,2),0,stream>>>(a,b,x,y,blocks,m,n);
    } else {
        return false;
    }
    return true;
}

template<bool Pair>
static void sm72_verify_multi(const uint4 * a, const uint4 * b, const sm72_dense_inputs * x, float * y,
                              int blocks, int m, int n, cudaStream_t stream) {
    GGML_ASSERT(m%64 == 0 && sm72_wide_verify(n) == 2);
    // At four 16-row tiles, the two 8x32 fragments keep the same table
    // reuse with fewer registers. Keep smaller requests on their own paths.
    static const bool m8 = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_M8");
    // At 48 rows, target 16 resident warps per SM. Square fragments
    // meet this bound without spilling on paired projections. For a
    // single projection the mixed layout keeps its accumulators local
    // to the register file at the same bound.
    if (m8 && n == 48) {
        if constexpr (Pair) {
            sm72_bounded_q4<3,true,4><<<m/32,dim3(32,4),0,stream>>>(a,b,x,y,blocks,m,n);
        } else {
            sm72_mixed_q4<48,false,4,16><<<m/64,dim3(32,4),0,stream>>>(a,nullptr,x,y,blocks,m,n);
        }
        return;
    }
    if (m8 && n == 64) {
        constexpr int warps = Pair ? 2 : 4;
        constexpr int stride = 16*warps/(Pair ? 2 : 1);
        sm72_m8_q4<2,Pair,2,warps,12><<<m/stride,dim3(32,warps),0,stream>>>(a,b,x,y,blocks,m);
        return;
    }
    auto kernel = n <= 32 ? sm72_multi_q4<2,Pair> : n == 48 ? sm72_multi_q4<3,Pair> : sm72_multi_q4<4,Pair>;
    kernel<<<m/(Pair ? 32 : 64),dim3(32,4),0,stream>>>(a,b,x,y,blocks,m,n);
}

static bool sm72_verify_mat(const ggml_tensor * w, const sm72_dense_inputs * x, float * y,
                            int blocks, int m, int n, cudaStream_t stream) {
    if ((n>16 && !sm72_wide_verify(n)) || m%64!=0) return false;
    bool packed=false;
    const auto * data=sm72_verify_lookup(w,stream,packed);
    if (!data) return false;
    const auto * src=static_cast<const block_q4_K *>(w->data);
    if (packed) {
        // One CTA per 16 outputs for small grids. Keep up to 32 KiB of
        // block contributions in shared memory and sum in original order.
        static const bool split_k = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_SPLIT_K");
        const bool single = sm72_direct_imma(n) && sm72_resident_packed(w);
        if (((split_k && n >= 4) || single) && m <= 256 && blocks >= 13 && blocks <= 32) {
            if (n > 16) {
                sm72_split_q4<13, 2, 1, false, true><<<dim3(m/16,(n+15)/16), dim3(32,13), blocks*256*sizeof(float), stream>>>(
                    data, x, y, blocks, m, n);
                return true;
            }
            sm72_split_q4<13, 2, 1><<<m/16, dim3(32, 13), blocks*256*sizeof(float), stream>>>(
                data, x, y, blocks, m, n);
            return true;
        }
        if (sm72_verify_n8<false>(data, nullptr, x, y, blocks, m, n, stream)) return true;
        // Isolate the cache hint on large complete tables. Keep activation
        // loads, coefficients and all other matrix shapes unchanged.
        static const bool stream_tables = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_STREAM");
        constexpr int table_bytes = sizeof(uint4)*sm72_t_size<15>::words;
        if (stream_tables && n == 16 && int64_t(m/16)*blocks*table_bytes >= (512 << 20)) {
            sm72_tile_q4<4,5,15,1,1,0,-1,false,false,false,true><<<m/64,dim3(32,4),0,stream>>>(
                src,data,x,y,blocks,m,n);
        } else if (sm72_wide_verify(n) == 2) {
            sm72_verify_multi<false>(data, nullptr, x, y, blocks, m, n, stream);
        } else if (n > 16) {
            sm72_tile_q4<4,5,15,1,1,0,-1,false,false,true><<<dim3(m/64,(n+15)/16),dim3(32,4),0,stream>>>(
                src,data,x,y,blocks,m,n);
        } else if (single) {
            sm72_tile_q4<4,5,15,1,1,0,-1,false,true><<<m/64,dim3(32,4),0,stream>>>(src,data,x,y,blocks,m,n);
        } else {
            sm72_tile_q4<4,5,15,1,1,0,-1><<<m/64,dim3(32,4),0,stream>>>(src,data,x,y,blocks,m,n);
        }
    } else {
        if (n > 16) {
            sm72_tile_q4<4,4,0,1,1,0,1,false,false,true><<<dim3(m/64,(n+15)/16),dim3(32,4),0,stream>>>(
                src,data,x,y,blocks,m,n);
        } else {
            sm72_tile_q4<4,4,0,1,1,0,1><<<m/64,dim3(32,4),0,stream>>>(src,data,x,y,blocks,m,n);
        }
    }
    return true;
}
#endif

static int sm72_dense_group() {
    static const int group = ggml_cuda_env_int("GGML_CUDA_SM72_DA8", 0);
    return group;
}

static bool sm72_dense_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y,
                                 int cc, bool single = false) {
    const int group = sm72_dense_group();
    static const int lo = ggml_cuda_env_int("GGML_CUDA_SM72_DA8_MIN", 4);
    static const int hi = ggml_cuda_env_int("GGML_CUDA_SM72_DA8_MAX", 16);
    if ((group!=32 && group!=256) || !sm72_imma_compiled(cc) || w->type!=GGML_TYPE_Q4_K ||
        x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(y) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        (uintptr_t(w->data)|uintptr_t(x->data))%16 || w->ne[0]%256 || w->ne[1]%16 ||
        w->ne[0]>65536 || w->ne[1]>524288 || (!single && x->ne[1]<lo) || x->ne[1]>hi || x->ne[1]>1024 ||
        ggml_get_src_scale(y,0) || ggml_get_src_scale(y,1)) return false;
    return true;
}

#if CUDART_VERSION >= 11080
static int sm72_lt_policy() {
    static const int policy = ggml_cuda_env_int("GGML_CUDA_SM72_LT8", 0);
    return policy;
}

static int sm72_lt_min_rows() {
    static const int cut = ggml_cuda_env_int("GGML_CUDA_SM72_LT8_MIN", 128);
    return cut;
}

static bool sm72_lt_supports(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, int cc, int policy);

bool sm72_resident_supported(const ggml_tensor * y, int cc) {
    const int cut = sm72_lt_min_rows();
    const int policy = sm72_lt_policy();
    const auto * w = y->src[0], * x = y->src[1];
    if (sm72_dense_group()!=32 || !x || w->ne[1]%64 || y->ne[1]!=x->ne[1] ||
        ggml_cuda_op_mul_mat_use_fwht(y)) return false;
    static const int vector = ggml_cuda_env_int("GGML_CUDA_SM72_RESIDENT_VECTOR", 0);
    if (vector && x->ne[1]>=1 && x->ne[1]<=3 && !sm72_dense_supported(w,x,y,cc)) {
        // A lowered LT8_MIN lets cuBLASLt run before MMVQ even for a
        // single token. Only the two-word COL32 converter reads packed rows.
        if (x->ne[1] >= cut && policy != 2 && sm72_lt_supports(w, x, y, cc, policy)) {
            return false;
        }
        return w->type==GGML_TYPE_Q4_K && x->type==GGML_TYPE_F32 && y->type==GGML_TYPE_F32 &&
               ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(y) &&
               ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y) &&
               w->ne[0]%512==0 && w->ne[0]>=1024 && w->ne[0]<=65536 && w->ne[1]<=524288 &&
               !(uintptr_t(w->data)%16) && sm72_imma_compiled(cc) &&
               !ggml_get_src_scale(y,0) && !ggml_get_src_scale(y,1) &&
               !ggml_cuda_should_use_mmq_few(w,x,nullptr,y,cc) && ggml_cuda_should_use_mmvq(w->type,cc,x->ne[1]);
    }
    if (sm72_dense_supported(w, x, y, cc)) {
        static const int wide = ggml_cuda_env_int("GGML_CUDA_SM72_DA8_WIDE", 0);
        return x->ne[1] >= 4 && x->ne[1] < cut &&
            (x->ne[1] <= 16 || sm72_wide_verify(x->ne[1]) || (wide==256 && x->ne[1] <= 128));
    }
    // Only the two-word COL32 path consumes the reversible layout directly.
    return policy == 2 && x->ne[1] >= 129 && sm72_lt_supports(w, x, y, cc, policy);
}

// A complete 16-column group-32 panel has a different layout from both
// cuBLASLt inputs. A consumer must check the conversion lifetime, layout
// and extent before bypassing its own pack, including on graph capture.
static constexpr int sm72_verify_panel_layout = 0x563332;

static int sm72_verify_rms_mode() {
    static const int mode = ggml_cuda_env_int("GGML_CUDA_SM72_VERIFY_RMS", 0);
    return mode >= 1 && mode <= 3 ? mode : 0;
}

static const sm72_dense_inputs * sm72_verify_panel(const ggml_backend_cuda_context & ctx, const ggml_tensor * x) {
    if (sm72_verify_rms_mode() < 2 || x->ne[1] != 16 || !ggml_is_matrix(x) || x->ne[0]%256 != 0) {
        return nullptr;
    }
    const auto * data = ggml_cuda_convert_lookup(ctx, x, GGML_TYPE_I8);
    if (!data) {
        return nullptr;
    }
    const auto * scratch = ggml_cuda_convert_scratch(ggml_cuda_convert_producer(x));
    if (ggml_get_op_params_i32(scratch, sm72_pack_layout_param) != sm72_verify_panel_layout ||
        ggml_nbytes(scratch) < size_t(x->ne[0]/256)*sizeof(sm72_dense_inputs)) {
        return nullptr;
    }
    return static_cast<const sm72_dense_inputs *>(data);
}
#endif

static bool sm72_try_dense_imma(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                ggml_tensor * y, int cc) {
    const int group = sm72_dense_group();
    // Leave admission and storage unchanged. Only bypass the configured
    // minimum width after this weight has a complete, validated table.
    bool single = false;
#if CUDART_VERSION >= 11080
    single = sm72_direct_imma(x->ne[1]) && group == 32 && w->ne[1]%64 == 0 && sm72_resident_packed(w);
#endif
    if (!sm72_dense_supported(w, x, y, cc, single)) return false;

    const int nb = int(w->ne[0]/256), m = int(w->ne[1]), n = int(x->ne[1]), tiles = (n+15)/16;
    const bool verify = group == 32 && sm72_wide_verify(n);
    auto stream = ctx.stream();
    // Allow prefill to use a coarser activation scale independently of
    // the 1-16 row path used for decode and speculative verification.
    static const int wide = ggml_cuda_env_int("GGML_CUDA_SM72_DA8_WIDE", 0);
    auto run = [&](auto mode) {
        constexpr int G = decltype(mode)::value;
        auto launch = [&](auto count, auto occupancy) {
            constexpr int T = decltype(count)::value;
            constexpr int R = decltype(occupancy)::value;
            const int groups = (tiles+T-1)/T;
            ggml_cuda_pool_alloc<sm72_dense_inputs> tmp(ctx.pool());
            const sm72_dense_inputs * panel = nullptr;
#if CUDART_VERSION >= 11080
            if constexpr (G == 32 && T == 1) {
                panel = sm72_verify_panel(ctx, x);
            }
#endif
            if (!panel) {
                // The packer zeroes missing columns in the final group.
                auto * data = tmp.alloc(groups*T*nb);
                sm72_dense_pack<G><<<dim3(nb,groups*T*4),dim3(32,4),0,stream>>>(
                    static_cast<const float4 *>(x->data),data,nb,n);
                panel = data;
            }
#if CUDART_VERSION >= 11080
            if constexpr (G==256) {
                if (n>16 && sm72_resident_packed(w)) {
                    sm72_resident_batch<T,R><<<dim3(m/64,groups),dim3(32,4),0,stream>>>(
                        static_cast<const uint4 *>(w->data),panel,static_cast<float *>(y->data),nb,m,n);
                    return;
                }
            }
            if constexpr (G==32 && T==1) {
                if (sm72_verify_mat(w,panel,static_cast<float *>(y->data),nb,m,n,stream)) return;
            }
#endif
            sm72_dense_imma<G,T,R><<<dim3((m+63)/64,groups),dim3(32,4),0,stream>>>(
                static_cast<const block_q4_K *>(w->data),panel,static_cast<float *>(y->data),nb,m,n);
        };
        using two   = std::integral_constant<int,2>;
        using three = std::integral_constant<int,3>;
        using four  = std::integral_constant<int,4>;
        if (verify) return launch(std::integral_constant<int,1>{}, std::integral_constant<int,5>{});
        // Preserve enough independent blocks for narrow K/V matrices.
        if (m >= 1024 && tiles >= 2 && tiles <= 8) {
            if (tiles == 2)               return launch(two{}, four{});
            if (tiles == 4 || tiles >= 7) return launch(four{}, three{});
            return launch(three{}, three{});
        }
        launch(std::integral_constant<int,1>{}, std::integral_constant<int,5>{});
    };
    const int scale = !verify && n > 16 && (wide == 32 || wide == 256) ? wide : group;
    if (scale == 32) run(std::integral_constant<int,32>{});
    else             run(std::integral_constant<int,256>{});
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080

// Reexpress an affine Q4_K matrix at eight bits per value for the duration
// of one multiply. Each row gets one gain. Only enable when requested.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
static __device__ __forceinline__ float2 sm72_lt_coefficient(const uint4 * record, int r) {
    const auto c = reinterpret_cast<const float4 *>(record+128)[r%8];
    return (r&8) ? make_float2(c.z,c.w) : make_float2(c.x,c.y);
}
#endif

template<bool Resident>
static __global__ void sm72_lt_weight_scale(const block_q4_K * __restrict__ src,
        float2 * __restrict__ gain, int blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int r = blockIdx.x*4 + threadIdx.y;
    float cap=0.f;
    for (int j=threadIdx.x; j<blocks; j+=32) {
        if constexpr (Resident) {
            const uint4 * record = reinterpret_cast<const uint4 *>(src)+((r/16)*blocks+j)*136;
            const float2 dm = sm72_lt_coefficient(record,r);
            cap=fmaxf(cap,fmaxf(fabsf(dm.y),fabsf(15.f*dm.x-dm.y)));
        } else {
            const uint4 h=*reinterpret_cast<const uint4 *>(&src[r*blocks+j]);
            const int groups=sm72_dense_shared(h) ? 1 : 8;
#pragma unroll 1
            for (int i=0; i<groups; ++i) {
                const float2 dm=sm72_dense_dm(h,i);
                cap=fmaxf(cap,fmaxf(fabsf(dm.y),fabsf(15.f*dm.x-dm.y)));
            }
        }
    }
#pragma unroll
    for (int j=16; j>0; j>>=1) cap=fmaxf(cap,__shfl_xor_sync(0xffffffffu,cap,j));
    if (threadIdx.x==0) gain[r]=make_float2(cap*(1.f/127.f),cap ? __fdiv_rn(127.f,cap) : 0.f);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
// Keep each pair of unsigned nibbles in disjoint halfwords. Since the
// extrema map into [-127,127], the 128.5 bias (offset plus rounding)
// provides a guard even with eight fractional bits in the scale.
static __device__ __forceinline__ uint2 sm72_lt_affine(float2 dm,float f) {
    const float step=dm.x*f*256.f;
    const int d=__float2int_rn(step);
    const int b=__float2int_rn((128.5f-dm.y*f)*256.f+7.5f*(step-float(d)));
    return make_uint2(unsigned(d),unsigned(b)*0x10001u);
}
static __device__ __forceinline__ unsigned sm72_lt_pack4(unsigned u,uint2 dm) {
    const unsigned a=(u&0x000f000fu)*dm.x+dm.y;
    const unsigned b=((u>>8)&0x000f000fu)*dm.x+dm.y;
    return __byte_perm(a,b,0x7351)^0x80808080u;
}
#endif

template<int Words,bool Alternate, bool Columns = false, bool Resident = false>
static __global__ void sm72_lt_weights(const block_q4_K * __restrict__ src, const float2 * __restrict__ gain,
                                       unsigned * __restrict__ out, int blocks,int m, unsigned * __restrict__ columns = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr int lanes=32/Words, rows=Columns ? 32 : 128/lanes;
    static_assert(!Columns || (!Alternate && Words == 2), "Column transpose expects two words per lane");
    const int tid=threadIdx.x;
    const int r=blockIdx.x*rows+tid/lanes;
    const int j=blockIdx.y;
    const int word=tid%lanes*Words, group=2*(word/8);
    const float inv=gain[r].y;
    struct alignas(Words*4) packet { unsigned q[Words]; };
    packet a;
    uint2 dl, dh;
    if constexpr (Resident) {
        static_assert(Words==2 && !Alternate);
        const uint4 * record = reinterpret_cast<const uint4 *>(src)+((r/16)*blocks+j)*136;
        const uint4 v = record[32*(word/8)+(r%8)*4+(word%8)/2];
        a.q[0] = (r&8) ? v.z : v.x;
        a.q[1] = (r&8) ? v.w : v.y;
        dl = dh = sm72_lt_affine(sm72_lt_coefficient(record,r),inv);
    } else {
        const block_q4_K & b=src[r*blocks+j];
        const uint4 h=*reinterpret_cast<const uint4 *>(&b);
        dl=sm72_lt_affine(sm72_dense_dm(h,group),inv);
        dh=sm72_lt_affine(sm72_dense_dm(h,group+1),inv);
        a=*reinterpret_cast<const packet *>(b.qs+4*word);
    }
    packet lo,hi;
#pragma unroll
    for (int i=0;i<Words;++i) {
        lo.q[i]=sm72_lt_pack4(a.q[i],dl);
        hi.q[i]=sm72_lt_pack4(a.q[i]>>4,dh);
    }
    const int col=j*8+group;
    int pos;
    if constexpr (Alternate) {
        pos=(col*m+(r&~7))*8+((r%2)*8+word%8)*4+(r%8/2);
    } else {
        pos=(col*m+r)*8+word%8;
    }
    if constexpr (Alternate) {
#pragma unroll
        for (int i=0;i<Words;++i) {
            out[pos+4*i]=lo.q[i];
            out[pos+8*m+4*i]=hi.q[i];
        }
    } else {
        *reinterpret_cast<packet *>(out+pos)=lo;
        *reinterpret_cast<packet *>(out+pos+8*m)=hi;
    }
    if constexpr (Columns) {
        // Swap the row and column indices while the codes are in registers.
        // The padding makes the 4x4 reordering read distinct shared banks.
        constexpr int stride = 65;
        __shared__ unsigned tile[32*stride];
        const int offset = (r%32)*stride + group*8 + word%8;
#pragma unroll
        for (int i = 0; i < Words; ++i) {
            tile[offset+i] = lo.q[i];
            tile[offset+i+8] = hi.q[i];
        }
        __syncthreads();
        const int local = tid/8;
        const int first = (tid%8)*4*stride + local;
        const unsigned p = tile[first], q = tile[first+stride];
        const unsigned s = tile[first+2*stride], t = tile[first+3*stride];
        const unsigned ab = __byte_perm(p,q,0x5140), cd = __byte_perm(s,t,0x5140);
        const unsigned ef = __byte_perm(p,q,0x7362), gh = __byte_perm(s,t,0x7362);
        const int dst = (j*64+local)*m + blockIdx.x*8 + tid%8;
        columns[dst]           = __byte_perm(ab,cd,0x5410);
        columns[dst + m/4]     = __byte_perm(ab,cd,0x7632);
        columns[dst + 2*(m/4)] = __byte_perm(ef,gh,0x5410);
        columns[dst + 3*(m/4)] = __byte_perm(ef,gh,0x7632);
    }
#endif
}

template<bool Alternate>
static __global__ void sm72_lt_inputs(const float4 * __restrict__ src, unsigned * __restrict__ out,
                                      float * __restrict__ gain, int k, int n, int valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int row=blockIdx.x, t=threadIdx.x;
    __shared__ float tops[8];
    const float4 *x=src+min(valid-1,row)*(k/4);
    float cap=0.f;
    if (row<valid) {
        for (int j=t;j<k/4;j+=256) cap=fmaxf(cap,sm72_amax4(x[j]));
    }
#pragma unroll
    for (int j=16;j>0;j>>=1) cap=fmaxf(cap,__shfl_xor_sync(0xffffffffu,cap,j));
    if (t%32==0) tops[t/32]=cap;
    __syncthreads();
    cap=tops[t%8];
#pragma unroll
    for (int j=4;j>0;j>>=1) cap=fmaxf(cap,__shfl_xor_sync(0xffffffffu,cap,j));
    const float inv=cap ? __fdiv_rn(127.f,cap) : 0.f;
    if (!t) gain[row]=cap*(1.f/127.f);
    for (int j=t;j<k/4;j+=256) {
        int pos;
        if constexpr (Alternate) {
            pos=(j/8*n+row)*8+j%8;
        } else {
            pos=(j/8*n+(row&~7))*8+((row%2)*8+j%8)*4+(row%8/2);
        }
        out[pos]=row<valid ? sm72_pack4_rn(x[j],inv) : 0u;
    }
#endif
}

// Read the activation once. Keep the FP32 vectors live across the
// maximum reduction. A padded token consumes no input and emits zeros.
template<int Threads,int Iterations>
static __global__ void __launch_bounds__(Threads) sm72_lt_cache(
        const float4 * __restrict__ src, unsigned * __restrict__ out,
        float * __restrict__ gain,int k,int n,int valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr int warps=Threads/32;
    static_assert(warps==8 || warps==16 || warps==32);
    __shared__ float tops[warps];
    const int row=blockIdx.x, t=threadIdx.x;
    float4 v[Iterations];
    float cap=0.f;
#pragma unroll
    for (int i=0;i<Iterations;++i) {
        const int j=i*Threads+t;
        v[i]=row<valid && j<k/4 ? src[row*(k/4)+j] : make_float4(0,0,0,0);
        cap=fmaxf(cap,sm72_amax4(v[i]));
    }
#pragma unroll
    for (int j=16;j>0;j>>=1) cap=fmaxf(cap,__shfl_xor_sync(0xffffffffu,cap,j));
    if (t%32==0) tops[t/32]=cap;
    __syncthreads();
    cap=tops[t%warps];
#pragma unroll
    for (int j=warps/2;j>0;j>>=1) cap=fmaxf(cap,__shfl_xor_sync(0xffffffffu,cap,j));
    const float inv=cap ? __fdiv_rn(127.f,cap) : 0.f;
    if (!t) gain[row]=cap*(1.f/127.f);
#pragma unroll
    for (int i=0;i<Iterations;++i) {
        const int j=i*Threads+t;
        if (j<k/4) {
            const int pos=(j/8*n+(row&~7))*8+((row%2)*8+j%8)*4+(row%8/2);
            out[pos]=sm72_pack4_rn(v[i],inv);
        }
    }
#endif
}

// Pack the four rows occupying the same aligned 16 bytes of a permuted
// column. Reductions use the same token-wise scale as the scalar scatter.
template<int Threads,int Iterations>
static __global__ void __launch_bounds__(Threads) sm72_lt_quad(
        const float4 * __restrict__ src, uint4 * __restrict__ out,
        float * __restrict__ gain,int k,int n,int valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr int warps=Threads/32;
    __shared__ float tops[4][warps];
    const int row=(blockIdx.x/2)*8+blockIdx.x%2, t=threadIdx.x;
    float4 v[Iterations][4];
    float cap[4]={};
#pragma unroll
    for (int i=0;i<Iterations;++i) {
        const int j=i*Threads+t;
#pragma unroll
        for (int r=0;r<4;r++) {
            const int token=row+2*r;
            const float4 p=token<valid && j<k/4 ? src[token*(k/4)+j] : make_float4(0,0,0,0);
            v[i][r]=p;
            cap[r]=fmaxf(cap[r],sm72_amax4(p));
        }
    }
#pragma unroll
    for (int r=0;r<4;r++) {
#pragma unroll
        for (int j=16;j>0;j>>=1) cap[r]=fmaxf(cap[r],__shfl_xor_sync(0xffffffffu,cap[r],j));
        if (t%32==0) tops[r][t/32]=cap[r];
    }
    __syncthreads();
    float inv[4];
#pragma unroll
    for (int r=0;r<4;r++) {
        cap[r]=tops[r][t%warps];
#pragma unroll
        for (int j=warps/2;j>0;j>>=1) cap[r]=fmaxf(cap[r],__shfl_xor_sync(0xffffffffu,cap[r],j));
        inv[r]=cap[r] ? __fdiv_rn(127.f,cap[r]) : 0.f;
        if (!t) gain[row+2*r]=cap[r]*(1.f/127.f);
    }
#pragma unroll
    for (int i=0;i<Iterations;++i) {
        const int j=i*Threads+t;
        if (j<k/4) {
            const int pos=(j/8*n+(row&~7))*2+(row%2)*8+j%8;
            out[pos]=make_uint4(sm72_pack4_rn(v[i][0],inv[0]),sm72_pack4_rn(v[i][1],inv[1]),
                                sm72_pack4_rn(v[i][2],inv[2]),sm72_pack4_rn(v[i][3],inv[3]));
        }
    }
#endif
}

// Use one scale for the ordinary channels and carry unusually large
// activations separately. Codes of carried values are zero. The same
// quantized weight bytes are consumed by the main product and correction.
template<int Threads, int Iters>
static __device__ __forceinline__ void sm72_pack_corrected(
        const float4 (&values)[Iters], unsigned * __restrict__ out, float * __restrict__ scale,
        sm72_tail_entry * __restrict__ tail, int * __restrict__ counts, int k, int n, float cutoff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    constexpr int warps = Threads/32;
    const int t = threadIdx.x, r = blockIdx.x, warp = t/32, lane = t%32;
    __shared__ float peaks[warps], sums[warps];
    __shared__ int partial[warps];
    float top = 0.0f, ss = 0.0f;
#pragma unroll
    for (int i = 0; i < Iters; ++i) {
        const float4 x = values[i];
        top = fmaxf(top, sm72_amax4(x));
        ss += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    }
    top = block_reduce<block_reduce_method::MAX, Threads>(top, peaks);
    ss = block_reduce<block_reduce_method::SUM, Threads>(ss, sums);
    __shared__ float row_cap;
    if (!t) row_cap = fminf(top, cutoff*sqrtf(ss/k));
    __syncthreads();
    float cap = row_cap;
    int local = 0;
#pragma unroll
    for (int i = 0; i < Iters; ++i) {
        const float4 x = values[i];
        local += (fabsf(x.x) > cap) + (fabsf(x.y) > cap) + (fabsf(x.z) > cap) + (fabsf(x.w) > cap);
    }
    // Inclusive scan within each warp, then across warp counts. Every
    // activation has a deterministic index, even when magnitudes tie.
    int prefix = local;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int prev = __shfl_up_sync(0xffffffffu, prefix, step);
        if (lane >= step) prefix += prev;
    }
    if (lane == 31) partial[warp] = prefix;
    __syncthreads();
    int sum = lane < warps ? partial[lane] : 0;
#pragma unroll
    for (int step = 1; step < warps; step *= 2) {
        const int prev = __shfl_up_sync(0xffffffffu, sum, step);
        if (lane >= step) sum += prev;
    }
    const int total = __shfl_sync(0xffffffffu, sum, warps-1);
    int begin = __shfl_sync(0xffffffffu, sum, warp) - partial[warp] + prefix - local;
    // Fall back for this row before writing any corrections. In particular
    // the bound must never silently clip or discard an activation.
    const bool use = total > 0 && total <= sm72_tail_limit && cap > 0.0f;
    cap = use ? cap : top;
    const float inv = cap ? __fdiv_rn(127.0f, cap) : 0.0f;
    if (!t) {
        counts[r] = use ? total : 0;
        scale[r] = cap*(1.0f/127.0f);
    }
#pragma unroll
    for (int i = 0; i < Iters; ++i) {
        const int j = t + i*Threads;
        if (j < k/4) {
            float4 x = values[i];
            if (use && local) {
                float v[4] = {x.x,x.y,x.z,x.w};
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    if (fabsf(v[a]) > cap) {
                        tail[r*sm72_tail_limit + begin++] = {4*j+a, v[a]};
                        v[a] = 0.0f;
                    }
                }
                x = make_float4(v[0],v[1],v[2],v[3]);
            }
            const int offset = (j/8*n + (r&~7))*8 + ((r%2)*8+j%8)*4 + r%8/2;
            out[offset] = sm72_pack4_rn(x, inv);
        }
    }
#endif
}

template<int Threads, int Iters>
static __global__ void __launch_bounds__(Threads) sm72_residual_pack(
        const float4 * __restrict__ src, unsigned * __restrict__ out, float * __restrict__ scale,
        sm72_tail_entry * __restrict__ tail, int * __restrict__ counts,
        int k, int n, int valid, float cutoff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int t = threadIdx.x, r = blockIdx.x;
    float4 values[Iters];
#pragma unroll
    for (int i = 0; i < Iters; ++i) {
        const int j = t + i*Threads;
        values[i] = r < valid && j < k/4 ? src[r*(k/4)+j] : make_float4(0,0,0,0);
    }
    sm72_pack_corrected<Threads>(values, out, scale, tail, counts, k, n, cutoff);
#endif
}

// Convert the existing COL32 view to adjacent rows for indexed columns.
// One warp of the epilogue reads 128 consecutive bytes per outlier.
static __global__ void sm72_residual_columns(const unsigned * __restrict__ src,
                                            unsigned * __restrict__ dst, int m) {
    __shared__ unsigned tile[32][9];
    const int t = threadIdx.x, row = blockIdx.x*32, group = blockIdx.y;
    tile[t/8][t%8] = src[(group*m + row)*8 + t];
    __syncthreads();
    const int c = t/8, i = (t%8)*4;
    const int shift = 8*(c%4);
    unsigned packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        packed |= ((tile[i+j][c/4] >> shift) & 255u) << (8*j);
    }
    dst[(group*32+c)*(m/4) + row/4 + t%8] = packed;
}

template<bool Grouped>
static __global__ void sm72_residual_output(
        const int * __restrict__ src, float4 * __restrict__ dst,
        const float2 * __restrict__ sg, const float * __restrict__ xg,
        const char4 * __restrict__ weights, const sm72_tail_entry * __restrict__ tail,
        const int * __restrict__ counts, int m, int valid, int stride) {
    int bx = blockIdx.x, by = blockIdx.y;
    if constexpr (Grouped) {
        // Schedule the four adjacent 8-token blocks for the same 128 channels
        // together. The caller rounds n to a multiple of 32, including the tail.
        const int q = (by%4)*gridDim.x + bx;
        bx = q/4;
        by = by/4*4 + q%4;
    }
    const int t = threadIdx.x, row = bx*128, token = by*8;
    // Four consecutive channels per lane. Use a stride of 33 words
    // for the grouped transpose so the warp reads a different bank in every lane.
    constexpr int width = Grouped ? 8 : 2;
    __shared__ int tile[256/width][4*width+1];
    __shared__ float4 scales[32];
    const int offset = ((token/32)*m + row + t/2)*32 + token%32 + (t%2)*4;
    const int4 x = *reinterpret_cast<const int4 *>(src + offset);
    const int s = (t%width)*4;
    tile[t/width][s]   = x.x;
    tile[t/width][s+1] = x.y;
    tile[t/width][s+2] = x.z;
    tile[t/width][s+3] = x.w;
    if constexpr (Grouped) {
        if (t < 128) reinterpret_cast<float *>(scales)[t] = sg[row+t].x;
    }
    __syncthreads();
    const int u = t/32, r = token + u, col = (t%32)*4;
    if (r >= valid) return;
    const int ne = counts[r];
    const float a = xg[r];
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = float(Grouped ? tile[col/4][j*8+u] : tile[col+j][u])*a;
    }
#pragma unroll 4
    for (int i = 0; i < ne; ++i) {
        const sm72_tail_entry e = tail[r*sm72_tail_limit + i];
        const char4 q = weights[e.index*(m/4) + (row+col)/4];
        v[0] = fmaf(float(q.x), e.value, v[0]);
        v[1] = fmaf(float(q.y), e.value, v[1]);
        v[2] = fmaf(float(q.z), e.value, v[2]);
        v[3] = fmaf(float(q.w), e.value, v[3]);
    }
    if constexpr (Grouped) {
        const float4 g = scales[col/4];
        v[0] *= g.x;
        v[1] *= g.y;
        v[2] *= g.z;
        v[3] *= g.w;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sg[row+col+j].x;
    }
    dst[r*(stride/4)+(row+col)/4] = make_float4(v[0],v[1],v[2],v[3]);
}

static __global__ void sm72_lt_output(const int * __restrict__ src, float * __restrict__ out,
        const float2 * __restrict__ sg, const float * __restrict__ xg,int m,int valid) {
    const int lane=threadIdx.x, w=threadIdx.y;
    const int r=blockIdx.x*32, token=blockIdx.y*32;
    __shared__ int tile[32][33];
#pragma unroll
    for(int j=0;j<32;j+=8) tile[w+j][lane]=src[token*m+(r+w+j)*32+lane];
    __syncthreads();
    const float sw=sg[r+lane].x;
#pragma unroll
    for(int j=0;j<32;j+=8) if (token+w+j<valid) out[(token+w+j)*m+r+lane]=float(tile[lane][w+j])*(sw*xg[token+w+j]);
}
static __global__ void sm72_lt_output_nt(const int * __restrict__ src, float * __restrict__ out,
        const float2 * __restrict__ sg, const float * __restrict__ xg,int m,int n,int valid) {
    const int token=blockIdx.y*8+threadIdx.y, r=blockIdx.x*32+threadIdx.x;
    if (token<valid) out[token*m+r]=float(src[(blockIdx.x*n+token)*32+threadIdx.x])*(sg[r].x*xg[token]);
}


// The two projections consume the same quantized activations. Apply the
// row and token factors before SiLU, then scatter a single F32 result.
static __global__ void sm72_lt_swiglu(const int * __restrict__ up,const int * __restrict__ gate,
        float * __restrict__ out, const float2 * __restrict__ ug, const float2 * __restrict__ gg,
        const float * __restrict__ xg,int m,int valid,int stride) {
    const int lane=threadIdx.x, warp=threadIdx.y;
    const int r=blockIdx.x*32, token=blockIdx.y*32;
    __shared__ float tile[32][33];
    const float sx=xg[token+lane];
#pragma unroll
    for (int j=0;j<32;j+=8) {
        const int row=r+warp+j;
        const int idx=token*m+row*32+lane;
        const float u=float(up[idx])*(ug[row].x*sx);
        const float g=float(gate[idx])*(gg[row].x*sx);
        tile[warp+j][lane]=u*ggml_cuda_op_silu_single(g);
    }
    __syncthreads();
#pragma unroll
    for (int j=0;j<32;j+=8) {
        const int t=token+warp+j;
        if (t<valid) out[t*stride+r+lane]=tile[lane][warp+j];
    }
}

// With 512 physical threads keep two independent partials per thread.
// This preserves the 1024-thread RMS tree while the same registers also
// have the four-vector order required by the sparse correction scan.
template<int N>
static __device__ __forceinline__ float sm72_rms_reduce(const float (&sum)[N], float * sums) {
    if constexpr (N == 1) {
        return block_reduce<block_reduce_method::SUM, 1024>(sum[0], sums);
    } else {
        static_assert(N == 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v = warp_reduce_sum(sum[j]);
            if (threadIdx.x % 32 == 0) {
                sums[threadIdx.x/32 + j*16] = v;
            }
        }
        __syncthreads();
        return warp_reduce_sum(sums[threadIdx.x%32]);
    }
}

// Keep the same sum order as the vectorized 1024-thread RMS kernel.
// The FP32 result remains available to every graph consumer. In parallel,
// produce one signed activation matrix in cuBLASLt COL4_4R2_8C layout.
template<bool Pair, bool Corrected = false, bool NormalizeOnly = false, bool PackPanel = false>
static __global__ void __launch_bounds__(Corrected ? 512 : 1024) sm72_rms_pack(
        const float4 * x, const float4 * mul, float4 * y, unsigned * __restrict__ codes,
        float * __restrict__ gains, int k, int n, int valid, float eps,
        const float4 * post_mul, const float4 * skip, float4 * residual, float next_eps, float cutoff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int r = blockIdx.x, tid = threadIdx.x;
    const int offset = r*(k/4);
    __shared__ float sums[32], maxima[32];
    constexpr int Threads = Corrected ? 512 : 1024;
    constexpr int Parts = 1024/Threads;
    float4 v[2*Parts] = {};
    float sum[Parts] = {};
#pragma unroll
    for (int j = 0; j < 2*Parts; ++j) {
        const int i = tid + j*Threads;
        if (r < valid && i < k/4) {
            const float4 f = x[offset+i];
            v[j] = f;
            sum[j%Parts] += f.x*f.x + f.y*f.y + f.z*f.z + f.w*f.w;
        }
    }
    float scale = rsqrtf(sm72_rms_reduce(sum, sums) / k + eps);
    if constexpr (Pair) {
        // Preserve the residual as a second live output. The next
        // normalization can read it directly from registers.
        float sq[Parts] = {};
#pragma unroll
        for (int j = 0; j < 2*Parts; ++j) {
            const int i = tid + j*Threads;
            if (r < valid && i < k/4) {
                const float4 a = post_mul[i], f = v[j], b = skip[offset+i];
                const float4 u = make_float4(scale*f.x*a.x + b.x, scale*f.y*a.y + b.y,
                                             scale*f.z*a.z + b.z, scale*f.w*a.w + b.w);
                residual[offset+i] = u;
                v[j] = u;
                sq[j%Parts] += u.x*u.x + u.y*u.y + u.z*u.z + u.w*u.w;
            }
        }
        __shared__ float squares[32];
        scale = rsqrtf(sm72_rms_reduce(sq, squares) / k + next_eps);
    }
    float top = 0.f;
#pragma unroll
    for (int j = 0; j < 2*Parts; ++j) {
        const int i = tid + j*Threads;
        if (r < valid && i < k/4) {
            const float4 a = mul[i], f = v[j];
            const float4 u = make_float4(scale*f.x*a.x, scale*f.y*a.y, scale*f.z*a.z, scale*f.w*a.w);
            y[offset+i] = u;
            v[j] = u;
            if constexpr (!Corrected && !NormalizeOnly) top = fmaxf(top, sm72_amax4(u));
        }
    }
    static_assert(!PackPanel || NormalizeOnly);
    if constexpr (NormalizeOnly) {
        static_assert(Pair && !Corrected);
        if constexpr (PackPanel) {
            // One 16-token panel. The 1024-thread reduction assigns
            // adjacent halves of a 256-element block to adjacent warps.
            // Only the odd warp's values have to cross the barrier.
            __shared__ float4 upper[2][16][32];
            const int lane = tid%32, pair = tid/64;
            if (tid & 32) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    upper[j][pair][lane] = v[j];
                }
            }
            __syncthreads();
            if (!(tid & 32)) {
                auto * out = reinterpret_cast<sm72_dense_inputs *>(codes);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int kb = j*16 + pair;
                    if (kb < k/256) {
                        sm72_pack_fragment<32>(v[j],upper[j][pair][lane],out[kb],r,lane);
                    }
                }
            }
        }
        return;
    }
    if constexpr (Corrected) {
        auto * entries = reinterpret_cast<sm72_tail_entry *>(gains+n);
        auto * counts = reinterpret_cast<int *>(entries+n*sm72_tail_limit);
        sm72_pack_corrected<Threads>(v, codes, gains, entries, counts, k, n, cutoff);
        return;
    }
    top = block_reduce<block_reduce_method::MAX, 1024>(top, maxima);
    const float inv = top ? __fdiv_rn(127.f, top) : 0.f;
    if (!tid) gains[r] = top*(1.f/127.f);
#pragma unroll
    for (int j = 0; j < 2*Parts; ++j) {
        const int i = tid + j*Threads;
        if (i < k/4) {
            const int pos = (i/8*n+(r&~7))*8+((r%2)*8+i%8)*4+(r%8/2);
            codes[pos] = r < valid ? sm72_pack4_rn(v[j], inv) : 0u;
        }
    }
#endif
}

static float sm72_tail_cutoff(int k) {
    static const int sigma = ggml_cuda_env_int("GGML_CUDA_SM72_LT8_SIGMA", 0);
    return sigma > 0 ? float(sigma) : k > 8192 ? 10.0f : 6.0f;
}

// Preserve the dense result for other readers and providers. Only a
// corrected projection can reuse the packed INT8 view.
static __global__ void __launch_bounds__(512) sm72_sigmoid_pack(
        const float4 * src, const float4 * gate, float4 * dst,
        unsigned * __restrict__ codes, float * __restrict__ gains,
        sm72_tail_entry * __restrict__ entries, int * __restrict__ counts,
        int k, int n, int valid, float cutoff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int r = blockIdx.x;
    float4 values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = threadIdx.x + i*512;
        float4 v = make_float4(0,0,0,0);
        if (r < valid && j < k/4) {
            const int p = r*(k/4) + j;
            const float4 a = src[p], g = gate[p];
            // Same sigmoid and FP32 product as unary_gated_op_kernel.
            v.x = (1.f/(1.f + expf(-g.x)))*a.x;
            v.y = (1.f/(1.f + expf(-g.y)))*a.y;
            v.z = (1.f/(1.f + expf(-g.z)))*a.z;
            v.w = (1.f/(1.f + expf(-g.w)))*a.w;
            dst[p] = v;
        }
        values[i] = v;
    }
    sm72_pack_corrected<512>(values, codes, gains, entries, counts, k, n, cutoff);
#endif
}

bool sm72_gate_can_pack(const ggml_backend_cuda_context & ctx, const ggml_tensor * x) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_SM72_LT8_GATE_PACK");
    const int policy = sm72_lt_policy();
    static const int mask = ggml_cuda_env_int("GGML_CUDA_SM72_LT8_OUTLIERS", 0);
    return enabled && (policy == 1 || policy == 2) && (mask & (x->ne[0] <= 4096 ? 2 : 4)) &&
           sm72_lt_min_rows() <= 2048 && sm72_imma_compiled(ggml_cuda_info().devices[ctx.device].cc) &&
           x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[0] >= 2048 && x->ne[0] <= 8192 && x->ne[0]%256 == 0;
}

bool sm72_sigmoid_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, ggml_tensor * dst) {
    if (!sm72_gate_can_pack(ctx, dst) || ctx.curr_stream_no != 0 ||
            (dst->src[0] != sig && dst->src[1] != sig) || sig->type != GGML_TYPE_F32 || dst->ne[1] < 17 ||
            dst->ne[1] < sm72_lt_min_rows() || dst->ne[1] > 2048) {
        return false;
    }
    auto * scratch = ggml_cuda_convert_scratch(dst);
    const auto * gate = sig->src[0];
    const auto * x = dst->src[dst->src[0] == sig ? 1 : 0];
    const int k = dst->ne[0], valid = dst->ne[1], n = GGML_PAD(valid, 32);
    if (!scratch || ggml_nbytes(scratch) < sm72_pack_bytes(k, n, sm72_tail_only) || x == sig ||
            gate->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(gate, dst) || !ggml_are_same_shape(x, dst) ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
            ((uintptr_t(gate->data)|uintptr_t(x->data)|uintptr_t(dst->data)|uintptr_t(scratch->data)) & 15)) {
        return false;
    }
    const int words = n*(k/4);
    auto * codes = static_cast<unsigned *>(scratch->data);
    auto * gains = reinterpret_cast<float *>(codes + words);
    auto * entries = reinterpret_cast<sm72_tail_entry *>(gains+n);
    auto * counts = reinterpret_cast<int *>(entries+n*sm72_tail_limit);
    sm72_sigmoid_pack<<<n,512,0,ctx.stream()>>>(
        static_cast<const float4 *>(x->data), static_cast<const float4 *>(gate->data),
        static_cast<float4 *>(dst->data), codes, gains, entries, counts, k, n, valid, sm72_tail_cutoff(k));
    CUDA_CHECK(cudaGetLastError());
    ggml_set_op_params_i32(scratch, sm72_pack_layout_param, sm72_tail_only);
    ctx.convert_scratch_set(scratch, valid, GGML_TYPE_I8);
    return true;
}

template<bool Pair>
static void sm72_launch_rms(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul,
                            ggml_tensor * dst, ggml_tensor * scratch, bool prefer_tail, float eps,
                            const float4 * post_mul = nullptr, const float4 * skip = nullptr,
                            float4 * residual = nullptr, float next_eps = 0.f) {
    const int k = x->ne[0], valid = x->ne[1], n = GGML_PAD(valid, 32);
    const bool corrected = prefer_tail && ggml_nbytes(scratch) >= sm72_pack_bytes(k, n, sm72_tail_only);
    const int words = n*(k/4);
    auto * codes = static_cast<unsigned *>(scratch->data);
    auto * gains = reinterpret_cast<float *>(codes + words);
    const auto * src = static_cast<const float4 *>(x->data);
    const auto * gain = static_cast<const float4 *>(mul->data);
    auto * out = static_cast<float4 *>(dst->data);
    if (corrected) {
        sm72_rms_pack<Pair, true><<<n,512,0,ctx.stream()>>>(src, gain, out, codes, gains, k, n, valid, eps,
                post_mul, skip, residual, next_eps, sm72_tail_cutoff(k));
    } else {
        sm72_rms_pack<Pair><<<n,1024,0,ctx.stream()>>>(src, gain, out, codes, gains, k, n, valid, eps,
                post_mul, skip, residual, next_eps, 0.f);
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_set_op_params_i32(scratch, sm72_pack_layout_param, corrected ? sm72_tail_only : sm72_ordinary_only);
    ctx.convert_scratch_set(scratch, valid, GGML_TYPE_I8);
}

// Use only properties shared by all batch sizes during allocation.
bool sm72_rms_can_pack(const ggml_backend_cuda_context & ctx, const ggml_tensor * x) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_SM72_RMS");
    const int policy = sm72_lt_policy();
    return enabled && (policy == 1 || policy == 2) && sm72_lt_min_rows() <= 2048 &&
           sm72_imma_compiled(ggml_cuda_info().devices[ctx.device].cc) &&
           x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[0] > 4096 && x->ne[0] <= 8192 && x->ne[0]%256 == 0;
}

static bool sm72_rms_valid(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul,
                           const ggml_tensor * dst, const ggml_tensor * scratch, bool verify = false) {
    const bool rows = verify ? x->ne[1] == 16 : x->ne[1] >= 17 && x->ne[1] >= sm72_lt_min_rows() && x->ne[1] <= 2048;
    if (!rows || !sm72_rms_can_pack(ctx, x) ||
        mul->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(x, dst) || !ggml_is_vector(mul) || mul->ne[0] != x->ne[0] ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(mul) || !ggml_is_contiguous(dst) ||
        ((uintptr_t(x->data)|uintptr_t(mul->data)|uintptr_t(dst->data)|uintptr_t(scratch->data)) & 15)) {
        return false;
    }
    const int k = x->ne[0], valid = x->ne[1], n = GGML_PAD(valid, 32);
    if (verify) {
        return ggml_nbytes(scratch) >= size_t(k/256)*sizeof(sm72_dense_inputs);
    }
    if (ggml_nbytes(scratch) < sm72_pack_bytes(k, n, sm72_ordinary_only)) {
        return false;
    }
    return true;
}

bool sm72_rms_sequence(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * weighted,
                       ggml_tensor * sum, ggml_tensor * pre, ggml_tensor * dst, bool prefer_tail) {
    static const int rms = ggml_cuda_env_int("GGML_CUDA_SM72_RMS", 0);
    const int mode = sum->ne[1] == 16 && sm72_dense_group() == 32 ? sm72_verify_rms_mode() : 0;
    if (rms != 2 || ctx.curr_stream_no != 0 || pre->src[0] != sum || weighted->src[0] != post ||
        sum->src[0] != weighted || dst->src[0] != pre || (!mode && sum->ne[1] < 17)) {
        return false;
    }
    auto * scratch = ggml_cuda_convert_scratch(dst);
    auto * x = post->src[0];
    auto * post_mul = weighted->src[1];
    auto * skip = sum->src[1];
    auto * mul = dst->src[1];
    if (!scratch || !sm72_rms_valid(ctx, x, mul, dst, scratch, mode != 0) ||
        !ggml_are_same_shape(skip, x) || !ggml_are_same_shape(sum, x) ||
        !ggml_is_vector(post_mul) || post_mul->ne[0] != x->ne[0] ||
        ggml_cuda_tensors_overlap(sum,dst)) {
        return false;
    }
    // The original two fusions have independent lifetimes. Allow a full
    // same-row alias only. Scratch must not overwrite an earlier input.
    for (auto * src : {x, skip, post_mul, mul, sum, dst}) {
        if (src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || (uintptr_t(src->data) & 15) ||
            ggml_cuda_tensors_overlap(scratch,src)) {
            return false;
        }
        for (auto * out : {sum, dst}) {
            if (ggml_cuda_tensors_overlap(src,out) && (out->data != src->data || !ggml_are_same_shape(src,out))) {
                return false;
            }
        }
    }
    if (mode) {
        // Preserve both FP32 outputs. A later consumer may still be on
        // the ordinary path. Publish only complete, initialized panels.
        const int k = x->ne[0], rows = x->ne[1];
        auto * out = static_cast<float4 *>(dst->data);
        auto launch = [&](auto fuse) {
            auto * codes = fuse.value ? static_cast<unsigned *>(scratch->data) : nullptr;
            sm72_rms_pack<true,false,true,decltype(fuse)::value><<<rows,1024,0,ctx.stream()>>>(
                static_cast<const float4 *>(x->data), static_cast<const float4 *>(mul->data), out,
                codes, nullptr, k, rows, rows, ggml_get_op_params_f32(post,0),
                static_cast<const float4 *>(post_mul->data), static_cast<const float4 *>(skip->data),
                static_cast<float4 *>(sum->data), ggml_get_op_params_f32(pre,0), 0.0f);
            CUDA_CHECK(cudaGetLastError());
        };
        if (mode == 3) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
        if (mode == 2) {
            sm72_dense_pack<32><<<dim3(k/256,4),dim3(32,4),0,ctx.stream()>>>(
                out,static_cast<sm72_dense_inputs *>(scratch->data),k/256,rows);
            CUDA_CHECK(cudaGetLastError());
        }
        if (mode >= 2) {
            ggml_set_op_params_i32(scratch, sm72_pack_layout_param, sm72_verify_panel_layout);
            ctx.convert_scratch_set(scratch, rows, GGML_TYPE_I8);
        }
        return true;
    }
    sm72_launch_rms<true>(ctx, x, mul, dst, scratch, prefer_tail, ggml_get_op_params_f32(post,0),
            static_cast<const float4 *>(post_mul->data), static_cast<const float4 *>(skip->data),
            static_cast<float4 *>(sum->data), ggml_get_op_params_f32(pre,0));
    return true;
}

bool sm72_lt_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul,
                  ggml_tensor * dst, ggml_tensor * scratch, float eps, bool prefer_tail) {
    if (!sm72_rms_valid(ctx, x, mul, dst, scratch)) {
        return false;
    }
    sm72_launch_rms<false>(ctx, x, mul, dst, scratch, prefer_tail, eps);
    return true;
}

template<int Words, bool Alternate>
static void sm72_lt_materialize(const ggml_tensor * w, cudaStream_t stream, float2 *& gain, unsigned *& data,
                                 unsigned * columns, int m) {
    const auto * weights = static_cast<const block_q4_K *>(w->data);
    const int k = w->ne[0];
    float2 * saved_gain = nullptr;
    unsigned * saved_data = nullptr;
    // COL32 data depends on the row stride. Never reinterpret a full cached
    // tensor as a packed prefix with a shorter leading dimension.
    const bool ready = !Alternate && m == w->ne[1] && sm72_lt_saved(w, stream, &saved_gain, &saved_data);
    if (saved_gain) gain = saved_gain;
    if (saved_data) data = saved_data;
    if constexpr (!Alternate && Words == 2) {
        if (sm72_resident_packed(w) && (!ready || !saved_data)) {
            if (!ready) {
                sm72_lt_weight_scale<true><<<m/4,dim3(32,4),0,stream>>>(weights,gain,k/256);
            }
            if (columns) {
                sm72_lt_weights<2,false,true,true><<<dim3(m/32,k/256),512,0,stream>>>(
                        weights,gain,data,k/256,m,columns);
            } else {
                sm72_lt_weights<2,false,false,true><<<dim3(m/8,k/256),128,0,stream>>>(
                        weights,gain,data,k/256,m);
            }
            return;
        }
    }
    if (!ready) {
        sm72_lt_weight_scale<false><<<m/4,dim3(32,4),0,stream>>>(weights,gain,k/256);
    }
    if constexpr (!Alternate && Words == 2) {
        if (columns && (!ready || !saved_data)) {
            sm72_lt_weights<Words,false,true><<<dim3(m/32,k/256),512,0,stream>>>(
                weights,gain,data,k/256,m,columns);
            return;
        }
    }
    if (!ready || !saved_data) {
        sm72_lt_weights<Words,Alternate><<<dim3(m/(4*Words),k/256),128,0,stream>>>(
            weights,gain,data,k/256,m);
    }
    if (columns) {
        sm72_residual_columns<<<dim3(m/32,k/32),256,0,stream>>>(data,columns,m);
    }
}

// Optional application-owned suffix of a fused SwiGLU projection.
// Phase 0 queries the number of rows without queueing work. Commit it
// only after selecting an IMMA algorithm, then join before consumption.
static thread_local sm72_split_cb sm72_swiglu_hook = nullptr;
extern "C" void sm72_swiglu_register(sm72_split_cb cb) {
    sm72_swiglu_hook = cb;
}

// The corrected dense projection has no gate. Preserve the output pitch
// while the GPU materializes and computes only the leading rows.
static thread_local sm72_split_cb sm72_projection_hook = nullptr;
extern "C" void sm72_projection_register(sm72_split_cb cb) {
    sm72_projection_hook = cb;
}

struct sm72_cached_input {
    unsigned * codes = nullptr;
    ggml_tensor * pending = nullptr; // publish both views after the first correction
};

static sm72_cached_input sm72_lt_input(const ggml_backend_cuda_context & ctx, const ggml_tensor * x,
                                       int k, int n, bool carry) {
    // Validate stream, evaluation and complete input shape before looking
    // through a zero-offset view to the producer's scratch.
    if (!ggml_cuda_convert_lookup(ctx, x, GGML_TYPE_I8)) {
        return {};
    }
    auto * scratch = ggml_cuda_convert_scratch(ggml_cuda_convert_producer(x));
    const int layout = ggml_get_op_params_i32(scratch, sm72_pack_layout_param);
    if (layout == sm72_tail_only) {
        // Ordinary and gated readers must repack from the live FP32 rows.
        if (!carry || ggml_nbytes(scratch) < sm72_pack_bytes(k, n, sm72_tail_only)) {
            return {};
        }
        return { static_cast<unsigned *>(scratch->data), nullptr };
    }
    if (layout != sm72_ordinary_only && layout != sm72_ordinary_and_tail) {
        return {};
    }
    if (ggml_nbytes(scratch) < sm72_pack_bytes(k, n, carry ? sm72_ordinary_and_tail : sm72_ordinary_only)) {
        return {};
    }
    auto * codes = static_cast<unsigned *>(scratch->data);
    if (carry) {
        codes += sm72_pack_bytes(k, n, sm72_ordinary_only)/sizeof(unsigned);
    }
    return { codes, carry && layout == sm72_ordinary_only ? scratch : nullptr };
}

static bool sm72_lt_corrected(int k, const ggml_tensor * y) {
    static const int mask = ggml_cuda_env_int("GGML_CUDA_SM72_LT8_OUTLIERS", 0);
    const int bucket = k > 8192 ? 1 : k <= 4096 ? 2 : 4;
    return (mask & bucket) && !(uintptr_t(y->data) & 15) && k >= 2048 && k <= 20480;
}

struct sm72_lt_plan {
    const int m, n, k;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulHeuristicResult_t choice{};
    bool supported = false;

    sm72_lt_plan(const sm72_lt_plan &) = delete;
    sm72_lt_plan(cublasLtHandle_t lt, int rows, int cols, int channels, bool alternate) :
        m(rows), n(cols), k(channels) {
        const int mr = alternate ? n : m, nr = alternate ? m : n;
        const auto trans=CUBLAS_OP_T;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32I,CUDA_R_32I));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&trans,sizeof trans));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a,CUDA_R_8I,mr,k,32*mr));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b,CUDA_R_8I,nr,k,32*nr));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c,CUDA_R_32I,mr,nr,32*mr));
        const auto col=CUBLASLT_ORDER_COL32, perm=CUBLASLT_ORDER_COL4_4R2_8C;
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(a,CUBLASLT_MATRIX_LAYOUT_ORDER,&col,sizeof col));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(b,CUBLASLT_MATRIX_LAYOUT_ORDER,&perm,sizeof perm));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(c,CUBLASLT_MATRIX_LAYOUT_ORDER,&col,sizeof col));
        cublasLtMatmulPreference_t pref;
        int count=0;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        const auto rc=cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,c,c,pref,1,&choice,&count);
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
        uint64_t flags=0;
        size_t got=0;
        if (!rc && count==1 && !choice.state && !choice.workspaceSize) {
            CUBLAS_CHECK(cublasLtMatmulAlgoCapGetAttribute(&choice.algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                                           &flags,sizeof(flags),&got));
        }
        if (!(flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA)) {
            return;
        }
        supported = true;
        // On long rectangular projections, changing CTA order can reuse
        // more of the weight panel while it is still in cache. Keep the
        // selected algorithm unless the alternate order is supported.
        static const bool reorder = ggml_cuda_env_flag("GGML_CUDA_SM72_SWIZZLE");
        if (!alternate && reorder && n >= 768 && m >= 4096 && k >= 4096 && (m >= 2*k || k >= 2*m)) {
            auto test = choice.algo;
            const uint32_t swizzle = 1;
            cublasLtMatmulHeuristicResult_t checked{};
            if (cublasLtMatmulAlgoConfigSetAttribute(&test, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                                                     &swizzle, sizeof(swizzle)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoCheck(lt, op, a, b, c, c, &test, &checked) == CUBLAS_STATUS_SUCCESS &&
                checked.state == CUBLAS_STATUS_SUCCESS && checked.workspaceSize == 0) {
                choice.algo = test;
            }
        }
    }

    ~sm72_lt_plan() {
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a));
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b));
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(c));
        CUBLAS_CHECK(cublasLtMatmulDescDestroy(op));
    }
};

#if defined(GGML_CUDA_SM72_PROVIDER)
static thread_local const sm72_provider_plans * sm72_active_plans = nullptr;

sm72_provider_plans::sm72_provider_plans(ggml_backend_cuda_context & ctx) : owner(ctx) {}

sm72_provider_plans::~sm72_provider_plans() {
    if (sm72_active_plans == this) {
        sm72_active_plans = nullptr;
    }
}

bool sm72_provider_plans::prepare(int m, int n, int k) {
    GGML_ASSERT(!sm72_active_plans);
    if (find(owner, m, n, k)) {
        return true;
    }
    auto plan = std::make_unique<sm72_lt_plan>(owner.cublaslt_handle(), m, n, k, false);
    if (!plan->supported) {
        return false;
    }
    plans.push_back(std::move(plan));
    return true;
}

void sm72_provider_plans::activate() {
    GGML_ASSERT(!sm72_active_plans && !plans.empty());
    sm72_active_plans = this;
}

const sm72_lt_plan * sm72_provider_plans::find(const ggml_backend_cuda_context & ctx, int m, int n, int k) const {
    if (&owner == &ctx) {
        for (const auto & p : plans) {
            if (p->m == m && p->n == n && p->k == k) {
                return p.get();
            }
        }
    }
    return nullptr;
}
#endif

template<bool Alternate,int Words>
static bool sm72_lt_run(ggml_backend_cuda_context & ctx,const ggml_tensor * w,const ggml_tensor * x,ggml_tensor * y, const ggml_tensor * gate=nullptr) {
    const int k=w->ne[0],stride=w->ne[1],valid=x->ne[1],n=((valid+31)/32)*32;
    const bool carry = !Alternate && !gate && sm72_lt_corrected(k, y);
    auto hook = !Alternate && ggml_cuda_info().devices[ctx.device].cc == 720 ?
            (gate ? sm72_swiglu_hook : carry && ggml_is_contiguous(y) ? sm72_projection_hook : nullptr) : nullptr;
    if (hook && !sm72_can_submit(ctx.stream())) {
        hook = nullptr;
    }
    const int side = hook ? hook(ctx.stream(), SM72_SPLIT_QUERY, w, gate, x, y) : 0;
    // A complete independent projection may have been issued from an
    // earlier branch sharing the same input. Let the provider join the
    // result here, without constructing a zero-row cuBLASLt matrix.
    if (hook && !gate && side > 0 && side == stride) {
        cudaStream_t stream = ctx.stream();
        GGML_ASSERT(hook(stream, SM72_SPLIT_SUBMIT, w, gate, x, y) == side);
        GGML_ASSERT(hook(stream, SM72_SPLIT_JOIN, w, gate, x, y) == side);
        return true;
    }
    GGML_ASSERT(side >= 0 && side < stride && side % 128 == 0);
    const int m = stride - side;
    const cublasLtHandle_t lt = ctx.cublaslt_handle();
#if defined(GGML_CUDA_SM72_PROVIDER)
    std::optional<sm72_lt_plan> local;
    const auto * prepared = !Alternate && hook && sm72_active_plans ? sm72_active_plans->find(ctx, m, n, k) : nullptr;
    GGML_ASSERT(!side || !sm72_active_plans || prepared);
    const auto & plan = prepared ? *prepared : local.emplace(lt, m, n, k, Alternate);
#else
    const sm72_lt_plan plan(lt, m, n, k, Alternate);
#endif
    if (plan.supported) {
        const auto op = plan.op;
        const auto a = plan.a, b = plan.b, c = plan.c;
        const auto & choice = plan.choice;
        cudaStream_t stream=ctx.stream();
        if (hook) GGML_ASSERT(hook(stream, SM72_SPLIT_SUBMIT, w, gate, x, y) == side);
        ggml_cuda_pool_alloc<float2> wg(ctx.pool(),m);
        const auto cache = Alternate ? sm72_cached_input{} : sm72_lt_input(ctx, x, k, n, carry);
        auto * packed = cache.codes;
        ggml_cuda_pool_alloc<float> xg(ctx.pool());
        const float * gains = packed ? reinterpret_cast<const float *>(packed + n*(k/4)) : xg.alloc(n);
        ggml_cuda_pool_alloc<unsigned> wt(ctx.pool(), m*(k/4)), xt(ctx.pool());
        const unsigned * input = packed ? packed : xt.alloc(n*(k/4));
        ggml_cuda_pool_alloc<int> z(ctx.pool(),m*n);
        float2 * up_gain = wg.get();
        unsigned * up_data = wt.get();
        ggml_cuda_pool_alloc<unsigned> extra(ctx.pool());
        ggml_cuda_pool_alloc<sm72_tail_entry> residual(ctx.pool());
        ggml_cuda_pool_alloc<int> counts(ctx.pool());
        unsigned * columns = carry ? extra.alloc(m*(k/4)) : nullptr;
        sm72_lt_materialize<Words,Alternate>(w, stream, up_gain, up_data, columns, m);
        sm72_tail_entry * entries = nullptr;
        int * sizes = nullptr;
        if (carry) {
            const float cutoff = sm72_tail_cutoff(k);
            const auto * activations = static_cast<const float4 *>(x->data);
            auto * codes = packed ? packed : xt.get();
            auto * scale = packed ? reinterpret_cast<float *>(packed + n*(k/4)) : xg.get();
            entries = packed ? reinterpret_cast<sm72_tail_entry *>(scale+n) : residual.alloc(n*sm72_tail_limit);
            sizes = packed ? reinterpret_cast<int *>(entries+n*sm72_tail_limit) : counts.alloc(n);
            if (!packed || cache.pending) {
                if (k <= 8192) {
                    sm72_residual_pack<512,4><<<n,512,0,stream>>>(
                        activations,codes,scale,entries,sizes,k,n,valid,cutoff);
                } else {
                    sm72_residual_pack<1024,5><<<n,1024,0,stream>>>(
                        activations,codes,scale,entries,sizes,k,n,valid,cutoff);
                }
                if (cache.pending) {
                    ggml_set_op_params_i32(cache.pending, sm72_pack_layout_param, sm72_ordinary_and_tail);
                }
            }
        } else if (!packed) {
            const auto * activations=static_cast<const float4 *>(x->data);
            if (Alternate || k<2048 || k>20480) {
                sm72_lt_inputs<Alternate><<<n,256,0,stream>>>(activations,xt.get(),xg.get(),k,n,valid);
            } else if (k<=8192) {
                sm72_lt_quad<256,8><<<n/4,256,0,stream>>>(
                    activations,reinterpret_cast<uint4 *>(xt.get()),xg.get(),k,n,valid);
            } else {
                sm72_lt_cache<1024,5><<<n,1024,0,stream>>>(activations,xt.get(),xg.get(),k,n,valid);
            }
        }
        const int one=1,zero=0;
        CUBLAS_CHECK(cublasLtMatmul(lt,op,&one,Alternate?input:up_data,a,Alternate?up_data:input,b,
                                    &zero,z.get(),c,z.get(),c,&choice.algo,nullptr,0,stream));
        if (gate) {
            ggml_cuda_pool_alloc<float2> gg(ctx.pool(),m);
            ggml_cuda_pool_alloc<int> gz(ctx.pool(),m*n);
            float2 * gate_gain = gg.get();
            unsigned * gate_data = wt.get();
            sm72_lt_materialize<Words,false>(gate, stream, gate_gain, gate_data, nullptr, m);
            CUBLAS_CHECK(cublasLtMatmul(lt,op,&one,gate_data,a,input,b,&zero,
                                        gz.get(),c,gz.get(),c,&choice.algo,nullptr,0,stream));
            sm72_lt_swiglu<<<dim3(m/32,n/32),dim3(32,8),0,stream>>>(
                z.get(),gz.get(),static_cast<float *>(y->data),up_gain,gate_gain,gains,m,valid,stride);
        } else if (carry) {
            static const bool group_tiles = ggml_cuda_env_flag("GGML_CUDA_SM72_LT8_EPILOGUE");
            const auto output = group_tiles ? sm72_residual_output<true> : sm72_residual_output<false>;
            output<<<dim3(m/128,n/8),256,0,stream>>>(
                z.get(),static_cast<float4 *>(y->data),up_gain,gains,
                reinterpret_cast<const char4 *>(extra.get()),entries,sizes,m,valid,stride);
        } else if constexpr (Alternate) {
            sm72_lt_output_nt<<<dim3(m/32,n/8),dim3(32,8),0,stream>>>(
                z.get(),static_cast<float *>(y->data),up_gain,gains,m,n,valid);
        } else {
            sm72_lt_output<<<dim3(m/32,n/32),dim3(32,8),0,stream>>>(
                z.get(),static_cast<float *>(y->data),up_gain,gains,m,valid);
        }
        CUDA_CHECK(cudaGetLastError());
        if (hook) GGML_ASSERT(hook(stream, SM72_SPLIT_JOIN, w, gate, x, y) == side);
    }
    return plan.supported;
}

static bool sm72_lt_supports(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, int cc, int policy) {
    static const int mask = ggml_cuda_env_int("GGML_CUDA_SM72_LT8_USE", 7);
    const int cut = sm72_lt_min_rows();
    if (!policy || !sm72_imma_compiled(cc) || w->type!=GGML_TYPE_Q4_K || x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(y) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        ((uintptr_t(w->data)|uintptr_t(x->data))&15) || w->ne[0]%256 || w->ne[1]%128 ||
        w->ne[0]>65536 || w->ne[1]>65536 || w->ne[0]*w->ne[1]>(1<<29) ||
        x->ne[1]<cut || x->ne[1]>2048 ||
        ggml_get_src_scale(y,0) || ggml_get_src_scale(y,1)) return false;
    if (!(mask & (w->ne[1]>=2*w->ne[0] ? 1 : w->ne[0]>=2*w->ne[1] ? 2 : 4))) return false;
    return true;
}

static bool sm72_try_lt(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                         ggml_tensor * y,int cc, const ggml_tensor * gate=nullptr, ggml_tensor * glu=nullptr) {
    const int policy = sm72_lt_policy();
    if (!sm72_lt_supports(w, x, y, cc, policy)) return false;
    if (gate && policy!=1 && policy!=2) return false;
    auto * dst=glu ? glu : y;
    switch(policy) {
        case 1: return sm72_lt_run<false,1>(ctx,w,x,dst,gate);
        case 2: return sm72_lt_run<false,2>(ctx,w,x,dst,gate);
        case 3: return sm72_lt_run<true,1>(ctx,w,x,dst,gate);
        case 4: return sm72_lt_run<true,2>(ctx,w,x,dst,gate);
        default:return false;
    }
}

static bool sm72_dense_pair_supported(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT ||
        glu->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) ||
        glu->src[0] != gate || glu->src[1] != up || gate->src[1] != up->src[1] ||
        gate->src[0]->type != GGML_TYPE_Q4_K || uintptr_t(gate->src[0]->data)%16 ||
        !ggml_are_same_shape(gate->src[0], up->src[0]) || !ggml_are_same_shape(up, glu) ||
        !ggml_is_contiguous(gate->src[0]) || ggml_get_src_scale(gate, 0) || ggml_get_src_scale(gate, 1)) {
        return false;
    }
    return true;
}

// Reuse one group-32 activation pack for sibling projections. Only the
// final GLU tensor is live outside the fused graph. Use it as the up
// projection's destination, then finish the elementwise product in place.
bool sm72_verify_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
                      const ggml_tensor * gate, ggml_tensor * glu) {
    if (!sm72_dense_pair_supported(up, gate, glu)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const auto * x = up->src[1];
    const auto * a = up->src[0];
    const auto * b = gate->src[0];
    const bool single = sm72_direct_imma(x->ne[1]);
    static const bool paired = ggml_cuda_env_flag("GGML_CUDA_SM72_VERIFY_PAIR");
    if ((!single && x->ne[1] < 4) || (x->ne[1] > 16 && (!paired || !sm72_wide_verify(x->ne[1]))) ||
        sm72_dense_group() != 32 ||
        !sm72_dense_supported(a, x, up, cc, single) || !sm72_dense_supported(b, x, gate, cc, single) ||
        !sm72_resident_supported(up, cc) || !sm72_resident_supported(gate, cc) ||
        !sm72_resident_packed(a) || !sm72_resident_packed(b)) {
        return false;
    }

    const int blocks = int(a->ne[0]/256);
    const int m = int(a->ne[1]);
    const int n = int(x->ne[1]);
    auto * dst = static_cast<float *>(glu->data);
    const auto stream = ctx.stream();
    const int tiles = (n+15)/16;
    ggml_cuda_pool_alloc<sm72_dense_inputs> tmp(ctx.pool());
    const auto * panel = sm72_verify_panel(ctx, x);
    if (!panel) {
        auto * data = tmp.alloc(blocks*tiles);
        sm72_dense_pack<32><<<dim3(blocks, 4*tiles), dim3(32, 4), 0, stream>>>(
            static_cast<const float4 *>(x->data), data, blocks, n);
        panel = data;
    }
    if (paired && sm72_verify_n8<true>(static_cast<const uint4 *>(a->data), static_cast<const uint4 *>(b->data),
                                      panel, dst, blocks, m, n, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (sm72_wide_verify(n) == 2) {
        sm72_verify_multi<true>(static_cast<const uint4 *>(a->data), static_cast<const uint4 *>(b->data),
                                panel, dst, blocks, m, n, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (n > 16) {
        sm72_pair_q4<2, 6, 0, false, true><<<dim3(m/32,tiles), dim3(32,2), 0, stream>>>(
            static_cast<const uint4 *>(a->data), static_cast<const uint4 *>(b->data), panel, dst, blocks, m, n);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (single) {
        sm72_pair_q4<2, 6, 0, true><<<m/32, dim3(32, 2), 0, stream>>>(
            static_cast<const uint4 *>(a->data), static_cast<const uint4 *>(b->data), panel, dst, blocks, m, n);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (paired) {
        // Both tables use the same tile geometry. One warp keeps the
        // two 16x16 accumulators live and stores only the final product.
        sm72_pair_q4<2, 6, 0><<<m/32, dim3(32, 2), 0, stream>>>(
            static_cast<const uint4 *>(a->data), static_cast<const uint4 *>(b->data), panel, dst, blocks, m, n);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    sm72_tile_q4<4, 5, 15, 1, 1, 0, -1><<<m/64, dim3(32, 4), 0, stream>>>(
        static_cast<const block_q4_K *>(a->data), static_cast<const uint4 *>(a->data), panel, dst, blocks, m, n);
    sm72_tile_q4<4, 5, 15, 1, 1, 0, -1, true><<<m/64, dim3(32, 4), 0, stream>>>(
        static_cast<const block_q4_K *>(b->data), static_cast<const uint4 *>(b->data), panel, dst, blocks, m, n);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool sm72_lt_pair_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_SM72_LT8_GLU");
    return enabled;
}

#if defined(GGML_CUDA_SM72_PROVIDER)
bool sm72_provider_can_split(const ggml_tensor * mm, const ggml_tensor * gate, const ggml_tensor * glu) {
    const auto * w = mm->src[0];
    const auto * x = mm->src[1];
    const int cc = ggml_cuda_info().devices[0].cc;
    const int policy = sm72_lt_policy();
    if ((policy != 1 && policy != 2) || !sm72_lt_supports(w, x, mm, cc, policy)) {
        return false;
    }
    if (gate) {
        return sm72_lt_pair_enabled() && glu && glu->data && !(uintptr_t(glu->data) & 15) &&
               sm72_dense_pair_supported(mm, gate, glu);
    }
    // A non-fused projection reaches the provider only on the corrected
    // path and only if an earlier narrow kernel does not claim it.
    return sm72_lt_corrected(w->ne[0], mm) && !sm72_dense_supported(w, x, mm, cc) &&
           !ggml_cuda_op_mul_mat_use_fwht(mm);
}
#endif

bool sm72_lt_pair(ggml_backend_cuda_context & ctx, ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    return sm72_lt_pair_enabled() && sm72_dense_pair_supported(up, gate, glu) &&
           sm72_try_lt(ctx, up->src[0], up->src[1], up, ggml_cuda_info().devices[ctx.device].cc, gate->src[0], glu);
}
#endif

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (sm72_try_bf(ctx,src0,src1,dst,cc)) return false;
    if (sm72_try_dense_imma(ctx,src0,src1,dst,cc)) return false;
#if CUDART_VERSION >= 11080
    if (sm72_try_lt(ctx,src0,src1,dst,cc)) return false;
    // cuBLASLt is allowed to decline an eligible shape. Unpack just that
    // matrix on the same stream so all following paths see canonical Q4_K.
    ggml_cuda_pool_alloc<unsigned char> scratch(ctx.pool());
    ggml_tensor plain;
    if (ne11>3 && src0->type == GGML_TYPE_Q4_K && sm72_resident_packed(src0)) {
        plain = *src0;
        plain.data = scratch.alloc(ggml_nbytes(src0));
        plain.view_src = const_cast<ggml_tensor *>(src0);
        sm72_resident_export(src0, plain.data, ctx.stream());
        src0 = &plain;
    }
#endif
#endif
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}
