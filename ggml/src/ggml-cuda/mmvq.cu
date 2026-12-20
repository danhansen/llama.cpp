#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-env.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "sm72-dense.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        // The five- and six-row verification kernels are in MMVQ.
        // Xavier falls through to the Pascal thresholds otherwise.
        if (cc == 720 && (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K)) {
            return 6;
        }
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == 720
    if constexpr (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K) return 6;
    return get_mmvq_mmid_max_batch_pascal_older(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// ggml combines two partial dot products per lane for K=2048. Preserve
// the individual warp accumulators and their subsequent plain adds. Without
// these intrinsics ptxas can contract the first product with a later sum.
static __device__ __forceinline__ float sm72_q8_add(const block_q8_0 & w,
        const block_q8_1 & y, int part, float acc) {
    int prod = ggml_cuda_dp4a(get_int_b2(w.qs, part), get_int_b4(y.qs, part), 0);
    prod = ggml_cuda_dp4a(get_int_b2(w.qs, part + 1), get_int_b4(y.qs, part + 1), prod);
    const float d = __fmul_rn(__half2float(w.d), __half2float(__low2half(y.ds)));
    return __fmaf_rn(d, float(prod), acc);
}

// Xavier, batch one. Compute a row in a single warp, without the four-warp
// staging buffer and barrier. Retain the order of the upstream partial sums.
template <int K>
static __global__ void sm72_q8_dense(const block_q8_0 * __restrict__ w,
        const block_q8_1 * __restrict__ y, float * __restrict__ dst, int stride_row) {
    static_assert(K == 256 || K == 512 || K == 2048);
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int part = (threadIdx.x % 4) * 2;
    w += size_t(row) * stride_row;
    float result = 0.f;
#pragma unroll
    for (int r = 0; r < (K < 1024 ? K / 256 : 4); ++r) {
        const int k = threadIdx.x / 4 + r * 8;
        float dot = sm72_q8_add(w[k], y[k], part, 0.f);
        if constexpr (K == 2048) {
            dot = sm72_q8_add(w[k + 32], y[k + 32], part, dot);
        }
        result = __fadd_rn(result, dot);
    }
    result = warp_reduce_sum<32, true>(result);
    if (threadIdx.x == 0) {
        dst[row] = result;
    }
}

static bool sm72_four() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_SM72_FOUR", 1) != 0;
    return enabled;
}

// Two to four columns for the target's verification pass. Read each
// quantized Q8 weight once and keep the baseline warp partials in
// the same addition order as mul_mat_vec_q. Match the FMA boundaries too.
template<int K, int N>
static __global__ void sm72_q8_verify(const block_q8_0 * __restrict__ w,
        const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        int stride_row, int stride_y, int stride_dst) {
    static_assert((K == 512 || K == 256) && (N >= 2 && N <= 6));
    const int row = blockIdx.x * 4 + threadIdx.y;
    w += size_t(row) * stride_row;
    const int part = (threadIdx.x % 4) * 2;
    float result[N] = {};
#pragma unroll
    for (int r = 0; r < K / 256; ++r) {
        const int k = threadIdx.x / 4 + r * 8;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const block_q8_1 * col = y + j*stride_y;
            float dot = sm72_q8_add(w[k], col[k], part, 0.f);
            result[j] = __fadd_rn(result[j], dot);
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float dot = warp_reduce_sum<32, true>(result[j]);
        if (threadIdx.x == 0) dst[row + j*stride_dst] = dot;
    }
}

// Read Q8_0 as pairs. Two 34-byte blocks start at a 4-byte boundary.
// Within a pair, the 8 signed bytes for one DP4A pair start at byte
// 2 + 8*p or byte 36 + 8*p. Even the last lane stays in these 68 bytes.
struct sm72_w8 {
    int lo, hi;
    float d;
};
static __device__ __forceinline__ sm72_w8 sm72_q8_pair(
        const block_q8_0 * __restrict__ w, int k, int part) {
    static_assert(sizeof(block_q8_0) == 34);
    const unsigned * p = (const unsigned *)(w + (k & ~1)) + (k&1)*8 + part;
    const unsigned mask = (k & 1) ? 0x7654u : 0x5432u;
    const unsigned a=p[0], b=p[1], c=p[2];
    return {int(__byte_perm(a,b,mask)),int(__byte_perm(b,c,mask)),__half2float(w[k].d)};
}

// Rearrange quantized activations once. One lane then needs two aligned
// vector reads for all three Q8_1 vectors, including their original scales.
// The model weights, KV cache and persistent tensor formats are unchanged.
template<int N>
static __global__ void sm72_pack_verify(const block_q8_1 * __restrict__ y,
        int4 * __restrict__ packed, int stride_y) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int k = i/4, p = (i%4)*2;
    const int size = gridDim.x*blockDim.x;
    const block_q8_1 &a = y[k];
    const int a0=get_int_b4(a.qs,p), a1=get_int_b4(a.qs,p+1);
    if constexpr (N == 1) {
        packed[i]=make_int4(a0,a1,__float_as_int(__half2float(__low2half(a.ds))),0);
    } else {
        const block_q8_1 &b = y[stride_y+k];
        packed[i]=make_int4(a0,a1,get_int_b4(b.qs,p),get_int_b4(b.qs,p+1));
        int4 last=make_int4(0,0,int(__half_as_ushort(__low2half(a.ds))) |
                            (int(__half_as_ushort(__low2half(b.ds)))<<16),0);
        if constexpr (N>=3) {
            const block_q8_1 &c = y[2*stride_y+k];
            last.x=get_int_b4(c.qs,p);
            last.y=get_int_b4(c.qs,p+1);
            last.w=__float_as_int(__half2float(__low2half(c.ds)));
        }
        if constexpr (N>=4) {
            const block_q8_1 &d = y[3*stride_y+k];
            if constexpr (N>=5) {
                const block_q8_1 &e=y[4*stride_y+k];
                packed[size*2+i]=make_int4(get_int_b4(d.qs,p),get_int_b4(d.qs,p+1),
                                           get_int_b4(e.qs,p),get_int_b4(e.qs,p+1));
                int4 extra=make_int4(0,0,int(__half_as_ushort(__low2half(d.ds))) |
                                      (int(__half_as_ushort(__low2half(e.ds)))<<16),0);
                if constexpr (N==6) {
                    const block_q8_1 &f=y[5*stride_y+k];
                    extra.x=get_int_b4(f.qs,p);
                    extra.y=get_int_b4(f.qs,p+1);
                    extra.w=__float_as_int(__low2float(f.ds));
                }
                packed[size*3+i]=extra;
            } else {
                packed[size*2+i]=make_int4(get_int_b4(d.qs,p),get_int_b4(d.qs,p+1),
                                           __float_as_int(__low2float(d.ds)),0);
            }
        }
        packed[size+i]=last;
    }
}

// Each warp emulates the four original partial sums in their original
// order. Reuse both inputs when the warp processes two consecutive rows.
template<int K, int N, int Rows, bool Packed>
static __global__ void __launch_bounds__(128,6) sm72_wide_verify(
        const block_q8_0 * __restrict__ w, const void * __restrict__ data,
        float * __restrict__ dst, int stride_y, int stride_out) {
    static_assert(K == 2048);
    const int row = (blockIdx.x*4+threadIdx.y)*Rows;
    w += size_t(row)*(K/32);
    const int part=(threadIdx.x%4)*2;
    // The SM72 MMVQ parameter table halves the number of partials
    // above four columns. Match the original K order and FMA boundaries.
    constexpr int Partial=N>4 ? 2 : 4;
    float result[Rows][N]={};
#pragma unroll
    for (int r=0; r<Partial; ++r) {
        float acc[Rows][N]={};
#pragma unroll
        for (int s=0; s<K/(256*Partial); ++s) {
            const int k=threadIdx.x/4 + r*8 + s*8*Partial;
            sm72_w8 v[N];
            if constexpr (Packed) {
                const int i=threadIdx.x+r*32+s*32*Partial;
                const int4 * y=(const int4 *) data;
                const int4 a = y[i];
                if constexpr (N==1) {
                    v[0]={a.x,a.y,__int_as_float(a.z)};
                } else {
                    const int4 b = y[K/8+i];
                    const float da=__half2float(__ushort_as_half((unsigned short)b.z));
                    const float db=__half2float(__ushort_as_half((unsigned short)(unsigned(b.z)>>16)));
                    v[0]={a.x,a.y,da};
                    v[1]={a.z,a.w,db};
                    if constexpr (N>=3) v[2]={b.x,b.y,__int_as_float(b.w)};
                    if constexpr (N>=4) {
                        const int4 c=y[K/4+i];
                        if constexpr (N>=5) {
                            const int4 d=y[3*K/8+i];
                            v[3]={c.x,c.y,__half2float(__ushort_as_half((unsigned short)d.z))};
                            v[4]={c.z,c.w,__half2float(__ushort_as_half((unsigned short)(unsigned(d.z)>>16)))};
                            if constexpr (N==6) v[5]={d.x,d.y,__int_as_float(d.w)};
                        } else {
                            v[3]={c.x,c.y,__int_as_float(c.z)};
                        }
                    }
                }
            } else {
#pragma unroll
                for (int j=0; j<N; ++j) {
                    const block_q8_1 & y = ((const block_q8_1 *)data)[j*stride_y+k];
                    v[j]={get_int_b4(y.qs,part),get_int_b4(y.qs,part+1),__half2float(__low2half(y.ds))};
                }
            }
#pragma unroll
            for (int h=0; h<Rows; ++h) {
                sm72_w8 a = sm72_q8_pair(w+h*(K/32),k,part);
#pragma unroll
                for (int j=0; j<N; ++j) {
                    int dot=ggml_cuda_dp4a(a.lo,v[j].lo,0);
                    dot=ggml_cuda_dp4a(a.hi,v[j].hi,dot);
                    acc[h][j]=__fmaf_rn(__fmul_rn(a.d,v[j].d),float(dot),acc[h][j]);
                }
            }
        }
#pragma unroll
        for (int h=0; h<Rows; ++h) {
#pragma unroll
            for (int j=0; j<N; ++j) result[h][j]=__fadd_rn(result[h][j],acc[h][j]);
        }
    }
#pragma unroll
    for (int h=0; h<Rows; ++h) {
#pragma unroll
        for (int j=0; j<N; ++j) {
            float dot=warp_reduce_sum<32,true>(result[h][j]);
            if (threadIdx.x==0) dst[row+h+j*stride_out]=dot;
        }
    }
}

// Two Q6_K superblocks per row, one half-warp per superblock.
static __global__ void sm72_q6_down(const block_q6_K * __restrict__ w,
        const block_q8_1 * __restrict__ y, const int32_t * __restrict__ ids,
        float * __restrict__ dst, int stride_row, int stride_x, int stride_y, int stride_dst) {
    static_assert(QI6_K / VDR_Q6_K_Q8_1_MMVQ == 16 && QK_K == 256);
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int id = ids[blockIdx.y];
    float value = 0.f;
    if (id >= 0) {
        const int k = threadIdx.x / 16;
        const int part = (threadIdx.x % 16) * 2;
        w += size_t(id) * stride_x + size_t(row) * stride_row;
        y += blockIdx.y * stride_y + k * 8;
        value = warp_reduce_sum<32, true>(vec_dot_q6_K_q8_1(w, y, k, part));
    }
    if (threadIdx.x == 0) {
        dst[blockIdx.y * stride_dst + row] = value;
    }
}

// Qwen4 routed SwiGLU. Each lane computes two subgroups of the two-warp
// baseline. Up and gate share the same quantized activation. Only use this
// path for exactly eight routes, one input vector and no bias or scales.
template <ggml_type type>
static __device__ __forceinline__ float sm72_dot(const void * w,
        const block_q8_1 * y, int base, int k, int part) {
    if constexpr (type == GGML_TYPE_Q5_K) {
        return vec_dot_q5_K_q8_1(w, y + k * 8, base + k, part);
    } else {
        return vec_dot_q6_K_q8_1(w, y + k * 8, base + k, part);
    }
}


// A Q6_K coefficient is unsigned with a bias of 32. Compute the
// correction for eight Q8_1 samples once, instead of per output row.
static __global__ void sm72_q6_prepare(const block_q8_1 * __restrict__ y,
        int4 * __restrict__ data) {
    const int i=blockIdx.x*128+threadIdx.x;
    const int p=(i%4)*2;
    const block_q8_1 &b=y[i/4];
    const int a=get_int_b4(b.qs,p), c=get_int_b4(b.qs,p+1);
    int offset=ggml_cuda_dp4a(0xe0e0e0e0,a,0);
    offset=ggml_cuda_dp4a(0xe0e0e0e0,c,offset);
    data[i]=make_int4(a,c,offset,__float_as_int(__low2float(b.ds)));
}

// Q6_K blocks are 210 bytes each. Even blocks start on word boundaries,
// odd blocks start two bytes into a word. No read crosses a block pair.
struct sm72_q6_parts {
    int a0, a1, b0, b1, sa, sb;
    float d;
};
static __device__ __forceinline__ sm72_q6_parts sm72_q6_read(
        const block_q6_K * __restrict__ row, int k, int part) {
    static_assert(sizeof(block_q6_K)==210);
    const unsigned *p=(const unsigned *)(row+(k&~1))+(k&1)*52;
    const unsigned perm=(k&1) ? 0x5432u : 0x3210u;
    const unsigned *lo=p+part, *hi=p+32+(part/16)*8+(part%8);
    const unsigned u0=__byte_perm(lo[0],lo[1],perm), u1=__byte_perm(lo[1],lo[2],perm);
    const unsigned shift=((part/8)%2)*2;
    const unsigned v0=__byte_perm(hi[0],hi[1],perm)>>shift;
    const unsigned v1=__byte_perm(hi[1],hi[2],perm)>>shift;
    const int so=(part/16)*8+(part%16)/4;
    return {
        int((u0&0x0f0f0f0fu)|((v0<<4)&0x30303030u)),
        int((u1&0x0f0f0f0fu)|((v1<<4)&0x30303030u)),
        int(((u0>>4)&0x0f0f0f0fu)|(v0&0x30303030u)),
        int(((u1>>4)&0x0f0f0f0fu)|(v1&0x30303030u)),
        row[k].scales[so],row[k].scales[so+4],__half2float(row[k].d)
    };
}
static __device__ __forceinline__ float sm72_q6_madd(
        const sm72_q6_parts &w, const int4 &a, const int4 &b, float value) {
    int x=ggml_cuda_dp4a(w.a0,a.x,a.z);
    x=ggml_cuda_dp4a(w.a1,a.y,x);
    int y=ggml_cuda_dp4a(w.b0,b.x,b.z);
    y=ggml_cuda_dp4a(w.b1,b.y,y);
    float first=__fmul_rn(__int_as_float(a.w),float(x*w.sa));
    float both=__fmaf_rn(__int_as_float(b.w),float(y*w.sb),first);
    return __fmaf_rn(w.d,both,value);
}

// Two adjacent output rows share the prepared activation loads.
static __global__ void sm72_q6_down_pair(
        const block_q6_K * __restrict__ w, const int4 * __restrict__ y,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        int stride_row,int stride_x,int id_stride,int out_chan,int out_col) {
    const int token=blockIdx.z, slot=blockIdx.y;
    const int row=(blockIdx.x*4+threadIdx.y)*2;
    const int id=ids[token*id_stride+slot];
    const int k=threadIdx.x/16, part=2*(threadIdx.x%16);
    float sum[2]={};
    if (id>=0) {
        const int off=(token*8+slot)*64 + k*32 + (part/16)*16 + (part%16)/2;
        int4 a=y[off], b=y[off+8];
#pragma unroll
        for(int i=0;i<2;i++) {
            const auto pkg=sm72_q6_read(w+id*stride_x+(row+i)*stride_row,k,part);
            sum[i]=warp_reduce_sum<32,true>(sm72_q6_madd(pkg,a,b,0.f));
        }
    }
    if (threadIdx.x==0) {
        dst[token*out_col+slot*out_chan+row]=sum[0];
        dst[token*out_col+slot*out_chan+row+1]=sum[1];
    }
}

// All 24 route slots for three verified tokens fit in a warp. Match IDs
// before reading the GGUF rows, even when an expert has changed rank. Only
// its first slot works. A negative ID instead writes its own zero result.
// One ballot covers four tokens. Wider groups use two ballots.
// Keep the first four columns on the compact, single-word path.
static __device__ __forceinline__ int sm72_first(unsigned m){return __ffs(m);}
static __device__ __forceinline__ int sm72_first(unsigned long long m){return __ffsll(m);}
static __device__ __forceinline__ int sm72_count(unsigned m){return __popc(m);}
static __device__ __forceinline__ int sm72_count(unsigned long long m){return __popcll(m);}
template<bool Wide> static __device__ __forceinline__ auto sm72_routes(
        const int *ids,int n,int stride,int slot,int &id) {
    const int i=threadIdx.x;
    const int a=i<n*8 ? ids[(i/8)*stride+i%8] : -1;
    if constexpr(Wide) {
        const int b=i+32<n*8 ? ids[(4+i/8)*stride+i%8] : -1;
        id=__shfl_sync(0xffffffffu,slot<32?a:b,slot%32);
        const unsigned lo=__ballot_sync(0xffffffffu,a==id);
        const unsigned hi=__ballot_sync(0xffffffffu,b==id);
        return (static_cast<unsigned long long>(hi)<<32)|lo;
    } else {
        id=__shfl_sync(0xffffffffu,a,slot);
        return __ballot_sync(0xffffffffu,a==id);
    }
}
template<int Count,class Mask>
static __device__ __forceinline__ void sm72_q6_rows(
        const void * __restrict__ w, const void * __restrict__ gate,
        const int4 * __restrict__ y, float * __restrict__ dst,
        int row, int id, Mask matches,
        int stride_row, int stride_x, int y_col, int out_chan, int out_col) {
    const int base = id*stride_x + row*stride_row;
    const int part = (threadIdx.x % 16)*2;
    const int4 * col[Count];
    int out[Count];
#pragma unroll
    for (int j=0; j<Count; ++j) {
        const int i = sm72_first(matches) - 1;
        matches &= matches - 1;
        const int token = i/8, slot = i%8;
        col[j] = y + token*y_col;
        out[j] = token*out_col + slot*out_chan + row;
    }
    float u[Count] = {}, g[Count] = {};
    // Preserve the per-warp partials and summation order used by MMVQ.
#pragma unroll 1
    for (int k=threadIdx.x/16; k<8; k+=2) {
        const int off=k*32 + (part/16)*16 + (part%16)/2;
        const auto up=sm72_q6_read((const block_q6_K *)w+base,k,part);
        const auto gt=sm72_q6_read((const block_q6_K *)gate+base,k,part);
#pragma unroll
        for (int j=0; j<Count; ++j) {
            int4 a=col[j][off], b=col[j][off+8];
            u[j]=sm72_q6_madd(up,a,b,u[j]);
            g[j]=sm72_q6_madd(gt,a,b,g[j]);
        }
    }
#pragma unroll
    for (int j=0; j<Count; ++j) {
        const float a = warp_reduce_sum<32,true>(u[j]);
        const float b = warp_reduce_sum<32,true>(g[j]);
        if (threadIdx.x == 0) dst[out[j]] = a * ggml_cuda_op_silu_single(b);
    }
}

template<bool Wide>
static __global__ void __launch_bounds__(128,4) sm72_q6_gate_sorted(
        const void * __restrict__ w, const void * __restrict__ gate,
        const int4 * __restrict__ y, const int32_t * __restrict__ ids, float * __restrict__ dst,
        int n, int ids_stride, int stride_row, int stride_x, int y_col, int out_chan, int out_col) {
    const int lane = threadIdx.x;
    const int slot = blockIdx.y;
    const int row = blockIdx.x*4+threadIdx.y;
    int id;
    auto mask=sm72_routes<Wide>(ids,n,ids_stride,slot,id);
    if (id < 0) {
        if (lane==0) dst[(slot/8)*out_col + (slot%8)*out_chan + row] = 0.f;
        return;
    }
    if (sm72_first(mask)-1 != slot) return;
    // The normal router emits one occurrence per token at most. Accept
    // duplicates within a token, too, by walking the remainder in triples.
    for (;;) {
        const int count = sm72_count(mask);
        if (count==1) {
            sm72_q6_rows<1>(w,gate,y,dst,row,id,mask,stride_row,stride_x,y_col,out_chan,out_col);
            return;
        }
        if (count==2) {
            sm72_q6_rows<2>(w,gate,y,dst,row,id,mask,stride_row,stride_x,y_col,out_chan,out_col);
            return;
        }
        sm72_q6_rows<3>(w,gate,y,dst,row,id,mask,stride_row,stride_x,y_col,out_chan,out_col);
        if (count==3) return;
#pragma unroll
        for (int j=0; j<3; ++j) mask &= mask-1;
    }
}

// Q5_K's two 32-element affine groups use the same activation
// columns in every row. Move the signed-byte sums out of both GEMVs.
static __global__ void sm72_q5_prepare(const block_q8_1 *y,int4 *out) {
    const int i=blockIdx.x*128+threadIdx.x;
    const int p=i%4;
    const auto &v=y[i/4];
    const int a=get_int_b4(v.qs,p),b=get_int_b4(v.qs,p+4);
    const int sum=ggml_cuda_dp4a(0x01010101,a,ggml_cuda_dp4a(0x01010101,b,0));
    out[i]=make_int4(a,b,sum,__float_as_int(__low2float(v.ds)));
}
struct sm72_q5_parts {
    int u,v,h,i;
    unsigned sc,mn;
    float d,m;
};
template<class W>
static __device__ __forceinline__ sm72_q5_parts sm72_q5_read(
        const W *w,int k,int lane) {
    const auto &b=w[k];
    const int pair=(lane%16)/4;
    const auto *low=(const unsigned *)b.qs+8*pair+(lane%4);
    const unsigned a=low[0],c=low[4];
    unsigned u=0,v=0;
    if constexpr (std::is_same_v<W,block_q5_K>) {
        const auto *high=(const unsigned *)b.qh+(lane%4);
        u=high[0]>>(pair*2);
        v=high[4]>>(pair*2);
    }
    // Both 144- and 176-byte blocks preserve 16-byte alignment.
    static_assert(sizeof(W)%16==0 && offsetof(W,scales)==4);
    const uint4 header=*reinterpret_cast<const uint4 *>(&b);
    const unsigned st=__byte_perm(header.y,header.z,0x5410u+(pair%2)*0x2222u);
    const unsigned q=(header.w>>((pair%2)*16))&0xffffu;
    const unsigned scales=pair<2 ? (st&0x3f3f3f3fu) :
            ((st&0xc0c0c0c0u)>>2) | ((q|(q<<12))&0x0f0f0f0fu);
    const unsigned d=scales&0xffffu,m=scales>>16;
    return {int((a&0x0f0f0f0f)|((u<<4)&0x10101010)),
            int((c&0x0f0f0f0f)|((v<<4)&0x10101010)),
            int(((a>>4)&0x0f0f0f0f)|((u<<3)&0x10101010)),
            int(((c>>4)&0x0f0f0f0f)|((v<<3)&0x10101010)),
            d,m,__half2float(__ushort_as_half(header.x&0xffffu)),__half2float(__ushort_as_half(header.x>>16))};
}
static __device__ __forceinline__ float sm72_q5_part(
        const sm72_q5_parts &w,const int4 &a,const int4 &b) {
    const int x=ggml_cuda_dp4a(w.u,a.x,ggml_cuda_dp4a(w.v,a.y,0));
    const int y=ggml_cuda_dp4a(w.h,b.x,ggml_cuda_dp4a(w.i,b.y,0));
    const float u=__int_as_float(a.w),v=__int_as_float(b.w);
    const float sum=u*(x*int(w.sc&255u))+v*(y*int(w.sc>>8));
    const float off=u*(a.z*int(w.mn&255u))+v*(b.z*int(w.mn>>8));
    return w.d*sum-w.m*off;
}

template<class W,int Count,class Mask>
static __device__ __forceinline__ void sm72_q5_rows(
        const void * __restrict__ w, const void * __restrict__ gate,
        const int4 * __restrict__ y, float * __restrict__ dst,
        int row, int id, Mask matches,
        int stride_row, int stride_x, int y_col, int out_chan, int out_col) {
    const int base = id*stride_x + row*stride_row;
    const int part=threadIdx.x%16;
    const int4 * col[Count];
    int out[Count];
#pragma unroll
    for (int j=0; j<Count; ++j) {
        const int i = sm72_first(matches) - 1;
        matches &= matches - 1;
        const int token = i/8, slot = i%8;
        col[j] = y + token*y_col;
        out[j] = token*out_col + slot*out_chan + row;
    }
    float u[Count] = {}, g[Count] = {};
    // Preserve the per-warp partials and summation order used by MMVQ.
#pragma unroll 1
    for (int k=threadIdx.x/16; k<8; k+=2) {
        const int off=k*32 + (part/4)*8 + part%4;
        const auto up=sm72_q5_read((const W *)w+base,k,part);
        const auto gt=sm72_q5_read((const W *)gate+base,k,part);
#pragma unroll
        for (int j=0; j<Count; ++j) {
            int4 a=col[j][off], b=col[j][off+4];
            u[j]+=sm72_q5_part(up,a,b);
            g[j]+=sm72_q5_part(gt,a,b);
        }
    }
#pragma unroll
    for (int j=0; j<Count; ++j) {
        const float a = warp_reduce_sum<32,true>(u[j]);
        const float b = warp_reduce_sum<32,true>(g[j]);
        if (threadIdx.x == 0) dst[out[j]] = a * ggml_cuda_op_silu_single(b);
    }
}

template<class W,bool Wide>
static __global__ void __launch_bounds__(128,4) sm72_affine_gate(
        const void * __restrict__ w, const void * __restrict__ gate,
        const int4 * __restrict__ y, const int32_t * __restrict__ ids, float * __restrict__ dst,
        int n, int ids_stride, int stride_row, int stride_x, int y_col, int out_chan, int out_col) {
    const int lane = threadIdx.x;
    const int slot = blockIdx.y;
    const int row = blockIdx.x*4+threadIdx.y;
    int id;
    auto mask=sm72_routes<Wide>(ids,n,ids_stride,slot,id);
    if (id < 0) {
        if (lane==0) dst[(slot/8)*out_col + (slot%8)*out_chan + row] = 0.f;
        return;
    }
    if (sm72_first(mask)-1 != slot) return;
    // The normal router emits one occurrence per token at most. Accept
    // duplicates within a token, too, by walking the remainder in triples.
    for (;;) {
        const int count = sm72_count(mask);
        if (count==1) {
            sm72_q5_rows<W,1>(w,gate,y,dst,row,id,mask,stride_row,stride_x,y_col,out_chan,out_col);
            return;
        }
        if (count==2) {
            sm72_q5_rows<W,2>(w,gate,y,dst,row,id,mask,stride_row,stride_x,y_col,out_chan,out_col);
            return;
        }
        sm72_q5_rows<W,3>(w,gate,y,dst,row,id,mask,stride_row,stride_x,y_col,out_chan,out_col);
        if (count==3) return;
#pragma unroll
        for (int j=0; j<3; ++j) mask &= mask-1;
    }
}

// One pair of adjacent Q6 down rows per warp and unique expert.
// Each occurrence has its own route-specific activation and output.
template<class W,int Count,class Mask>
static __device__ __forceinline__ void sm72_affine_down_rows(
        const W *w,const int4 *y,float *dst,int row,int id,Mask matches,
        int stride_row,int stride_x,int out_chan,int out_col) {
    const int k=threadIdx.x/16,part=threadIdx.x%16;
    const int off=k*32+(part/4)*8+part%4;
    const int base=id*stride_x+row*stride_row;
    const auto r0=sm72_q5_read(w+base,k,part);
    const auto r1=sm72_q5_read(w+base+stride_row,k,part);
#pragma unroll
    for(int j=0;j<Count;j++) {
        const int slot=sm72_first(matches)-1;
        matches&=matches-1;
        const int4 a=y[slot*64+off],b=y[slot*64+off+4];
        const float x=warp_reduce_sum<32,true>(sm72_q5_part(r0,a,b));
        const float z=warp_reduce_sum<32,true>(sm72_q5_part(r1,a,b));
        if(threadIdx.x==0){
            const int index=(slot/8)*out_col+(slot%8)*out_chan+row;
            dst[index]=x;
            dst[index+1]=z;
        }
    }
}
template<class W,bool Wide>
static __global__ void __launch_bounds__(128,4) sm72_affine_down(
        const W *w,const int4 *y,const int *ids,float *dst,
        int n,int stride_row,int stride_x,int id_stride,int out_chan,int out_col) {
    const int lane=threadIdx.x,slot=blockIdx.y;
    const int row=2*(blockIdx.x*4+threadIdx.y);
    int id;
    auto mask=sm72_routes<Wide>(ids,n,id_stride,slot,id);
    if(id<0){
        if(lane<2) dst[(slot/8)*out_col+(slot%8)*out_chan+row+lane]=0.f;
        return;
    }
    if(sm72_first(mask)-1!=slot)return;
    for(;;){
        const int count=sm72_count(mask);
        if(count==1){
            sm72_affine_down_rows<W,1>(w,y,dst,row,id,mask,stride_row,stride_x,out_chan,out_col);
            return;
        }
        if(count==2){
            sm72_affine_down_rows<W,2>(w,y,dst,row,id,mask,stride_row,stride_x,out_chan,out_col);
            return;
        }
        sm72_affine_down_rows<W,3>(w,y,dst,row,id,mask,stride_row,stride_x,out_chan,out_col);
        if(count==3)return;
#pragma unroll
        for(int j=0;j<3;j++)mask&=mask-1;
    }
}

template<int Count,class Mask>
static __device__ __forceinline__ void sm72_q6_down_rows(
        const block_q6_K *w,const int4 *y,float *dst,int row,int id,Mask matches,
        int stride_row,int stride_x,int out_chan,int out_col) {
    const int k=threadIdx.x/16,part=(threadIdx.x%16)*2;
    const int off=k*32+(part/16)*16+(part%16)/2;
    const int base=id*stride_x+row*stride_row;
    const auto r0=sm72_q6_read(w+base,k,part);
    const auto r1=sm72_q6_read(w+base+stride_row,k,part);
#pragma unroll
    for(int j=0;j<Count;j++) {
        const int slot=sm72_first(matches)-1;
        matches&=matches-1;
        const int4 a=y[slot*64+off],b=y[slot*64+off+8];
        const float x=warp_reduce_sum<32,true>(sm72_q6_madd(r0,a,b,0.f));
        const float z=warp_reduce_sum<32,true>(sm72_q6_madd(r1,a,b,0.f));
        if(threadIdx.x==0){
            const int index=(slot/8)*out_col+(slot%8)*out_chan+row;
            dst[index]=x;
            dst[index+1]=z;
        }
    }
}
template<bool Wide>
static __global__ void __launch_bounds__(128,4) sm72_q6_down_unique(
        const block_q6_K *w,const int4 *y,const int *ids,float *dst,
        int n,int stride_row,int stride_x,int id_stride,int out_chan,int out_col) {
    const int lane=threadIdx.x,slot=blockIdx.y;
    const int row=2*(blockIdx.x*4+threadIdx.y);
    int id;
    auto mask=sm72_routes<Wide>(ids,n,id_stride,slot,id);
    if(id<0){
        if(lane<2) dst[(slot/8)*out_col+(slot%8)*out_chan+row+lane]=0.f;
        return;
    }
    if(sm72_first(mask)-1!=slot)return;
    for(;;){
        const int count=sm72_count(mask);
        if(count==1){
            sm72_q6_down_rows<1>(w,y,dst,row,id,mask,stride_row,stride_x,out_chan,out_col);
            return;
        }
        if(count==2){
            sm72_q6_down_rows<2>(w,y,dst,row,id,mask,stride_row,stride_x,out_chan,out_col);
            return;
        }
        sm72_q6_down_rows<3>(w,y,dst,row,id,mask,stride_row,stride_x,out_chan,out_col);
        if(count==3)return;
#pragma unroll
        for(int j=0;j<3;j++)mask&=mask-1;
    }
}

template <ggml_type type>
static __global__ void sm72_gate_up(const void * __restrict__ up,
        const void * __restrict__ gate, const block_q8_1 * __restrict__ y,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        int stride_row, int stride_x, int stride_dst) {
    static_assert(QI5_K / VDR_Q5_K_Q8_1_MMVQ == 16 && QI6_K / VDR_Q6_K_Q8_1_MMVQ == 16);
    const int id = ids[blockIdx.y];
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    float result = 0.f;
    if (id >= 0) {
        const int base = id * stride_x + row * stride_row;
        const int part = (threadIdx.x % 16) * 2;
        float u = 0.f, g = 0.f;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int k = threadIdx.x / 16 + r * 2;
            float a = __fadd_rn(sm72_dot<type>(up,   y, base, k, part), 0.f);
            float b = __fadd_rn(sm72_dot<type>(gate, y, base, k, part), 0.f);
            a += sm72_dot<type>(up,   y, base, k + 4, part);
            b += sm72_dot<type>(gate, y, base, k + 4, part);
            u = __fadd_rn(u, a);
            g = __fadd_rn(g, b);
        }
        u = warp_reduce_sum<32, true>(u);
        g = warp_reduce_sum<32, true>(g);
        if (threadIdx.x == 0) {
            result = u * ggml_cuda_op_silu_single(g);
        }
    }
    if (threadIdx.x == 0) {
        dst[blockIdx.y * stride_dst + row] = result;
    }
}
#endif

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (cc == 720 && (ncols_dst == 2 || ncols_dst == 3 || (ncols_dst>=4 && ncols_dst<=6 && sm72_four())) && type_dst == GGML_TYPE_F32 &&
                nsamples_x == 1 && nsamples_dst == 1 && nrows_x == nrows_dst &&
                !ids && nchannels_x == 1 && nchannels_y == 1 && nchannels_dst == 1 &&
                !fusion.gate && !fusion.shared_up && !fusion.x_bias && !fusion.gate_bias &&
                !fusion.x_scale && !fusion.gate_scale) {
            const dim3 block(32, 4);
            const auto * w = (const block_q8_0 *) vx;
            const auto * y = (const block_q8_1 *) vy;
            const auto launch = [&](auto k) {
                constexpr int K = decltype(k)::value;
                if (ncols_dst == 6) {
                    sm72_q8_verify<K,6><<<nrows_x/4,block,0,stream>>>(
                        w,y,(float *) dst,stride_row_x,stride_col_y,stride_col_dst);
                } else if (ncols_dst == 5) {
                    sm72_q8_verify<K,5><<<nrows_x/4,block,0,stream>>>(
                        w,y,(float *) dst,stride_row_x,stride_col_y,stride_col_dst);
                } else if (ncols_dst == 4) {
                    sm72_q8_verify<K,4><<<nrows_x/4,block,0,stream>>>(
                        w,y,(float *) dst,stride_row_x,stride_col_y,stride_col_dst);
                } else if (ncols_dst == 3) {
                    sm72_q8_verify<K,3><<<nrows_x/4,block,0,stream>>>(
                        w,y,(float *) dst,stride_row_x,stride_col_y,stride_col_dst);
                } else {
                    sm72_q8_verify<K,2><<<nrows_x/4,block,0,stream>>>(
                        w,y,(float *) dst,stride_row_x,stride_col_y,stride_col_dst);
                }
            };
            if (ncols_x == 256 && nrows_x == 8192) return launch(std::integral_constant<int,256>{});
            if (ncols_x == 512 && nrows_x == 2048) return launch(std::integral_constant<int,512>{});
        }
    }
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K) {
        if (cc == 720 && type_dst == GGML_TYPE_F32 && ncols_dst == 1 && nsamples_dst == 1 &&
                nrows_x == nrows_dst && nrows_x % 4 == 0 && !fusion.gate && !fusion.shared_up &&
                !fusion.x_bias && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale) {
            const dim3 grid(nrows_x / 4, nchannels_dst);
            const dim3 block(32, 4);
            if constexpr (type == GGML_TYPE_Q8_0) {
                if (!ids && nchannels_dst == 1 && nchannels_y == 1 && nchannels_x == 1) {
                    const auto * w = (const block_q8_0 *) vx;
                    const auto * y = (const block_q8_1 *) vy;
                    if (ncols_x == 2048 && (nrows_x == 12288 || nrows_x == 8192 || nrows_x == 248320 || nrows_x == 512)) {
                        sm72_q8_dense<2048><<<grid, block, 0, stream>>>(w, y, (float *) dst, stride_row_x);
                        return;
                    }
                    if (ncols_x == 256 && nrows_x == 8192) {
                        sm72_q8_dense<256><<<grid, block, 0, stream>>>(w, y, (float *) dst, stride_row_x);
                        return;
                    }
                    if (ncols_x == 512 && nrows_x == 2048) {
                        sm72_q8_dense<512><<<grid, block, 0, stream>>>(w, y, (float *) dst, stride_row_x);
                        return;
                    }
                }
            } else if (ids && ncols_x == 512 && nrows_x == 2048 &&
                       nchannels_x == 256 && nchannels_dst == 8 && nchannels_y == 8) {
                sm72_q6_down<<<grid, block, 0, stream>>>((const block_q6_K *) vx,
                    (const block_q8_1 *) vy, ids, (float *) dst, stride_row_x,
                    stride_channel_x, stride_channel_y, stride_channel_dst);
                return;
            }
        }
    }
    if constexpr (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        if (cc == 720 && type_dst == GGML_TYPE_F32 && ncols_dst == 1 && nsamples_dst == 1 &&
                ids && ncols_x == 2048 && nrows_x == 512 && nrows_dst == nrows_x &&
                nchannels_x == 256 && nchannels_dst == 8 && nchannels_y == 1 &&
                fusion.gate && fusion.glu_op == GGML_GLU_OP_SWIGLU && !fusion.shared_up &&
                !fusion.x_bias && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale) {
            static const bool enabled = ggml_cuda_env_set("GGML_CUDA_SM72_GATE");
            if (type == GGML_TYPE_Q5_K || enabled) {
                sm72_gate_up<type><<<dim3(nrows_x / 4, nchannels_dst), dim3(32, 4), 0, stream>>>(
                    vx, fusion.gate, (const block_q8_1 *) vy, ids, (float *) dst,
                    stride_row_x, stride_channel_x, stride_channel_dst);
                return;
            }
        }
    }
#endif

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// A pair of Q4_K projections consumes the same Q8_1 vector. Load the
// activation bytes, scales and partial sums once for both projections.
// A lane owns eight positions from each of two adjacent 32-value groups.
static __device__ __forceinline__ float sm72_glu_dot(
        const block_q4_K & w, int group, int p, int4 x, float2 d, int2 sum) {
    const int * q = reinterpret_cast<const int *>(w.qs) + group*8 + p;
    const uint4 h = *reinterpret_cast<const uint4 *>(&w);
    const int shift = (group & 1)*16;
    const unsigned a = h.y >> shift, b = h.z >> shift, c = h.w >> shift;
    const int scales = group < 2 ? a & 0x3f3f : (c & 0x0f0f) | ((a & 0xc0c0) >> 2);
    const int mins   = group < 2 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b & 0xc0c0) >> 2);
    constexpr int mask = 0x0f0f0f0f;
    const int l = q[0], r = q[4];
    const int lo = ggml_cuda_dp4a(r & mask, x.y, ggml_cuda_dp4a(l & mask, x.x, 0));
    const int hi = ggml_cuda_dp4a((r >> 4) & mask, x.w, ggml_cuda_dp4a((l >> 4) & mask, x.z, 0));
    // Match the first rounded product and the following FMA in the
    // two-iteration Q4_K vector dot. An unconstrained a*b + c*d lets
    // ptxas exchange the order and changes low bits during generation.
    const float sd = __fmaf_rn(d.y, float(hi * (scales >> 8)), __fmul_rn(d.x, float(lo * (scales & 63))));
    const float sm = __fmaf_rn(d.y, float(sum.y * (mins >> 8)), __fmul_rn(d.x, float(sum.x * (mins & 63))));
    half2 dm;
    memcpy(&dm, &h.x, sizeof(dm));
    const float2 gain = __half22float2(dm);
    return __fmaf_rn(gain.x, sd, -__fmul_rn(gain.y, sm));
}

struct sm72_vector_q8 {
    int4 v;
    float2 d;
    int2 sum;
};

static __device__ __forceinline__ sm72_vector_q8 sm72_vector_input(
        const block_q8_1 * __restrict__ x, int b, int lane) {
    const int p = lane % 4, group = (lane/4) % 4;
    const auto * a = x + 8*b + 2*group;
    const int * lo = reinterpret_cast<const int *>(a[0].qs);
    const int * hi = reinterpret_cast<const int *>(a[1].qs);
    const int4 v = make_int4(lo[p], lo[p+4], hi[p], hi[p+4]);
    const float2 d = make_float2(__low2float(a[0].ds), __low2float(a[1].ds));
    const int2 sum = make_int2(
            ggml_cuda_dp4a(0x01010101, v.y, ggml_cuda_dp4a(0x01010101, v.x, 0)),
            ggml_cuda_dp4a(0x01010101, v.w, ggml_cuda_dp4a(0x01010101, v.z, 0)));
    return {v, d, sum};
}

static __global__ void sm72_glu_q4(
        const block_q4_K * __restrict__ up, const block_q4_K * __restrict__ gate,
        const block_q8_1 * __restrict__ act, float * __restrict__ dst, int blocks) {
    const int lane = threadIdx.x, warp = threadIdx.y, row = 2*blockIdx.x + threadIdx.z;
    const int p = lane % 4, group = (lane/4) % 4;
    float u = 0.f, g = 0.f;
    for (int b = 2*warp + lane/16; b < blocks; b += 4) {
        const auto a = sm72_vector_input(act, b, lane);
        const int i = row*blocks + b;
        u += sm72_glu_dot(up[i],   group, p, a.v, a.d, a.sum);
        g += sm72_glu_dot(gate[i], group, p, a.v, a.d, a.sum);
    }
    __shared__ float partial[2][2][32];
    if (warp) {
        partial[threadIdx.z][0][lane] = u;
        partial[threadIdx.z][1][lane] = g;
    }
    __syncthreads();
    if (warp) return;
    u = warp_reduce_sum<32, true>(u + partial[threadIdx.z][0][lane]);
    g = warp_reduce_sum<32, true>(g + partial[threadIdx.z][1][lane]);
    if (!lane) dst[row] = u * ggml_cuda_op_silu_single(g);
}

// One vector, one contiguous Q4_K matrix. Issue a whole header load per
// block alongside the two code words, independently of the Q8_1 sums.
// Use the same lane assignment and rounding as the two-projection dot.
static __global__ void __launch_bounds__(128) sm72_stream_q4(
        const block_q4_K * __restrict__ w, const block_q8_1 * __restrict__ x,
        float * __restrict__ dst, int blocks) {
    const int lane = threadIdx.x, warp = threadIdx.y, row = 2*blockIdx.x + threadIdx.z;
    const int p = lane % 4, group = (lane/4) % 4;
    w += row*blocks;
    float u = 0.f;
#pragma unroll 1
    for (int b = 2*warp + lane/16; b < blocks; b += 4) {
        const auto a = sm72_vector_input(x, b, lane);
        u += sm72_glu_dot(w[b], group, p, a.v, a.d, a.sum);
    }
    __shared__ float partial[2][32];
    if (warp) partial[threadIdx.z][lane] = u;
    __syncthreads();
    if (warp) return;
    u = warp_reduce_sum<32, true>(u + partial[threadIdx.z][lane]);
    if (!lane) dst[row] = u;
}

#if CUDART_VERSION >= 11080
struct sm72_compact_record {
    uint2 scale;
    int lo, hi;
};

struct sm72_compact_pair {
    sm72_compact_record up, gate;
};

template<bool Pair>
static __device__ __forceinline__ sm72_compact_pair sm72_compact_load(
        const unsigned char * data, int i, int n, int lane) {
    const int j = 16*i + lane%16;
    sm72_compact_pair r{};
    if constexpr (Pair) {
        const uint4 q = reinterpret_cast<const uint4 *>(data)[j];
        const uint2 h = reinterpret_cast<const uint2 *>(data + 256*n)[i];
        const unsigned s = reinterpret_cast<const unsigned short *>(data + 264*n)[i];
        r.up   = {make_uint2(h.x, s & 63u), int(q.x), int(q.y)};
        r.gate = {make_uint2(h.y, s >> 8), int(q.z), int(q.w)};
    } else {
        const uint2 q = reinterpret_cast<const uint2 *>(data)[j];
        const unsigned d = reinterpret_cast<const unsigned *>(data)[32*n+i];
        r.up = {make_uint2(d, data[132*n+i]), int(q.x), int(q.y)};
    }
    return r;
}

static __device__ __forceinline__ float sm72_compact_dot(
        sm72_compact_record w, int4 x, float2 d, int2 sum) {
    constexpr int mask = 0x0f0f0f0f;
    const int lo = ggml_cuda_dp4a(w.hi & mask, x.y, ggml_cuda_dp4a(w.lo & mask, x.x, 0));
    const int hi = ggml_cuda_dp4a((w.hi>>4) & mask, x.w, ggml_cuda_dp4a((w.lo>>4) & mask, x.z, 0));
    const int m = int(w.scale.y);
    const float sd = __fmaf_rn(d.y, float(hi), __fmul_rn(d.x, float(lo)));
    const float sm = __fmaf_rn(d.y, float(sum.y*m), __fmul_rn(d.x, float(sum.x*m)));
    half2 dm;
    memcpy(&dm, &w.scale.x, sizeof(dm));
    const float2 gain = __half22float2(dm);
    return __fmaf_rn(gain.x, sd, -__fmul_rn(gain.y, sm));
}

// Decode one to three tokens without restoring the resident buffer
// for the last target call. Each warp owns one of four 64-code
// groups. The low/high row pair shares the same 16-byte transaction.
static __device__ __forceinline__ float2 sm72_resident_dot(
        const uint4 * table, int blocks, int m, int b, const sm72_vector_q8 & a) {
    const int p=threadIdx.x%4, r=threadIdx.x/4;
    const int off=(blockIdx.x*blocks+b)*136+threadIdx.y*32+r*4+p/2;
    const uint4 lo=table[off], hi=table[off+2];
    const auto * heads=reinterpret_cast<const uint2 *>(table+(m/16)*blocks*136);
    uint2 l=heads[(blockIdx.x*16+r  )*blocks+b];
    uint2 h=heads[(blockIdx.x*16+r+8)*blocks+b];
    l.y&=63u;
    h.y&=63u;
    sm72_compact_record u{l,int(p&1 ? lo.y : lo.x),int(p&1 ? hi.y : hi.x)};
    sm72_compact_record v{h,int(p&1 ? lo.w : lo.z),int(p&1 ? hi.w : hi.z)};
    return make_float2(sm72_compact_dot(u,a.v,a.d,a.sum),sm72_compact_dot(v,a.v,a.d,a.sum));
}

template<bool Pair, int Warps = 2>
static __global__ void __launch_bounds__(128) sm72_resident_q4(
        const uint4 * __restrict__ up, const uint4 * __restrict__ gate,
        const block_q8_1 * __restrict__ act, float * __restrict__ dst, int blocks, int m, int stride = 0) {
    const int g=threadIdx.y, lane=threadIdx.x, p=lane%4, r=lane/4;
    constexpr int Count=Pair ? 2 : 1;
    static_assert(Warps==2 || Warps==4);
    if constexpr (Warps==4) {
        act += blockIdx.y*stride;
        dst += blockIdx.y*m;
    }
    // Mirror MMVQ, which partitions K over two warps for one column
    // and four warps for two or three. Match its serial partial sums.
    float2 sum[Count][2*Warps]={};
#pragma unroll 1
    for (int j=0; j<blocks; j+=2*Warps) {
#pragma unroll
        for (int i=0; i<2*Warps; ++i) {
            if (j+i>=blocks) break;
            const auto a=sm72_vector_input(act,j+i,g*4+p);
#pragma unroll
            for (int w=0;w<Count;++w) {
                const auto v=sm72_resident_dot(w ? gate : up,blocks,m,j+i,a);
                sum[w][i].x+=v.x;
                sum[w][i].y+=v.y;
            }
        }
    }
    __shared__ float partial[Count][2][4][32];
#pragma unroll
    for (int w=0;w<Count;++w) {
        auto * s=sum[w];
#pragma unroll
        for (int i=2; i<2*Warps; ++i) {
            s[i%2].x += s[i].x;
            s[i%2].y += s[i].y;
        }
        partial[w][0][g][lane]=s[0].x+s[1].x;
        partial[w][1][g][lane]=s[0].y+s[1].y;
    }
    __syncthreads();
    if (g>=2) return;
    float value[Count];
#pragma unroll
    for (int w=0;w<Count;++w) {
        const auto & v=partial[w][g];
        value[w]=warp_reduce_sum<4,true>((v[0][lane]+v[2][lane])+(v[1][lane]+v[3][lane]));
    }
    if (p==0) {
        if constexpr (Pair) dst[blockIdx.x*16+g*8+r]=value[0]*ggml_cuda_op_silu_single(value[1]);
        else dst[blockIdx.x*16+g*8+r]=value[0];
    }
}

static bool sm72_resident_vector(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * x, ggml_tensor * y, const ggml_cuda_mm_fusion_args_host * f,
        const void * q, bool packed_up, bool packed_gate) {
    if (!packed_up || !ggml_is_vector(x) || !ggml_is_vector(y) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(y)) return false;
    const auto * a=static_cast<const block_q8_1 *>(q);
    const auto * data=static_cast<const uint4 *>(w->data);
    auto * dst=static_cast<float *>(y->data);
    const int m=int(w->ne[1]), blocks=int(w->ne[0]/256);
    if (f) {
        static const bool glu = ggml_cuda_env_flag("GGML_CUDA_SM72_GLU4");
        if (!glu || !packed_gate || f->glu_op!=GGML_GLU_OP_SWIGLU || f->x_bias || f->gate_bias ||
                f->x_scale || f->gate_scale || f->shared_up || f->shared_gate || f->shared_dst) return false;
        sm72_resident_q4<true><<<m/16,dim3(32,4),0,ctx.stream()>>>(
                data,static_cast<const uint4 *>(f->gate->data),a,dst,blocks,m);
    } else {
        sm72_resident_q4<false><<<m/16,dim3(32,4),0,ctx.stream()>>>(data,nullptr,a,dst,blocks,m);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template<bool Pair>
static __global__ void __launch_bounds__(128) sm72_compact_q4(
        const unsigned char * __restrict__ data, const block_q8_1 * __restrict__ x,
        float * __restrict__ dst, int blocks, int n) {
    const int lane = threadIdx.x, warp = threadIdx.y, row = 2*blockIdx.x + threadIdx.z;
    const int off = row*blocks;
    const int initial = 2*warp + lane/16;
    float u = 0.f, g = 0.f;
    if constexpr (Pair) {
        // Issue the next pair of weight loads while reducing this pair.
        int b = initial;
        auto w = sm72_compact_load<true>(data, off+b, n, lane);
        for (;;) {
            const auto a = sm72_vector_input(x, b, lane);
            const int next = b + 4;
            sm72_compact_pair pending{};
            if (next < blocks) pending = sm72_compact_load<true>(data, off+next, n, lane);
            u += sm72_compact_dot(w.up,   a.v, a.d, a.sum);
            g += sm72_compact_dot(w.gate, a.v, a.d, a.sum);
            if (next >= blocks) break;
            b = next;
            w = pending;
        }
    } else {
        // Retain the short loop and its lower register count for singles.
#pragma unroll 1
        for (int b = initial; b < blocks; b += 4) {
            const auto w = sm72_compact_load<false>(data, off+b, n, lane);
            const auto a = sm72_vector_input(x, b, lane);
            u += sm72_compact_dot(w.up, a.v, a.d, a.sum);
        }
    }
    __shared__ float partial[2][Pair ? 2 : 1][32];
    if (warp) {
        partial[threadIdx.z][0][lane] = u;
        if constexpr (Pair) partial[threadIdx.z][1][lane] = g;
    }
    __syncthreads();
    if (warp) return;
    u = warp_reduce_sum<32, true>(u + partial[threadIdx.z][0][lane]);
    if constexpr (Pair) g = warp_reduce_sum<32, true>(g + partial[threadIdx.z][1][lane]);
    if (!lane) dst[row] = Pair ? u * ggml_cuda_op_silu_single(g) : u;
}

static bool sm72_try_compact(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * gate, const void * q, ggml_tensor * y) {
    if (w->ne[0] < 1024 || w->ne[0] % 512 || w->ne[1] < 2) return false;
    const auto * data = sm72_compact_lookup(w, gate, ctx.stream());
    if (!data) return false;
    const auto * x = static_cast<const block_q8_1 *>(q);
    auto * dst = static_cast<float *>(y->data);
    const int nb = w->ne[0]/256, m = w->ne[1];
    if (gate) {
        sm72_compact_q4<true><<<m/2,dim3(32,2,2),0,ctx.stream()>>>(data, x, dst, nb, nb*m);
    } else {
        sm72_compact_q4<false><<<m/2,dim3(32,2,2),0,ctx.stream()>>>(data, x, dst, nb, nb*m);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

static bool sm72_try_stream(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        ggml_tensor * y, const ggml_cuda_mm_fusion_args_host * f, const void * q) {
    static const int enable = ggml_cuda_env_int("GGML_CUDA_SM72_STREAM", 0);
    if (!enable || f || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        !ggml_is_vector(x) || !ggml_is_vector(y) || !ggml_is_matrix(w) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        x->ne[0] != w->ne[0] || y->ne[0] != w->ne[1] || w->ne[0] % 512 || w->ne[0] < 1024 ||
        w->ne[0] > 65536 || w->ne[1] < 2 || w->ne[1] % 2 || w->ne[1] > 524288 ||
        uintptr_t(w->data) % 16 || ggml_cuda_info().devices[ctx.device].cc != 720) return false;
#if CUDART_VERSION >= 11080
    if (sm72_try_compact(ctx, w, nullptr, q, y)) return true;
#endif
    sm72_stream_q4<<<w->ne[1]/2, dim3(32,2,2), 0, ctx.stream()>>>(
            static_cast<const block_q4_K *>(w->data), static_cast<const block_q8_1 *>(q),
            static_cast<float *>(y->data), int(w->ne[0]/256));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool sm72_try_glu_q4(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        ggml_tensor * y, const ggml_cuda_mm_fusion_args_host * f, const void * q) {
    static const int enable = ggml_cuda_env_int("GGML_CUDA_SM72_GLU4", 0);
    if (!enable || !f || !f->gate || f->glu_op != GGML_GLU_OP_SWIGLU ||
        f->x_bias || f->gate_bias || f->x_scale || f->gate_scale || f->shared_up ||
        f->shared_gate || f->shared_dst || w->type != GGML_TYPE_Q4_K ||
        x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        !ggml_is_vector(x) || !ggml_is_vector(y) || !ggml_is_matrix(w) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        x->ne[0] != w->ne[0] || y->ne[0] != w->ne[1] || w->ne[0] % 256 || w->ne[0] > 65536 ||
        w->ne[1] % 2 || w->ne[1] > 524288 || ggml_cuda_info().devices[ctx.device].cc != 720 ||
        f->gate->type != w->type || !ggml_are_same_shape(w, f->gate) || !ggml_is_contiguous(f->gate) ||
        (uintptr_t(w->data) | uintptr_t(f->gate->data)) % 16) return false;
#if CUDART_VERSION >= 11080
    if (sm72_try_compact(ctx, w, f->gate, q, y)) return true;
#endif
    sm72_glu_q4<<<w->ne[1]/2, dim3(32,2,2), 0, ctx.stream()>>>(
            static_cast<const block_q4_K *>(w->data), static_cast<const block_q4_K *>(f->gate->data),
            static_cast<const block_q8_1 *>(q), static_cast<float *>(y->data), int(w->ne[0]/256));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// The verification kernels reuse an expert across route slots. Their K
// loops read eight 256-element blocks on the way up and two on the way
// down. Keep these restrictions local to verification, separate from MMQ.
static bool sm72_try_verify_moe(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * ids, ggml_tensor * out, const ggml_cuda_mm_fusion_args_device & f,
        const void * q8, int64_t padded_k) {
    constexpr int routes = 8;
    static const int mode = ggml_cuda_env_int("GGML_CUDA_SM72_SLOTS", 3);
    const bool affine = w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K;
    const int64_t n = x->ne[2];
    if (!ids || (w->type != GGML_TYPE_Q6_K && (!affine || !(mode & 1))) ||
            n < 2 || n > 6 || (n > 3 && !sm72_four()) || ggml_cuda_info().devices[ctx.device].cc != 720 ||
            w->ne[2] != 256 || w->ne[3] != 1 || x->ne[3] != 1 || out->ne[3] != 1 ||
            x->ne[0] != w->ne[0] || padded_k != w->ne[0] || out->ne[0] != w->ne[1] ||
            out->ne[1] != routes || out->ne[2] != n || out->type != GGML_TYPE_F32 ||
            ids->ne[0] != routes || ids->ne[1] != n || !ggml_is_matrix(ids) ||
            f.shared_up || f.x_bias || f.gate_bias || f.x_scale || f.gate_scale) {
        return false;
    }
    const bool up = w->ne[0] == 2048 && w->ne[1] == 512 && x->ne[1] == 1 && f.gate &&
                    f.glu_op == GGML_GLU_OP_SWIGLU;
    const bool down = w->ne[0] == 512 && w->ne[1] == 2048 && x->ne[1] == routes && !f.gate;
    if (!up && !down) {
        return false;
    }

    // The kernels use signed 32-bit offsets, including on padded views.
    const size_t block_size = ggml_type_size(w->type);
    const size_t row = w->nb[1]/block_size, expert = w->nb[2]/block_size;
    const size_t slot = out->nb[1]/sizeof(float), col = out->nb[2]/sizeof(float);
    const size_t pitch = ids->nb[1]/sizeof(int32_t);
    // Q6_K reads pairs of 210-byte blocks. Q4_K and Q5_K use 16-byte loads.
    if (((uintptr_t(w->data) | uintptr_t(f.gate)) & (affine ? 15u : 3u)) || ((row | expert) & 1) ||
            w->nb[1] % block_size || w->nb[2] % block_size || ids->nb[1] % sizeof(int32_t) ||
            out->nb[1] % sizeof(float) || out->nb[2] % sizeof(float) ||
            row > INT32_MAX || expert > INT32_MAX || pitch > INT32_MAX || slot > INT32_MAX || col > INT32_MAX ||
            (w->ne[2] - 1)*expert + (w->ne[1] - 1)*row + w->ne[0]/256 - 1 > INT32_MAX ||
            (n - 1)*pitch + routes - 1 > INT32_MAX || (n - 1)*col + (routes - 1)*slot + out->ne[0] - 1 > INT32_MAX) {
        return false;
    }

    const int count = padded_k/8*x->ne[1]*n;
    ggml_cuda_pool_alloc<int4> packed(ctx.pool(), count);
    const auto * input = static_cast<const block_q8_1 *>(q8);
    const auto * map = static_cast<const int32_t *>(ids->data);
    auto * dst = static_cast<float *>(out->data);
    const dim3 block(32, 4), grid(w->ne[1]/(up ? 4 : 8), routes*n);
    cudaStream_t stream = ctx.stream();
    if (affine) {
        sm72_q5_prepare<<<count/128, 128, 0, stream>>>(input, packed.get());
    } else {
        sm72_q6_prepare<<<count/128, 128, 0, stream>>>(input, packed.get());
    }
    const auto launch = [&](auto * weights, auto wide) {
        using W = std::remove_cv_t<std::remove_pointer_t<decltype(weights)>>;
        constexpr bool Wide = decltype(wide)::value;
        if constexpr (std::is_same_v<W, block_q6_K>) {
            if (up) {
                sm72_q6_gate_sorted<Wide><<<grid, block, 0, stream>>>(
                    weights, f.gate, packed.get(), map, dst, n, pitch, row, expert, padded_k/8, slot, col);
            } else if (mode & 2) {
                sm72_q6_down_unique<Wide><<<grid, block, 0, stream>>>(
                    weights, packed.get(), map, dst, n, row, expert, pitch, slot, col);
            } else {
                sm72_q6_down_pair<<<dim3(grid.x, routes, n), block, 0, stream>>>(
                    weights, packed.get(), map, dst, row, expert, pitch, slot, col);
            }
        } else if (up) {
            sm72_affine_gate<W, Wide><<<grid, block, 0, stream>>>(
                weights, f.gate, packed.get(), map, dst, n, pitch, row, expert, padded_k/8, slot, col);
        } else {
            sm72_affine_down<W, Wide><<<grid, block, 0, stream>>>(
                weights, packed.get(), map, dst, n, row, expert, pitch, slot, col);
        }
    };
    // Eight routes per token fit in one warp ballot for up to four tokens.
    const auto select = [&](auto * weights) {
        if (n <= 4) {
            launch(weights, std::false_type{});
        } else {
            launch(weights, std::true_type{});
        }
    };
    switch (w->type) {
        case GGML_TYPE_Q4_K: select(static_cast<const block_q4_K *>(w->data)); break;
        case GGML_TYPE_Q5_K: select(static_cast<const block_q5_K *>(w->data)); break;
        case GGML_TYPE_Q6_K: select(static_cast<const block_q6_K *>(w->data)); break;
        default: GGML_ABORT("unsupported verification type");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if CUDART_VERSION >= 11080
    if (!ids && src0->type == GGML_TYPE_Q4_K && ne11 <= 3) {
        const bool up = sm72_resident_packed(src0);
        const bool gate = fusion && fusion->gate && sm72_resident_packed(fusion->gate);
        if (up || gate) {
            if (up && !fusion && ne11>=2 && ggml_is_matrix(src1) && ggml_is_matrix(dst) &&
                    ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
                sm72_resident_q4<false,4><<<dim3(ne01/16, ne11), dim3(32,4), 0, stream>>>(
                        static_cast<const uint4 *>(src0->data), nullptr, static_cast<const block_q8_1 *>(src1_q8_1_d),
                        static_cast<float *>(dst->data), ne00/256, ne01, stride_col_y);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (ne11==1 && sm72_resident_vector(ctx, src0, src1, dst, fusion, src1_q8_1_d, up, gate)) return;
            // Mixed or unsupported fusions use the original MMVQ. Keep
            // both temporary layouts local to this stream and invocation.
            ggml_cuda_pool_alloc<unsigned char> up_data(ctx.pool()), gate_data(ctx.pool());
            ggml_tensor u{}, g{};
            ggml_cuda_mm_fusion_args_host local{};
            if (up) {
                u=*src0;
                u.data=up_data.alloc(ggml_nbytes(src0));
                u.view_src=const_cast<ggml_tensor *>(src0);
                sm72_resident_export(src0,u.data,stream);
            }
            if (gate) {
                local=*fusion;
                g=*fusion->gate;
                g.data=gate_data.alloc(ggml_nbytes(fusion->gate));
                g.view_src=const_cast<ggml_tensor *>(fusion->gate);
                sm72_resident_export(fusion->gate,g.data,stream);
                local.gate=&g;
            }
            ggml_cuda_mul_mat_vec_q(ctx,up ? &u : src0,src1,nullptr,dst,gate ? &local : fusion);
            return;
        }
    }
#endif
    if (!ids && sm72_try_glu_q4(ctx, src0, src1, dst, fusion, src1_q8_1_d)) return;
    if (!ids && sm72_try_stream(ctx, src0, src1, dst, fusion, src1_q8_1_d)) return;
    if (ids && sm72_try_verify_moe(ctx, src0, src1, ids, dst, fusion_local, src1_q8_1_d, ne10_padded)) {
        return;
    }
#endif

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (src0->type == GGML_TYPE_Q8_0 && !ids && !fusion && dst->type == GGML_TYPE_F32 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne2 == 1 && ne3 == 1 &&
            ne11 == ne1 && ne10 == ne00 && ne01 == ne0 && s01 == ne00/32 &&
            ne1 >= 1 && (ne1 <= 3 || (ne1<=6 && sm72_four())) && ((uintptr_t)src0->data & 3u) == 0 &&
            ne00==2048 && (ne0==12288 || ne0==8192 || ne0==248320 || ne0==512 ||
                // Single-proposal view of the Qwen4 Q8_0 vocabulary head.
                (ne1==1 && src0->view_src && src0->view_src->ne[0]==2048 &&
                 src0->view_src->ne[1]==248320 && (ne0%256)==0)) &&
            ggml_cuda_info().devices[ggml_cuda_get_device()].cc == 720) {
        // Same 4-way accumulation as the stock K=2048 implementation.
        // Tiny K/V projections don't amortize the packing kernel.
        const auto launch=[&](auto n) {
            constexpr int K=2048,N=decltype(n)::value;
            const block_q8_0 *w=(const block_q8_0 *)src0->data;
            const block_q8_1 *y=(const block_q8_1 *)src1_q8_1_d;
            const dim3 block(32,4);
            if (ne0==512) {
                sm72_wide_verify<K,N,1,false><<<ne0/4,block,0,stream>>>(w,y,(float *)dst_d,s11,s1);
                return;
            }
            ggml_cuda_pool_alloc<int4> packed(ctx.pool(),(K/8)*(N==1 ? 1 : N>=5 ? 4 : N==4 ? 3 : 2));
            sm72_pack_verify<N><<<K/1024,128,0,stream>>>(y,packed.get(),s11);
            if constexpr(N==3) {
                if (ne0==248320) {
                    sm72_wide_verify<K,N,2,true><<<ne0/8,block,0,stream>>>(
                        w,packed.get(),(float *)dst_d,s11,s1);
                    return;
                }
            }
            sm72_wide_verify<K,N,1,true><<<ne0/4,block,0,stream>>>(
                w,packed.get(),(float *)dst_d,s11,s1);
        };
        if (ne1==6) return launch(std::integral_constant<int,6>{});
        if (ne1==5) return launch(std::integral_constant<int,5>{});
        if (ne1==4) return launch(std::integral_constant<int,4>{});
        if (ne1==3) return launch(std::integral_constant<int,3>{});
        if (ne1==2) return launch(std::integral_constant<int,2>{});
        return launch(std::integral_constant<int,1>{});
    }
#endif
    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
