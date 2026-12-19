#pragma once
#include "dense_runner.cuh"
#include <cublasLt.h>

namespace {
// One block per 32 columns by 8 rows. An operand may be useful in two
// formats, so time the input and output transforms separately.
static __global__ void split32(const unsigned * __restrict__ raw, unsigned * __restrict__ dst, int k) {
    int lane=threadIdx.x;
    int row=blockIdx.x*8+lane/8;
    int seg=(blockIdx.y*32)+lane%8*4;
    int rows=gridDim.x*8;
    dst[(blockIdx.y*rows+row)*8+lane%8]=raw[(row*k+seg)/4];
}

struct packed_lt {
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixTransformDesc_t transform{};
    cublasLtMatrixLayout_t a{},b{},c{},raw_b{},raw_c{};
    cublasLtMatmulAlgo_t alg{};
    cublasLtMatmulPreference_t pref{};
    int32_t one=1,zero=0;
    float fx=1.f,fz=0.f;
    void * w{}, * x{}, * y{};
    int m,k,n;
    explicit packed_lt(int m_,int k_,int n_) : m(m_), k(k_), n(n_) {
        CUDA_SAFE(cudaMalloc(&w,size_t(m)*k));
        CUDA_SAFE(cudaMalloc(&x,size_t(n)*k));
        CUDA_SAFE(cudaMalloc(&y,size_t(n)*m*4));
        BLAS_SAFE(cublasLtCreate(&lt));
        const auto op=CUBLAS_OP_T;
        BLAS_SAFE(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32I,CUDA_R_32I));
        BLAS_SAFE(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSB,&op,sizeof(op)));
        BLAS_SAFE(cublasLtMatrixTransformDescCreate(&transform,CUDA_R_32F));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&a,CUDA_R_8I,m,k,32*m));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&b,CUDA_R_8I,n,k,32*n));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&c,CUDA_R_32I,m,n,32*m));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&raw_b,CUDA_R_8I,k,n,k));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&raw_c,CUDA_R_32I,m,n,m));
        const auto col=CUBLASLT_ORDER_COL32, perm=CUBLASLT_ORDER_COL4_4R2_8C;
        BLAS_SAFE(cublasLtMatrixLayoutSetAttribute(a,CUBLASLT_MATRIX_LAYOUT_ORDER,&col,sizeof col));
        BLAS_SAFE(cublasLtMatrixLayoutSetAttribute(b,CUBLASLT_MATRIX_LAYOUT_ORDER,&perm,sizeof perm));
        BLAS_SAFE(cublasLtMatrixLayoutSetAttribute(c,CUBLASLT_MATRIX_LAYOUT_ORDER,&col,sizeof col));
        cublasLtMatmulHeuristicResult_t top{};
        int nc=0;
        BLAS_SAFE(cublasLtMatmulPreferenceCreate(&pref));
        BLAS_SAFE(cublasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,c,pref,1,&top,&nc));
        check(nc==1&&top.state==CUBLAS_STATUS_SUCCESS&&top.workspaceSize==0,"Missing packed IMMA algorithm");
        alg=top.algo;
        uint64_t flags=0;
        size_t bytes=0;
        BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&alg,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof flags,&bytes));
        check(flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA,"Not an integer matrix multiply algorithm");
    }
    void pack_a(void * src) {
        split32<<<dim3(m/8,k/32),64>>>((unsigned *)src,(unsigned *)w,k);
    }
    void pack_b(void * src) {
        const auto op=CUBLAS_OP_T;
        BLAS_SAFE(cublasLtMatrixTransformDescSetAttribute(transform,CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,&op,sizeof op));
        BLAS_SAFE(cublasLtMatrixTransform(lt,transform,&fx,src,raw_b,&fz,nullptr,nullptr,x,b,nullptr));
    }
    void unpack_c(void * dst) {
        const auto op=CUBLAS_OP_N;
        BLAS_SAFE(cublasLtMatrixTransformDescSetAttribute(transform,CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,&op,sizeof op));
        BLAS_SAFE(cublasLtMatrixTransform(lt,transform,&fx,y,c,&fz,nullptr,nullptr,dst,raw_c,nullptr));
    }
    void select(int tile,int stage) {
        BLAS_SAFE(cublasLtMatmulAlgoConfigSetAttribute(&alg,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof tile));
        BLAS_SAFE(cublasLtMatmulAlgoConfigSetAttribute(&alg,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stage,sizeof stage));
        cublasLtMatmulHeuristicResult_t state{};
        BLAS_SAFE(cublasLtMatmulAlgoCheck(lt,desc,a,b,c,c,&alg,&state));
        check(!state.state && !state.workspaceSize,"Unsupported IMMA tile");
    }
    void run() {
        BLAS_SAFE(cublasLtMatmul(lt,desc,&one,w,a,x,b,&zero,y,c,y,c,&alg,nullptr,0,nullptr));
    }
    ~packed_lt() {
        cublasLtMatmulDescDestroy(desc);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(raw_c);
        cublasLtMatrixLayoutDestroy(raw_b);
        cublasLtMatrixLayoutDestroy(c);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixTransformDescDestroy(transform);
        cublasLtDestroy(lt);
        cudaFree(y); cudaFree(x); cudaFree(w);
    }
};
} // namespace
