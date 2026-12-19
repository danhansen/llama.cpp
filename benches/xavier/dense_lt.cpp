// Enumerate cuBLASLt integer algorithms on the selected GPU without timing or
// allocating input matrices. Keep general capability and layout checks separate.
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
#include <cstdio>

#define LT(op) do { auto s=(op); if(s!=CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr,"%s returned %d\n", #op, int(s)); throw std::runtime_error(#op); } } while (0)

void inspect(cublasLtHandle_t h, int m,int k,int n,bool packed,cudaDataType_t out,cudaDataType_t scale) {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a,b,c;
    auto ta=packed?CUBLAS_OP_N:CUBLAS_OP_T, tb=packed?CUBLAS_OP_T:CUBLAS_OP_N;
    LT(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32I,scale));
    LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof ta));
    LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof tb));
    LT(cublasLtMatrixLayoutCreate(&a,CUDA_R_8I,packed?m:k,packed?k:m,packed?32*m:k));
    LT(cublasLtMatrixLayoutCreate(&b,CUDA_R_8I,packed?n:k,packed?k:n,packed?32*n:k));
    LT(cublasLtMatrixLayoutCreate(&c,out,m,n,packed?32*m:m));
    if (packed) {
        auto ac=CUBLASLT_ORDER_COL32;
        auto bt=CUBLASLT_ORDER_COL4_4R2_8C;
        LT(cublasLtMatrixLayoutSetAttribute(a,CUBLASLT_MATRIX_LAYOUT_ORDER,&ac,sizeof ac));
        LT(cublasLtMatrixLayoutSetAttribute(b,CUBLASLT_MATRIX_LAYOUT_ORDER,&bt,sizeof bt));
        LT(cublasLtMatrixLayoutSetAttribute(c,CUBLASLT_MATRIX_LAYOUT_ORDER,&ac,sizeof ac));
    }
    int ids[512],num=0;
    const auto rc=cublasLtMatmulAlgoGetIds(h,CUBLAS_COMPUTE_32I,scale,CUDA_R_8I,CUDA_R_8I,out,out,512,ids,&num);
    std::printf("m=%d k=%d n=%d order=%s out=%s scale=%s rc=%d ids=%d",m,k,n,
                packed?"COL32":"TN",out==CUDA_R_8I?"i8":"i32",scale==CUDA_R_32I?"i32":"f32",rc,num);
    int ij=0,valid=0,itotal=0,alg_valid=0;
    auto query=[&](cublasLtMatmulAlgo_t & alg,cublasLtMatmulAlgoCapAttributes_t param) {
        std::array<int,512> v{};
        size_t bytes=0;
        LT(cublasLtMatmulAlgoCapGetAttribute(&alg,param,v.data(),sizeof(v),&bytes));
        if(bytes>sizeof(v) || bytes%sizeof(int)) throw std::runtime_error("malformed capabilities");
        return std::vector<int>(v.begin(),v.begin()+std::max<size_t>(1,bytes/sizeof(int)));
    };
    for(int i=0;i<num;++i) {
        cublasLtMatmulAlgo_t alg{};
        if(cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32I,scale,CUDA_R_8I,CUDA_R_8I,out,out,ids[i],&alg)) continue;
        uint64_t flags=0;
        size_t len=0;
        LT(cublasLtMatmulAlgoCapGetAttribute(&alg,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof(flags),&len));
        bool imma=flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA;
        if(imma) ++itotal;
        const auto tiles=query(alg,CUBLASLT_ALGO_CAP_TILE_IDS);
        const auto stages=query(alg,CUBLASLT_ALGO_CAP_STAGES_IDS);
        const auto init=alg;
        int ok=0;
        for(int tile:tiles) for(int stage:stages) {
            alg=init;
            cublasLtMatmulHeuristicResult_t r{};
            if (tile && cublasLtMatmulAlgoConfigSetAttribute(&alg,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile))) continue;
            if (stage && cublasLtMatmulAlgoConfigSetAttribute(&alg,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stage,sizeof(stage))) continue;
            auto st=cublasLtMatmulAlgoCheck(h,op,a,b,c,c,&alg,&r);
            if (st==CUBLAS_STATUS_SUCCESS && r.state==CUBLAS_STATUS_SUCCESS) {
                if (imma) ++ij;
                if (!ok++) ++alg_valid;
                if (++valid<=4||imma) std::printf(" %d/%d/%d%s",ids[i],tile,stage,imma?"*":"");
            }
        }
    }
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t results[128]{};
    int count=0;
    auto st=cublasLtMatmulAlgoGetHeuristic(h,op,a,b,c,c,pref,128,results,&count);
    LT(cublasLtMatmulPreferenceDestroy(pref));
    int eligible=0;
    for(int i=0;i<count;++i) {
        size_t sz=0; uint64_t flags=0;
        LT(cublasLtMatmulAlgoCapGetAttribute(&results[i].algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof(flags),&sz));
        eligible+=!!(flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA);
    }
    std::printf(" imma_ids=%d alg_ok=%d conf_ok=%d imma_ok=%d heuristic=%d/%d/%d\n",itotal,alg_valid,valid,ij,st,count,eligible);
    LT(cublasLtMatrixLayoutDestroy(a)); LT(cublasLtMatrixLayoutDestroy(b)); LT(cublasLtMatrixLayoutDestroy(c));
    LT(cublasLtMatmulDescDestroy(op));
}
int main() try {
    cublasLtHandle_t h;
    LT(cublasLtCreate(&h));
    std::printf("cuBLASLt %zu\n",cublasLtGetVersion());
    for (int m: {19968,6656}) for(bool packed: {false,true}) {
        int k=(m==19968?6656:19968);
        inspect(h,m,k,512,packed,CUDA_R_32I,CUDA_R_32I);
        inspect(h,m,k,512,packed,CUDA_R_8I,CUDA_R_32F);
        inspect(h,m,k,512,packed,CUDA_R_8I,CUDA_R_32I);
    }
    LT(cublasLtDestroy(h));
    return 0;
} catch(const std::exception & e) {
    std::fprintf(stderr,"cuBLASLt: %s\n",e.what());
    return 1;
}
