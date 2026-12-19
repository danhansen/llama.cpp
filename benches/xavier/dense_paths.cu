// Sweep the supported zero-workspace packed IMMA tile, stage, CTA order
// and custom option combinations. Compare every output with cublasGemmEx.
#include "dense_packed.cuh"

namespace {

__global__ void initialize_s8(signed char * ptr, int size, unsigned seed) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) {
        unsigned x = (i + seed)*0x9e3779b9u;
        x = (x ^ (x>>16))*0x85ebca6bu;
        ptr[i] = int((x>>24)%255) - 127;
    }
}

__global__ void compare_all(const int * __restrict__ ref,const int * __restrict__ actual,int count,int * errors,int m) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count && ref[i]!=actual[(i/m/32)*(m*32)+(i%m)*32+(i/m)%32]) atomicAdd(errors,1);
}

void paths(measurement & r,int m,int k,int n) {
    check(m <= M && k <= M && n <= 2*N && n%32 == 0, "projection shape");
    const auto suffix="_"+std::to_string(m)+"_"+std::to_string(k)+"_"+std::to_string(n);
    packed_lt p(m,k,n);
    int *ref, *errors;
    CUDA_SAFE(cudaMalloc(&ref,size_t(n)*m*4));
    CUDA_SAFE(cudaMalloc(&errors,sizeof(int)));
    initialize_s8<<<(m*k+255)/256,256>>>((signed char *)r.a,m*k,72);
    initialize_s8<<<(n*k+255)/256,256>>>((signed char *)r.b,n*k,73);
    int one=1, zero=0;
    BLAS_SAFE(cublasGemmEx(r.h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,r.a,CUDA_R_8I,k,r.b,CUDA_R_8I,k,
                          &zero,ref,CUDA_R_32I,m,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    p.pack_a(r.a);
    p.pack_b(r.b);
    auto trial=[&](std::string name){
        CUDA_SAFE(cudaMemset(p.y,0x7f,size_t(n)*m*4));
        r.measure(name+suffix,m,k,n,2.*m*k*n,double(m+n)*k,[&](){p.run();});
        CUDA_SAFE(cudaMemset(errors,0,sizeof(int)));
        // Read the raw COL32 accumulators directly to avoid an FP32 transform.
        compare_all<<<(m*n+255)/256,256>>>(ref,(const int *)p.y,m*n,errors,m);
        int count=0;
        CUDA_SAFE(cudaMemcpy(&count,errors,sizeof count,cudaMemcpyDeviceToHost));
        check(!count,"incorrect integer dot products");
    };
    trial("default");
    int ids[128], found=0;
    BLAS_SAFE(cublasLtMatmulAlgoGetIds(p.lt,CUBLAS_COMPUTE_32I,CUDA_R_32I,CUDA_R_8I,CUDA_R_8I,
                                      CUDA_R_32I,CUDA_R_32I,128,ids,&found));
    check(found>0 && found<128,"algorithm count");
    int valid=0;
    for (int j=0;j<found;++j) {
        cublasLtMatmulAlgo_t alg{};
        if (cublasLtMatmulAlgoInit(p.lt,CUBLAS_COMPUTE_32I,CUDA_R_32I,CUDA_R_8I,CUDA_R_8I,
                                   CUDA_R_32I,CUDA_R_32I,ids[j],&alg)!=CUBLAS_STATUS_SUCCESS) continue;
        size_t b=0;
        uint64_t flags=0;
        BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&alg,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof flags,&b));
        if (!(flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA)) continue;
        auto list=[&](cublasLtMatmulAlgoCapAttributes_t attr) {
            BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&alg,attr,nullptr,0,&b));
            if (!b) return std::vector<int>{0};
            std::vector<int> vals(b/sizeof(int));
            BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&alg,attr,vals.data(),b,&b));
            return vals;
        };
        auto tiles=list(CUBLASLT_ALGO_CAP_TILE_IDS);
        auto stages=list(CUBLASLT_ALGO_CAP_STAGES_IDS);
        int sw=0, custom=0;
        BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&alg,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,&sw,sizeof sw,&b));
        BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&alg,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,&custom,sizeof custom,&b));
        for (int t : tiles) for (int s : stages) for(int o=0;o<=custom;o++) for(int w=0;w<=sw;w++){
            p.alg=alg;
            auto set=[&](cublasLtMatmulAlgoConfigAttributes_t attr,int value){
                return cublasLtMatmulAlgoConfigSetAttribute(&p.alg,attr,&value,sizeof value)==CUBLAS_STATUS_SUCCESS;
            };
            if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID,t) || !set(CUBLASLT_ALGO_CONFIG_STAGES_ID,s) ||
                !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,w) || !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,o)) continue;
            cublasLtMatmulHeuristicResult_t state{};
            if (cublasLtMatmulAlgoCheck(p.lt,p.desc,p.a,p.b,p.c,p.c,&p.alg,&state)!=CUBLAS_STATUS_SUCCESS ||
                state.state!=CUBLAS_STATUS_SUCCESS || state.workspaceSize) continue;
            ++valid;
            trial("a"+std::to_string(ids[j])+"t"+std::to_string(t)+"s"+std::to_string(s)+
                  "c"+std::to_string(o)+"w"+std::to_string(w));
        }
    }
    check(valid>0,"no IMMA candidates");
    CUDA_SAFE(cudaFree(ref));
    CUDA_SAFE(cudaFree(errors));
}
} // namespace
int main(int argc,char **argv) try {
    check(argc==2 && (std::string(argv[1])=="profile" || std::string(argv[1])=="time"),"time or profile");
    measurement r(std::string(argv[1])=="profile");
    if (r.profile) CUDA_SAFE(cudaProfilerStart());
    for (int n : {128,192,256,512,768,1024,1536,2048}) {
        paths(r,19968,6656,n);
        paths(r,6656,19968,n);
        paths(r,4096,6656,n);
        paths(r,6656,4096,n);
        paths(r,256,6656,n);
    }
    if (r.profile) CUDA_SAFE(cudaProfilerStop());
    return 0;
} catch(const std::exception & e) {
    std::fprintf(stderr,"dense_paths failed %s\n",e.what());
    return 1;
}
