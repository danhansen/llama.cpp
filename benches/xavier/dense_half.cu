// Sweep SM72 FP16 input, FP32 output projection algorithms. The reference
// and candidate multiply small exact integers so every sum fits the 24-bit
// float significand. No input or output conversion is included in timing.
#include "dense_runner.cuh"
#include <cublasLt.h>

namespace {
__host__ __device__ int signed_input(unsigned i, unsigned seed) {
    unsigned x=(i+seed)*0x9e3779b9u;
    x=(x^(x>>16))*0x85ebca6bu;
    return int((x>>24)%31)-15;
}

__global__ void fill_half(half * x, int count, unsigned seed) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) x[i]=__int2half_rn(signed_input(i,seed));
}

__global__ void compare_f32(const float * ref, const float * out, int count, int * bad) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count && ref[i]!=out[i]) atomicExch(bad,1);
}

constexpr int widest=5*K;
static_assert(2ull*widest*K<=bytes,"weight buffer");

struct scan {
    measurement & r;
    cublasLtHandle_t lt;
    float * ref;
    int * bad;
    void * workspace;
    explicit scan(measurement & runner) : r(runner) {
        BLAS_SAFE(cublasLtCreate(&lt));
        BLAS_SAFE(cublasSetMathMode(r.h,CUBLAS_TF32_TENSOR_OP_MATH));
        CUDA_SAFE(cudaMalloc(&ref,size_t(M)*2*N*sizeof(float)));
        CUDA_SAFE(cudaMalloc(&bad,sizeof(int)));
        CUDA_SAFE(cudaMalloc(&workspace,4u<<20));
        BLAS_SAFE(cublasSetWorkspace(r.h,workspace,4u<<20));
        fill_half<<<(widest*K+255)/256,256>>>((half *)r.a,widest*K,72);
        fill_half<<<(widest*2*N+255)/256,256>>>((half *)r.b,widest*2*N,73);
        CUDA_SAFE(cudaGetLastError());
    }
    ~scan() {
        cublasLtDestroy(lt);
        cublasSetWorkspace(r.h,nullptr,0);
        cudaFree(workspace);
        cudaFree(ref);
        cudaFree(bad);
    }

    void shape(int m,int k,int n) {
        check(m*k<=widest*K && n<=2*N && k<=widest && m<=M && k*15*15<(1<<24),"shape");
        const std::string suffix="_"+std::to_string(m)+"_"+std::to_string(k)+"_"+std::to_string(n);
        const float one=1,zero=0;
        const auto classic=[&](void * out,cublasGemmAlgo_t policy) {
            return cublasGemmEx(r.h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,r.a,CUDA_R_16F,k,
                                r.b,CUDA_R_16F,k,&zero,out,CUDA_R_32F,m,CUBLAS_COMPUTE_32F,policy);
        };
        BLAS_SAFE(classic(ref,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        for (int t=0; t<17; ++t) {
            const int row=(t*5171+17)%m,col=(t*43+1)%n;
            float y=0;
            CUDA_SAFE(cudaMemcpy(&y,ref+col*m+row,sizeof(y),cudaMemcpyDeviceToHost));
            int sum=0;
            for (int j=0;j<k;++j) sum+=signed_input(row*k+j,72)*signed_input(col*k+j,73);
            check(y==float(sum),"CPU reference mismatch");
        }
        const auto trial=[&](const std::string & name,auto launch) {
            CUDA_SAFE(cudaMemset(r.c,0x7f,size_t(n)*m*sizeof(float)));
            const auto rc=launch();
            if (rc==CUBLAS_STATUS_NOT_SUPPORTED) return false;
            BLAS_SAFE(rc);
            auto matches=[&]() {
                CUDA_SAFE(cudaMemset(bad,0,sizeof(int)));
                compare_f32<<<(m*n+255)/256,256>>>(ref,(const float *)r.c,m*n,bad);
                int failed=0;
                CUDA_SAFE(cudaMemcpy(&failed,bad,sizeof(failed),cudaMemcpyDeviceToHost));
                return failed==0;
            };
            if (!matches()) {
                std::fprintf(stderr,"Skipping inexact algorithm %s%s\n",name.c_str(),suffix.c_str());
                return false;
            }
            r.measure(name+suffix,m,k,n,2.*m*n*k,2.*(m+n)*k,[&](){BLAS_SAFE(launch());});
            check(matches(),"output changed during timing");
            return true;
        };
        check(trial("default",[&](){return classic(r.c,CUBLAS_GEMM_DEFAULT_TENSOR_OP);}),"default");
        for (int id=CUBLAS_GEMM_ALGO0_TENSOR_OP; id<=CUBLAS_GEMM_ALGO15_TENSOR_OP; ++id) {
            trial("ex"+std::to_string(id),[&](){return classic(r.c,cublasGemmAlgo_t(id));});
        }
        cublasLtMatmulDesc_t desc;
        cublasLtMatrixLayout_t a,b,c;
        BLAS_SAFE(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t tr=CUBLAS_OP_T;
        BLAS_SAFE(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&a,CUDA_R_16F,k,m,k));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&b,CUDA_R_16F,k,n,k));
        BLAS_SAFE(cublasLtMatrixLayoutCreate(&c,CUDA_R_32F,m,n,m));
        int ids[512],found=0;
        BLAS_SAFE(cublasLtMatmulAlgoGetIds(lt,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16F,CUDA_R_16F,
                                          CUDA_R_32F,CUDA_R_32F,512,ids,&found));
        check(found>0 && found<512,"algorithm count");
        int valid=0;
        for (int j=0;j<found;++j) {
            cublasLtMatmulAlgo_t base{};
            if (cublasLtMatmulAlgoInit(lt,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16F,CUDA_R_16F,
                                       CUDA_R_32F,CUDA_R_32F,ids[j],&base)!=CUBLAS_STATUS_SUCCESS) continue;
            size_t len=0;
            uint64_t flags=0;
            BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&base,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                                         &flags,sizeof flags,&len));
            if (!(flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA)) continue;
            auto list=[&](cublasLtMatmulAlgoCapAttributes_t attr) {
                BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&base,attr,nullptr,0,&len));
                if (!len) return std::vector<int>{0};
                std::vector<int> result(len/sizeof(int));
                BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&base,attr,result.data(),len,&len));
                return result;
            };
            const auto tiles=list(CUBLASLT_ALGO_CAP_TILE_IDS);
            const auto stages=list(CUBLASLT_ALGO_CAP_STAGES_IDS);
            int sw=0, custom=0;
            BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&base,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,&sw,sizeof sw,&len));
            BLAS_SAFE(cublasLtMatmulAlgoCapGetAttribute(&base,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,&custom,sizeof custom,&len));
            for(int t:tiles) for(int s:stages) for(int o=0;o<=custom;++o) for(int w=0;w<=sw;++w) {
                auto alg=base;
                auto set=[&](cublasLtMatmulAlgoConfigAttributes_t key,int v) {
                    return cublasLtMatmulAlgoConfigSetAttribute(&alg,key,&v,sizeof v)==CUBLAS_STATUS_SUCCESS;
                };
                if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID,t) || !set(CUBLASLT_ALGO_CONFIG_STAGES_ID,s) ||
                    !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,w) || !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,o)) continue;
                cublasLtMatmulHeuristicResult_t state{};
                if (cublasLtMatmulAlgoCheck(lt,desc,a,b,c,c,&alg,&state)!=CUBLAS_STATUS_SUCCESS ||
                    state.state!=CUBLAS_STATUS_SUCCESS || state.workspaceSize) continue;
                const auto name="a"+std::to_string(ids[j])+"t"+std::to_string(t)+"s"+
                        std::to_string(s)+"c"+std::to_string(o)+"w"+std::to_string(w);
                valid+=trial(name,[&](){
                    return cublasLtMatmul(lt,desc,&one,r.a,a,r.b,b,&zero,r.c,c,r.c,c,&alg,nullptr,0,nullptr);
                });
            }
        }
        std::fprintf(stderr,"m %d k %d n %d accepted %d cuBLASLt paths\n",m,k,n,valid);
        BLAS_SAFE(cublasLtMatrixLayoutDestroy(a));
        BLAS_SAFE(cublasLtMatrixLayoutDestroy(b));
        BLAS_SAFE(cublasLtMatrixLayoutDestroy(c));
        BLAS_SAFE(cublasLtMatmulDescDestroy(desc));
    }
};
} // namespace

int main(int argc,char ** argv) try {
    check(argc==2 && (std::string(argv[1])=="profile" || std::string(argv[1])=="time"),"time or profile");
    measurement r(std::string(argv[1])=="profile",2*N,widest);
    scan test(r);
    if (r.profile) CUDA_SAFE(cudaProfilerStart());
    for (int n : {512,2048}) {
        test.shape(19968,6656,n);
        test.shape(6656,19968,n);
        test.shape(4096,6656,n);
        test.shape(6656,4096,n);
        test.shape(256,6656,n);
        test.shape(6656,widest,n);
        test.shape(1024,6656,n);
    }
    if (r.profile) CUDA_SAFE(cudaProfilerStop());
    return 0;
} catch (const std::exception & ex) {
    std::fprintf(stderr,"dense_half failed %s\n",ex.what());
    return 1;
}
