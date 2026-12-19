// Compare conventional and tiled integer GEMMs against FP16 on Xavier.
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

// Input vectors contain two successive k=16 WMMA inputs for one lane.
// The encoded fragment layout is private to this SM72 test.
__global__ void pack_mma(const unsigned * __restrict__ src,uint4 * __restrict__ dst,int k,int rows) {
    int r=blockIdx.x*16+threadIdx.x/4;
    int j=blockIdx.y*4+threadIdx.y;
    int pos=(r*k+j*32)/4+threadIdx.x%4;
    dst[(j*(rows/16)+blockIdx.x)*32+threadIdx.x] =
        make_uint4(src[pos],src[pos+2*k],src[pos+4],src[pos+2*k+4]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__==720
using acc_t=nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,int>;
template<int high>
__device__ __forceinline__ void dotint(acc_t & sum, uint4 a, uint4 b) {
    using namespace nvcuda::wmma;
    fragment<matrix_a,16,16,16,signed char,row_major> l;
    fragment<matrix_b,16,16,16,signed char,col_major> r;
    static_assert(l.num_elements==8 && r.num_elements==8 && acc_t::num_elements==8);
    memcpy(l.x,high?&a.z:&a.x,8);
    memcpy(r.x,high?&b.z:&b.x,8);
    mma_sync(sum,l,r,sum);
}
#endif

template<int Height,int Width,int Steps,bool Order>
__global__ void __launch_bounds__(128) packed_mma(const uint4 * __restrict__ a,const uint4 * __restrict__ b,
                                                 int * __restrict__ dst,int m,int k,int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__==720
    constexpr int A=Height/32,B=Width/32;
    constexpr int SizeA=Height*2,SizeB=Width*2;
    constexpr int Ap=SizeA/128,Bp=SizeB/128;
    const int x=threadIdx.x,i=x%32,warp=x/32;
    const int r=Order?blockIdx.y:blockIdx.x,c=Order?blockIdx.x:blockIdx.y;
    const int wi=warp%2,wj=warp/2;
    a+=r*SizeA+x;
    b+=c*SizeB+x;
    __shared__ uint4 sm[2][Steps][SizeA+SizeB];
    acc_t acc[A][B];
#pragma unroll
    for (int i0=0;i0<A;++i0) {
#pragma unroll
        for(int j=0;j<B;++j) nvcuda::wmma::fill_fragment(acc[i0][j],0);
    }
#pragma unroll
    for (int d=0;d<Steps;++d) {
#pragma unroll
        for(int e=0;e<Ap;++e) sm[0][d][e*128+x]=a[(2*m)*d+e*128];
#pragma unroll
        for(int e=0;e<Bp;++e) sm[0][d][SizeA+e*128+x]=b[(2*n)*d+e*128];
    }
    int u=0;
    const int stride_a=2*m*Steps,stride_b=2*n*Steps;
    for(int base=0;base<k;base+=32*Steps) {
        a+=stride_a; b+=stride_b;
        uint4 row[Steps][Ap],col[Steps][Bp];
        const bool more=base+32*Steps<k;
        __syncthreads();
        if (more) {
#pragma unroll
            for(int d=0;d<Steps;++d) {
#pragma unroll
                for(int e=0;e<Ap;++e) row[d][e]=a[2*m*d+e*128];
#pragma unroll
                for(int e=0;e<Bp;++e) col[d][e]=b[2*n*d+e*128];
            }
        }
#pragma unroll
        for(int d=0;d<Steps;++d) {
            uint4 ar[A],br[B];
#pragma unroll
            for(int e=0;e<A;++e) ar[e]=sm[u][d][(wi*A+e)*32+i];
#pragma unroll
            for(int e=0;e<B;++e) br[e]=sm[u][d][SizeA+(wj*B+e)*32+i];
#pragma unroll
            for(int h=0;h<2;++h) {
#pragma unroll
                for(int ii=0;ii<A;++ii) {
#pragma unroll
                    for(int jj=0;jj<B;++jj) {
                        int j=(ii&1)?(B-1-jj):jj;
                        if (h==0) dotint<0>(acc[ii][j],ar[ii],br[j]);
                        else      dotint<1>(acc[ii][j],ar[ii],br[j]);
                    }
                }
            }
        }
        u^=1;
        if (more) {
#pragma unroll
            for(int d=0;d<Steps;++d) {
#pragma unroll
                for(int e=0;e<Ap;++e) sm[u][d][e*128+x]=row[d][e];
#pragma unroll
                for(int e=0;e<Bp;++e) sm[u][d][SizeA+e*128+x]=col[d][e];
            }
        }
    }
#pragma unroll
    for(int ii=0;ii<A;++ii) {
#pragma unroll
        for(int jj=0;jj<B;++jj) {
            const int row=r*Height+(wi*A+ii)*16;
            const int col=c*Width+(wj*B+jj)*16;
            nvcuda::wmma::store_matrix_sync(dst+row+col*m,acc[ii][jj],m,nvcuda::wmma::mem_col_major);
        }
    }
#endif
}

// Exact C comparison, including the transforms. Build the dense reference
// with cuBLAS and independently cross-check deterministic CPU dot products.
__global__ void compare_all(const int * __restrict__ ref,const int * __restrict__ actual,int count,int * errors) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count && ref[i]!=actual[i]) atomicAdd(errors,1);
}

void tile_trial(measurement & r,int m,int n) {
    const int k=m==M?K:M;
    const double ops=2.*m*k*n, rd=double(m+n)*k;
    const auto suffix="_"+std::to_string(m)+"_"+std::to_string(n);
    packed_lt p(m,k,n);
    int * ref=nullptr,*errors=nullptr;
    CUDA_SAFE(cudaMalloc(&ref,size_t(n)*m*4));
    CUDA_SAFE(cudaMalloc(&errors,sizeof(int)));
    auto verify=[&]() {
        CUDA_SAFE(cudaMemset(errors,0,sizeof(int)));
        compare_all<<<(m*n+255)/256,256>>>(ref,(const int *)r.c,m*n,errors);
        int count=0;
        CUDA_SAFE(cudaMemcpy(&count,errors,sizeof count,cudaMemcpyDeviceToHost));
        if (count) std::fprintf(stderr,"m=%d n=%d mismatches=%d\n",m,n,count);
        check(!count,"integer comparison");
    };
    initialize<half><<<(m*k+255)/256,256>>>((half *)r.a,m*k,72);
    initialize<half><<<(n*k+255)/256,256>>>((half *)r.b,n*k,73);
    float fone=1,fzero=0;
    int one=1,zero=0;
    r.measure("f16"+suffix,m,k,n,ops,2*rd,[&](){
        BLAS_SAFE(cublasGemmEx(r.h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&fone,r.a,CUDA_R_16F,k,r.b,CUDA_R_16F,k,
                              &fzero,r.c,CUDA_R_32F,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    });
    initialize<signed char><<<(m*k+255)/256,256>>>((signed char *)r.a,m*k,72);
    initialize<signed char><<<(n*k+255)/256,256>>>((signed char *)r.b,n*k,73);
    r.measure("i8"+suffix,m,k,n,ops,rd,[&](){
        BLAS_SAFE(cublasGemmEx(r.h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,r.a,CUDA_R_8I,k,r.b,CUDA_R_8I,k,
                              &zero,ref,CUDA_R_32I,m,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    });
    for (int t=0; t<37; ++t) {
        const int i=(t*5171+17)%m, col=(t*43+1)%n;
        float a; int b;
        CUDA_SAFE(cudaMemcpy(&a,(float *)r.c+col*m+i,sizeof(a),cudaMemcpyDeviceToHost));
        CUDA_SAFE(cudaMemcpy(&b,ref+col*m+i,sizeof(b),cudaMemcpyDeviceToHost));
        int truth=0;
        for (int j=0; j<k; ++j) truth+=value(i*k+j,72)*value(col*k+j,73);
        check(a==truth&&b==truth,"baseline GEMM check");
    }
    r.measure("pack_a"+suffix,m,k,n,0,double(m)*k,[&](){ p.pack_a(r.a); });
    r.measure("pack_b"+suffix,m,k,n,0,double(n)*k,[&](){ p.pack_b(r.b); });
    r.measure("lt"+suffix,m,k,n,ops,rd,[&](){p.run();});
    r.measure("unpack_c"+suffix,m,k,n,0,double(m)*n*4,[&](){p.unpack_c(r.c);});
    verify();
    // Tile and stage IDs validated by dense_lt for the Xavier 12.6 toolkit.
    for (int tile : {20,21,23,24}) {
        const int stage=13;
        p.select(tile,stage);
        std::string name="lt"+std::to_string(tile)+"s"+std::to_string(stage);
        r.measure(name+suffix,m,k,n,ops,rd,[&](){p.run();});
        p.unpack_c(r.c);
        verify();
    }
    r.measure("warp_pack_a"+suffix,m,k,n,0,double(m)*k,[&](){
        pack_mma<<<dim3(m/16,k/128),dim3(32,4)>>>((const unsigned *)r.a,(uint4 *)p.w,k,m);
    });
    r.measure("warp_pack_b"+suffix,m,k,n,0,double(n)*k,[&](){
        pack_mma<<<dim3(n/16,k/128),dim3(32,4)>>>((const unsigned *)r.b,(uint4 *)p.x,k,n);
    });
    CUDA_SAFE(cudaMemset(r.c,0xff,size_t(m)*n*4));
    r.measure("tensor_128x128x32m"+suffix,m,k,n,ops,rd,[&](){
        packed_mma<128,128,1,0><<<dim3(m/128,n/128),128>>>((uint4 *)p.w,(uint4 *)p.x,(int *)r.c,m,k,n);
    });
    verify();
    CUDA_SAFE(cudaMemset(r.c,0xff,size_t(m)*n*4));
    r.measure("tensor_128x128x64m"+suffix,m,k,n,ops,rd,[&](){
        packed_mma<128,128,2,0><<<dim3(m/128,n/128),128>>>((uint4 *)p.w,(uint4 *)p.x,(int *)r.c,m,k,n);
    });
    verify();
    CUDA_SAFE(cudaMemset(r.c,0xff,size_t(m)*n*4));
    r.measure("tensor_128x128x64n"+suffix,m,k,n,ops,rd,[&](){
        packed_mma<128,128,2,1><<<dim3(n/128,m/128),128>>>((uint4 *)p.w,(uint4 *)p.x,(int *)r.c,m,k,n);
    });
    verify();
    CUDA_SAFE(cudaMemset(r.c,0xff,size_t(m)*n*4));
    r.measure("tensor_128x64x64m"+suffix,m,k,n,ops,rd,[&](){
        packed_mma<128,64,2,0><<<dim3(m/128,n/64),128>>>((uint4 *)p.w,(uint4 *)p.x,(int *)r.c,m,k,n);
    });
    verify();
    CUDA_SAFE(cudaMemset(r.c,0xff,size_t(m)*n*4));
    r.measure("tensor_64x128x64m"+suffix,m,k,n,ops,rd,[&](){
        packed_mma<64,128,2,0><<<dim3(m/64,n/128),128>>>((uint4 *)p.w,(uint4 *)p.x,(int *)r.c,m,k,n);
    });
    verify();
    CUDA_SAFE(cudaMemset(r.c,0xff,size_t(m)*n*4));
    r.measure("tensor_64x64x64m"+suffix,m,k,n,ops,rd,[&](){
        packed_mma<64,64,2,0><<<dim3(m/64,n/64),128>>>((uint4 *)p.w,(uint4 *)p.x,(int *)r.c,m,k,n);
    });
    verify();
    CUDA_SAFE(cudaFree(ref));
    CUDA_SAFE(cudaFree(errors));
}
} // namespace

int main(int argc, char **argv) try {
    check(argc==2 && (std::string(argv[1])=="profile" || std::string(argv[1])=="time"),
          "dense_tiles time|profile");
    measurement r(std::string(argv[1])=="profile");
    if(r.profile) CUDA_SAFE(cudaProfilerStart());
    for (int m : {M,K}) tile_trial(r,m,512);
    if(r.profile) CUDA_SAFE(cudaProfilerStop());
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"dense_tiles: %s\n",e.what());
    return 1;
}
