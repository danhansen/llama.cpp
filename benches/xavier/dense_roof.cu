// Measure Xavier memory reads, register-resident Tensor Cores, and the cost
// of real dense projection shapes with both operands already converted.
#include "dense_runner.cuh"

namespace {
constexpr int warps=4, ctas=192, cycles=512;
constexpr int readers=256*256;

__global__ void stream_read(const uint4 * __restrict__ src, uint4 * __restrict__ dst) {
    const int t=blockDim.x*blockIdx.x+threadIdx.x;
    uint4 v[4]={};
#pragma unroll 4
    for (int j=t; j<int(bytes/sizeof(uint4)); j+=4*readers) {
#pragma unroll
        for (int i=0; i<4; ++i) {
            const uint4 r=src[j+i*readers];
            v[i].x+=r.x;
            v[i].y+=r.y;
            v[i].z+=r.z;
            v[i].w+=r.w;
        }
    }
#pragma unroll
    for (int i=1; i<4; ++i) {
        v[0].x+=v[i].x;
        v[0].y+=v[i].y;
        v[0].z+=v[i].z;
        v[0].w+=v[i].w;
    }
    dst[t]=v[0];
}

template<class T, class S, int Chains>
__global__ void register_products(const T * seed,S * out) {
    using namespace nvcuda::wmma;
    fragment<matrix_a,16,16,16,T,row_major> a[Chains];
    fragment<matrix_b,16,16,16,T,col_major> b;
    fragment<accumulator,16,16,16,S> c[Chains];
    fill_fragment(b,seed[Chains]);
#pragma unroll
    for (int i=0; i<Chains; ++i) {
        fill_fragment(a[i],seed[i]);
        fill_fragment(c[i],S(0));
    }
#pragma unroll 8
    for (int step=0; step<cycles; ++step) {
#pragma unroll
        for (int i=0; i<Chains; ++i) mma_sync(c[i],a[i],b,c[i]);
    }
    const int warp=blockIdx.x*warps+threadIdx.x/32;
#pragma unroll
    for (int i=0; i<Chains; ++i) {
        store_matrix_sync(out+(warp*Chains+i)*256,c[i],16,mem_col_major);
    }
}

struct runner : measurement {
    using measurement::measurement;

    void bandwidth(const char * label) {
        // Deterministic nonconstant data. Check the first vector sum.
        initialize<signed char><<<(bytes+255)/256,256>>>((signed char *)a,bytes,71);
        measure(label,0,0,0,0,bytes,[&](){stream_read<<<readers/256,256>>>((uint4 *)a,(uint4 *)c);});
        uint32_t result[4]={};
        CUDA_SAFE(cudaMemcpy(result,c,sizeof(result),cudaMemcpyDeviceToHost));
        for (unsigned i=0; i<4; ++i) {
            uint32_t sum=0;
            for (unsigned t=0; t<bytes; t+=readers*16) {
                uint32_t word=0;
                for (unsigned j=0; j<4; ++j) word |= unsigned(uint8_t(value(t+4*i+j,71)))<<(8*j);
                sum+=word;
            }
            check(result[i]==sum,"bandwidth check");
        }
    }

    template<class T, class S, int Chains>
    void registers(const std::string & name) {
        T seeds[Chains+1];
        for (int i=0; i<=Chains; ++i) seeds[i]=T(i+1);
        CUDA_SAFE(cudaMemcpy(a,seeds,sizeof(seeds),cudaMemcpyHostToDevice));
        measure(name+"_c"+std::to_string(Chains),16,16*cycles,16,
                2.*16*16*16*ctas*warps*Chains*cycles,0,[&](){
                    register_products<T,S,Chains><<<ctas,32*warps>>>((T *)a,(S *)c);
                });
        std::vector<S> out(256*Chains);
        CUDA_SAFE(cudaMemcpy(out.data(),c,out.size()*sizeof(S),cudaMemcpyDeviceToHost));
        for (int i=0; i<256*Chains; ++i)
            check(out[i]==S((i/256+1)*(Chains+1)*cycles*16),"MMA check");
    }

    template<class T, class S>
    void gemm(const std::string & name) {
        constexpr bool integer=std::is_same_v<T,signed char>;
        constexpr auto in_type=integer?CUDA_R_8I:CUDA_R_16F;
        constexpr auto out_type=integer?CUDA_R_32I:CUDA_R_32F;
        constexpr auto compute=integer?CUBLAS_COMPUTE_32I:CUBLAS_COMPUTE_32F;
        S one=1,zero=0;
        initialize<T><<<(M*K+255)/256,256>>>((T *)a,M*K,72);
        initialize<T><<<(M*N+255)/256,256>>>((T *)b,M*N,73);
        for (int m : {M,K}) {
            const int k = (m==M ? K : M);
            for (int n : {4,8,16,32,64,128,256,512,1024}) {
                const auto label=name+"_"+std::to_string(m)+"_"+std::to_string(n);
                measure(label,m,k,n,2.*m*k*n,double(sizeof(T))*(m+n)*k,[&](){
                    BLAS_SAFE(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,a,in_type,k,b,in_type,k,
                                          &zero,c,out_type,m,compute,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                });
                for (int t=0; t<11; ++t) {
                    const int r=(t*5171+17)%m, col=(t*43+1)%n;
                    S result;
                    CUDA_SAFE(cudaMemcpy(&result,(S *)c+col*m+r,sizeof(result),cudaMemcpyDeviceToHost));
                    int ref=0;
                    for (int j=0; j<k; ++j) ref+=value(r*k+j,72)*value(col*k+j,73);
                    check(result==S(ref),"GEMM check");
                }
            }
        }
    }
};
} // namespace

int main(int argc, char ** argv) try {
    check(argc==2 && (std::string(argv[1])=="profile" || std::string(argv[1])=="time"),
          "dense_roof time|profile");
    runner r(std::string(argv[1])=="profile");
    if (r.profile) CUDA_SAFE(cudaProfilerStart());
    r.bandwidth("read_first");
    r.registers<half,float,4>("hmma");
    r.registers<half,float,8>("hmma");
    r.registers<signed char,int,4>("imma");
    r.registers<signed char,int,8>("imma");
    r.gemm<half,float>("f16");
    r.gemm<signed char,int>("i8");
    r.bandwidth("read_last");
    if (r.profile) CUDA_SAFE(cudaProfilerStop());
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"dense_roof: %s\n",e.what());
    return 1;
}
