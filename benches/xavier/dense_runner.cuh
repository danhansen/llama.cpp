// Deterministic GEMM inputs and a CUDA-event harness shared by the Xavier tests.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <nvtx3/nvToolsExt.h>
#include "nsys_range.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
void check(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}
#define CUDA_SAFE(f) do { auto rc=(f); check(rc==cudaSuccess,cudaGetErrorString(rc)); } while (0)
#define BLAS_SAFE(f) do { check((f)==CUBLAS_STATUS_SUCCESS,#f); } while (0)

constexpr int K=6656, M=19968, N=1024;
constexpr size_t bytes=512ull<<20;

__host__ __device__ int value(unsigned i, unsigned seed) {
    unsigned x=(i+seed)*0x9e3779b9u;
    x=(x^(x>>16))*0x85ebca6bu;
    return int((x>>24)%5)-2;
}

template<class T>
__global__ void initialize(T * ptr, int size, unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) ptr[i]=T(value(i,seed));
}

struct measurement {
    bool profile;
    cublasHandle_t h;
    cudaEvent_t begin, end;
    void * a;
    void * b;
    void * c;

    explicit measurement(bool trace,int columns=N,int inner=M) : profile(trace) {
        cudaDeviceProp prop{};
        CUDA_SAFE(cudaGetDeviceProperties(&prop,0));
        check(prop.major==7 && prop.minor==2 && prop.multiProcessorCount==8,"requires SM72 Xavier");
        check(columns>0 && columns<=2*N,"column capacity");
        check(inner>0 && inner<=5*K,"inner capacity");
        CUDA_SAFE(cudaMalloc(&a,bytes));
        CUDA_SAFE(cudaMalloc(&b,2*columns*inner));
        CUDA_SAFE(cudaMalloc(&c,4*columns*M));
        BLAS_SAFE(cublasCreate(&h));
        CUDA_SAFE(cudaEventCreate(&begin));
        CUDA_SAFE(cudaEventCreate(&end));
        std::puts("case,m,k,n,us,p90_us,operations,read_bytes,tops,gbs");
    }
    ~measurement() {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        cublasDestroy(h);
        cudaFree(a);
        cudaFree(b);
        cudaFree(c);
    }

    template<class Launch>
    void measure(const std::string & label,int m,int k,int n,double ops,double read,Launch launch) {
        for (int i=0; i<3; ++i) launch();
        CUDA_SAFE(cudaGetLastError());
        CUDA_SAFE(cudaDeviceSynchronize());
        std::vector<float> times(profile?1:11);
        if (profile) nvtxRangePushA(label.c_str());
        for (auto & t : times) {
            CUDA_SAFE(cudaEventRecord(begin));
            launch();
            CUDA_SAFE(cudaEventRecord(end));
            CUDA_SAFE(cudaGetLastError());
            CUDA_SAFE(cudaEventSynchronize(end));
            CUDA_SAFE(cudaEventElapsedTime(&t,begin,end));
            check(t>0 && std::isfinite(t),"timing");
        }
        if (profile) nvtxRangePop();
        std::sort(times.begin(),times.end());
        const double us=1000.*times[times.size()/2];
        std::printf("%s,%d,%d,%d,%.4f,%.4f,%.0f,%.0f,%.6f,%.5f\n",label.c_str(),m,k,n,us,
                    1000.*times[times.size()*9/10],ops,read,ops/(us*1.e6),read/(us*1.e3));
        std::fflush(stdout);
    }
};
} // namespace
