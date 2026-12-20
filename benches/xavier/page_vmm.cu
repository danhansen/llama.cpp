// Verify every word on both sides of virtual memory segment boundaries.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <string>
#include <algorithm>
#include "page_vmm.cuh"
#define TRY(f) do{int e=(f);if(e)throw std::runtime_error(std::string(#f)+" code "+std::to_string(e));}while(0)
__host__ __device__ unsigned value(unsigned i,unsigned pass) {
    return (i*0xa5f613a7u+pass)^(i>>15);
}
__global__ void populate(unsigned *p,unsigned words,unsigned pass){
    for(unsigned i=threadIdx.x+blockIdx.x*256;i<words;i+=256*512)
        p[i]=value(i,pass);
}
int main() try {
    TRY(cudaFree(nullptr));
    int supported;
    TRY(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,0));
    CUmemAllocationProp prop={};
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
    size_t minimum=0,recommended=0;
    TRY(cuMemGetAllocationGranularity(&minimum,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    TRY(cuMemGetAllocationGranularity(&recommended,&prop,CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    printf("vmm=%d min=%zu recommended=%zu\n",supported,minimum,recommended);
    std::vector<unsigned> copy(1<<19);
    unsigned pass=0;
    for(size_t bytes:{(386u<<20)-129u,(514u<<20)-4u,256u<<20}) {
        sm72_vmm_allocation region;
        TRY(region.create(bytes,0));
        unsigned *gpu=(unsigned *)region.base;
        size_t words=region.mapped/4;
        populate<<<512,256>>>(gpu,words,++pass);
        TRY(cudaGetLastError());
        TRY(cudaDeviceSynchronize());
        for(size_t i=0;i<words;i+=copy.size()){
            size_t n=std::min(copy.size(),words-i);
            TRY(cudaMemcpy(copy.data(),gpu+i,n*4,cudaMemcpyDeviceToHost));
            for(size_t j=0;j<n;++j)if(copy[j]!=value(i+j,pass))throw std::runtime_error("data mismatch");
        }
        printf("verified_words=%zu bytes=%zu gpu_mod_2m=%zu\n",words,region.mapped,size_t(region.base%(2u<<20)));
        TRY(region.destroy());
    }
    TRY(cudaDeviceReset());
    puts("PASS all 3 VMM reservations");
    return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
