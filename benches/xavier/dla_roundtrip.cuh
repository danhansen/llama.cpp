// Xavier round-trip test. Each buffer is allocated and registered once.
// CUDA addresses are the only values given to CUDA. cuDLA uses its mapping.
#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudla.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <cstdint>

namespace trip {
using std::string;
using std::to_string;
using Clock = std::chrono::steady_clock;
inline double us(Clock::time_point start) {
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}
inline void require(bool ok,const string &message) {
    if (!ok) throw std::runtime_error(message);
}
inline void check(cudaError_t e, const char *what) {
    if (e!=cudaSuccess) throw std::runtime_error(string(what)+" "+cudaGetErrorName(e));
}
inline void check(CUresult e, const char *what) {
    if(e!=CUDA_SUCCESS) {
        const char *name=nullptr;
        cuGetErrorName(e,&name);
        throw std::runtime_error(string(what)+" "+(name?name:to_string(int(e))));
    }
}
inline void check(cudlaStatus e,const char *what) {
    if (e!=cudlaSuccess) throw std::runtime_error(string(what)+" cuDLA="+to_string(int(e)));
}
#define RT_CHECK(x) ::trip::check((x),#x)
struct Owner {
    Owner()=default;
    Owner(const Owner&)=delete;
    Owner& operator=(const Owner&)=delete;
};
struct Stream:Owner {
    cudaStream_t s=nullptr;
    Stream() { RT_CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    void sync() { RT_CHECK(cudaStreamSynchronize(s)); }
    ~Stream(){if(s)cudaStreamDestroy(s);}
};
struct Event:Owner {
    cudaEvent_t e=nullptr;
    Event(){RT_CHECK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));}
    void record(cudaStream_t s) {RT_CHECK(cudaEventRecord(e,s));}
    void wait(cudaStream_t s) {RT_CHECK(cudaStreamWaitEvent(s,e,0));}
    ~Event(){if(e)cudaEventDestroy(e);}
};
struct Engine:Owner {
    cudlaDevHandle d=nullptr;
    Stream stream;
    cudlaModule mod=nullptr;
    explicit Engine(unsigned i,unsigned mode=CUDLA_CUDA_DLA) {
        RT_CHECK(cudlaCreateDevice(i,&d,mode));
    }
    void sync(){ stream.sync(); RT_CHECK(cudlaGetLastError(d)); }
    ~Engine(){
        cudaStreamSynchronize(stream.s);
        if (mod)cudlaModuleUnload(mod,0);
        if (d)cudlaDestroyDevice(d);
    }
};
// Page-aligned storage also keeps CUDA suballocations from sharing a mapping.
struct Allocation:Owner {
    void *ptr=nullptr, *host=nullptr;
    CUdeviceptr va=0;
    CUmemGenericAllocationHandle h{};
    size_t cap=0;
    bool owned=false,mapped=false,registered=false;
    string kind;
    void create(const string &method,size_t n) {
        require(n>0 && n<=(256u<<20) && !ptr,"invalid allocation");
        kind=method;
        cap=(n+65535)&~size_t(65535);
        if (kind=="device") RT_CHECK(cudaMalloc(&ptr,cap));
        else if (kind=="managed") RT_CHECK(cudaMallocManaged(&ptr,cap,cudaMemAttachGlobal));
        else if (kind=="pool"){
            RT_CHECK(cudaMallocAsync(&ptr,cap,nullptr));
            RT_CHECK(cudaStreamSynchronize(nullptr));
        } else if (kind=="pinned" || kind=="wc" || kind=="registered"){
            if(kind=="registered") {
                require(!posix_memalign(&host,65536,cap),"posix_memalign");
                RT_CHECK(cudaHostRegister(host,cap,cudaHostRegisterMapped));
                registered=true;
            } else {
                RT_CHECK(cudaHostAlloc(&host,cap,cudaHostAllocMapped|(kind=="wc"?cudaHostAllocWriteCombined:0)));
            }
            RT_CHECK(cudaHostGetDevicePointer(&ptr,host,0));
        } else if(kind=="vmm"){
            CUmemAllocationProp prop{};
            prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location={CU_MEM_LOCATION_TYPE_DEVICE,0};
            size_t gran=0;
            RT_CHECK(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
            cap=(n+gran-1)/gran*gran;
            RT_CHECK(cuMemCreate(&h,cap,&prop,0));owned=true;
            RT_CHECK(cuMemAddressReserve(&va,cap,0,0,0));
            RT_CHECK(cuMemMap(va,cap,0,h,0));mapped=true;
            CUmemAccessDesc access{};
            access.location=prop.location;
            access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            RT_CHECK(cuMemSetAccess(va,cap,&access,1));
            ptr=reinterpret_cast<void*>(va);
        } else throw std::runtime_error("unknown storage "+kind);
    }
    ~Allocation(){
        if(kind=="vmm"){
            if(mapped)cuMemUnmap(va,cap);
            if(va)cuMemAddressFree(va,cap);
            if(owned)cuMemRelease(h);
        } else if(kind=="registered"){
            if(registered)cudaHostUnregister(host);
            free(host);
        } else if(host)cudaFreeHost(host);
        else if(ptr)cudaFree(ptr);
    }
};
struct Mapping:Owner {
    cudlaDevHandle dev=nullptr;
    uint64_t *p=nullptr;
    void reg(Engine &e, Allocation &b, size_t n) {
        require(b.ptr && n<=b.cap && !dev,"bad registration");
        dev=e.d;
        RT_CHECK(cudlaMemRegister(dev,static_cast<const uint64_t*>(b.ptr),n,&p,0));
        require(p!=nullptr,"null mapping");
    }
    ~Mapping(){if(p)cudlaMemUnregister(dev,p);}
};
} // namespace trip
