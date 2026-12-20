// Registered, page-aligned ordinary memory is shared by CUDA and NvMap.
// There is no host allocation export through the CUDA DMA-BUF interface.
#pragma once
#include "device.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
namespace xdla {
struct CudaError : std::runtime_error { using std::runtime_error::runtime_error; };
inline void check_cuda(cudaError_t err,const char *op) {
    if (err != cudaSuccess) throw CudaError(std::string(op)+" "+cudaGetErrorName(err));
}
inline void check_cu(CUresult rc,const char *op) {
    const char *name = nullptr;
    if (rc == CUDA_SUCCESS) return;
    cuGetErrorName(rc,&name);
    throw CudaError(std::string(op)+" "+(name?name:"driver error"));
}
class Registered : Unique {
    int client;
    size_t size;
    void *ptr = MAP_FAILED;
    void *remote = nullptr;
    uint32_t handle = 0;
    int shared = -1;
    bool registered = false;
public:
    Registered(int v, size_t n):client(v) {
        require(n > 0 && n <= (128U<<20), "shared allocation size");
        size = (n+65535)&~size_t(65535);
        ptr = mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (ptr == MAP_FAILED) checked(-1,"anonymous map");
        try {
            std::memset(ptr,0,size);
            nvmap_create_handle_from_va op{};
            op.va = uintptr_t(ptr);
            op.size = uint32_t(size);
            op.flags = (0x1600u<<16)|3u;
            checked(ioctl(client,NVMAP_IOC_FROM_VA,&op),"map memory in NvMap");
            handle = op.handle;
            require(handle != 0, "null NvMap handle");
            nvmap_create_handle fd{};
            fd.handle = handle;
            checked(ioctl(client,NVMAP_IOC_GET_FD,&fd),"export from NvMap");
            shared = checked(fd.fd,"get descriptor");
            check_cuda(cudaHostRegister(ptr,size,cudaHostRegisterMapped),"register");
            registered=true;
            check_cuda(cudaHostGetDevicePointer(&remote,ptr,0),"CUDA view");
        } catch (...) {
            reset();
            throw;
        }
    }
    void reset() noexcept {
        if (registered) {
            if (cudaHostUnregister(ptr)!=cudaSuccess) std::fputs("unregister failed\n",stderr);
            registered=false;
        }
        if (shared>=0) close_check(close(std::exchange(shared,-1)),"close registered dma-buf");
        if (handle) close_check(ioctl(client,NVMAP_IOC_FREE,static_cast<unsigned long>(std::exchange(handle,0))),"free registered allocation");
        if (ptr!=MAP_FAILED) close_check(munmap(std::exchange(ptr, MAP_FAILED),size),"unmap");
    }
    ~Registered() {reset();}
    uint32_t fd() const {return uint32_t(shared);}
    void *gpu(size_t off=0) const {
        require(off<size,"device extent");
        return static_cast<char *>(remote)+off;
    }
    uint32_t observe(size_t off) const {
        require(!(off&3) && off<=size-4,"counter");
        return __atomic_load_n(reinterpret_cast<uint32_t *>(static_cast<char *>(ptr)+off),__ATOMIC_ACQUIRE);
    }
    void write(cudaStream_t s, size_t off, uint32_t value) const {
        require(!(off&3) && off<=size-4,"counter");
        check_cu(cuStreamWriteValue32(s,CUdeviceptr(gpu(off)),value,0),"write semaphore");
    }
    void wait(cudaStream_t s, size_t off, uint32_t value) const {
        require(!(off&3) && off<=size-4,"counter");
        check_cu(cuStreamWaitValue32(s,CUdeviceptr(gpu(off)),value,CU_STREAM_WAIT_VALUE_GEQ),"wait semaphore");
    }
};
} // namespace xdla
