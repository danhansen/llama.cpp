// Estimate the resident warp ceiling from Nsight Systems launch metadata.
// This does not measure actual active or eligible warps over time.
#include <cuda_runtime_api.h>
#include <cuda_occupancy.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char ** argv) {
    if (argc!=5) {
        std::fprintf(stderr,"usage: dense_occupancy THREADS REGISTERS STATIC_BYTES DYNAMIC_BYTES\n");
        return 1;
    }
    cudaDeviceProp raw{};
    if (cudaGetDeviceProperties(&raw,0)!=cudaSuccess || raw.major!=7 || raw.minor!=2) return 2;
    const int threads=std::atoi(argv[1]);
    cudaFuncAttributes attr{};
    attr.numRegs=std::atoi(argv[2]);
    attr.sharedSizeBytes=std::atoi(argv[3]);
    attr.maxDynamicSharedSizeBytes=std::atoi(argv[4]);
    attr.maxThreadsPerBlock=raw.maxThreadsPerBlock;
    if (threads<1 || threads>raw.maxThreadsPerBlock || threads%raw.warpSize || attr.numRegs<1 ||
        attr.numRegs>255 || attr.maxDynamicSharedSizeBytes<0 ||
        attr.sharedSizeBytes+attr.maxDynamicSharedSizeBytes>raw.sharedMemPerBlockOptin) return 3;
    const cudaOccDeviceProp device(raw);
    const cudaOccFuncAttributes fn(attr);
    const cudaOccDeviceState state;
    cudaOccResult result{};
    auto rc=cudaOccMaxActiveBlocksPerMultiprocessor(&result,&device,&fn,&state,threads,attr.maxDynamicSharedSizeBytes);
    if (rc!=CUDA_OCC_SUCCESS || !result.activeBlocksPerMultiprocessor) return 4;
    std::printf("device %s, SMs %d, thread slots %d, registers %d, shared bytes %zu\n",
                raw.name,raw.multiProcessorCount,raw.maxThreadsPerMultiProcessor,
                raw.regsPerMultiprocessor,raw.sharedMemPerMultiprocessor);
    const int active=threads*result.activeBlocksPerMultiprocessor;
    std::printf("threads %d, regs/thread %d, allocated regs/block %d, shared bytes/block %zu, "
                "blocks/SM %d, max warps %d of %d, occupancy upper bound %.3f%%\n",
                threads,attr.numRegs,result.allocatedRegistersPerBlock,result.allocatedSharedMemPerBlock,
                result.activeBlocksPerMultiprocessor,active/raw.warpSize,raw.maxThreadsPerMultiProcessor/raw.warpSize,
                100.0*active/raw.maxThreadsPerMultiProcessor);
}
