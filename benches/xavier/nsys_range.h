#pragma once
#include <cuda_runtime_api.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
// The CUDA 12.6 runtime on the Fedora board exports both public
// functions but omits the optional profiler API development package.
// https://docs.nvidia.com/cuda/archive/12.6.3/cuda-runtime-api/group__CUDART__PROFILER.html
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);
#endif
