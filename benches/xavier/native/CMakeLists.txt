# Opt-in adapter for locally compiled T194 modules. CUDA units here need
# precise division, so do not inherit ggml-cuda's -use_fast_math setting.
cmake_minimum_required(VERSION 3.18)

if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    message(FATAL_ERROR "LLAMA_XAVIER_DLA requires a Linux AArch64 target")
endif()
if (NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^72(-real)?$")
    message(FATAL_ERROR "Use -DCMAKE_CUDA_ARCHITECTURES=72 for the Xavier DLA provider")
endif()

find_package(CUDAToolkit 12 REQUIRED)
find_package(Threads REQUIRED)
set(TEGRA_UAPI "$ENV{TEGRA_UAPI}" CACHE PATH "Directory containing the matching Tegra linux/ UAPI headers")
set(DLA_RUST_LIB "$ENV{DLA_RUST_LIB}" CACHE FILEPATH "Runtime-enabled AArch64 libtegra_dla.a")
set(NVTX_INCLUDE "$ENV{NVTX_INCLUDE}" CACHE PATH "Optional directory containing nvtx3")
foreach (header IN ITEMS nvmap nvdev_fence nvhost_nvdla_ioctl)
    if (NOT EXISTS "${TEGRA_UAPI}/linux/${header}.h")
        message(FATAL_ERROR "Missing ${header}.h. Set TEGRA_UAPI to the directory containing linux/")
    endif()
endforeach()
if (NOT EXISTS "${DLA_RUST_LIB}" OR NOT DLA_RUST_LIB MATCHES "/libtegra_dla[.]a$")
    message(FATAL_ERROR "Set DLA_RUST_LIB to the AArch64 archive built with --features runtime")
endif()

add_library(xavier-dla OBJECT backend/platform.cu glimmer/provider.cu)
set_target_properties(xavier-dla PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(xavier-dla PRIVATE include "${TEGRA_UAPI}"
    "${PROJECT_SOURCE_DIR}/ggml/include" "${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda")
target_compile_options(xavier-dla PRIVATE -Xcompiler=-fvisibility=hidden)
if (NVTX_INCLUDE)
    target_compile_definitions(xavier-dla PRIVATE DLA_NVTX)
    target_include_directories(xavier-dla PRIVATE "${NVTX_INCLUDE}")
endif()
target_compile_definitions(xavier-dla PRIVATE GGML_CUDA_SM72_PROVIDER)
# The graph-scoped Lt plans also instantiate std::optional in mm.cu.
target_compile_features(ggml-cuda PRIVATE cuda_std_17)
target_compile_definitions(ggml-cuda PRIVATE GGML_CUDA_SM72_PROVIDER)
target_sources(ggml-cuda PRIVATE $<TARGET_OBJECTS:xavier-dla>)
target_link_options(ggml-cuda PRIVATE "LINKER:--exclude-libs,libtegra_dla.a")
target_link_libraries(ggml-cuda PRIVATE "${DLA_RUST_LIB}" CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS} m)
