#!/usr/bin/env bash
# Keep the tested builder and the cuDLA process on separate library paths.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(realpath "$1")
cuda=${CUDA_HOME:-/usr/local/cuda}
cxx=${CXX:-g++}
"${NVCC:-$cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_72 -ccbin "$cxx" \
    -I"${NVTX_INCLUDE:-$cuda/include}" "$src/dla_activation.cpp" \
    -L"$cuda/lib64" -lcudla -lcudart -L"$cuda/lib64/stubs" -lcuda -ldl -o "$out/activation"
if [[ -n ${TENSORRT_INCLUDE:-} ]]; then
    "$cxx" -std=c++17 -O2 -I"$cuda/include" -isystem "$TENSORRT_INCLUDE" \
        "$src/dla_activation_build.cpp" -L"${TENSORRT_LIB:?Set TENSORRT_LIB with TENSORRT_INCLUDE}" \
        -l:libnvinfer.so.8 -o "$out/build-activation"
fi
