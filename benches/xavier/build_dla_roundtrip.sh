#!/usr/bin/env bash
# Build independently of ggml. All dependencies are supplied by the caller.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(realpath "$1")
cuda=${CUDA_HOME:-/usr/local/cuda}
cxx=${CXX:-g++}
flags=(-O3 -std=c++17 -arch=sm_72 -ccbin "$cxx" -I"${NVTX_INCLUDE:-$cuda/include}")
libs=(-lcudla -lcuda -ldl)
if [[ -n ${NVSCI_INCLUDE:-} ]]; then
    flags+=(-DTRIP_SCI -I"$NVSCI_INCLUDE")
    libs+=(-L"${NVSCI_LIB:?Set NVSCI_LIB with NVSCI_INCLUDE}" -lnvscibuf -lnvscisync)
fi
"${NVCC:-$cuda/bin/nvcc}" "${flags[@]}" "$src/dla_roundtrip.cu" "${libs[@]}" -o "$out/roundtrip"
"${NVCC:-$cuda/bin/nvcc}" "${flags[@]}" "$src/dla_register.cu" "${libs[@]}" -o "$out/register"
"${NVCC:-$cuda/bin/nvcc}" "${flags[@]}" "$src/dla_precision.cu" "${libs[@]}" -o "$out/precision"
if [[ -n ${TENSORRT_INCLUDE:-} ]]; then
    "$cxx" -O2 -std=c++17 -I"$cuda/include" -isystem "$TENSORRT_INCLUDE" \
        "$src/dla_roundtrip_build.cpp" -L"${TENSORRT_LIB:?Set TENSORRT_LIB with TENSORRT_INCLUDE}" \
        -l:libnvinfer.so.8 -o "$out/compile"
fi
