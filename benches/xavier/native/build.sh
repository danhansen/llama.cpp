#!/usr/bin/env bash
# Build on the Jetson using its matching driver UAPI. If cross-compiling
# Rust on a host, supply DLA_RUST_LIB pointing at its ARM64 staticlib.
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == aarch64 ]] || { echo "Build the Tegra adapter on the board" >&2; exit 2; }
uapi=${TEGRA_UAPI:?set TEGRA_UAPI to the Tegra include/uapi directory}
cuda=${CUDA_HOME:-/usr/local/cuda}
for h in nvmap nvdev_fence nvhost_nvdla_ioctl; do test -f "$uapi/linux/$h.h"; done
if [[ -z ${DLA_RUST_LIB:-} ]]; then
    cargo build --release --locked --features runtime --lib
    DLA_RUST_LIB=target/release/libtegra_dla.a
fi
mkdir -p out
nvcc=${NVCC:-$cuda/bin/nvcc}
flags=(-std=c++17 -arch=sm_72 -O3 -ccbin "${CUDAHOSTCXX:-g++}" -Iinclude)
if [[ -n ${NVTX_INCLUDE:-} ]]; then flags+=(-DDLA_NVTX -I"$NVTX_INCLUDE"); fi
"$nvcc" "${flags[@]}" tests/slices.cu -o out/slices
"$nvcc" "${flags[@]}" -I"$uapi" -c backend/platform.cu -o out/platform.o
libs=(out/platform.o "$DLA_RUST_LIB" "-L$cuda/lib64/stubs" -lcuda -ldl -lpthread -lm)
"$nvcc" "${flags[@]}" tests/check.cu "${libs[@]}" -o out/check
"$nvcc" "${flags[@]}" tests/reuse.cu "${libs[@]}" -o out/reuse
if [[ ${DLA_COMPARE:-0} == 1 ]]; then
    : "${NVTX_INCLUDE:?set NVTX_INCLUDE for the scheduling comparison}"
    "$nvcc" "${flags[@]}" tests/compare.cu "${libs[@]}" -lcudla -Xcompiler -pthread -o out/compare
fi
