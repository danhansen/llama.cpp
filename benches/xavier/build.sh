#!/usr/bin/env bash
# Run after building the fork with the CUDA backend enabled.
set -euo pipefail
cd "$(dirname "$0")"/../..
bin=$(realpath "${1:-build}/bin")
cuda=${CUDA_HOME:-/usr/local/cuda}
include=${NVTX_INCLUDE:-$cuda/include}
flags=(-O3 -std=c++17 -Iggml/include -Iinclude -I"$cuda/include" -I"$include")
libs=(-L"$bin" -Wl,-rpath,"$bin" -L"$cuda/lib64" -lggml-cuda -lggml-base -lcudart -ldl)
"${CXX:-g++}" -O3 -std=c++17 benches/xavier/check_tree.cpp -o "$bin/check_tree"
for unit in check_moe_policy check_attn_policy; do
    "${CXX:-g++}" -O3 -std=c++17 -Iggml/include "benches/xavier/$unit.cpp" \
        -L"$bin" -Wl,-rpath,"$bin" -lggml-base -o "$bin/$unit"
done
for unit in generic_loss score_windows score_tail; do
    "${CXX:-g++}" "${flags[@]}" -fopenmp "benches/xavier/$unit.cpp" "${libs[@]}" -lllama -lggml -o "$bin/$unit"
done
"${CXX:-g++}" "${flags[@]}" benches/xavier/route_live.cpp "${libs[@]}" -lllama -lggml \
    -Wl,--export-dynamic -o "$bin/route_live"
for unit in chain_lab expert_split route_grid route_lab sequence_lab muse_history replay_tokens replay_lab dense_lab check_outliers check_cache check_stream dense_occupancy gqa_lab check_mha check_mha96 moe_lab pick_lab attention_replay attention_capture; do
    extra=()
    if [[ $unit == route_grid || $unit == attention_capture || $unit == sequence_lab || $unit == muse_history || $unit == replay_tokens || $unit == check_mha96 ]]; then extra=(-lllama -lggml); fi
    "${CXX:-g++}" "${flags[@]}" "benches/xavier/$unit.cpp" "${libs[@]}" "${extra[@]}" -o "$bin/$unit"
done
"${NVCC:-$cuda/bin/nvcc}" -ccbin "${CXX:-g++}" -O3 -std=c++17 -arch=sm_72 -I"$include" \
    benches/xavier/dense_roof.cu -lcublas -ldl -o "$bin/dense_roof"
"${CXX:-g++}" "${flags[@]}" benches/xavier/dense_lt.cpp -L"$cuda/lib64" -lcublasLt -lcudart -o "$bin/dense_lt"
for unit in dense_tiles dense_paths dense_half; do
    "${NVCC:-$cuda/bin/nvcc}" -ccbin "${CXX:-g++}" -O3 -std=c++17 -arch=sm_72 -I"$include" \
        "benches/xavier/$unit.cu" -lcublas -lcublasLt -ldl -o "$bin/$unit"
done

"${NVCC:-$cuda/bin/nvcc}" -ccbin "${CXX:-g++}" -std=c++17 -O3 -arch=sm_72 \
    -Iggml/include -I"$include" benches/xavier/qkv_probe.cu -lcublas -lcublasLt -ldl \
    -L"$bin" -Xlinker -rpath -Xlinker "$bin" -lggml-base -o "$bin/qkv_probe"

# Verify the relative GGUF access and reorder costs on synthetic inputs.
"${NVCC:-$cuda/bin/nvcc}" -ccbin "${CXX:-g++}" -std=c++17 -O3 -arch=sm_72 --use_fast_math \
    -Xptxas=-v -I"$include" benches/xavier/dense_layout.cu -lcublas -lcublasLt -ldl -o "$bin/dense_layout"

# Optional microbenchmarks require a Muse Q4_K GGUF at run time.
for unit in stream_probe tight_probe verify_probe tile_probe; do
    "${NVCC:-$cuda/bin/nvcc}" -ccbin "${CXX:-g++}" -std=c++17 -O3 -arch=sm_72 --use_fast_math \
        -Xptxas=-v -Iggml/include -I"$include" "benches/xavier/$unit.cu" \
        -L"$bin" -Xlinker -rpath -Xlinker "$bin" -lggml-base -lcublas -ldl -o "$bin/$unit"
done
