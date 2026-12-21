#!/usr/bin/env bash
# Build the same checks against either a CPU-only or a CUDA build of ggml-base.
set -euo pipefail
cd "$(dirname "$0")"/../..
if (( $# > 2 )) || [[ ${2:-} != "" && $2 != --build-only ]]; then
    echo "usage: bash benches/xavier/check_host.sh [build-directory [--build-only]]" >&2
    exit 2
fi
bin=$(realpath "${1:-build}/bin")
root=benches/xavier
compile_check() {
    local source=$1 output=$2
    "${CXX:-g++}" -std=c++17 -O3 -UNDEBUG -Iggml/include "$root/$source.cpp" \
        -L"$bin" -Wl,-rpath,"$bin" -lggml-base -o "$bin/$output"
    if [[ $build_only == 0 ]]; then
        "$bin/$output"
    fi
}
build_only=0
if [[ ${2:-} == --build-only ]]; then build_only=1; fi
for unit in check_tree check_moe_policy check_attn_policy; do
    compile_check "$unit" "$unit"
done
for unit in graph route; do
    compile_check "native/glimmer/test-$unit" "check_glimmer_$unit"
done
if [[ $build_only == 0 ]]; then
    python3 -B -m unittest discover -s "$root" -p 'test_*.py'
fi
