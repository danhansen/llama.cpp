# SM72 kernels on Jetson AGX Xavier

This branch targets a single 32K sequence on a 32 GB Xavier, CUDA 12.6 and SM72. Its starting point is `8142a9c76663bf117b3583eea5c25f170f9e47f6`. The tests use Qwen4 35B A3B with F16 KV, full GPU offload and lazy access to the second GGUF shard. Keep both shards together. A 32,640-token prompt leaves room for 128 generated tokens.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 -DGGML_CUDA_NCCL=OFF \
    -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FORCE_MMQ=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CONNECT=OFF
cmake --build build -j 4 --target llama-server llama-bench
bash benches/xavier/build.sh build
```

Set `CUDA_HOME` to the toolkit directory. Set `NVTX_INCLUDE` to the directory containing `nvtx3` if these headers are installed separately.

## Single-stream server

Set `MODEL` to the first local GGUF file. The grouped expert kernels are opt-in. Set `GGML_CUDA_SM72_MMA=7` to enable the tested expert paths. The draft limit affects proposals only. The target still scores the full vocabulary. To test direct generation omit the draft settings and speculative options.

```bash
export GGML_CUDA_SM72_MMA=7 GGML_CUDA_SM72_DRAFT=65536
build/bin/llama-server -m "$MODEL" -ngl 99 -lm dio -lzm on -fit off \
    -c 32768 -np 1 -t 4 -fa on -b 512 -ub 512 --temp 0 -s 72 \
    --ctx-checkpoints 0 --cache-ram 0 --no-cache-prompt --no-mmproj \
    --spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 2 --spec-draft-p-min 0
```

## Isolated attention checks

The index test checks both output arrays against an independent CPU implementation, including holes, partial groups, exceptional scores and duplicate picks. The attention test collects the fifth attention layer on a fixed source file, then reuses the inputs and live rows for each dispatch. The large binary captures stay in the scratch directory. Callback recording changes the execution schedule. Only the subsequent replay is timed.

```bash
export GGML_CUDA_DISABLE_GRAPHS=1
build/bin/pick_lab time
samples=$(mktemp -d)
build/bin/attention_capture "$MODEL" ggml/src/ggml-cuda/ggml-cuda.cu "$samples"
build/bin/attention_replay time "$samples"
```

Repeat each timing run with `profile` in place of `time` under Nsight Systems. Use `--trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop`. The tests label each case with an NVTX range. The default `GGML_CUDA_SM72_FLASH=3` enables both dense and indexed MMA. For the four-query indexed path, add 4 to alternate heads in launch order or 8 to round the upper bound to 256 instead of 32.

The 32K, three-query index test took 96.35 microseconds before fusion and 9.16 after fusion on one Xavier. For 2,048 queries the same comparison took 5.86 and 1.18 milliseconds. These are list and mask construction times. Full request timings include model execution, row lookup, cache state and generation.

## Applying the kernels to another model

The CUDA code dispatches on operators, data types, tensor dimensions and device capabilities. The Qwen4 graph builder still owns the indexed attention policy, Engram prefetch and draft vocabulary limit. Keep these choices local to the architecture. The grouped expert path uses the same kernels across compatible models.

| Operation | Conditions on this branch |
| --- | --- |
| Prompt gate and up | F32 activations and contiguous Q4_K, Q5_K or Q6_K experts. SwiGLU uses matched gate and up tensors, input and route IDs. |
| Grouped dimensions | Hidden width 512 through 8192 in multiples of 512. Intermediate width 256 through 16384 in multiples of 64. Two through 16 selected routes, at most 512 experts, 32 through 2048 input tokens. |
| Fused down projection | Same routes and inverse dimensions. K-quant reduction width must contain complete 256-element blocks. If the down format is unsupported the gate and up pair can still run. |
| Dense attention with separate values | One query head per KV head with width 192 for queries and keys, 128 for values. Single sequence, F16 keys, values and padded mask. No indexed bias, sinks or softcap. |
| Short verification | Several specialized kernels still require particular input widths and route counts. The extended prompt dispatch does not imply those fast paths will run. |

These bounds describe eligible layouts. They do not predict throughput. Avoid adding a template for every model dimension. The compiled specializations implement quantization formats, fragment layout, tile width and fused epilogues. The graph supplies expert count, route count and the dimensions used in the strides, grid and scratch space. The 2048-wide gather keeps a compile-time stride.

### Check a new layout

```bash
bash benches/xavier/build.sh build
export GGML_CUDA_SM72_MMA=7
build/bin/check_mha
GGML_CUDA_SM72_CHAIN=1 build/bin/moe_lab time
GGML_CUDA_SM72_CHAIN=0 build/bin/moe_lab time
source_file=ggml/src/ggml-cuda/ggml-cuda.cu
build/bin/sequence_lab time "$MODEL" "$source_file" mixed 512 5
```

Run the same timed tests under the profiler with `profile` in place of `time`. Check that the expected `sm72_imma_moe` launches appear inside each input range and that the reported output hashes match the timed run. Compare a separate process with `GGML_CUDA_SM72_MMA=0` to disable these grouped products. That switch leaves the attention dispatch unchanged.

The shape test checks four complete output vectors per case against CPU dequantization and double-precision dot products. It also checks zero inputs, padded route IDs and finite values across each full output tensor. Add cases in `moe_lab.cpp`. The sequence test accepts any compatible local model and tokenizable text. It warms up once, scores the same positions on every repetition, and optionally writes raw float logits from the first repetition. `direct` runs one-token steps, `mixed` also runs three-token verification and `rollback` requires recurrent partial rollback. The generator may accept fewer than three verified positions.

### Measurements on one AGX Xavier

DeepSeek-Coder-V2-Lite-Instruct Q4_K_M uses 64 experts, six selected routes, a hidden width of 2048 and an intermediate width of 1408. Its Q4_K gate and up matrices qualified. Its Q5_0 and Q8_0 down matrices took their original paths. A warm 512-token forward pass on fixed source text with a 32768-token allocation produced these medians over five repetitions per cell.

| SM72 gate and up | 192 by 128 CUDA attention | Prefill tokens/s |
| --- | --- | ---: |
| Off | Off | 262.9 |
| On | Off | 325.1 |
| Off | On | 393.5 |
| On | On | 546.6 |

The first row used commit `ff83be2`, the second used `da8b5c1` and the final two used `a11870a` with the grouped products disabled and enabled respectively. Both features together reduced the scheduler's graph splits from 56 to two. The 27 scored positions agreed on the most likely token in all four runs. Scores changed, so this short smoke test cannot establish generation quality. The figures cover fixed-input forward passes and exclude model loading and text generation overhead.
