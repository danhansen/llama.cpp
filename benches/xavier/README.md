# SM72 kernels on Jetson AGX Xavier

This branch starts at `8142a9c76663bf117b3583eea5c25f170f9e47f6` and targets one request at a time on a 32 GB Jetson AGX Xavier with CUDA 12.6. The settings below apply to the named workloads. Building llama.cpp does not select either model preset.

The Qwen4 35B A3B runs below use a 32,768-token slot, F16 KV, full GPU offload and lazy access to the second GGUF shard. Keep both shards together. A 32,640-token prompt leaves room for at most 128 generated tokens.

For the dense text model, see [Muse Glimmer 1.5 on Xavier](MUSE.md). Its guide includes prefill and DFlash2 switches, kernel checks and paired accuracy measurements. A separate [native prefill guide](native/GLIMMER.md) describes the optional GPU and DLA build.

For kernel work, start with the [AGX Xavier tuning guide](SM72.md). It connects NVIDIA's Volta and Tegra documentation to measured tile sizes, register thresholds and bandwidth on SM 7.2.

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

### Check on a CPU host

Run from the repository root. The checks cover grouped expert and indexed attention dispatch, DFlash2 tree construction, Glimmer graph matching and callback order, cache configuration and the Python launchers. They need a shared build of ggml-base, a C++17 compiler and Python 3.10 or newer. No GGUF, CUDA or driver is needed.

```bash
cmake -S . -B build-host -G Ninja -DGGML_CUDA=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build-host --target ggml-base test-graph-reuse-unified
bash benches/xavier/check_host.sh build-host
ctest --test-dir build-host --output-on-failure -R '^test-graph-reuse-unified$'
```

The CTest also checks the Qwen4 draft vocabulary policy and graph reuse. See [the native runtime](native/README.md) for device tests.

### Scheduling routed experts

For fused INT8 gate, up and down products with 32-column tiles, `GGML_CUDA_SM72_MOE_ORDER=4` partitions work by tile width on the GPU. It schedules up to four neighboring wide tiles together to reuse expert weights. The scheduler preserves the route and output indices. The group can shrink to divide the launch grid. Values 1, 2, 4, 8 and 16 enable partitioning. Zero or an unset variable keeps the original order. Use a fresh process for each setting.

Compare hashes for the same routes and weights, then time the whole prompt. In a separate CUDA trace look for one `sm72_split_tiles` launch and four `sm72_imma_moe` launches per eligible chain. Check the GPU time for all five kernels together. The best group depends on the distribution of expert loads.

## Single-stream Qwen4

Set `MODEL` to the first local GGUF file. For the Q4_K_XL build with the Q8 table, start with grouped expert products and a 2,048-token microbatch for prompt processing. Smaller 512-token batches are useful on tighter memory budgets and were used for the early MTP tests. The following Bash example runs a single loopback slot.

```bash
export GGML_CUDA_SM72_MMA=7 GGML_CUDA_SM72_MOE_ORDER=4
options=(-m "$MODEL" -ngl 99 -lm dio -lzm on -fit off
    -c 32768 -np 1 -t 4 -fa on -b 2048 -ub 2048 --temp 0 -s 72
    --ctx-checkpoints 0 --cache-ram 0 --no-cache-prompt --no-mmproj)
LLAMA_QWEN4_MTP_ROWS=65536 build/bin/llama-server "${options[@]}" \
    --spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 2 --spec-draft-p-min 0
```

For direct generation use `build/bin/llama-server "${options[@]}"`. For full-vocabulary MTP leave both `LLAMA_QWEN4_MTP_ROWS` and the older `GGML_CUDA_SM72_DRAFT` unset. The former takes precedence. The model policy applies to single-token draft projections with the expected 248,320-entry vocabulary. It looks back up to 48 tokens, widens the shortlist for high IDs and uses all rows for short histories, transformed outputs, adapters and unsupported layouts. It never truncates the target projection.

For the Qwen4 prefill breakdown and the controlled expert replay, see [Qwen4 routing and grouped products](QWEN_PREFILL.md).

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

For a single sequence with all layers on one SM72 GPU, the F16 head-256 policy uses a dense mask up to a padded KV extent of 10,240 for prompts and 3,072 for batches of up to eight tokens. Beyond these limits, four queries share a row list during prefill and small batches get one list per query. To test earlier crossovers set `GGML_CUDA_SM72_INDEX_PROMPT`, `GGML_CUDA_SM72_INDEX_DECODE` (one query) or `GGML_CUDA_SM72_INDEX_VERIFY` (two to eight queries) before startup. Each accepts multiples of 256 from 2,048 through its default. Compare both timing and model scores at the boundary because the order of floating point operations can change.

The 32K, three-query index test took 96.35 microseconds before fusion and 9.16 after fusion on one Xavier. For 2,048 queries the same comparison took 5.86 and 1.18 milliseconds. These are list and mask construction times. Full request timings include model execution, row lookup, cache state and generation.

## Applying the kernels to another model

The CUDA code dispatches on operators, data types, tensor dimensions and device capabilities. The Qwen4 graph builder owns selection semantics, Engram prefetch and the draft vocabulary limit. The optional backend procedure `ggml_backend_dev_attn_rows_v1` recommends a mask or a row group size. The graph falls back to the generic row list if the procedure is absent or declines a shape. The grouped expert path uses the same kernels across compatible models.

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

## Optional rolling replay for scalar Gated DeltaNet

Set `LLAMA_SM72_REPLAY=8` before starting the process to try the output-only recurrence in [ReplaySSM](https://arxiv.org/abs/2610.13778). Leave it unset for the normal path. The capacity can be 3 through 32 updates per bank. There are two banks. When a step would overflow, the kernel commits the accepted history, then appends the new corrections to the other bank. The convolution window advances by the accepted part of the most recent batch.

Use one sequence, GPU state, 128-wide scalar-decay heads, FP32 recurrent state, and zero through two rollback slots. Use the same build and capacity when loading saved state. The checkpoint and keys are packed by lane. Output-only reduction changes floating point results. Recheck quality and throughput on each workload. The number of updates in a bank stays bounded as total prompt length grows.

```bash
bash benches/xavier/build.sh build
build/bin/replay_lab time 3 16
build/bin/replay_lab profile 3 16
LLAMA_SM72_REPLAY=8 build/bin/sequence_lab time "$MODEL" ggml/src/ggml-cuda/ggml-cuda.cu rollback 128 2
```

Use the profile invocation under Nsight as above. The first numeric argument selects packed layout 3. The second controls the maximum number of independent kernel sequences. The model path still requires one sequence. For the direct comparison, use `direct` in place of `rollback` and repeat both workloads with replay unset.

With an eight-update bank on Xavier the kernel averaged 43.21 µs for one token versus 51.03 µs for ordinary direct updates. It averaged 74.44 µs for three verified tokens versus 91.48 µs with ordinary pending updates. These are means over a steady cycle, including flushes and assuming full acceptance. The sampled checkpoint and output relative L2 error versus the CPU recurrence was below 1.35e-7 in all 158 profiled configurations.

A fixed-input Qwen4 check agreed on the top token at 73 of 74 scored verification positions and 40 of 41 direct positions. With a 512-token physical batch, a two-token MTP draft and 128 generated tokens, an 8,192-token prompt gave 33.15 generated tokens/s with replay and 33.38 without. A 32,640-token prompt gave 33.24 and 33.58 respectively. These are single runs. The shorter recurrent kernel did not give a demonstrated end-to-end gain.
