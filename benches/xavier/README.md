# Qwen4 on Jetson AGX Xavier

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
