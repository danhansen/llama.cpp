# Glimmer prefill on both Xavier DLAs

The optional provider runs selected linear projections during text prefill. It needs a single SM72 device, both Xavier DLA engines, matching Linux driver headers and trusted, locally compiled programs for [the reference Glimmer weights](../MUSE.md#files-and-build). The normal GPU build has none of these DLA dependencies. For that path follow the [ordinary build instructions](../README.md#build).

## What runs where

By default only complete 2,048-token microbatches with the expected graph can use the provider. An optional 1,024-token plan covers expansion only. The two engines share input packing work with CUDA. Each uses its own queue. The GPU continues computing the other output rows or an independent attention branch. CUDA joins the results on the consumer stream.

| Projection | Work on the two DLAs | GPU work |
|---|---|---|
| Attention gates | Gate matrix for blocks 0 through 50 | Query, key, value, attention, sigmoid, multiplication and output projection |
| Feed-forward expansion | Last 8,192 output rows of up and gate in blocks 13–40 or 8–46 | Remaining rows, activation and combination |
| Feed-forward contraction | Last 2,304 output rows in blocks 0, 1, 12, 24, 31, 37 and 50 | Remaining rows and correction for eight selected contraction output channels |

The bank keeps programs and filter weights ready between full microbatches. The smaller bank uses 28 expansion layers and the larger one uses 39. They have the same gates and contraction layers. The last transformer block can have fewer output rows and stays on the GPU. Unmatched tails, direct decode, draft generation and verification use the ordinary GPU path.

Before loading the bank, the backend checks fusion and input scales and selects zero-workspace INT8 tensor-core algorithms for the three GPU matrix shapes. Those algorithms live for one graph evaluation. If CUDA cannot run any required split, the complete graph stays on the GPU. Disabling CUDA fusion or scheduling the graph across concurrent CUDA streams also prevents DLA participation.

## Build the optional backend

Run these commands from the llama.cpp root on a T194 Linux system. The native scheduler needs Rust 1.88 or newer. To cross-compile just the Rust archive use the [AArch64 instructions](README.md#streaming-on-xavier) and set `DLA_RUST_LIB` to its location on the board.

```bash
cd benches/xavier/native
cargo test --locked --features runtime
cargo build --release --locked --features runtime --lib
export DLA_RUST_LIB="$PWD/target/release/libtegra_dla.a"
cd ../../..
export TEGRA_UAPI=/path/to/matching/tegra/include/uapi

cmake -S . -B build-dla -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 -DGGML_CUDA_NCCL=OFF \
    -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FORCE_MMQ=OFF \
    -DLLAMA_XAVIER_DLA=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CONNECT=OFF
cmake --build build-dla -j 4 --target llama-server llama-bench
build-dla/bin/llama-server --list-devices
```

The expected capability line is `CUDA graph provider: glimmer-dla-v1`. This is part of the device listing even with `--log-disable`. Use a clean build directory when changing the UAPI, archives or compiler. The provider compiles separately from the CUDA kernels that use fast math. Keep the provider's divisions precise. Setting `NVTX_INCLUDE` to the directory containing `nvtx3` at configure time adds scheduling ranges.

## Supply an existing bank

Set `MODEL` and `DRAFT` as in [local inference](../MUSE.md#local-inference). Set `BANK` to a trusted, immutable directory prepared for these exact weights. Keep the original tree under that directory.

The launcher checks environment variables for alternate model sources and placements that can split the graph. Also check system and user llama.cpp configuration files for extra shards, adapters and placement overrides. A provider in the device listing confirms backend support. Use the per-batch trace below to confirm that it ran.

| Path | Contents |
|---|---|
| `layout/tight/tiles/` and `layout/tight/down/` | Compiled INT8 expansion and contraction programs |
| `attn-layout/tight/equal_gate/` | Compiled INT8 attention gate programs |
| `tiles/`, `down/` and `equal_gate/` | Matching `.dla.gain` files and attention `.factor` files |

[The launcher](../glimmer_profile.py) enumerates all 1,243 or 1,419 inputs and checks the aggregate SHA-256 and the target GGUF before starting the model. This reads the files once and adds cold-start I/O. The weights, calibration outputs, compiled programs, proprietary compiler, firmware and kernel headers are external inputs. The Rust packer alone cannot recreate this bank. Use the GPU path if you do not have the matching files. Do not bypass the identity check or reuse these weights with a different model, adapters or modified projection scales.

```bash
# Check cooling and available RAM before loading this many resident weights.
ulimit -Sn 32768
python3 benches/xavier/muse_chat.py \
    --server build-dla/bin/llama-server --model "$MODEL" --draft "$DRAFT" \
    --preset balanced --dla-dir "$BANK" --dla-layers 28 --timings --chat
```

Use one client, one model and a dedicated process. Allow access to the devices described in [streaming on Xavier](README.md#streaming-on-xavier). The tested board used 64 KiB system pages. Confirm that the fan is turning at its intended speed and that thermal and memory telemetry are working before sustained inference. Monitor system memory, including the rest of the operating system. The 39-layer bank uses about 1,148 MiB more memory. Warmup and the first weight installation are separate from steady-state prompt timing.

## Short expansion on cached turns

With the 28-layer bank, add `--dla-short` to the command above. Keep the 2,048-token microbatch. A request with 3,072 cached tokens and 1,024 fresh tokens can now split the last 8,192 rows of the two FFN projections in layers 13–40. The GPU still handles attention and contraction. Other chunk sizes retain their usual dispatch.

The option requires 224 additional locally compiled programs and their 224 gain files. They follow the expansion paths above with `N1024` in place of `N2048`. Compile the actual shorter geometry and use its own task descriptors. Renaming a larger program is invalid. The launcher checks the target, full bank and short bank identities before starting. The programs are specific to the model and are not distributed here.

For an independently verified raw server launch, the additional settings are `LLAMA_XAVIER_GLIMMER_SHORT=28` and `XAVIER_DLA_SHARE_CONSTANTS=1`. Use the matching backend build. Set `LLAMA_XAVIER_DLA_TRACE=1` during validation and check for `Glimmer DLA batch 1024: 28 expansion, 0 contraction, 0 gates fused`. Each queue reported 1,528,561,664 shared bytes at shutdown in the reference run. The queue compares immutable DRAM segments byte for byte before sharing pins. Scratch buffers, dependency images, input and output buffers remain separate. Plan installation increases startup time and requires extra workspace.

On one sampled 4,096-token Rust turn with 512 generated tokens and a warm 32K slot, prefill rose from 242.95 to 259.06 tokens/s. Time to first token went from 4.22 to 3.96 seconds. The DLA computation changes rounding and can change sampled continuations. Compare first-token time separately from acceptance and generation speed.

## Reuse and validation

- The [provider interface](../../../ggml/src/ggml-cuda/sm72-provider.cuh) defines the query, submission and join phases. A declined graph keeps ordinary GPU execution. A transaction already using shared outputs cannot be retried safely after a partial submission.
- [Buffer and queue management](include/dla_pair.cuh) and [INT8 packing](include/dla_slices.cuh) are independent of Glimmer. The packing templates specialize input channels, slice count, core partitioning and scaling. `bash benches/xavier/native/build.sh` builds the standalone tests. Run `benches/xavier/native/out/slices` to compare CUDA packing with the host calculation.
- [Graph recognition](glimmer/graph.h) takes a shape policy. The [layout](glimmer/layout.h), [program identities](glimmer/assets.h), coverage and compensation choices are specific to these weights. A new model needs its own policy, compatible compiled weights and new accuracy checks.
- Run the [CPU checks](../README.md#check-on-a-cpu-host) before loading any programs. For a device run verify one bank installation, one full set of projections per eligible microbatch and zero DLA submissions in generation. A short request may legitimately use the GPU alone. Set `LLAMA_XAVIER_DLA_TRACE=1` to record per-batch counts in the server log. The chat launcher normally captures that log in a temporary directory.
