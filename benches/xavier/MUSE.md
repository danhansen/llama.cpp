# Muse Glimmer 1.5 on AGX Xavier

These tests use one 32 GB Jetson AGX Xavier, SM72, CUDA 12.6, one text stream and a 32,768-token context. The baseline and optimized runs use the same official INT4 Q4_K weights. The model files are unmodified.

## Files and build

Follow [the build instructions](README.md#build) with `CMAKE_CUDA_ARCHITECTURES=72`. Use the two files from [Meta's GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The target works by itself. DFlash2 also requires the draft. The text client uses no multimodal projector.

| File | SHA-256 |
|---|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |

## Local inference

Set `DIR` to the directory containing the two GGUFs. The Python client starts a local server on a private Unix socket. It applies the embedded chat template, prints the final channel, and shuts down the server when the client exits. Use `/clear` for a new conversation and `/quit` to exit.

```bash
export MODEL="$DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
export DRAFT="$DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

export GGML_CUDA_SM72_DQ4=1 GGML_CUDA_SM72_Q4_ACC=3
export GGML_CUDA_SM72_DA8=32 GGML_CUDA_SM72_GLU4=1
export GGML_CUDA_SM72_LT8=2 GGML_CUDA_SM72_LT8_GLU=1 GGML_CUDA_SM72_GQA=4
export GGML_CUDA_SM72_DA8_MAX=128 GGML_CUDA_SM72_DA8_WIDE=256 GGML_CUDA_SM72_LT8_MIN=129
export GGML_CUDA_SM72_WINDOW=1 GGML_CUDA_SM72_RMS=2 GGML_CUDA_SM72_SWIZZLE=1
export GGML_CUDA_SM72_IMMUTABLE_MIB=64
export GGML_CUDA_SM72_BF=2
export LLAMA_DFLASH_TREE=12 LLAMA_DFLASH_TREE_TEMP=1.75 LLAMA_DFLASH_TREE_BIAS=0

python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --batch 2048 --timings --chat
```

Replace `--chat` with a quoted prompt or `-` for standard input. For a coding client, use `--serve 8095` in place of `--chat`. This starts a single-slot, loopback-only llama-server. Set the client's base URL to `http://127.0.0.1:8095/v1`, model to `muse-glimmer`, and temperature to zero. If the client is on a different machine, forward the loopback port through SSH. The server implements tool calling. The client supplies and runs its own tools. Use a fresh working copy and review edits before running code.

Prompt caching reuses the shared prefix of consecutive requests in the same slot. The first request pays the full cost of prefill. A tool result normally changes a suffix of the conversation. The short-prompt cache fix admits a live sliding window starting at zero, including the interval before any eviction. The launcher disables context shifts. Leave room for the entire response in the 32,768-token budget.

For single-token decoding, omit the draft and disable the branch option. The switches are read when the server starts.

```bash
LLAMA_DFLASH_TREE=0 python3 benches/xavier/muse_chat.py --model "$MODEL" --batch 2048 --timings --chat
```

Use `LLAMA_DFLASH_TREE=0` with a draft for linear DFlash2. The tree requires all 15 draft positions. The setter for the proposal temperature only changes the branching policy. Leave it independent of the target sampling temperature.

## Prefill kernels

For these dense Q4_K matrices, the number of columns in the current activation matrix selects the path. It can be smaller than the server batch, especially on a final chunk or when only selected output rows are needed.

| Columns | Computation in this preset |
|---|---|
| 1–3 | Existing short paths, including the opt-in paired feed-forward vector kernel when eligible |
| 4–16 | Fused Q4_K and INT8 Tensor Core product with one activation scale per 32 values |
| 17–128 | Multiple 16-column tiles share the same Q4_K blocks. A common activation scale covers 256 values. Set `GGML_CUDA_SM72_DA8_WIDE=32` to use finer grouping. |
| 129–2048 | Requantize Q4_K to signed INT8 per output row and activations per token. Use packed cuBLASLt INT8 GEMM with INT32 accumulation, then apply the two scales. |

The short paths retain the Q4_K sub-block scales and minima. The wide cuBLASLt path introduces a second rounding of the original weights. Both paths round activations. These options can change logits and greedy output. They only apply to eligible CUDA matrices. Disable the opt-in switches for a stock comparison.

* `GGML_CUDA_SM72_RMS=2` packs INT8 activation data for consumers of an RMS-normalized row. It also combines eligible consecutive normalizations around a residual addition. The original floating-point results stay available. A separate SwiGLU path reuses the packed down-projection input.
* `GGML_CUDA_SM72_WINDOW=1` inspects the actual mask. It skips fully masked tiles, and omits the mask addition for a tile only if every mask bit is zero. Rotated windows, arbitrary finite biases and partial tiles use the appropriate masked operation.
* `GGML_CUDA_SM72_IMMUTABLE_MIB=64` saves per-row conversion scales. Larger budgets also keep packed weights that fit. The budget applies per eligible CUDA weights buffer of at least 4 GiB, subject to 2 GiB of free memory beyond the allocation. A hit requires the same stream and submission thread. Capture bypasses the cache. Use only with immutable inference weights. Leave the cache disabled if weights can be modified outside ggml's buffer APIs.
* `GGML_CUDA_SM72_SWIZZLE=1` asks cuBLASLt to reorder thread blocks on sufficiently large rectangular projections. The selected algorithm is changed only when cuBLASLt validates it without extra workspace. With a 64 MiB budget, the packed matrix still needs conversion on each use.

A 2,048-token tile trades more workspace for fewer weight conversions. The 64 MiB cache and the draft share memory with the target, KV cache, operating system and profiler on this integrated GPU. Check available RAM before increasing the budget.

## How decode works

* Direct generation needs one target pass per token. The optional fused SwiGLU kernel shares input bytes, scales and partial sums between the two Q4_K projections. It keeps the Q8_1 activation format and explicitly rounds the first product before the second multiply-add.
* DFlash2 supplies a lattice of candidate IDs and conditional scores. The linear drafter chooses the most likely token at each position. The tree option spends the same 16 verifier rows on the last emitted token and 15 candidate prefixes. A confident draft can still be one long chain.
* Each leaf gets a temporary sequence ID in the unified KV cache. The membership of an interior node is the union of the IDs below it. A causal query sees its own prefix. The target sampler chooses the next token, including the bonus token after the accepted path. The selected feature rows feed the draft in order. Any padding is trimmed before the next pass.
* The score temperature and depth bias affect which proposals are verified. They leave the target sampling temperature unchanged. The tree requires one non-recurrent text slot, a compatible DFlash2 draft with device feature rows, a complete block, greedy sampling and removable KV suffixes. Short tail batches use the ordinary verifier. The server keeps one sampler history on the host while branching is enabled.
* Verification quantizes activations in groups of 32. The loader pairs adjacent four-byte words on both sides of the integer matrix product. This replaces pairs of 32-bit weight loads with 64-bit loads and leaves every integer sum unchanged. A per-block check retains support for Q4_K tensors with distinct sub-block scales or minima.

## BF16 on Xavier

The BF16 tensors are stored in the draft model. Xavier has compute capability 7.2. BF16 matrix instructions start at 8.0 in the [PTX instruction reference](https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma). This build uses FP16 inputs to `mma.sync.aligned.m8n8k4` and FP32 accumulation. The generated code contains `HMMA.884.F32.F32`. A 16-column projection expands its weights in registers as each warp consumes them.

| `GGML_CUDA_SM72_BF` | Action | Median time per projection | Worst sampled relative L2 error |
|---|---|---:|---:|
| 0 | Original FP32 conversion and product | 1.433 ms | 0.000059% |
| 1 | FP16 operands | 0.320 ms | 0.02173% |
| 2 | Scale weights for 4-to-1 compression | 0.342 ms | 0.02173% |
| 3 | Scaled weights and a second FP16 activation component | 0.568 ms | 0.000105% |

These are medians across four 6656 by 1664 draft matrices with 16 activation columns, with numerical checks against CPU dot products. Modes 2 and 3 multiply the weights of a 4-to-1 compression by 65536 before conversion and undo the factor in FP32. This preserved every one of the 110,755,840 scanned BF16 weights in the ten compression matrices. The unscaled conversion changed 16,619 values, including 93 that became zero. The activation conversion and accumulation still incur rounding. Compression with different ratios and expansion use unscaled FP16. An overflow that produces a nonfinite tile triggers FP32 recomputation from the original operands. Other shapes, unsupported types and explicit precision requests retain the original dispatch.

Use this path only after checking the numerical range on the intended workload. The projection measurements alone say little about overall speed because Q4_K verification consumes most decode time.

## Checking accuracy

Compare an unmodified target build to the optimized target using identical Q4_K weights. The reference here is the released INT4 model. These comparisons say nothing about the accuracy cost of the original quantization.

### Reference code

The scorer reads 164 [HumanEval](https://github.com/openai/human-eval) prompts and their canonical Python continuations. It never runs the Python. It tokenizes the prompt and continuation separately, fixes the history before each prediction and records the rank and probability of the next token. All logits are computed on the target without a draft. Both runs have 512-token batches, a 32K context and up to 96 requested outputs. The largest first batch in this set is under 512 tokens.

Build the base revision separately. Set `STOCK` to its absolute `build/bin` directory. Run the following from the fork root with the optimized options above exported. Change `LD_LIBRARY_PATH` as needed so each command resolves the intended llama and ggml libraries. The Python preparation script checks the upstream data hash. Supply a local `HumanEval.jsonl.gz` as its second argument to work offline.

```bash
out=$(mktemp -d)
python3 benches/xavier/code_reference.py "$out/records.bin"
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" \
    build/bin/generic_loss "$MODEL" "$out/records.bin" >"$out/stock.csv"
build/bin/generic_loss "$MODEL" "$out/records.bin" >"$out/fast.csv"
python3 benches/xavier/code_scores.py "$out/stock.csv" "$out/fast.csv"
```

| Metric | Stock | Optimized |
|---|---:|---:|
| Reference tokens ranked first | 7,727 / 8,849 | 7,726 / 8,849 |
| Top 1 | 87.321% | 87.309% |
| Top 5 | 97.808% | 97.683% |
| Perplexity on the reference answers | 1.54612 | 1.54776 |

The two paths agreed on 98.64% of next-token choices. Of 120 differences, 41 lost a correct prediction, 40 gained one and 39 changed between two incorrect predictions. One of 6,798 stock predictions above 90% confidence changed, and it became correct. With 2,000 paired bootstrap draws over whole problems, the 95% interval for the change in top-1 accuracy was −0.205 to +0.171 percentage points. The corresponding relative change in perplexity was +0.106%, with an interval of −0.182% to +0.379%. Small changes are consistent with these data. A generation test is still needed because a sampled token affects later inputs.

### Long context

The history tool reads one text file of more than 32,768 tokens and compares the same positions across two executions. It alternates prompt spans of 2,048 and 1,920 tokens, splitting them at the chosen batch limit. Each span feeds 64 fixed continuation tokens. The direct path advances one token per step. Verification advances by 1, 3, 12, 16, 16 and 16 tokens. The first distribution at each depth is read at the end of the prompt span. The last distribution is read after position 32,768.

Use identical source bytes for both runs. The examples use the base revision's CUDA backend source. Each logit file needs about 802 MiB for Muse. The comparison needs NumPy.

```bash
git show 8142a9c76663bf117b3583eea5c25f170f9e47f6:ggml/src/ggml-cuda/ggml-cuda.cu >"$out/source.cu"
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" build/bin/muse_history direct \
    "$MODEL" "$out/source.cu" 512 "$out/stock.f32" >"$out/stock-history.csv"
build/bin/muse_history verify "$MODEL" "$out/source.cu" 2048 "$out/fast.f32" >"$out/fast-history.csv"
python3 benches/xavier/history_scores.py "$out/stock-history.csv" "$out/stock.f32" \
    "$out/fast-history.csv" "$out/fast.f32"
```

## Coding with tools

A small local client sent `/v1/chat/completions` requests with the built-in Muse tool format, greedy sampling and low reasoning effort. The model chose when to read a file, run tests, edit and answer. Calls were serial, and tests stopped at the first failing case on the Python tasks. Both Python fixes passed separate CPython checks. The server was already loaded.

| Task | Before cache fix | With cache fix | Independent checks |
|---|---:|---:|---|
| Python pagination | 51.6 s | 30.4 s | 54,000 inputs |
| Python shipping fee | 55.4 s | 32.1 s | 49,527 inputs |
| C++ sliding-window prefix | | 120.3 s plus 22.8 s for review, transfer and testing | 522 assertions in 80 tests |

Each task took six model requests. The C++ exercise used the original `server_prompt::get_reuse` method, its header excerpt and the relevant tests. The first test call returned the baseline failures. The model read the implementation and tests, proposed a patch, and requested a retest. A reviewer checked the generated edit before the host built and tested it in a disposable checkout. The patch passed on its first try. The fork retains a shorter, independently written fix. The model had a scoped view of the source, so these results do not test navigating a large repository, running unrestricted commands or coordinating edits across files. The benchmark client is separate from the chat launcher.

## Checks and profiling

Run from the repository root. `check_tree` only needs a C++17 compiler.

```bash
c++ -std=c++17 -O2 benches/xavier/check_tree.cpp -o build/bin/check_tree
build/bin/check_tree
build/bin/dense_lab time "$MODEL" 31 \
    blk.0.ffn_up.weight+blk.0.ffn_gate.weight 1 16 \
    blk.0.ffn_down.weight 1 16
build/bin/dense_lab time "$DRAFT" 31 \
    blk.0.attn_conv_proj.weight 16 blk.0.ffn_conv_proj.weight 16
```

The dense tests report median latency and relative L2 error on 256 sampled CPU dot products per case. Use the same arguments in a separate profiler process, switching `time` to `profile`.

```bash
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
    --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o xavier-glu build/bin/dense_lab profile "$MODEL" 31 \
    blk.0.ffn_up.weight+blk.0.ffn_gate.weight 1 16 \
    blk.0.ffn_down.weight 1 16
```

Use maximum clocks for comparisons and monitor thermals. Keep timing separate from profiling. Verify model hashes, launch shapes, kernel names and generated token IDs before interpreting a speedup. A 32K allocation is different from generation behind a 32K prompt. A 32,640-token prompt leaves 128 positions for output.

The full mask tests include 23 ordinary attention cases and nine additional masked cases, including windows at a 32K depth. The cache regression exercises ten CUDA buffer mutation paths with three memory budgets. It needs a 4 GiB device allocation. Run it with the model unloaded.

```bash
build/bin/dense_occupancy 256 222 49152 0
for budget in 0 64 128; do
    GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_SM72_IMMUTABLE_MIB=$budget build/bin/check_cache
done
for scope in full masks; do
    build/bin/gqa_lab time 7 "$scope"
    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
        --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o "gqa-$scope" build/bin/gqa_lab profile 7 "$scope"
done
```

The occupancy utility takes threads per block, registers per thread, static shared bytes and dynamic shared bytes from a recorded kernel. A 2,048-token projection on this system used 222 registers per thread in a 256-thread block. CUDA's allocator reserves 57,344 registers per block out of 65,536 per SM. That caps resident warps at eight out of 64. Multiple independent accumulations can keep Tensor Cores busy at that occupancy. The [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) describes the distinction between occupancy and throughput.

The forward-ported Xavier driver used here faulted when enabling CUPTI hardware range profiling. The results use separate Nsight Systems launch traces and unprofiled server timings. Avoid hardware-counter capture on the affected driver.
