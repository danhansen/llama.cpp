# Full and sharded projection measurements on AGX Xavier

[shard_probe.cpp](shard_probe.cpp) measures local work at full width and at the width one GPU would handle in a two-way tensor split. There is one GPU, no network, and no exchange of partial sums in this test. Time covers the synchronous ggml call. The benchmark uses nonzero generated values and sizes from the dense Muse Glimmer 1.5 text graph. It does not load a checkpoint, build a KV cache, run attention or predict tokens.

## Reproduce

Build the shared SM72 libraries using the [Xavier instructions](README.md#build). Set `NVTX` to the directory containing `nvtx3/nvToolsExt.h`. Run under the same verified cooling and clock policy for each comparison.

```bash
c++ -std=c++17 -O3 -Iggml/include -I"$NVTX" benches/xavier/shard_probe.cpp \
    -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml-cuda -lggml-cpu -lggml-base -ldl -o build/bin/shard_probe
export GGML_CUDA_SM72_VERIFY_MIB=1 GGML_CUDA_SM72_IMMUTABLE_MIB=64
export GGML_CUDA_SM72_RESIDENT_MIB=120 GGML_CUDA_SM72_RESIDENT_CHUNKS=1 GGML_CUDA_SM72_RESIDENT_VECTOR=2
export GGML_CUDA_SM72_BF=2 GGML_CUDA_SM72_DQ4=1 GGML_CUDA_SM72_SWIZZLE=1 GGML_CUDA_SM72_Q4_ACC=3
export GGML_CUDA_SM72_DA8=32 GGML_CUDA_SM72_DA8_MAX=128 GGML_CUDA_SM72_DA8_WIDE=256 GGML_CUDA_SM72_GLU4=1
export GGML_CUDA_SM72_VERIFY_KIND=2 GGML_CUDA_SM72_VERIFY_PAIR=1 GGML_CUDA_SM72_VERIFY_SPLIT_K=1
export GGML_CUDA_SM72_VERIFY_SWIGLU=1 GGML_CUDA_SM72_VERIFY_WINDOW=1 GGML_CUDA_SM72_VERIFY_STREAM=1
export GGML_CUDA_SM72_LT8=2 GGML_CUDA_SM72_LT8_MIN=129 GGML_CUDA_SM72_LT8_OUTLIERS=7
export GGML_CUDA_SM72_LT8_EPILOGUE=1 GGML_CUDA_SM72_LT8_GLU=1 GGML_CUDA_CONVERT_SCRATCH=1
results=$(mktemp -d)
build/bin/shard_probe time > "$results/time.csv"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
    -o "$results/shards" build/bin/shard_probe profile > "$results/profile.log"
diff -u <(tail -n+2 "$results/time.csv" | cut -d, -f1-6,10) \
        <(grep -E '^(q8_0|q4_K),' "$results/profile.log" | cut -d, -f1-6,10)
```

The small verification cap and vector setting make single-layer buffers use the resident path on a cold one-row graph. Keep the server settings separate. Timings exclude allocation, initialization, conversion to a persistent layout and checks. Each graph has three warm-up calls. Report the median and 90th percentile of 15 repetitions at one or 16 rows and seven at 512, 1,024 or 2,048. Each replay includes one marked call per shape. Compare all 48 rows, output signatures, kernel names and device coverage. The signature checks determinism within a configuration. Different shapes and precisions are separate workloads.

## First observations

The two projections of the attention gate and output are included with Q, K and V. The benchmark passes a generated attention result into the gate. The feed-forward stage includes both input projections, SiLU, multiplication and the down projection. The head covers the final matrix multiplication. Times below are unprofiled ms at 16 rows. A second width measures one rank.

| Region | Q4_K full | Q4_K half | Q8_0 full | Q8_0 half |
| --- | ---: | ---: | ---: | ---: |
| Attention projections | 0.608 | 0.360 | 2.036 | 1.110 |
| Feed-forward | 2.179 | 1.140 | 8.749 | 4.546 |
| Output head | 6.889 | 5.138 | 38.216 | 19.127 |

Q8 verification used generic `mul_mat_q`. Full-width Q4 used the packed SM72 verification path. Half of the vocabulary has 101,024 rows, which does not divide evenly into 64-row tiles. The Q4 head changed kernel. At one row the complete attention projections, FFN and head took 0.998, 4.448 and 14.553 ms respectively in Q8_0. Counting 52 layers plus one head gives 298 ms before attention, normalization, sampling, synchronization and any network communication.

Full Q8_0 prefill also changed kernel. At 1,024 rows the full FFN took 166.43 ms and the half-width FFN 64.35 ms. Nsight showed half accumulation and a separate FP32 conversion for the full size. The smaller up and gate used direct FP32 output with FP32 accumulation. Verify that precision choice before treating the ratio as evidence of parallel scaling.

## Q8_0 prefill and accumulation

Use `GGML_CUDA_SM72_DENSE=7` for the original policy or `15` for the opt-in extension. Bit 8 allows aligned Q8_0 matrices beyond the smaller dispatch limits to use the existing FP32 accumulation and direct FP32 result on SM72. Both weight dimensions must be multiples of 128 and at most 20,480. A single converted FP16 matrix is limited to 256 MiB. This is a bound on that conversion only. It does not cap the memory of the entire graph. Keep activations and outputs contiguous with no additional source scales. The extension has no effect on the one-row or 16-row graphs.

These are isolated FFN medians in ms, averaged over a base / wide / wide / base run with all 48 graphs and an independent Nsight replay each time. Each rank runs on the same single GPU. The wide dispatch removed three of 13 launches at full width and one of 11 at half width. Only the six intended FFN graphs changed their output signatures. Within each mode, the timed graphs and replays matched.

| Rows | Full base | Full wide | Time saved | Half base | Half wide | Time saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 86.159 | 65.358 | 24.1% | 34.743 | 31.177 | 10.3% |
| 1,024 | 165.070 | 124.426 | 24.6% | 63.925 | 57.374 | 10.2% |
| 2,048 | 304.764 | 232.122 | 23.8% | 122.474 | 113.073 | 7.7% |

Check numerical error separately. Run `GGML_CUDA_SM72_DENSE=7 build/bin/shard_probe check` and repeat with `15`. For each matrix the test reads 32 evenly spaced Q8_0 weight rows and 32 input vectors from the device. It independently decodes signed bytes and FP16 scales, then accumulates 1,024 dots in FP64. The comparison includes converted input error and accumulated rounding. It excludes error from the original quantization of the weights.

On the nine changed linear cases, relative RMS error against the reference fell from 0.505–1.046% to 0.020–0.022%. All three already eligible half-width expansions and both oversized boundary cases were unchanged. These synthetic data do not predict accuracy on coding tasks. The default policy stays at 7.

## Limit peak memory at load time

For Glimmer text, set `LLAMA_LAZY_TOKEN_EMBD=1` together with `-lm dio -lzm on --no-host --no-repack`. Glimmer has a separate vocabulary output head, so it can read just the selected input rows through the existing lazy-file loader. The output weights stay on the GPU. An explicit tensor buffer override, an external data callback or disabling lazy reads takes precedence. Without the switch the reader uses the original placement.

Check the server log for `tensor token_embd.weight` with `lazy read enabled` and confirm the full target was offloaded. The CPU mapping is 721.42 MiB for the Q4_K table and about 1,363 MiB for Q8_0. The mapping can still incur file faults. Track those and the kernel swap counters separately. On this unified-memory board mapping the entire Q4 model produced compressed swap traffic during startup. The selective mapping passed the no-swap check on the first 4,096-input, 64-output direct control. First access to new rows can still affect TTFT.

## What must cross a link

With two equal ranks, partition 32 query heads and two KV heads into 16 and one. Partition the shared width of the up, gate and down matrices into 9,984 channels per rank. Sum partial results after attention output and after FFN down, before post-normalization. Each rank needs the complete 6,656-element residual. Replicating attention and splitting only the FFN halves this count, retaining both KV heads and the entire attention computation on each rank.

For 16 verifier rows, two reductions per layer and FP32 partials, each rank sends 44,302,336 bytes over 104 direct, full-duplex exchanges. A peer-to-peer full-vector exchange followed by a local sum is sufficient for two ranks. Extra copies, multiple collective phases, CPU coordination, local summation and contention can all cost more. FP16 halves payload and changes arithmetic. Keep it a separate quality test. A sharded greedy head can exchange local winning scores and global IDs if ties, nonfinite scores, scaling, soft caps and the fallback sampler follow the same contract. Keep the draft on one rank to start. A layer pipeline must also return any early target features used by that draft.
