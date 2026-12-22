# Qwen4 prefill and expert load distribution

The prompt kernels quantize each incoming token once, gather it into tiles for the selected experts and use grouped INT8 Tensor Core products on the original K-quant weights. Each launch covers many experts. The gate/up kernel fuses SwiGLU and packs the next activation. The down kernel restores token slots before the weighted reduction.

In one direct 8,192-token source request on the 32 GB Xavier, Q4_K_XL with the Q8 table reached 454.3 prompt tokens/s with 2,048-token batches. This was a historical control before the updated metadata handling. The separate Nsight replay took 17.70 s through prefill. The gate/up and down kernels took 3.05 and 1.91 s. Router scoring took 0.387 s, top-eight selection and expert lists took 0.058 s, packing and gathering input took 0.182 s, and weighted reduction took 0.253 s. Dense projections, the shared expert and attention have additional costs. The first complete vocabulary projection separates prompt work from subsequent decode steps.

### Reproducing the routing comparison

Use the Q4_K_XL gate/up and down formats and the [SM72 CUDA build](README.md#build) in this directory. The [capture tool](route_grid.cpp) uses graph callbacks and splits the graph. Use it for correctness and for collecting input data only. From the repository root set `MODEL` to the first XL GGUF shard and `PUBLIC_TEXT` to a public calibration file long enough for 32,768 tokens. The scripts below require Python 3.10 or newer, Nsight Systems with CUDA graph node tracing and the NVTX headers. The outputs include activations, router IDs and logits which may reveal source text. Keep these in a private directory.

```bash
umask 077
route=$(mktemp -d)
mkdir "$route/inputs"
unset GGML_CUDA_DISABLE_GRAPHS
export GGML_CUDA_SM72_MMA=7
SM72_GRID_DIR="$route/inputs" build/bin/route_grid "$MODEL" "$PUBLIC_TEXT" \
    "$route/logits.f32" > "$route/counts.csv"
for lab in route_lab chain_lab; do
    name="$route/$lab"
    build/bin/"$lab" time "$MODEL" "$route/inputs" > "$name.csv"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$name" \
        build/bin/"$lab" profile "$MODEL" "$route/inputs" > "$name.log" 2>&1
    nsys export --type=sqlite -o "$name.sqlite" "$name.nsys-rep"
    python3 -B benches/xavier/route_compare.py "$name.csv" "$name.log" "$name.sqlite"
done
```

[The replay program](route_lab.cpp) holds the shapes, weights, number of assignments and activation set fixed. It reports two orders with 11 synchronized repetitions per timing cell. The second pass reverses the order of layers, widths and treatments. The original distribution runs first and last within each group. Grouping, activation packing, gate/up and down are included. The score matrix, top-k and final weighted reduction are outside this graph.

* `first` groups by the first selected expert. `shuffle` permutes tokens deterministically. The program restores each token to its original position and compares every byte with the original expert outputs.
* `flat` distributes assignments evenly over the same active expert IDs. `aligned` distributes groups of 16 over that same set. `uniform` uses all 256 experts. `hot64` and `hot8` restrict the number of active experts. These controls change routing and therefore the predictions. Keep them out of model inference.

The [shorter graph replay](chain_lab.cpp) uses the captured assignments for 1, 3, 128, 512, 1,024 and 2,048 rows. Use it to compare kernel changes. Each timing cell takes the median of 15 samples with eight repetitions per sample at 1 or 3 rows and one elsewhere. The [comparison script](route_compare.py) checks that the two runs agree on cases and output hashes. It also checks which SM72 kernels ran inside the NVTX ranges. To compare two versions, preserve the first timing CSV, repeat the timing and profiling on the same inputs and add `--control /path/to/first.csv` to the second comparison. This rejects different outputs, including signed zero differences. Full-model checks additionally compare the GPU-selected router IDs through their sequence hashes, exact counts for every expert and all 248,320 float logits at 11 batch boundaries. Use `cmp` on the two counts files and separately on the two logits files.

The summary covers the three widest batch sizes. Each row combines the measured medians for layers 0, 20 and 34 with weights of 16, 8 and 15. That represents the frequency of the three gate/down type pairs in the first 39 layers. The last layer can process just the final token. Treat this as a sampling estimate for comparing kernels. The actual distribution and speed of each layer can differ. Only a server measurement can establish the change in prompt rate.

## Connecting the prompt and its expert counts

For a source excerpt of exactly 512, 2,048, 8,192 or 32,640 total prompt tokens, use [the prompt checker](route_live.cpp). It uses a 32K context, 2,048-token microbatches, FP16 KV, and Qwen4-35B-A3B with the Q4_K_XL expert mix. Supply a source file long enough for the largest prompt and short prefix and suffix files. It recognizes special tokens in both wrappers and adds initial special tokens only to the prefix. Keep input IDs, activation files and logits private.

The usual ggml evaluation callbacks can change fusion and therefore logits. This test uses [a separate build overlay](observe_routes.patch) that reads the selected IDs after the fused CUDA kernel and can also save four dense inputs. It synchronizes the CUDA stream during capture. Exclude these runs from performance measurements. Use a clean checkout and an existing CUDA build with the benchmark programs built. Repeat the same test after rebuilding the CUDA library with the overlay. Keep both the model and executable fixed and ensure the runtime loads the rebuilt library.

```bash
set -euo pipefail
umask 077
experiment=$(mktemp -d)
export GGML_CUDA_SM72_MMA=7
export LD_LIBRARY_PATH="$PWD/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
check_prompt() {
    local mode=$1 output=$2
    mkdir "$experiment/$output"
    SM72_QKVZ_CAPTURE=1 build/bin/route_live "$mode" "$MODEL" "$PUBLIC_TEXT" \
        "$PREFIX_FILE" "$SUFFIX_FILE" "$experiment/$output" 512 2048 8192 32640 \
        > "$experiment/$output.csv"
}
check_prompt control unmodified
overlay=benches/xavier/observe_routes.patch
git apply --check "$overlay"
git apply "$overlay"
trap 'git apply -R "$overlay"' EXIT
cmake --build build --target ggml-cuda
check_prompt capture capture
check_prompt control control
git apply -R "$overlay"
trap - EXIT
cmake --build build --target ggml-cuda
for n in 512 2048 8192 32640; do
    for ext in i32 f32; do
        for run in unmodified control; do
            cmp "$experiment/$run/pp$n.$ext" "$experiment/capture/pp$n.$ext"
        done
    done
done
```

Only use the counts if the token IDs and every final logit agree byte for byte. The first 39 layers route every row. The last layer has a single output at the end of each prompt, so a 32,640-token request contributes 625 records. The four prompts together have 862 records. Check the model, backend, token list, microbatch size, context and first token against the separate timed server. To verify a kernel change, repeat capture with that change enabled. Compare the CSV containing the ordered-ID hashes and counts as well as all output logits.

## Interpreting expert counts

Use the [Xavier tile selection rules](SM72.md#pick-a-tile-before-compiling-a-sweep) with the distribution of routed counts below. The register budget comes from the compiled expert kernel. Matrix dimensions and activation layouts differ from Glimmer's dense examples.

[The summary tool](route_summary.py) checks all 256 counts, layer coverage, and the row totals. It pools counts including zeros across the 39 full layers at each position. Use the optional `--candidate` argument to check that a second capture agrees on the count vectors and ordered ID hashes. Also compare the saved logits as shown above.

```bash
python3 -B benches/xavier/route_summary.py "$experiment/capture.csv"
```

A narrow tile holds 1–16 assignments and a wide tile holds 17–32. The last column of the summary shows how many arithmetic columns could be avoided by using an eight-column increment for the final tile. Reading the weights and applying their scales still costs time.

## Effect of expert balance in the controlled replay

In two orders on Xavier the original assignments averaged 10.946, 17.104 and 29.332 ms per representative layer at widths 512, 1,024 and 2,048 respectively. Sorting by first expert changed these figures by +0.28%, +0.32% and −0.33%. Shuffling tokens changed them by +0.20%, −0.10% and +0.50%. Both exclude the cost of permuting the tokens. The four control measurements at width 2,048 were also close, with the two starting and two ending runs averaging 29.423 and 29.241 ms respectively.

A diagnostic that kept the active expert set and reassigned tokens in groups of 16 saved 25.08%, 18.41% and 10.14% of layer time, respectively. Reassigning evenly without alignment instead increased time by 10.40% at width 1,024. There were more tiles to process. These synthetic reassignments change the model's predictions. They help isolate kernel costs and cannot serve as generation optimizations.

The graph calibration uses the raw text capture and callbacks. Use the separate fused replay above to inspect production-style routing. In the 8,192-token example with 2,048-token batches, the mean was 64 assignments per expert, the median was 28 and the maximum was 1,971. The busiest eight experts at each layer accounted for 25.23% of assignments across the prompt. Useful columns accounted for 89.45% of the columns in active tiles. These statistics exclude the final single-row output projection.

## Measuring the dense QKV and gate projection

The wide 12,288 × 2,048 Q8_0 projection in the linear attention layers is separate from the experts. The finite inputs saved above at layers 0 and 20 allow a direct comparison. The probe uses FP32 accumulation after conversion to FP16 as the baseline. Three INT8 layouts use the same rounded values with a single scale for each token and each weight row. This adds a second rounding step to the original Q8_0 block quantization. Use those methods for the cost and error study only.

```bash
run="$experiment/projection"
build/bin/qkv_probe time "$MODEL" "$experiment/capture" > "$run.csv"
nsys profile --trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop -o "$run" \
    build/bin/qkv_probe profile "$MODEL" "$experiment/capture" > "$run.log" 2>&1
nsys export --type=sqlite -o "$run.sqlite" "$run.nsys-rep"
diff -u <(tail -n +2 "$run.csv" | cut -d, -f1-10) \
    <(grep -E '^(fp16|int8|packed|reverse)(Sw)?_' "$run.log" | cut -d, -f1-10)
```

[The probe](qkv_probe.cu) checks 4,096 sampled coordinates per input and layer against a double precision calculation. All INT8 methods compare the entire output to each other. The FP16 methods do the same within their group. Timed runs take 11 CUDA event measurements after warmup. Separate NVTX ranges capture one pass under Nsight. The second pass reverses the layer, input length and method order.

* `all` includes weight conversion, activation packing, multiplication and final conversion as needed.
* `saved` prepares the weight operand once outside the interval. Additional memory and preparation would be needed to keep it available in the model.
* `core` includes only the matrix multiplication. The probe still expands and verifies the result after timing.
* `int8` uses ordinary row-major signed bytes. `packed` and `reverse` use the two supported operand orientations with COL32 and COL4_4R2_8C. The optional `Sw` versions request a different CUDA thread block order when cuBLASLt accepts it.

At 2,048 positions the default FP16 path took 13.35 ms including conversion. Ordinary byte multiplication took 22.21 ms. The packed version with a cuBLASLt thread block swizzle took 9.58 ms end to end for this projection, including 6.66 ms in the product itself. At 512 positions the corresponding figures were 3.79, 5.92 and 2.78 ms including conversion. These are means of the per-case medians over layers 0 and 20 and the two passes. The sampled relative L2 error at width 2,048 increased from roughly 0.01% for FP16 to 1.06% for the integer paths. Treat this as a performance and error tradeoff on one projection. It does not establish model accuracy.

## Testing the expert roofline

The [weight reuse tool](route_roofline.py) takes the capture used by the routing summary. Choose a layout matching the actual model. For the Q4_K_XL checkpoint used here, gate and up are Q4_K in layers 0–23 and Q5_K in layers 24–38. Down uses Q5_K in layers 0–15 and Q6_K in layers 16–38. The remaining layer produces just one row and is excluded. The tool assumes the default grouped launch sizes and reports the expert weights in the three matrices only.

```bash
python3 -B benches/xavier/route_roofline.py "$experiment/capture.csv" --layout Q4_K_XL
python3 -B benches/xavier/route_roofline.py "$experiment/capture.csv" --layout Q4_K_XL \
    --peak 21.907138 --bandwidth 106.588775
```

The first call uses [Xavier's rated 22 INT8 TOPS and 136.5 GB/s](https://www.nvidia.com/en-gb/autonomous-machines/embedded-systems/jetson-agx-xavier/). The second uses [separate register and read tests](dense_roof.cu) on this board. The measurements in different units do not imply that those peaks can be sustained simultaneously.

For eight assignments per token across 256 experts, the mean expert load is the batch size divided by 32. At 4 bits per weight, reading every expert once permits one useful operation per byte for every eight input tokens. The INT8 crossover falls at about 1,289 positions. Including the stored scales and the mix of tensor types raises the average to 5.299 bits and the rated crossover to 1,708 positions. With the separate microbenchmark rates it rises to 2,178 positions.

On one 8,192-token prompt using four 2,048-token batches, the 39 full layers required 16.08 trillion useful expert operations. Reading each active expert's weights once per layer and batch would fetch 76.49 GB. Reading once per 16- or 32-column tile instead would fetch 209.29 GB. These assumptions imply 210.2 and 76.8 useful operations per weight byte. To cross 161.2 using these weights alone would require avoiding 82.5% of the **repeat bytes** between those cases. More than 100% in the CSV means even perfect reuse within a batch falls short. The tool has no measure of the cache hit rate. Activation traffic, output traffic and extra memory transactions are omitted.

For a separate check on the original grouped graph, changing only GPU frequency from 1,377 to 1,032.75 MHz increased time by 21.7% at 2,048 tokens. Changing only memory frequency from 2,133 to 1,600 MHz increased it by 6.3%. Both changes are about 25%. The result includes packing and grouped products. It measures clock sensitivity, which can include instruction issue, loads and caches, conversion and dependency stalls. It cannot establish Tensor Core cycle utilization.

## Splitting routed work

[expert_split.cpp](expert_split.cpp) runs both halves on a single GPU. It uses the same weights and original assignment arrays as `chain_lab`. Run the capture and control in the first example, then run the following in the same shell.

```bash
name="$route/expert_split"
build/bin/expert_split time "$MODEL" "$route/inputs" > "$name.csv"
nsys profile -o "$name" --trace=cuda,nvtx --cuda-graph-trace=node \
    --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    build/bin/expert_split profile "$MODEL" "$route/inputs" > "$name.log" 2>&1
nsys export --type=sqlite -o "$name.sqlite" "$name.nsys-rep"
python3 -B benches/xavier/split_compare.py "$name.csv" "$name.log" "$name.sqlite" \
    --chain "$route/chain_lab.csv"
```

For each trial, the program checks that both halves cover each original route once. It compares every FP32 value to its original slot, including zeros for masked slots. It runs two orders. Each timing uses the median of eleven samples. A sample contains twelve synchronized evaluations for one and three rows, and one evaluation for the three prefill widths.

* `stripe` assigns even and odd IDs to different devices and can use separate sets of weights. The test keeps the full weight tensors and masks the unused IDs.
* `greedy` assigns each whole expert to one of the devices according to its current batch load. This requires access to every expert on each device. It estimates work in units of sixteen columns for prompt processing.
* `slots` gives each side four of the eight choices for each token and retains the eight-slot layout. `packed` stores only the four active choices. `tokens` divides the input rows in half. These require all weights on both devices. The last two apply only to prefill.

The comparison uses the slower side in each layer format after averaging the forward and reverse passes. It weights the three layer samples by 16, 8 and 15 for full prompt projections, and 16, 8 and 16 for short steps. It excludes the shared expert, router, reduction and network. A deployment also pays for packing, synchronization at every layer, and transport in both directions. Combining sums on the peer may change floating-point rounding. Returning every individual output preserves the option to reduce the eight original slots in order.
