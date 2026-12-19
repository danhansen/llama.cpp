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
