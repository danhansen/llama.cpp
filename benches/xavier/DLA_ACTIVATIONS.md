# Testing activation functions on Xavier DLA

This companion to the [round-trip test](DLA_ROUNDTRIP.md) feeds every signed INT8 value through a 1×1 identity convolution and a selected activation. It uses the first DLA and explicit CUDA stream dependencies. The standalone builder disables GPU fallback. Inspect the builder logs for internal promotions. The INT8 tensor format at the boundary does not determine the internal precision.

## Reproducing the test

Use a Xavier with working cuDLA hybrid mode, the CUDA toolkit, NVTX 3 headers and the matching TensorRT 8.5.2 builder and DLA compiler. Adjust the two paths for your installation. The build also accepts `CXX`, `NVCC`, `CUDA_HOME` and `NVTX_INCLUDE`. With a separate installation, set its library search path only for building and running the builder. The test binary uses the system cuDLA runtime directly.

```bash
cd benches/xavier
export TENSORRT_INCLUDE=/usr/include/aarch64-linux-gnu
export TENSORRT_LIB=/usr/lib/aarch64-linux-gnu
bash build_dla_activation.sh out
for op in identity relu sigmoid tanh silu; do
    out/build-activation 65536 4 "$op" "out/$op-65536.dla" > "out/$op.log" 2>&1 || exit 1
done
out/activation out check 2>out/check.log
grep '^CHECK,' out/check.log
```

The tensor is 1×32×32×64 in CHW32. The input code `q` represents `8q/127`. Output scales are 1/127 for sigmoid and tanh and 8/127 otherwise. The verifier permutes all 256 codes twice and resets output bytes before each call. It checks each element, the second pass and the same tests after timing. The CHECK columns give the operation, number of exact codes, worst difference in codes, maximum absolute error and RMS error. VALUE records give per-code details. Rounding the reference can hide real-valued error.

## Optional single-table experiment

The public [NVDLA programming guide](https://nvdla.org/hw/v1/ias/lut-programming.html) and [LUT generator](https://github.com/nvdla/sw/blob/79538ba1b52b040a4a4645f630e457fa01839e90/umd/core/src/compiler/LutManager.cpp#L270-L387) describe the mechanism. The lookup table belongs to the activation hardware. It does not require the CVSRAM heap.

Use only the local sigmoid program generated above. This is an experimental test of one known compiler output, outside TensorRT's supported API. The script recognizes the exact task data and instruction hashes and reproduces four blocks of 64 sign-extended FP16 samples before replacing those samples. It leaves the endpoint, instruction stream and descriptor layout alone. Each test result is normalized by 8 and clipped to the output range. If the checks fail, use the five unmodified cases.

```bash
python3 -B dla_activation_table.py out
out/activation out check tables 2>out/tables.log
grep '^CHECK,' out/tables.log
```

On AGX Xavier, the explicit sigmoid and product SiLU matched 233 of 256 rounded reference codes. The single-table SiLU matched 254, QuickGELU matched 253 and GELU matched 256. The latter still had a maximum real-valued error of 0.031. These results cover this grid and scaling only.

## Timing and verification

Drop `tables` from both commands for the standard cases. Use the Tegra build of Nsight Systems.

```bash
out/activation out time tables >out/timing.csv 2>out/timing.log
nsys profile --trace=cuda,nvtx,cudla --accelerator-trace=tegra-accelerators \
    --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o out/activation-capture \
    out/activation out trace tables >out/trace.log 2>&1
```

Times include one submission, synchronization and error check on already registered CUDA buffers. The test rotates the order over 40 rounds. Use the separate four-round capture to check one DLA job per labeled range and no tensor copies in the measured region. Compare firmware duration and host wall time separately. This microbenchmark does not measure model throughput.
