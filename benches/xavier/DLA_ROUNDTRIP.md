# CUDA and cuDLA round trips on Jetson AGX Xavier

The benchmark gives each CUDA producer a different sequence number. The DLA exchanges the 16-byte halves of each 32-byte pixel using a standalone 1×1 INT8 convolution. The CUDA consumer checks every returned vector. Two successive layers must restore the input. Both physical engines see the same input in the fanout test. There are no host copies of tensors. The checker transfers only its final error count outside the timing window.

Build the loadables with a TensorRT 8.5 installation and its matching Xavier DLA compiler. The measurement process loads cuDLA directly and has no TensorRT dependency. I used CUDA 12.6, a CUDA-compatible C++17 compiler, the NVTX 3 headers and a 64 KiB page kernel. Supply any nonstandard header and library locations through the environment. Set `NVSCI_INCLUDE` and `NVSCI_LIB` to add the standalone runs. Keep their runtime libraries on the loader path. NVIDIA's [cuDLA samples](https://github.com/NVIDIA-AI-IOT/cuDLA-samples) describe the two interfaces.

```bash
cd benches/xavier
export TENSORRT_INCLUDE=/usr/include/aarch64-linux-gnu
export TENSORRT_LIB=/usr/lib/aarch64-linux-gnu
bash build_dla_roundtrip.sh out
out/register features
out/register device
for n in 1024 65536 3407872 16777216; do
    out/compile "$n" 4 1 "out/B$n-S4-L1.dla"
done
out/roundtrip out trip_example.tsv check
out/roundtrip out trip_example.tsv time > out/timing.csv
nsys profile --trace=cuda,nvtx,cudla --accelerator-trace=tegra-accelerators \
    --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none \
    --cpuctxsw=none -o out/trip out/roundtrip out trip_example.tsv profile
python3 summarize_roundtrip.py out/timing.csv
```

Use a platform build of Nsight Systems with permission to trace the Tegra accelerators. Each `trip_TAG` range in the shorter replay should contain one producer, one consumer and one firmware job on each participating DLA per iteration. Check for unexpected copies. A DLA queue ID alone cannot identify a physical core. Use the class ID at submission. Keep timings and profile data separate.

Each plan row gives the tag, storage, schedule, payload bytes per DLA in **each** direction, layer count, managed SRAM cap in KiB, buffer slots, iterations before synchronization and number of timed samples. Compile the corresponding `B{bytes}-S{cap}-L{layers}.dla` files in the first argument directory. Use unique alphanumeric tags and add a leading # for comments.

* `device` uses cudaMalloc. `vmm`, `pool`, `managed`, `pinned`, `wc` and `registered` use CUDA VMM, stream-ordered, managed, mapped pinned, write-combined and registered host allocations. Check each storage type separately on the target. A successful registration does not imply reliable submission at every size. On this Xavier, `pool` returned cuDLA status 7 with four slots, two engines and 3,407,872 bytes per direction.
* `direct` runs one stream. `events` separates producer, accelerator and consumer. `second` uses only DLA1. `host` waits at both boundaries. `staged` adds a device copy in each direction. `gpu` and `noop` measure control overhead. `unlocked` is only for a single submitter with exclusive ownership.
* `fanout` shares the input on two cores. `duplicate` writes two separate inputs. `serial2` submits both engines to a single CUDA stream. For independent requests, repeat `fanout` with two or more slots to pipeline the producer and consumer around the two physical DLA queues.
* The optional `sci` storage uses NvSciBuf allocations and NvSciSync fences with cuDLA standalone. `scifixed` uses deterministic fences. `scinc` requests uncached GPU mappings. `scifast` skips global NvSciBuf memory maintenance **only** when all imported buffers are reported uncached and require no software coherence on this GPU. Use it in an isolated process. These support `direct`, `events` and `fanout`.

With one iteration per sample the wall clock measures warm request latency, including the final CUDA stream wait. For queued runs it is the batch duration divided by the iteration count. The p95 of those samples describes variation in throughput. Logical bandwidth counts each DLA input and output once. It excludes weights, CUDA work and cache effects. It cannot be compared directly to a DRAM counter. Allocation, registration and module setup are outside the warm timings. Keep clocks, fan, power state and page size consistent across comparisons.

## CVSRAM on Xavier

The optional `cvsram` action checks the intermediate of a convolution chain. It requires a T194 CVNAS driver with runtime power management and a four-slice `counters` attribute under `/sys/bus/platform/devices/14000000.cvnas`. Run it on an idle board. CPU and GPU access only the external device buffers. The compiler decides whether the DLA can place internal activations in the 4 MiB heap shared by the two engines.

Use the build instructions above, then generate the matched programs for this plan.

```bash
set -euo pipefail
awk '{print $4, $5, $6}' trip_cvsram.tsv | sort -u |
while read -r bytes layers cap; do
    out/compile "$bytes" "$cap" "$layers" "out/B$bytes-S$cap-L$layers.dla"
done
out/roundtrip out trip_cvsram.tsv cvsram > out/counters.csv
out/roundtrip out trip_cvsram.tsv time > out/latency.csv
nsys profile --trace=cuda,nvtx,cudla --accelerator-trace=tegra-accelerators \
    --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none \
    -o out/cvtrace out/roundtrip out trip_cvsram.tsv profile
```

The probe runs 1, 4 and 16 changing passes with a single buffer slot per case. It reads the counters between groups with the modules kept resident and checks for runtime suspension after release. A 4 KiB allowance must leave the domain suspended. These control rows report zero activity without waking it. A larger allowance must activate the domain and produce nonzero read and write deltas. Counter values are sums of raw 32-bit differences from four slices in one powered interval. The probe checks all output vectors. Use the separate time and profile modes for latency and queue depth.

Check the actual CVNAS rate while the modules are loaded. A maximum listed by the power model does not establish the operating clock. On a 64 KiB Xavier test kernel the CVNAS clock stayed at 115.2 MHz during work. With a temporary request for the board's rated 1,356.8 MHz, the queued four-layer, 1 MiB two-engine trial went from 561 to 485 µs per pass compared with DRAM. The low-rate SRAM run took 1,316 µs. These are averages of the two run medians in opposite orders. Each pass includes the GPU producer and validator. The probe itself leaves clocks alone.
