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
