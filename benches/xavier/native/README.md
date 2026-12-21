# Xavier DLA runtime experiments

The runtime builds independently of ggml and any model. The [optional Glimmer prefill adapter](GLIMMER.md) links it into this fork and requires the corresponding weights and DLA programs. The Rust module reader targets the fixed-pitch INT8 CHW32 programs used by the Xavier benchmarks. It materializes the submitted address list in task order and exposes a C interface in [dla_module.h](include/dla_module.h).

## Preparing filter constants offline

The [CPU packer](src/projection.rs) accepts a row-major FP32 matrix and a positive output range. `Int8Projection::pack` and `dlaPackInt8Projection` use the same implementation. This is a narrow 1×1 direct-convolution path for complete groups of 32 output rows and 64 input channels. It follows the [NVDLA weight mapping](https://nvdla.org/hw/format.html#weight-format). The per-row normalization, positive signed multipliers and common shift describe the scaling policy used here. Check them against the program you have compiled.

For each row, the packer divides by the row L2 norm, determines the INT8 step from the largest absolute normalized weight, and multiplies by the reciprocal of the step before rounding to nearest even. Keep those FP32 operations in order. The multiplier converts an integer dot product to the chosen normalized output range. After the programmed shift, rounding and saturation, restore the result by multiplying the signed output by the returned row gain and the input vector's peak magnitude. For a sliced dot product, restore each partial before adding them.

Zero rows, non-finite values, incomplete blocks and unrepresentable scale factors are rejected. The packer has no dependency on the runtime feature and opens no device. It leaves the program, dependency image and bindings alone. A successful pack says nothing about whether a particular program consumes these constants. Compare the filters, multipliers, shift, gains, shapes and outputs with a trusted reference before using a new configuration.

```bash
cargo test --locked --test projection
cargo build --release --locked --lib
cc -std=c11 -Iinclude tests/projection.c target/release/libtegra_dla.a -ldl -lm -pthread -o target/projection
target/projection
```

## Reading a module

Use a 64-bit host with Rust 1.88 or later. For example, with a trusted locally compiled `B65536-S4-L1.dla` produced by the [round-trip builder](../dla_roundtrip_build.cpp), run the following commands from this directory.

```bash
cargo test --locked
cargo run --locked --bin inspect -- /path/to/B65536-S4-L1.dla
cargo build --locked --release --lib
cc -std=c11 -Iinclude tests/module.c target/release/libtegra_dla.a -ldl -lm -pthread -o target/module
target/module /path/to/B65536-S4-L1.dla
```

For a cross-build, add the `aarch64-unknown-linux-gnu` Rust target and pass `--target aarch64-unknown-linux-gnu` to `cargo build`. Link the resulting `target/aarch64-unknown-linux-gnu/release/libtegra_dla.a` on the board. It does not require Rust on the board.

The parser uses the [public NVDA schema](https://github.com/nvdla/sw/blob/79538ba1b52b040a4a4645f630e457fa01839e90/umd/core/src/common/loadable.fbs). Supported inputs have container version 0.8.0, a single native 1.2.0 task, one input, one output and a fixed memory layout. The reader never changes strides or applies pitch relocations. The official open compiler’s 0.12.3 operation and surface lists require a different firmware interface. This code cannot translate them.

`inspect` prints a SHA-256 fingerprint over each ordered segment's size, memory domain, flags, dependency indicator and image length as five little-endian 32-bit words, followed by its initialized bytes. This lets callers compare emitted data across serializations. Check the input and output shapes separately. The fingerprint covers the materialized task, excluding unused container metadata. It does not authenticate the source. Only load trusted locally generated programs. The instruction and data buffers remain opaque, and their internal semantics are outside these checks.

The tests use synthetic in-memory tables or a file supplied at invocation. No NVIDIA compiler output, model weights, firmware or driver headers are distributed here.

## Streaming on Xavier

The execution layer uses CUDA for GPU kernels, events and stream memory operations. It obtains DLA queues from the Tegra Linux driver. TensorRT and the NVIDIA DLA user libraries are absent at inference time. The tested programs still come from the NVIDIA Xavier compiler and require NVIDIA firmware. This is a research backend for trusted programs, tested under Linux on a T194 with 64 KiB pages and DLA firmware 1.2.0.

The Rust scheduler retains both borrowed allocations, tracks the next group and prevents joining an incomplete launch. [The CUDA adapter](backend/platform.cu) builds task descriptors from the installed kernel headers and enqueues waits and writes. Pages are ordinary anonymous memory registered once with CUDA and imported into NvMap. The NvMap DMA-BUF is pinned to the DLA queue. No host loop forwards a completion from one device to the other.

The board requires access to both the CUDA driver and the relevant `/dev/nvhost-ctrl-nvdla*` and `/dev/nvmap` devices. Supply a directory containing the board's `linux/nvmap.h`, `linux/nvhost_nvdla_ioctl.h` and `linux/nvdev_fence.h` under `TEGRA_UAPI`. Keep standard Linux system headers separate. The optional `NVTX_INCLUDE` enables per-engine submission ranges.

```bash
# On a host with the Rust AArch64 target
cargo build --release --locked --features runtime --lib --target aarch64-unknown-linux-gnu
# On the Jetson, point this at the transferred ARM64 archive.
# Leave DLA_RUST_LIB unset to build the Rust part on the Jetson instead.
export DLA_RUST_LIB=/path/to/libtegra_dla.a
export TEGRA_UAPI=/path/to/tegra/include/uapi
bash build.sh
out/check /path/to/B65536-S4-L1.dla 0 1 1
out/check /path/to/B65536-S4-L1.dla 1 5 2
```

Generate the fixture locally with the [round-trip builder](../DLA_ROUNDTRIP.md) using `compile 65536 4 1 B65536-S4-L1.dla`. The hardware test accepts fingerprints from the tested T194 builder only. Different compiler versions or schedules may produce a different fingerprint. The optional `B65536-S256-L2.dla` test requires working CVSRAM. CPU parsing does not exercise the driver.

### A CUDA producer and consumer

The C API is in [dla.h](include/dla.h). Check all return codes as in [the executable test](tests/check.cu). Create a module and a nonblocking CUDA stream in the same primary context used for setup. Allocate `input` and `output` with `dlaMalloc` and retrieve their GPU addresses with `dlaBufferGetDevicePointer`. One tile consumes and produces the byte counts returned by `dlaModuleGetInfo`.

```cpp
dlaExecConfig cfg{0, 4, 2};  // core 0, four tiles, two per submit
dlaExec_t exec{};
check(dlaExecCreate(&exec, module, &cfg, input, output));
produce<<<grid, block, 0, stream>>>(x);
check(dlaLaunchAsync(exec, stream));
consume<<<grid, block, 0, stream>>>(y);
check(cudaStreamSynchronize(stream));
check(dlaExecDestroy(exec));
```

`dlaLaunchAsync` returns after host submission and insertion of the completion wait. The driver may itself wait for command acceptance or queue space. CUDA graph capture and default streams are unsupported. A device hang can stall a stream. Use an isolated development board and validated programs.

Separate the producer and consumer when other GPU work can run independently. To submit groups alternately on the two cores, call `dlaExecSubmitNext` for each ready exec, or use `dlaExecSubmit` to issue all remaining groups. Do not overlap host calls on one exec. Different execs can be submitted from different host threads.

```cpp
check(dlaExecRecordInput(exec, producer, dlaDefault));
check(dlaExecSubmitNext(exec));
independent<<<grid, block, 0, other_stream>>>();
check(dlaExecSubmit(exec));  // the second group
check(dlaStreamWaitExec(consumer, exec));
consume<<<grid, block, 0, consumer>>>(y);
```

Firmware modifies the dependency graph on every invocation. The default path restores it using a GPU kernel. To fuse restoration into the producer, obtain the `dlaResetView` with `dlaExecGetResetView` and call `dlaResetAt` from [dla_reset.cuh](include/dla_reset.cuh) over all indices below `dlaResetCount`. Then use `dlaResetInProducer` when recording the input. Do this only with the correct exec and complete coverage. Do not change other command data.

Each tile has a fresh dependency image and a separate input and output slice. A chain of hardware semaphores orders reuse of scratch on each engine. The producer signals the first semaphore. The consumer waits on the final one. `dlaExecQuery` polls this join and `dlaExecSynchronize` waits for it. Neither covers later user kernels. Order all uses of a buffer before reuse, and synchronize those uses before releasing the final owner. The device pointers are borrowed. A handle passed to `dlaFree` is no longer valid, but a live exec retains the underlying storage.

A failed submission can leave an unknown prefix accepted by the driver. Stop that process on a submission failure. The scheduler refuses to resubmit or release potentially active pins. Successful runs release them on `dlaExecDestroy`. If a join is still pending, synchronize and retry destruction.

### Consuming an early group

Use `dlaStreamWaitExecPrefix(consumer, exec, count)` for the first `count` tiles of a submitted launch. The count must increase, be positive and stay below the total tile count. Enqueue those consumers on the same stream before the next wait. This never retires the launch. A final `dlaStreamWaitExec` on that stream and a successful query or synchronization are still required. Each tile's writable dependency image is limited to 8 KiB.

### Changing programs on a queue

Create one exec per physical core. Its original program occupies index zero. Add compatible modules before encoding. They can have different constants, including weights and lookup tables. They must use identical tensor shapes, ordered segment geometry, memory roles and dependency templates. Adding a module uploads its constants once. Small, read-only DRAM images with exactly the same bytes in the same segment slot can reuse an earlier pin of that execution. Each index tracks at most 64 entries, 64 KiB per image and 512 KiB of reference bytes in total. Dependency images, scratch, inputs and outputs never use the index. Run the host check with `c++ -std=c++17 -Iinclude -Ibackend tests/small-images.cpp -o target/small-images && ./target/small-images` after building the Rust library. The queue, scratch and input and output allocations stay in place. Release the module with `dlaModuleUnload` after registration if it is no longer required.

```cpp
uint32_t index{};
check(dlaExecAddModule(&index, exec, second));
check(dlaStreamAcquireExec(producer, exec, index));
produce<<<grid, block, 0, producer>>>(x);
check(dlaExecRecordInput(exec, producer, dlaDefault));
check(dlaExecSubmit(exec));
check(dlaStreamWaitExec(consumer, exec));
consume<<<grid, block, 0, consumer>>>(y);
```

Acquire before the producer. A join on another stream inserts a CUDA event dependency on that join. The first subsequent input record must use the acquiring stream. A new record on the previous join stream can also reuse the selected module directly. These dependencies cover only the DLA launch. If a later kernel still reads the previous output, carry its dependency to the next producer with normal CUDA stream ordering or an additional event.

To test program switching locally, generate a second fixture with the same shape and an incompatible two-layer fixture. The last two arguments request extra tests for module selection, ordering and rejection.

```bash
compile 65536 4 1 B65536-S4-L1.dla
compile 65536 4 1 B65536-S4-I1.dla identity
compile 65536 4 2 B65536-S4-L2.dla
out/check B65536-S4-L1.dla 1 5 2 B65536-S4-I1.dla B65536-S4-L2.dla
```

### Different layouts on the same engine

Call `dlaExecCreateOnQueue(&next, first, module, &cfg, input, output)` during idle setup for a different fixed layout or tile count. The core must match. Each execution has independent descriptors, scratch, dependency images and status storage. The queue remains live until the last execution is destroyed. Serialize setup on the host and use separate inputs and outputs when preparing work ahead.

The first successful input record reserves the shared queue. Only that execution may extend its launch chain until `dlaExecQuery` or `dlaExecSynchronize` has retired it. An input record on a different execution returns `dlaErrorBusy` before any reset, signal or submission. Retire the previous owner and retry that record on the acquiring stream. The early prefix wait does not release the queue. Never retry a failed driver submission. The optional device test alternates single- and multi-tile executions, checks both ownership directions and uses the second execution after destroying the first.

### Sharing one activation across multiple projections

Use `dlaExecCreateWithInputReuse` when several projections consume the same input on one engine. For example, six tiles can read two CHW32 tensors in the order 0, 1, 0, 1, 0, 1. This lets the CUDA producer write just two inputs.

```cpp
const dlaExecConfig cfg{core, 6, 6};
dlaExec_t projection{};
check(dlaExecCreateWithInputReuse(&projection, sibling, module, &cfg, input, output, 2));
```

The last argument is the number of distinct contiguous input slots. It must be positive and divide the tile count. The input buffer must fit that many complete tensors. The output buffer must fit **all six** tensors in this example. Tile `i` reads slot `i % inputSlots` and writes output slot `i`. The layout is fixed when the execution is created. Pass a null sibling to create a queue or an idle execution on the same core to share its queue.

Each tile retains independent dependency and status records. Reset every tile even if only a few inputs are being written. When using `dlaResetInProducer`, launch enough CUDA threads to cover `dlaResetCount(view)`. A prefix wait makes only the corresponding outputs available. Keep the inputs immutable through the **final** wait. The per-tile module indices follow execution order as usual.

Rebuild the Rust archive and platform object together. The original constructors keep their one-input-per-tile behavior. Run `out/reuse FIRST.dla SECOND.dla CORE` with the same two compatible test fixtures used for `out/check`. The two modules must have different transformations. The test checks the prefix and full outputs after rotating the module selections and inputs.

### Preparing several modules

The optional [C++17 loader](include/dla_prefetch.hpp) opens trusted, immutable regular files and parses them using a bounded set of CPU workers. Each reader materializes and fingerprints the program before releasing its private input mapping. Supply an expected fingerprint for each file to check program identity. Files must stay unchanged during loading. A truncated mapped file can fault the process.

```cpp
#include "dla_prefetch.hpp"

// Each entry holds a file name and an optional expected fingerprint.
// Four readers prepare up to eight images in total, including ready ones.
tegra_dla::ModuleQueue queue(std::move(files), 4, 8);
for (uint32_t &index : indices) {
    auto module = queue.take();
    check(dlaExecAddModule(&index, exec, module.get()));
}
```

Set the reader count to zero for synchronous loading. The queue has one consumer and returns modules in the original order. A worker error aborts the queue with an exception. Destruction joins every worker and frees unclaimed modules. Handles returned by `take()` can outlive the queue. Include the largest images, retained handles and device allocations in the memory budget. Account for the size of each outstanding file when setting the window.

Keep device setup and registration on the owner of each exec. A pair of independent execs can install their private constants at the same time. Create the execs and establish shared input ownership before that parallel step. Join both owners before starting inference.

The [host test](tests/prefetch.cpp) checks order, optional identity checks, invalid paths, early destruction and serial loading. Build the CPU library as above and supply two different locally generated fixtures.

```bash
c++ -std=c++17 -O2 -pthread -Iinclude tests/prefetch.cpp target/release/libtegra_dla.a -ldl -lm -o target/prefetch
target/prefetch B65536-S4-L1.dla B65536-S4-L2.dla
```
