# CUDA and DLA programming on Jetson AGX Xavier

Use this guide to decide what to offload, how to exchange tensors and how to prove that the result is useful. The examples target first-generation DLA. Verify the available features, numerical behavior and timing on each target. See the [native stream API](native/README.md), [cuDLA test](DLA_ROUNDTRIP.md) and [activation verifier](DLA_ACTIVATIONS.md).

**Start with a complete dependency chain.** Pick a block with a known producer, at least one independent GPU branch and a late first consumer. Time the original GPU path, the reduced GPU work, the DLA branch and their concurrent execution. Keep the faster schedule only after checking real outputs. Recheck when the GPU kernels improve.

| Question | First experiment | What decides |
|---|---|---|
| Is the partition useful? | Keep earlier output channels on CUDA. Assign a suffix to the DLAs. | The GPU can run independently up to the first consumer of the suffix. |
| Does sharing help? | Register a common read-only input once per participating device. Keep outputs disjoint. | Compare with two producer stores and private registrations. Include the extra GPU writes. |
| Are we submission bound? | Compare a single task, small lists and independent host submitters. | Measure wall time, firmware occupancy and simultaneous activity on both physical engines. |
| Is traffic inside the block dominant? | Put two projections and their activation in one DLA program. Compare matched local DRAM and CVSRAM scratch. | Confirm allocation, clock, traffic and output equivalence. Time pack and join. |
| Did a local win matter? | Repeat a complete layer and the consuming model with GPU-only controls. | Include cold load, warm steady state, memory footprint and accuracy. |

## Partitioning work

A useful first estimate for one fork and join is

```text
candidate time ≈ serial work outside the fork
               + max(GPU branch, DLA0 branch, DLA1 branch)
               + exposed transfer, submission and join time
```

Give each branch its measured **concurrent** duration. A pack or submit hidden behind independent work contributes only its exposed portion. If host submissions serialize the engines, include the offset between their actual start times. All three engines contend for memory. Device work, host API time and wait time can overlap.

* Express a dense projection as a 1×1 convolution. Put features in channels and independent positions in the spatial dimensions. Query the actual tensor descriptors. Compile a standalone DLA program with fallback disabled during characterization. Check builder logs for internal reformats and precision changes.
* For a projection, splitting output channels gives each engine a disjoint result. Splitting the reduction dimension produces partial sums that must all survive until reduction. Count those bytes before choosing a shape. A smaller number of partials can still slow down the engines.
* For an expansion, pointwise activation and contraction, split the **hidden** channels. Give each engine its own up rows, their biases, and the matching down columns. Add the partial projections in the consumer and apply the final bias and residual exactly once. This works for channel-independent activations. Channel reductions or normalizations may require a different cut.
* Keep nonlinearities inside the engine when the numerical contract permits. Check whether the builder changes INT8 work into FP16 internally. For table experiments, test all 256 input codes, endpoints, saturation, consistent outputs across positions, and error against the real function. The DLA interpolation table and the CVSRAM used for live tensors are separate resources. See [activation tests](DLA_ACTIVATIONS.md) and the [NVDLA LUT description](https://nvdla.org/hw/v1/ias/lut-programming.html).
* Calibrate scales per layer with representative inputs. For an isolated linear map a per-position dynamic input gain can be restored at output. A bias or a nonlinear activation inside the program breaks this simple rescaling. For fixed per-channel input ranges, absorb the inverse transformation into the corresponding weight columns. Propagate any activation offset through the contraction as a bias correction. Keep reference, calibration and evaluation samples distinct.

For a dense FFN, let the GPU keep a prefix of hidden channels. Split the suffix into two independent slices and issue each as a convolution, activation and contraction. Sweep the split point and number of positions per task together. Smaller tiles reduce the scratch requirement and increase submissions.

### Returning a complete projection

The optional `sm72_projection_register` hook runs on the calling thread of the SM72 CUDA backend. Install callbacks on the inference thread and unregister them at the end of each transaction. They are inactive by default and skipped during stream capture. Use the same CUDA context for producer and consumer.

For a corrected dense matrix with a contiguous destination, phase 0 may return any supported suffix length, including the entire output width. It must leave the queue and buffers untouched. Phase 1 commits the plan and phase 2 joins it. All phases must agree on the number of rows. A partial suffix retains the full output pitch. A complete projection has no remaining GPU matrix, so the two commit calls are adjacent.

Treat a text query as tentative. The GPU selects an algorithm after the query and can fall back without calling the provider again. Advance the provider state only on submit. A zero suffix can still receive submit and join if the GPU plan succeeds. This lets an earlier node start an independent operation without giving up any of its own rows.

The vision callback has a different convention. It returns the width of the GPU prefix. Zero declines the split immediately. A positive query commits the split and can begin preparing the provider input on the supplied stream before the GPU projections start.

One useful case is an independent projection submitted earlier while the GPU processes another branch of the graph. Keep the result in separate storage until the destination becomes live. Validate the exact producer, input, stream, output and position within the layer sequence before joining. A shared shape alone is insufficient. The consumer must observe the result on the supplied CUDA stream.

### Folding a pending projection into a sigmoid product

An opt-in `sm72_product_register` callback can replace a matrix multiplication followed by a sigmoid and a multiply with one final kernel. It is intended for a pending projection with a second live branch. The callback receives the stream, the matrix node, the other input of the product and the final output. A false return must leave all state untouched. Return true only after arranging the final writes on the supplied stream. If the pattern cannot be fused, the normal dense hook must still be able to consume the pending result.

The CUDA dispatcher requires single-use intermediates, a contiguous aligned FP32 result, matching elementwise shapes, valid memory lifetimes and an uncaptured stream. An exact in-place multiply can read each other operand before storing to its own element. A partially overlapping input is unsafe. Check the graph’s use counts, actual CUDA grids and every output against separate execution. Match the original sigmoid math mode independently of the rounding used for integer packing and rescaling.

## Deciding how often to cross between devices

Use two measurements. A dependent request measures the time from producing the input to reading the result. A queued list measures the cost per item when the engine can stay busy. Compare the *same* list size, tensor, clock policy and number of host submitters. The [comparison tool](native/tests/compare.cu) includes separate producer events, fused dependency reset and a second host submitter.

In the full application, separate time in firmware from time in a host API. A host call can include waiting for earlier GPU work. Compare the union of engine activity intervals, their intersection with GPU work and the exposed tail at the consumer. Adding the CPU and device durations counts some intervals twice.

Try finer scheduling in this order.

1. Split another independent matrix that has a balanced GPU prefix and DLA suffix. Leave the output pitch unchanged. Keep paired activation rows together and apply any nonlinearity after summing over input slices.
2. If tile outputs are independently usable, keep the submission batched. Use [a prefix wait](native/README.md#consuming-an-early-group) on a single consumer stream and reduce only complete output tiles while the next ones run. A completed input slice alone is a partial sum.
3. Split a tile only when earlier consumption can save more time than extra submissions, layout conversion, partial writes and the reduction. Compare against the best unsplit implementation and a split implementation without early consumption.

When alternating projections, use [separate layouts on the same physical queue](native/README.md#different-layouts-on-the-same-engine). Retire the owner before the next execution records input. Packing the next independent input can proceed earlier in separate storage. Use different status rings and reset storage. Account for the memory and open files held by all resident variants.

For an INT8 reduction, compute a high-precision reference from the actual stored weights. Compare the large-norm rows separately. If a few dominate the error, select them by weight norm without looking at evaluation text. The producer can accumulate their FP32 dot products while it packs the input. Apply the corrections after combining the DLA partials. Check both next-token loss on identical histories and full answer quality. A stable final token alone gives little information about the rest of the prompt.

## Storage and layout

For release-supported CUDA integration, start with ordinary `cudaMalloc` buffers and [cuDLA hybrid mode](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-for-tegra-appnote/index.html#memory-model). Allocate once. Register every tensor with each device handle that needs it. Pass the exact returned mapping to that handle. Keep the original storage and registrations alive through the last dependent operation. A shared physical allocation can still generate multiple reads from DRAM.

* Read the compiled shape, type, pitch, byte extent and padding before allocating or writing. For dense INT8 CHW32, a fixed-pitch tensor uses groups of 32 channels. The byte order is batch, channel group, row, column, lane. In a width-64 example each row of one 32-channel group spans 2,048 bytes. For 128 positions at 1,536 channels, a packed tensor occupies 196,608 bytes. Padding in another descriptor can change the storage required.
* Keep the base **and every offset** compatible with the actual layout. Xavier DLA_LINEAR rows use 64-byte width alignment. Xavier DLA_HWC4 input rows use 32-byte width alignment. CHW16 is the FP16 layout and CHW32 is the INT8 layout in these experiments. See [TensorRT 8.6.1, DLA I/O formats](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/pdf/TensorRT-Developer-Guide.pdf#page=126) and [NVDLA formats](https://nvdla.org/hw/format.html). CPU page size, allocation alignment and tensor stride answer different questions.
* Register each tensor slice separately with cuDLA. Use the exact token returned by registration for that handle. The [experimental native runtime](native/README.md) pins the allocation once per queue and uses the driver's explicit offset field. Never treat a cuDLA mapping as a general-purpose device pointer.
* Write the final blocked layout from the existing GPU producer if practical. Fuse conversion and scale restoration into the consuming kernel. Avoid allocate/register/unregister, host tensor copies and unnecessary intermediate buffers on the hot path. Check for device-to-device copies in packing, reformatting and weight slicing as well.
* Test two sets of independent input and output slots first for a pipelined workload. Use one for the latency control. Compare larger rings if either accelerator is waiting for a free slot. A ring slot stays owned until every reader has finished. Concurrent partial sums of one request each require their own storage.
* CUDA shared memory is private to GPU execution. The native buffer API uses mapped system memory. CVSRAM holds internal DLA intermediates. A compiler SRAM budget alone cannot prove SRAM allocation, use or speed. Stay within the [cuDLA release constraints](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-for-tegra-appnote/index.html#cudla-release-notes). Experimental successes with other allocators do not establish support.

For standalone NvSciBuf integration, reconcile attributes with all participants and follow their cache maintenance requirements. Benchmark both small messages and the full target layer. Inspect traffic and alignment separately.

## Ordering a fork and join

Use nonblocking streams and timing-disabled events for dependencies. Keep host locks and CPU waits out of the data path where possible. An asynchronous interface can still spend time in the driver waiting for a command acknowledgement.

```text
producer stream    pack x[i] → record ready[i] → independent GPU work
DLA0 stream        wait ready[i] → submit list 0 → record done0[i]
DLA1 stream        wait ready[i] → submit list 1 → record done1[i]
consumer stream    wait for the GPU result and both done events → reduce → record free[i]
next producer      wait free[i] before overwriting a slot still used by the consumer
```

Ordinary stream ordering covers dependencies within a stream. If the GPU branch runs on a different stream from the consumer, record and wait on its event too. Issue a wait only after the record it should observe has been enqueued. Keep completion handles valid across all users. For a shared input, wait for **both** readers. A DLA completion event covers the DLA work. A subsequent GPU reader of the output may still be active.

Start with one cuDLA handle per engine and a stream per handle. Submit only from a single owner unless the [cuDLA submit contract](https://docs.nvidia.com/cuda/archive/12.6.3/cudla-api/index.html) permits concurrency. In particular, use `CUDLA_SUBMIT_SKIP_LOCK_ACQUIRE` across threads only with exclusive handles, distinct streams, and independent task data and tensors. Keep locking enabled for shared inputs. When execution time per tile is very short, a second thread may cost more than it saves.

For the native API use `dlaLaunchAsync` for the common case. The [split path](native/README.md#streaming-on-xavier) exposes input recording, one-group or remaining-group submission, and a consumer stream wait. Acquire an exec before changing streams or selecting a compatible program. A module selection keeps the queue and scratch resident. Hold a separate exec per concurrent owner. Device-side reset fusion is optional. The caller must cover every mutable dependency word exactly once before signaling readiness.

## Measuring the right boundary

1. Record the model and input identity, software revisions, driver, firmware, program fingerprint, tensor descriptor, allocation strategy, power state, clock readbacks and number of independent requests.
2. Warm the same slots and execution paths. Use a different deterministic pattern for every request and check every returned vector. Synchronize to a real consumer. Alternate trial order and report wall time, variation and excluded runs. Report single-request latency separately from batch time divided by completed requests.
3. Follow **each** timing with a separate Nsight Systems replay. Use CUDA, NVTX, cuDLA where applicable and Tegra accelerator tracing. Match the workload and output. Verify producer and consumer kernel counts, expected copies, task counts and completion on each engine. Use physical class at submission. A queue ID alone is ambiguous and job IDs can repeat on different cores.
4. Match wall-clock, host, CUDA and firmware intervals with clock uncertainty. Compare the union of overlapping API intervals with their sum. A long call may be blocked on prior work. A faster enqueue can simply move the wait elsewhere. Use kernel function tracing as a separate diagnostic to count operations and locate waits. It adds overhead.
5. For a model, check full output distributions, worst positions and representative end tasks as well as mean similarity. Compare against a GPU-only reference and the strongest supported path. Validate accuracy again after stacking layers. Include the cost and memory of keeping multiple programs resident.

## Failure handling and compatibility

Use only trusted programs for the target firmware. The linked open [NVDLA compiler](https://github.com/nvdla/sw/tree/79538ba1b52b040a4a4645f630e457fa01839e90/umd/core/src/compiler) emits [0.12.3 task objects](https://github.com/nvdla/sw/blob/79538ba1b52b040a4a4645f630e457fa01839e90/umd/core/src/compiler/include/priv/dla/dla1/A/dla_fw_version.h#L32-L40). The tested T194 backend expects a 1.2.0 program and a different task representation. Accepting the container or changing a version field does not translate those instructions. The native reader still requires a compatible offline compiler.

* Check both launch and asynchronous completion errors. A rejected group can have a live prefix. Never resubmit the entire group on an error, enqueue a wait for an unissued suffix or unpin storage the device might still access. Quarantine the affected exec, stop issuing work and preserve driver logs.
* On a device fault, record the firmware response if available, queue and group, last completed request, first reported failure, later IOMMU or syncpoint errors, and driver recovery state. Verify engine idle, memory release, normal clock policy and a known-good small check before further use.
* Treat multi-queue stress as experimental. Exercise a new schedule with a small, bounded test on a development system first. Keep independently submitted queues isolated until the schedule passes sustained completion and output checks. Use the experimental runtime only on a development system.

## Where a change belongs

| If the evidence shows | Investigate first | Keep intact |
|---|---|---|
| Large setup and repeated uploads | Module caching, one queue per core, compatible constant banks | Tensor layout, dependency reset, lifetime and per-program identity |
| Many tiny kernel launches or copies | GPU producer packing and final consumer fusion | Quantization, bias, slot ownership and stream ordering |
| Host gaps with idle engines | Ready events, scheduling, independent submitters, group sizes | Per-handle ownership and completion semantics |
| Time inside the driver | Per-task mapping lookups, descriptor preparation, firmware acknowledgements and retirement | Validation, power references, error propagation, fences and partial-submit semantics |
| Large internal tensors or unsupported operations | Layer partition, compiler placement, activation lowering and numeric tests | Firmware target and byte-for-byte validation for equivalent transformations |

Keep the CUDA-facing API independent of these choices. A compiler change should first reproduce the address order, intermediate lifetimes, numerical output and supported hardware target of a known small program. A driver change should be justified by a matched trace and verified with correct, repeated operation on both engines.

## INT8 rounding and clipping

The [NVDLA precision guide](https://nvdla.org/hw/v1/ias/precision.html) describes a signed offset, integer multiplier, right shift, rounding of exact halves away from zero, and saturation. Use the rounding rule of the unit doing the conversion. GPU producers using `__float2int_rn` round exact halves to even. Offline weight quantization, FP16 conversions and LUT interpolation have their own behavior.

After building the [standalone test tools](DLA_ROUNDTRIP.md), compile the probes in the TensorRT environment. Run the check with the matching cuDLA libraries. The first command for each divisor creates an actual one-layer projection with a fixed INT8 output range. Use only those freshly built files.

```bash
set -e
for d in 1 2 4 8 16 32 64; do
    out/compile 65536 4 1 "out/P$d.dla" precision "$d"
done
for core in 0 1; do
    for d in 1 2 4 8 16 32 64; do
        out/precision "out/P$d.dla" "$d" "$core" >"out/precision-$core-$d.csv"
    done
done
```

The test keeps one input lane at zero and gives it weight 127 in every row so the nominal per-row weight unit is one. A second input takes all 256 signed codes with coefficient ±1, ±3, ±7 or ±15. Two different position permutations must agree. The reference clips the rounded product divided by the specified divisor to [−128, 127]. The CSV includes both rounding predictions for each measured value. The checker permits differences of one code for reporting alternate rounding policies. Require all 2,048 exact matches per file to verify the half-away hypothesis for a given projection.
