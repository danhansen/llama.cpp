# Choosing a DFlash2 verification budget on Xavier

Use **16 target rows** for the standard Glimmer 1.5 text configuration. The extra shapes in this branch are experiments. They are disabled in the ordinary [Balanced launcher](MUSE.md#local-inference). The [interactive comparison](https://danhansen.github.io/agent-dashboard-pages/projects/xavier-sm72/glimmer_verification.html) reports warmed requests at fixed lengths with no prompt reuse.

See [the Glimmer engine survey](GLIMMER_ENGINES.md) for implementation comparisons, [the INT4 conversion check](INT4_CHECK.md) for trained weight samples, and [the sharding study](SHARDING.md) for the Q8_0 control.

## What a row buys

The draft runs once for a block of 16 positions. One input is the anchor. Up to 15 new draft positions can follow. Each predecessor has its own distribution over the next token. A queue grows probable prefixes, subject to a leaf limit. Each retained prefix costs a row in the target. Target attention can see the common history and the ancestors of the row, so all of those prefixes can be checked together.

This implements the core [DDTree method](https://arxiv.org/abs/2604.12989) with DFlash2's conditional scores. Compare [NVIDIA's description](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/v0.12.2/docs/source/user_guide/examples/speculative-decoding.md#dflash2-ddtree). Here the live selector considers the available support, the target aliases KV membership by leaf and the usual tree has a 12-leaf cap. The DFlash2 block, proposal support, target budget and number of live leaves are separate quantities. Increasing the budget cannot raise the per-pass ceiling above 15 accepted drafts and one target token for this checkpoint. A tree that runs out of candidates can fall back to the ordinary chain. Short trees can legitimately have a single leaf.

Measure elapsed time and output per pass together. In a 1,024-token completion the first token comes from prefill. The remaining 1,023 equal the number of accepted drafts plus the number of target passes. The speculative rate is this sum divided by the time after the first token. For a proposed change to break even its fractional increase in time per pass must fit within its fractional increase in output per pass.

## What the Xavier resource limits predicted

See the [register thresholds and worked block calculation](SM72.md#register-thresholds) for the allocation rules, commands to reproduce them and examples where higher occupancy cost time.

The benchmark queries the actual device. Our AGX Xavier reported 8 SMs, 65,536 registers and 96 KiB of shared memory per SM, and 512 KiB of shared L2. For the 16-row FFN, each packed projection occupies 67.34 MiB. Up and gate together occupy 134.67 MiB and share one 131.625 KiB activation panel at K = 6,656. Even a compact activation panel of 118.625 KiB exceeds available shared memory per block. Only stage smaller chunks when repeated use justifies the copies and barriers.

On SM72 a warp's register allocation rounds to a multiple of 256. For the launches here, count the warps that fit in each of four 16,384-register partitions, then fit whole blocks. Check that count against the per-block limits, shared memory and thread limits. The [CUDA occupancy API](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#occupancy-calculator) gives a ceiling. Measure speed and inspect local memory independently. The [interactive kernel sweep](https://danhansen.github.io/agent-dashboard-pages/projects/xavier-sm72/glimmer_verification.html#kernels) includes an adjustable register model.

| Paired FFN | Registers per thread | Resident warps per SM | Local bytes per thread | Time in µs |
|---|---:|---:|---:|---:|
| 16 rows, cap at 128 | 158 → 128 | 12 → 16 | 0 → 0 | 1,358 → 1,361 |
| 24 rows, three 32 × 8 fragments | 132 → 127 | 12 → 16 | 0 → 0 | 1,805 → 1,597 |
| 32 rows, four 32 × 8 fragments | 160 → 128 | 12 → 16 | 0 → 16 | 1,923 → 2,529 |
| 48 rows, three square fragments | 154 → 128 | 12 → 16 | 0 → 0 | 3,381 → 3,107 |

Values are means of two medians at layers 8 and 41, with opposite test order. The same increase in residency had very different effects. At 48 rows the paired square schedule and mixed single schedules both fit the four-block target without spilling. In a warmed 4,096-token Rust prompt with a 1,024-token answer this improved the matched 48-row control from 14.31 to 16.01 tok/s. It did not catch 16 rows. The 16-row release measured 26.53 tok/s in the original width comparison.

### Keep the verification graph near an output cap

`LLAMA_DFLASH_TAIL=1` enables a fixed-width final draft for a single greedy text slot with an ordinary, unresized tree and no context shift. Start from the grouped convolution and streaming head configuration with `GGML_CUDA_SM72_VERIFY_RMS=2`. Leave `LLAMA_DFLASH_TAIL` unset for the control. The switch is experimental.

When two to 15 outputs remain and there is space for the usual 16-position block, the drafter can still submit a complete proposal. The greedy path cuts edges at the output limit by depth. Siblings at the same depth are allowed even if their row index is larger. The host sampler uses the same limit. Rollback still accounts for the original number of temporary rows. A one-token remainder, requested probabilities, an incompatible sampler, a replay or insufficient space keeps the ordinary draft bound.

Each row uses a warmed 4,096-token prompt with a 3,072-token hit, 512 outputs, 12 leaves, FP16 KV and an allocated 28-layer expansion bank. The measured fresh tail uses the GPU. Run a separate Nsight replay per timing. A large proposal read is a 416 KiB transfer to the host.

| Task | Control → full tree (s) | Time saved | Target passes | Large proposal reads |
| --- | ---: | ---: | ---: | ---: |
| Rust, two pairs in reverse order | 27.904 → 27.471 | 1.55% | 119 → 117 | 6 → 0 |
| C++, one pair | 26.647 → 26.549 | 0.37% | 112 → 112 | 2 → 0 |
| Python, one pair | 25.979 → 25.679 | 1.16% | 108 → 108 | 3 → 0 |

All 512 output IDs per task matched the control and each replay. Only the Rust pairs saved passes. A single comparison can include timing noise. Natural end-of-generation before the cap removes the opportunity.

For a diagnostic run set `LLAMA_GREEDY_PATH=6` and `LLAMA_DFLASH_PROPOSAL=2` to compare GPU decisions with the host. Reuse a cached prompt at each cap from 1 through 17. After each response, append its returned IDs and request two more. Check against a longer continuation, including the number of cached tokens. The Xavier test passed these 34 requests. Also request probabilities, test a prompt eight positions short of the context size, and stop just before, at and after a natural end token. The 42-request check covered all of these, including warm-up and references. Keep diagnostics out of performance timings.

### Changes that helped at 16 rows

In the [server experiment](#running-the-server-experiments), replace the 24-row `env.update` call with the following. Leave the default verification budget and leaf limit in place. The switches are experimental and affect both draft and target operations depending on shape.

```python
env.update(LLAMA_DFLASH_GROUPED_CONV="1", GGML_CUDA_SM72_VERIFY_STREAM="1")
```

The grouped draft operation removes 90 kernel launches and 60 device-to-device copies for each pass with a draft. The second switch changes how large full-sized vocabulary projections load the packed codes. The two options kept the same greedy output as the installed release in these tests with FP16 KV and the 28-layer DLA prefill bank.

| Coding prompt | Release tok/s | Both changes tok/s | Output tokens per target pass | Generation rate improvement |
|---|---:|---:|---:|---:|
| Rust | 26.193 | 26.661 | 5.33 | +1.79% |
| Python | 25.423 | 25.863 | 5.17 | +1.73% |
| C++ | 23.403 | 23.774 | 4.76 | +1.59% |

Rust is the mean of two runs in opposite orders. Python ran release first, C++ ran the candidate first. Each run had its own separate Nsight replay. All 1,024 generated token IDs agreed within each prompt. Other prompts and longer histories may change the size of the gain. These are timing and consistency checks. We did not grade the generated programs.

## Compare the compiled control

A launch bound can pin both builds to the same register count while one incurs spills. Use the same CUDA compiler, SM target, flags and provider configuration in both builds. Pass one `mm.cu.o` from each build. The check uses CUDA 12.x `cuobjdump` and `nvdisasm` on the host and does not run the GPU.

```bash
python3 benches/xavier/check_verify_code.py "$reference_object" "$candidate_object"
```

It compares the encoded SM72 instructions of every original function, allowing extra entry points and additional default-false template arguments in the three verification families. A nonzero exit flags missing or changed controls for inspection. Static instruction counts include alignment padding. Local-memory instructions can also address intentional per-thread storage. Confirm spills with `-Xptxas=-v` and check dispatch in the actual profile. Matching bodies alone cannot establish that a different graph uses them.

In the 16-row single projection, taking a pointer outside the streaming branch left the count at 96 registers per thread but added two 64-bit local stores and two loads. Restoring the original indexing in the ordinary path removed all four. See [the change](https://github.com/danhansen/llama.cpp/commit/0db3eb6).

## Reproduce the kernel checks

Build [llama.cpp for SM72](README.md#build) with shared libraries. Build the `test-sampling-unique` and `test-graph-reuse-unified` targets with tests enabled. Keep the server and libraries together. The private proposal and path procedures have versioned names and the payloads in this branch support larger trees. Use the matching CUDA toolkit and C++ host compiler. Check cooling under load on the board.

```bash
bin="$(realpath build/bin)"
export LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}"
bash benches/xavier/check_host.sh build
ctest --test-dir build --output-on-failure -R 'test-(sampling-unique|graph-reuse-unified)'
tmp="$(mktemp -d)"
nvcc -arch=sm_72 -std=c++17 -O3 -use_fast_math benches/xavier/check_wide.cu -o "$tmp/check-wide"
"$tmp/check-wide"
g++ -O2 -std=c++17 -Iggml/include benches/xavier/check_grouped_conv.cpp \
    -L"$bin" -lggml-cpu -lggml-base -o "$tmp/check-conv"
"$tmp/check-conv"
g++ -O2 -std=c++17 -Iggml/include -DTEST_CUDA benches/xavier/check_grouped_conv.cpp \
    -L"$bin" -lggml-cuda -lggml-cpu -lggml-base -o "$tmp/check-conv-gpu"
"$tmp/check-conv-gpu"
```

The device check uses a synthetic lattice and a CPU reference. It covers complete and underfilled trees, guard rows, late ties, path compaction and siblings split across the 32-row boundary. The convolution checks both coefficient views and block boundaries. The generic graph remains available for different types, layouts and kernel sizes.

For the weight tests set `MODEL` to the [Q4_K target](MUSE.md#files-and-build) and `NVTX` to an include directory containing `nvtx3/nvToolsExt.h`. The benchmark uses the actual tensors with generated activation columns. It checks the uniform Q4_K header required by this layout. It compares every output bit, checks partial stores, and reports device limits and compiled resource use. Do not generalize to arbitrary GGUF quantizations.

```bash
nvcc -arch=sm_72 -std=c++17 -O3 -use_fast_math -Xptxas=-v -I"$NVTX" -Iggml/include \
    benches/xavier/tile_probe.cu -L"$bin" -lggml-base -lcublas -ldl -o "$tmp/tiles"
for suite in wide m8 mixed panels routes ordered caps; do
    "$tmp/tiles" time "$MODEL" "--$suite" >"$tmp/$suite.csv" 2>"$tmp/$suite.log"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$tmp/$suite" \
        "$tmp/tiles" profile "$MODEL" "--$suite"
done
```

- `--wide` compares 16 × 16 and 32 × 8 INT8 fragments, independent and shared weight loads, thread blocks and register budgets. It checks split-K output separately.
- `--m8` compares 8 × 32 fragments on 32 and 64 rows with the same weights and a fresh control. The 32-row test also includes a 32 × 8 schedule.
- `--mixed` combines square and rectangular fragments for 20, 24 and 48 rows. It also varies register pressure and weight load order for the 16-row up and gate pair.
- `--panels` includes the activation pack in the timing. It changes group sum stores, stride, load policy, shared memory preferences and staging at 16 rows.
- `--routes` keeps the production 16-column pack and compares one and two shared activation buffers, gate/up warp handoff, streaming reads and coefficient prefetch. Two layers each have 54 timed cases including the ordinary controls at both ends. The second layer reverses candidate order. Every case checks the output against independent GGUF-order projections before and after timing.
- `--ordered` splits K across warps in a 16-row gate/up block. It tests 12 warp and grouping choices plus two controls per layer. The shared buffer holds one FP32 tile per 256-element input block and projection. The final reduction reads those tiles in the original order. This preserves rounding even at a partial final group.
- `--caps` uses CUDA 12.6 or newer to measure eight explicit register limits on the same square-tile bodies at 16, 32, 48 and 64 rows. At wider sizes it also repeats the rectangular control and two launch bounds with the original argument list. A register cap and a launch bound can produce different instruction sequences at the same register count. Read the actual number of registers, local storage and occupancy from the device. The [compiler register limit](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#maximum-number-of-registers-per-thread) is an upper bound. Remove this suite when using an older compiler.

The first dimension is output channels, the second is input tokens and the reduction step is 16. The activation scales cover 32 values. For each shape, take the median of 11 timed launches after three warmups. Layers 8 and 41 run the variants in opposite order. The vocabulary sample repeats the same first 65,536 channels. CUDA's occupancy calculation gives a residency ceiling. Nsight Systems confirms launch geometry and elapsed time. Neither measures an L2 hit rate.

### Reading the activation and weight tests

Use the average of **before** and **after** for each shape, layer and iteration. The ordinary kernel is what a new implementation must beat. The `matched` entry is an experimental control for the new reader. Inspect its compiled code too. On Xavier the single-projection matched reader had a 16-byte spill in a build where the reference kernel did not. Use the compiler report to check the function that actually ran in the replay.

Each warp uses the same packed activations across output channels. A shared staging buffer can replace repeated input loads, but copying a panel and waiting at every 256 input channels has a cost. In a two-buffer loop, the barrier at iteration j + 1 must cover all consumers of j before any thread can write to that buffer at j + 2. Keep all participating warps alive until the gate and up results have been exchanged.

With the 6,656-input Glimmer FFN, the best shared pair in this sweep took 14.3% longer than the existing pair. Fetching the 128-byte coefficient line one block ahead into L2 took 4.2% longer on the paired projection. These are kernel measurements including the activation pack on two layers. Neither experiment changes server dispatch.

The ordered split matched both layers in the timing and profile passes. The fastest configuration used two warps, two reduction blocks at once and 4 KiB of shared memory. Register use fell from 158 to 96 per thread, but mean time increased from 1,363 to 1,539 µs for the packed pair. This includes shared-memory handoff and barrier costs. Keep the existing register accumulation for this shape.

## Running the server experiments

Use a fresh process for each setting. Start from `BALANCED` and `DRAFT_SETTINGS` in [glimmer_profile.py](glimmer_profile.py) in a manual benchmark. The Balanced CLI rejects conflicting overrides to keep normal launches reproducible. Set the variables in the environment of the actual server. The following example launches a private Unix socket, uses FP16 KV, disables prompt reuse, and omits DLA prefill. It demonstrates the 24-row experiment. To reproduce the published prefill timing use the verified 28-layer DLA bank as in [the text setup](MUSE.md#local-inference). Always check the actual loaded libraries, model digests, microbatch boundaries, mask, generated IDs and trace.

```bash
PYTHONPATH=benches/xavier python3 -B - "$MODEL" "$DRAFT" <<'PY'
import os, sys
import glimmer_profile as profile
if any(key.startswith(profile.KNOBS) for key in os.environ):
    raise SystemExit("Use a clean environment for verification trials")
env = dict(os.environ, **profile.BALANCED, **profile.DRAFT_SETTINGS)
env.update(LLAMA_DFLASH_VERIFY_ROWS="24", GGML_CUDA_SM72_VERIFY_WIDE="2",
           GGML_CUDA_SM72_VERIFY_N8="1")
from pathlib import Path
import subprocess, tempfile
with tempfile.TemporaryDirectory() as root:
    subprocess.run(["build/bin/llama-server", "--host", str(Path(root)/"verify.sock"),
                    "--no-ui", "--no-slots", "-m", sys.argv[1], "-ngl", "99", "-lm", "dio",
                    "-lzm", "on", "-fit", "off", "-np", "1", "-c", "32768", "-t", "4",
                    "-b", "2048", "-ub", "2048", "-fa", "on", "--ctx-checkpoints", "0",
                    "--cache-ram", "0", "--no-context-shift", "--no-cache-prompt", "--no-mmproj",
                    "--jinja", "--reasoning-effort", "low", "--temp", "0", "-s", "72",
                    "-ctk", "f16", "-ctv", "f16", "-ctkd", "f16", "-ctvd", "f16",
                    "--spec-type", "draft-dflash2", "-md", sys.argv[2], "-ngld", "99",
                    "--spec-draft-n-ubatch", "2048", "--spec-draft-n-max", "15",
                    "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"], env=env, check=True)
PY
```

| Target rows | Experimental settings beyond the two dictionaries |
|---|---|
| 16 | None |
| 8 or 12 | `LLAMA_DFLASH_VERIFY_ROWS` and `GGML_CUDA_SM72_VERIFY_SMALL=1`. Set `GGML_CUDA_SM72_VERIFY_N8=1` to try narrow fragments on the large single projections at 8. |
| 20, 24, 28, 32 | `LLAMA_DFLASH_VERIFY_ROWS`, `GGML_CUDA_SM72_VERIFY_WIDE=2`, `GGML_CUDA_SM72_VERIFY_N8=1` |
| 48 or 64 | `LLAMA_DFLASH_VERIFY_ROWS` and `GGML_CUDA_SM72_VERIFY_WIDE=2`. For the tuned schedules at either width add `GGML_CUDA_SM72_VERIFY_M8=1`. |

For the wider controls, remove the N8 and M8 settings. Mode 1 uses individual 16-column tiles. Mode 2 shares a decoded table across tiles. Both keep the group-32 activation scales and the verification attention policy for the named widths. The GPU options are process-wide and shape-based. They also affect matching short prompt batches and tails. Keep the same prompt segmentation when comparing. Without a wide GPU option, a server-only change above 16 can select prefill arithmetic.

At 48 rows, the M8 switch uses 8 × 32 with a 16 × 16 tail for single projections, plus three 16 × 16 fragments for paired up and gate. Both target four blocks of four warps per SM. Check `sm72_mixed_q4` and `sm72_bounded_q4` in a replay. At 64 rows it selects two 8 × 32 panels with a 12-warp target. Small split-K projections keep the existing path. The 16-row default is unchanged. These are launch bounds and resource limits. The actual runtime occupancy can be lower.

The resized paths require one text slot, fixed context, no projector, sufficient batch and KV capacity, a 16-position draft, and enough leaves to fill the requested tree. A short verification must keep the draft block size and the available feature rows separate. For validation only, `LLAMA_DFLASH_PROPOSAL=2` checks against the CPU queue and `LLAMA_GREEDY_PATH=6` checks the sampler. Those checks transfer scores and invalidate speed comparisons. Leave them at their normal values for timings.

Two independent experiments are `LLAMA_DFLASH_GROUPED_CONV=1` for the two-tap FP32 draft operation and `GGML_CUDA_SM72_VERIFY_STREAM=1` for the load policy on 16-row complete tables of at least 512 MiB. The latter should affect the two vocabulary projections here. Check the actual trace before attributing a result to either one.

### Residual and input pack experiments

With the same Balanced options, `GGML_CUDA_SM72_VERIFY_RMS=1` combines the two RMS normalizations, gains and residual addition for eligible 16-row graphs. It retains the FP32 residual and final activations. Mode 2 also builds one 32-element-group panel per result. Mode 3 builds that same panel inside normalization. Adjacent warps share the upper half of each 256-value input block with one barrier. Multiple projections, including a zero-offset reshape, can reuse it within the same evaluation. A distinct scratch layout tag keeps the 16-row panel separate from prefill buffers. Other row counts follow the existing dispatch. The switch defaults to zero.

Build [the regression test](MUSE.md#files-and-build) from [check_rms_tail.cpp](check_rms_tail.cpp) against the matching backend. Use a fresh directory, the same SM72 policy in all processes and CUDA graphs enabled.

```bash
export GGML_CUDA_SM72_RMS=2 GGML_CUDA_SM72_DA8=32 GGML_CUDA_SM72_DA8_MAX=128 GGML_CUDA_SM72_DA8_WIDE=256
export GGML_CUDA_SM72_LT8=2 GGML_CUDA_SM72_LT8_MIN=129 GGML_CUDA_SM72_LT8_OUTLIERS=7 GGML_CUDA_CONVERT_SCRATCH=1
results=$(mktemp -d)
for mode in 0 1 2 3; do
    GGML_CUDA_SM72_VERIFY_RMS="$mode" build/bin/check_rms_tail "$results/$mode.f32" --verify
    cmp "$results/0.f32" "$results/$mode.f32"
done
```

Compare all 5,849,088 saved floats per mode, then verify the dispatch under Nsight Systems including graph nodes. The 48 fixtures include a changed input and an identical replay. On Xavier the four processes issued 0, 18, 18 and 18 paired normalization kernels and 576, 576, 522 and 504 standalone packs. These checks cover both sides of the width and reduction bounds. An unchanged tensor alone cannot tell you whether a kernel ran.

The 48 cases keep weights in a general input buffer. To check the packed resident consumers, repeat the loop above in a fresh results directory with `--verify-resident` in place of `--verify` and these additional settings.

```bash
export GGML_CUDA_SM72_RESIDENT_MIB=8 GGML_CUDA_SM72_VERIFY_MIB=1 GGML_CUDA_SM72_VERIFY_KIND=2
export GGML_CUDA_SM72_VERIFY_SPLIT_K=1 GGML_CUDA_SM72_VERIFY_PAIR=1 GGML_CUDA_SM72_VERIFY_SWIGLU=1
```

This adds 12 cases with a separate immutable weights buffer and 4,964,352 saved FP32 samples per mode. Each pass records a 256-output direct projection, a 512-output projection through a reshape, a 512-output SwiGLU result, the residual and the final activation. Check for `sm72_split_q4`, `sm72_tile_q4` and `sm72_pair_q4` in the 16-row trace. Keep the resident settings fixed when comparing modes so a fallback or different projection schedule cannot obscure a packing error.

On Xavier the resident fixture produced the same SHA-256 digest in every mode, `f5547b7c14d7a94fc5aa782027caca4491333a1f04b9b202210813ed4ff15707`. Each trace contained 24 launches each of `sm72_split_q4`, `sm72_tile_q4` and `sm72_pair_q4`, plus 48 of `sm72_dense_imma`. In mode order 0 through 3 the paired normalization counts were 0, 9, 9 and 9. Standalone pack counts were 120, 120, 102 and 93. These counts establish dispatch for this fixture. Measure elapsed time independently.

## Reading a verification trace

The projection report below infers the input dimension from a standalone pack immediately before the projection or the up and gate pair. For `GGML_CUDA_SM72_VERIFY_RMS=2` or `3`, count symbols directly in the Nsight trace. Reuse or fusion removes the separate producer, so the report can reject those traces with `missing producer in range`.

Capture an NVTX range around generation with CUDA graph node tracing. Export it as a SQLite file with Nsight Systems. Keep the range and database from the same replay.

```bash
python3 benches/xavier/tile_profile.py --verification window.sqlite long_generate
(cd benches/xavier && python3 -B -m unittest test_tile_profile)
```

The opt-in CSV adds the entry point, scheduled column capacity, 16-column activation panel count, grid Y size and a table traffic estimate to the [single-tile report](MUSE.md). A 20-row request with three 32 × 8 fragments has a column capacity of 24 and two activation panels. The same grid could serve 24 live rows. Use the request log or decision kernel to establish the live count.

`logical_GB` counts the packed weights once per projection, including both tables in a paired launch. `grid_table_GB` also counts repeated weight reads when grid Y splits independent sets of columns. One weight read can serve three activation panels in a warp. Both byte counts are estimates. Cache hits, instruction-level reloads and transfers to DRAM require separate measurement.

This report covers complete group-32 Q4_K table kernels on the server. Other projections, including short tails that use a different format, are outside its totals. Unsupported cap probes, inconsistent grid dimensions and mismatched panel counts fail explicitly.

## Interpreting the results

Changing the schedule for a fixed tree should preserve token IDs. Changing the tree can change the grouping of accepted positions and the next target scores, especially near a tie. Treat those as separate tests. The width sweep used one 4,096-token Rust task with a 1,024-token cap and one request at a time. The paired 16-row tests also covered Python and C++ at the same lengths. Larger batches, longer histories, other prompts, and other GPUs need their own comparisons.
