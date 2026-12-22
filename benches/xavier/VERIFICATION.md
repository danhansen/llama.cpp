# Choosing a DFlash2 verification budget on Xavier

Use **16 target rows** for the standard Glimmer 1.5 text configuration. The extra shapes in this branch are experiments. They are disabled in the ordinary [Balanced launcher](MUSE.md#local-inference). The [interactive comparison](https://danhansen.github.io/agent-dashboard-pages/projects/xavier-sm72/glimmer_verification.html) reports warmed, uncached requests at one specific workload.

## What a row buys

The draft runs once for a block of 16 positions. One input is the anchor. Up to 15 new draft positions can follow. Each predecessor has its own distribution over the next token. A queue grows probable prefixes, subject to a leaf limit. Each retained prefix costs a row in the target. Target attention can see the common history and the ancestors of the row, so all of those prefixes can be checked together.

This implements the core [DDTree method](https://arxiv.org/abs/2604.12989) with DFlash2's conditional scores. Compare [NVIDIA's description](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/v0.12.2/docs/source/user_guide/examples/speculative-decoding.md#dflash2-ddtree). Here the live selector considers the available support, the target aliases KV membership by leaf and the usual tree has a 12-leaf cap. The DFlash2 block, proposal support, target budget and number of live leaves are separate quantities. Increasing the budget cannot raise the per-pass ceiling above 15 accepted drafts and one target token for this checkpoint. A tree that runs out of candidates can fall back to the ordinary chain. Short trees can legitimately have a single leaf.

Measure elapsed time and output per pass together. In a 1,024-token completion the first token comes from prefill. The remaining 1,023 equal the number of accepted drafts plus the number of target passes. The speculative rate is this sum divided by the time after the first token. For a proposed change to break even its fractional increase in time per pass must fit within its fractional increase in output per pass.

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
for suite in wide m8 mixed panels caps; do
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
- `--caps` uses CUDA 12.6 or newer to measure eight explicit register limits on the same square-tile bodies at 16, 32, 48 and 64 rows. At wider sizes it also repeats the rectangular control and two launch bounds with the original argument list. A register cap and a launch bound can produce different instruction sequences at the same register count. Read the actual number of registers, local storage and occupancy from the device. The [compiler register limit](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#maximum-number-of-registers-per-thread) is an upper bound. Remove this suite when using an older compiler.

The first dimension is output channels, the second is input tokens and the reduction step is 16. The activation scales cover 32 values. For each shape, take the median of 11 timed launches after three warmups. Layers 8 and 41 run the variants in opposite order. The vocabulary sample repeats the same first 65,536 channels. CUDA's occupancy calculation gives a residency ceiling. Nsight Systems confirms launch geometry and elapsed time. Neither measures an L2 hit rate.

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

## Reading a verification trace

Capture an NVTX range around generation with CUDA graph node tracing. Export it as a SQLite file with Nsight Systems. Keep the range and database from the same replay.

```bash
python3 benches/xavier/tile_profile.py --verification window.sqlite long_generate
(cd benches/xavier && python3 -B -m unittest test_tile_profile)
```

The opt-in CSV adds the entry point, scheduled column capacity, 16-column activation panel count, grid Y size and a table traffic estimate to the [single-tile report](MUSE.md). A 20-row request with three 32 × 8 fragments has a column capacity of 24 and two activation panels. The same grid could serve 24 live rows. Use the request log or decision kernel to establish the live count.

`logical_GB` counts the packed weights once per projection, including both tables in a paired launch. `grid_table_GB` also counts repeated weight reads when grid Y splits independent sets of columns. One weight read can serve three activation panels in a warp. Both byte counts are estimates. Cache hits, instruction-level reloads and transfers to DRAM require separate measurement.

This report covers complete group-32 Q4_K table kernels on the server. Other projections, including short tails that use a different format, are outside its totals. Unsupported cap probes, inconsistent grid dimensions and mismatched panel counts fail explicitly.

## Interpreting the results

Changing the schedule for a fixed tree should preserve token IDs. Changing the tree can change the grouping of accepted positions and the next target scores, especially near a tie. Treat those as separate tests. The measured workload was one 4,096-token Rust task with a 1,024-token cap and one request at a time. Larger batches, longer histories, other prompts, and other GPUs need their own comparisons.
