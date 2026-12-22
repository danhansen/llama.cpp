# Glimmer 1.5 INT4 conversion check

The [OpenEvals coding results](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/blob/cadb76cb6f21cecddd674bbac5f1b6c56ffc463e/results.json) report 83/113 tasks solved with Unsloth Q8_0 and 73/113 with UD-Q4_K_XL, using Pi and llama.cpp on H200. The [composite index](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/blob/cadb76cb6f21cecddd674bbac5f1b6c56ffc463e/index.json) averages that result and Terminal-Bench 2.1. It was 77.1 and 69.25, with overlapping reported intervals. A single trial per task and the absence of the paired outcomes leave uncertainty about the size and cause of the difference. The official Meta GGUF on our board has a different conversion.

## Reproduce the sample

Use local files from the [Meta packed INT4 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf), the [official model package](MUSE.md#files-and-build) and the [Unsloth GGUFs](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a). The OpenEvals entry identifies the repository and format. We could not verify the exact file digest used by that run.

```bash
export PYTHONPATH=gguf-py
python3 benches/xavier/check_glimmer_int4.py "$PACKED_DIR" "$META_Q4"
python3 benches/xavier/check_glimmer_int4.py "$PACKED_DIR" "$UNSLOTH_Q4"
```

The reader compares the first 1,280 blocks of eight matrices, 2,621,440 codes in all. They cover the output, token embeddings, query, value, attention gate and the three FFN projections. It maps query row order before comparing, reconstructs each group in both formats and checks the result against gguf-py. All input files stay read-only. Local evidence was collected with header and payload ranges, including the first complete query head for reordering.

| Sampled property | Meta INT4 Q4_K | Unsloth UD-Q4_K_XL |
| --- | ---: | ---: |
| Changed 4-bit codes | 0 | 0 |
| Changed scales across 81,920 subgroups | 0 | 6,792 |
| Subgroup offsets above the smallest representable absolute error | 0 | 15,992 |
| Individual values that round to a different BF16 | 102,301 | 2,429 |
| Relative RMS error against unrounded trained weights, range over matrices | 0.0044–0.0116% | 0.0083–0.0146% |

[Meta's trained format](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/packed_quant_config.json) computes `(code + offset) × scale` before rounding to BF16. The Q4_K implementation subtracts a minimum represented by an FP16 number and a six-bit multiplier. We evaluated all 64 choices. The Meta file had the smallest possible absolute offset error in every sample at the original scale. The other file preserved more final BF16 rounding decisions. This difference is plausible because a small change near a rounding threshold can flip one bit. Our packed path uses integer dots and FP32 rescaling, so counting BF16 differences does not predict coding accuracy.

## Whole text model

For complete files, keep the three text shards and Meta’s `config.json` together. The scanner expects the Glimmer 1.5 text tensors only. It does not load the image encoder. Check the downloads separately against the file digests at the pinned repository revisions.

```bash
export PYTHONPATH=gguf-py
python3 -B benches/xavier/compare_glimmer_metadata.py "$PACKED_DIR" "$META_Q4" "$UNSLOTH_Q4" "$UNSLOTH_Q8"
python3 -B benches/xavier/audit_glimmer_text.py "$PACKED_DIR" "$META_Q4" --workers 3 > meta-text.csv
python3 -B benches/xavier/audit_glimmer_text.py "$PACKED_DIR" "$UNSLOTH_Q4" --workers 3 > xl-text.csv
```

The metadata comparison covers the tokenizer, chat template and named tensor shapes. It treats an omitted automatic EOS flag as the BPE default of false. Some writers store four axes even for vectors. Only trailing singleton axes are implicit in GGML. An interior singleton must remain in place.

A successful scan emits one row per tensor. Verify that all 731 rows are present and inspect nonzero differences. The scanner checks the global and local layer pattern, sliding window, rotary dimension and base, head geometry, soft cap and output multiplier. All 418 Q4_K matrices are compared in slices of 2,048 blocks by default. The row permutation is inverted for both Q and K, including when a slice ends inside a head. The relative RMS calculation combines the sums of squared errors and reference values before taking the square root.

For the 313 unquantized vectors, compare the four centered layer norms per layer with the original BF16 values plus one. Use the original unshifted final norm. Check the synthesized query multiplier and identity key vector separately. A discrepancy in a vector can have a different cause from a discrepancy in Q4_K coefficients. This audit checks the weights and selected metadata. It does not exercise the sampler, GPU arithmetic or chat template.

## Results across all 731 official text tensors

The [official Meta Q4_K](MUSE.md#files-and-build) file matched **all 27,853,389,824 trained codes** in 418 matrices. All 870,418,432 effective subgroup scales matched the repeated training scales. Each additive minimum was within the smallest representable absolute error at the original scale. Relative RMS error across entire matrices ranged from 0.0045012% to 0.0091183%. This is a stricter coverage check than the first 1,280 blocks of each sampled matrix. The extremes from a smaller sample can differ.

After rounding both reconstructions to BF16, 950,160,327 weights (3.41%) landed in different bins. This counts changed rounding outcomes, including very small differences. The optimized integer kernels do their own rescaling. Equal code streams alone cannot establish equal answers.

### Isolate one normalization choice

All 313 normalization vectors agree after BF16 rounding. There is an independently testable difference before that step. The [Transformers centered layer](https://github.com/huggingface/transformers/blob/22a44c7aec9f62e79f2d8c259dc4507acb762ccb/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L108-L122) converts the learned weight to FP32 before adding one. In the official GGUF all 208 centered vectors equal that sum rounded to BF16, then represented as FP32. The extra rounding changes 1,008,642 of 1,384,448 coefficients. Relative RMS difference was 0.18611%, with a largest absolute difference of 0.015625. The final normalization, query multiplier and key identity agreed exactly.

Use an independent output path for a paired ablation. The source is read-only and pinned to the official digest. The tool verifies every replacement against the original bytes, refuses existing destinations and publishes only after checking the source digest. The local derivative was independently checked against the GGUF header and all 731 tensor contents. Exactly the 208 centered vectors changed. Keep this a private test artifact, separate from the regular launcher.

```bash
PYTHONPATH=gguf-py python3 -B benches/xavier/glimmer_norm_control.py \
    "$PACKED_DIR" "$META_Q4" --write "$out/centered-f32.gguf"
```

The test copy has SHA-256 `7c4f756bd61ded0619b479fc86ed0c7408f647a797ebff8b0a825855d6b97edc`. Use the same Q4 configuration for both files. This isolates one possible source of drift without changing any 4-bit block.

## Isolate the runtime with identical histories

Use [the fixed windows](MUSE.md#full-2048-token-prompt-batches) for a quality test on one Xavier. The [generator](make_windows.py) alternates files from a pinned upstream llama.cpp tree and articles from WikiText-2 train. These are ordinary source and prose, potentially present in pretraining. This tests conditional prediction. Agent task success also depends on sampling, planning, tools, templates and recovery from earlier mistakes.

```bash
python3 -B benches/xavier/make_windows.py . "$WIKI" "$out/windows.bin"
sha256sum "$out/windows.bin"
c++ -O3 -fopenmp -std=c++17 -Iinclude -Iggml/include benches/xavier/q8_quality.cpp \
    -L"$BIN" -Wl,-rpath,"$BIN" -lllama -lggml -lggml-base -o "$out/quality"
```

Use the same build, binary input and GPU clocks for every case. The expected window digest is `7041cd770eaac4a1b0686e64d6d37c370d264892f00ba3777c3520df63c264e2`. Verify model hashes before loading. Use an idle board with active cooling and a memory guard. Stop on paging pressure. See [input table placement](SHARDING.md#limit-peak-memory-at-load-time) for the Q8 footprint. Set up the board's library path and run with a clean tuning environment. This example inherits the CUDA driver and library settings, then supplies the same Balanced environment as the isolated text runs.

```python
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, "benches/xavier")
from glimmer_profile import BALANCED

def score(probe, model, windows, log_dir, dense):
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("GGML_", "LLAMA_", "XAVIER_KV_", "DLA_", "MUSE_"))}
    clean.update(BALANCED, GGML_CUDA_SM72_DENSE=str(dense), LLAMA_LAZY_TOKEN_EMBD="1")
    for i in (0, 48):
        root = Path(log_dir) / f"part{i}"
        root.mkdir(parents=True)
        with (root / "scores.csv").open("xb") as out, (root / "model.log").open("xb") as err:
            subprocess.run([probe, model, windows, "1024", str(i), str(i + 48)],
                           env=clean, stdout=out, stderr=err, check=True)
```

Use dense mask 7 for both Q4_K files and the reference Q8_0 path. Use 15 for the wider Q8 accumulation test. Inspect each log for 53/53 offload, the lazy token table, the expected context and passing causality checks for documents 0 and 1. Compare identical prefixes and batch sizes. Keep file paths, raw scores and texts private.

```bash
python3 -B benches/xavier/verification_scores.py \
    --ref "$ref"/part*/scores.csv --alt "$alt"/part*/scores.csv
(cd benches/xavier && python3 -B -m unittest test_verification_scores)
```

The target clears KV between documents. FP16 K and V use 8,192 context slots. Score the first label directly from 1,024 prompt tokens, followed by 16 blocks of 16 positions. The target sees real preceding tokens at every step, even after a disagreement. This exercises narrow causal batches without a drafter or a tree mask. Each domain contributes 48 × 257 labels. The perturbation check changes the last eight IDs in the first 16-row block. The prompt boundary and the next eight distributions must agree byte for byte. The first changed ID must produce finite logits that differ from the original distribution, ruling out a stale replay.

The paired estimator uses 20,000 bootstrap draws of whole documents per domain. The reported intervals are the 2.5th and 97.5th percentiles. Perplexity is the exponential of the pooled mean negative log likelihood. A positive `ppl_delta_pct` means the alternative had higher loss. A positive `top1_pp` means more correct predictions in percentage points. Agreement counts identical top choices, including shared errors. High-confidence disagreements are counted in each direction with a 90% threshold. Treat these as descriptive comparisons of the chosen windows, with dependence possible between files in one repository.

### Paired normalization result

Keep the original Meta GGUF. Changing only the 208 shifted vectors slightly raised perplexity in both sets. Each excerpt used the same 1,024 tokens of history and 257 fixed labels. Both runs used Balanced prompt arithmetic, 16-row verification after the first prediction, FP16 KV and no draft model or DLA. The intervals resample whole excerpts in matched pairs.

| Sample | Excerpts | Original perplexity | FP32 shift | Relative change and 95% interval | Original top-1 | FP32 shift top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source code | 48 | 1.838750 | 1.840846 | +0.114% [+0.012, +0.224] | 85.34% | 85.25% |
| WikiText-2 English | 48 | 6.715066 | 6.722667 | +0.113% [+0.015, +0.208] | 56.49% | 56.57% |

This covers 24,672 next-token predictions. It tests one rounding choice. It cannot estimate a coding-agent success rate or compare the two quantization families.

## Interpretation

The full comparison rules out a changed code stream and scale mismatch in the official file. A runtime error or a genuine training difference remains possible. The two checkpoints can differ beyond the final GGUF conversion. [Meta's training recipe](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json) uses per-token INT8 activations and 4-bit global KV. The optimized verifier uses 32-value activation groups and the default KV cache is FP16. Compare token distributions on the same histories and test task success before changing a default.

See [the projection comparison](SHARDING.md) for local timings and the limits of two-board estimates.
