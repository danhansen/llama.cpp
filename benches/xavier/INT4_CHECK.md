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
python3 -B benches/xavier/audit_glimmer_text.py "$PACKED_DIR" "$META_Q4" --workers 3 > meta-text.csv
python3 -B benches/xavier/audit_glimmer_text.py "$PACKED_DIR" "$UNSLOTH_Q4" --workers 3 > xl-text.csv
```

A successful scan emits one row per tensor. Verify that all 731 rows are present and inspect nonzero differences. The scanner checks the global and local layer pattern, sliding window, rotary dimension and base, head geometry, soft cap and output multiplier. All 418 Q4_K matrices are compared in slices of 2,048 blocks by default. The row permutation is inverted for both Q and K, including when a slice ends inside a head. The relative RMS calculation combines the sums of squared errors and reference values before taking the square root.

For the 313 unquantized vectors, compare the four centered layer norms per layer with the original BF16 values plus one. Use the original unshifted final norm. Check the synthesized query multiplier and identity key vector separately. A discrepancy in a vector can have a different cause from a discrepancy in Q4_K coefficients. This audit checks the weights and selected metadata. It does not exercise the sampler, GPU arithmetic or chat template.

## Interpretation

A corrupted code stream or a simple scale mix-up is unlikely in these samples. This does not cover all layers or exclude a runtime error. The two checkpoints can differ beyond the final GGUF conversion. [Meta's training recipe](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json) uses per-token INT8 activations and 4-bit global KV. The optimized verifier uses 32-value activation groups and the default KV cache is FP16. Compare token distributions on the same histories and test task success before changing a default.

See [the projection comparison](SHARDING.md) for local timings and the limits of two-board estimates.
