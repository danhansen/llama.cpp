# Muse Glimmer 1.5 on AGX Xavier

These tests use one 32 GB Jetson AGX Xavier, SM72, CUDA 12.6 and one request stream. Unless otherwise specified, the context is 32,768 tokens. The baseline and optimized runs use the same official INT4 Q4_K weights. The model files are unmodified.

See the [verification sweep and tests](VERIFICATION.md) for the experimental branch and the [SM 7.2 tuning guide](SM72.md) for the register and memory budgets behind each tile. The standard text preset still verifies 16 rows.

## Files and build

Follow [the build instructions](README.md#build) with `CMAKE_CUDA_ARCHITECTURES=72`. For text, use the two files from [Meta's GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The target works by itself. DFlash2 also requires the draft. The optional image projector is listed below.

| File | SHA-256 |
|---|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |

## Local inference

Set `DIR` to the directory containing the two GGUFs. The Python client starts a local server on a private Unix socket. It applies the embedded chat template, prints the final channel, and shuts down the server when the client exits. Use `/clear` for a new conversation and `/quit` to exit.

The client selects **Balanced** automatically on Tegra194 for the named text files when no manual tuning is present. Use `--preset balanced` for an explicit request. The launcher owns the defaults in [glimmer_profile.py](glimmer_profile.py). It leaves the caller's environment unchanged.

```bash
export MODEL="$DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
export DRAFT="$DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --timings --chat
```

| Setting | Balanced text default |
|---|---|
| Slot | One 32,768-token slot, 2,048-token batches, greedy sampling |
| Matrix products | Q4_K weights, corrected INT8 prefill on eligible projections, FP32 activation and residual outputs |
| Global KV | FP16 for all supported contexts. Select `--global-kv q4_1` for packed global keys and values |
| Rolling and draft KV | FP16, shared rolling prefix for the DFlash2 tree |
| Generation | Direct without a draft. With `--draft`, 15 draft positions and a 12-leaf DFlash2 tree |
| DLA | Off until you supply a [verified native bank](native/GLIMMER.md). The smaller bank uses 28 expansion layers |

Use `--context 131584` to accommodate a 131,072-token input plus a 256-token generation and spare positions. The context size covers the entire conversation. A large slot allocates memory even with a much shorter prompt. For most coding requests the smaller default leaves more memory free. [Cache measurements and tradeoffs](#choosing-a-global-cache) below cover both prompt lengths.

Replace `--chat` with a quoted prompt or `-` for standard input. For a coding client, use `--serve 8095` in place of `--chat`. This starts a single-slot, loopback-only llama-server. Set the client's base URL to `http://127.0.0.1:8095/v1`, model to `muse-glimmer`, and temperature to zero. If the client is on a different machine, forward the loopback port through SSH. The server implements tool calling. The client supplies and runs its own tools. Use a fresh working copy and review edits before running code.

Prompt caching reuses the shared prefix of consecutive requests in the same slot. The first request pays the full cost of prefill. A tool result normally changes a suffix of the conversation. The short-prompt cache fix admits a live sliding window starting at zero, including the interval before any eviction. The launcher disables context shifts. Leave room for the entire response in the 32,768-token budget.

**For reproducible comparisons, keep the batch boundaries fixed.** A cache hit can change which projection and attention kernels see a token. On a 4,386-token prompt, caching 4,096 tokens preserved the original split of 2,048, 2,048 and 290. The top eight reported log probabilities matched at all nine output positions in each of six configurations. Changing the split changed the first greedy choice in both Balanced direct and DFlash2 runs. Replaying the direct input in the same smaller batches reproduced the change without any speculative branches or rollback. The untuned direct control kept its choices but its scores changed. For application tests, compare completed tasks as well as tokens.

### Choosing a global cache

**Use FP16 for interactive coding.** Choose `--global-kv q4_1` if you need more memory. A 131,584-token slot uses 1,670.50 MiB for the 13 global layers in FP16 and 522.03 MiB in Q4_1. The 39 rolling layers and the five draft layers stay in FP16. The Q4_K model weights do not change.

```bash
# Capacity option on a clean text-only launch
python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" \
    --context 131584 --global-kv q4_1 --timings --chat
```

These [paired measurements](https://danhansen.github.io/agent-dashboard-pages/projects/xavier-sm72/cache_depth.html?depth=131072&effect=precision) used the same 131,584-token allocation, low reasoning effort, a warm server and two DLAs. They are the tuning runs that informed the defaults. Each row includes one timed request with 256 generated tokens, plus a separate Nsight replay. Throughput excludes startup and weight installation.

| Input | Global KV | Warm expansion layers | Prefill tok/s | DFlash2 tok/s | Verification passes | Request seconds |
|---:|---|---:|---:|---:|---:|---:|
| 32,768 | FP16 | 28 | 241.64 | 19.04 | 56 | 149.03 |
| 32,768 | Q4_1 | 28 | 240.98 | 18.54 | 57 | 149.76 |
| 32,768 | Q4_1 | 39 | 247.48 | 18.39 | 58 | 146.31 |
| 131,072 | FP16 | 28 | 151.93 | 12.69 | 64 | 882.93 |
| 131,072 | Q4_1 | 28 | 150.70 | 11.67 | 64 | 891.72 |
| 131,072 | Q4_1 | 39 | 153.14 | 11.46 | 66 | 878.29 |

With 28 layers at 128K both formats accepted 191 drafts. Verification took 314.0 ms per pass in FP16 and 341.3 ms in Q4_1. Attention alone took 122.0 and 152.2 ms per pass in the profiles. Short verification read packed blocks directly. Longer prefill batches expanded the global cache. The larger bank trades almost all the saved memory for 11 more expansion layers. It saved about 0.5% in total time on this long prompt. Output length and accepted tokens per pass matter to that comparison.

We also scored the same uninterrupted 128K code history with 28 expansion layers. The original token followed every prediction, so the histories stayed identical. Perplexity on 7,680 sampled prefill positions was 2.0545 in FP16 and 2.0399 in Q4_1. On 8,191 positions from four windows processed in 16-token steps it was 1.6966 and 1.7045. The two paths agreed on their most likely token 95.65% and 97.62% of the time respectively. This is one archive and the short steps use ordinary causal inputs. Whole responses can diverge even with similar average scores.

Of the 10,235 positions where FP16 assigned at least 95% probability to its first choice, Q4_1 with the same bank changed eight. The 95% paired block intervals for the change in perplexity included zero on both sets. With 39 expansion layers the Q4_1 perplexities were 2.0197 and 1.6826. That configuration also changes where projection arithmetic runs. See the [per-depth scores and intervals](https://danhansen.github.io/agent-dashboard-pages/projects/xavier-sm72/cache_depth.html?depth=131072&effect=precision#histories) for all three comparisons.

### Reproduce earlier experiments

The remaining sections keep the explicit switches for reproducing older measurements and for image and video use. Run the following in a **separate shell** with `MODEL`, `DRAFT` and `DIR` set. These exports select the historical fast baseline. An existing SM72 or DFlash2 override switches `--preset auto` to manual mode. Explicit `--preset balanced` rejects conflicting overrides. The manual path retains the 512-token default unless you specify a batch size.

```bash
export GGML_CUDA_SM72_DQ4=1 GGML_CUDA_SM72_Q4_ACC=3
export GGML_CUDA_SM72_DA8=32 GGML_CUDA_SM72_GLU4=1
export GGML_CUDA_SM72_LT8=2 GGML_CUDA_SM72_LT8_GLU=1 GGML_CUDA_SM72_GQA=4
export GGML_CUDA_SM72_DA8_MAX=128 GGML_CUDA_SM72_DA8_WIDE=256 GGML_CUDA_SM72_LT8_MIN=129
export GGML_CUDA_SM72_WINDOW=1 GGML_CUDA_SM72_RMS=2 GGML_CUDA_SM72_SWIZZLE=1
export GGML_CUDA_SM72_IMMUTABLE_MIB=64
export GGML_CUDA_SM72_BF=2
export LLAMA_DFLASH_TREE=12 LLAMA_DFLASH_TREE_TEMP=1.75 LLAMA_DFLASH_TREE_BIAS=0

python3 benches/xavier/muse_chat.py --preset manual --model "$MODEL" --draft "$DRAFT" --batch 2048 --timings --chat
```

For manual direct generation omit the draft and turn off tree branching. All switches below refer to backend defaults with the launcher preset disabled.

```bash
LLAMA_DFLASH_TREE=0 python3 benches/xavier/muse_chat.py --model "$MODEL" --batch 2048 --timings --chat
```

For token-only greedy tree verification, including single-path passes and short tails, `LLAMA_DFLASH_TREE_GREEDY=2` cross-checks eligible CPU selections against the regular sampler. Mode 1 uses a unique finite maximum directly. Ties, probabilities, alternate chains, penalties, constrained generation and model suppression fall back. This does not eliminate logit transfers. The default is 0.

`LLAMA_GREEDY_PATH=2` validates device selection against the full sampler for single-client, token-only direct decode and DFlash2 trees. Mode 1 uses the device decisions and only requests full scores on an ambiguous path. The default is 0. Modes 3 and 4 defer a supported output scale and tanh cap into the GPU scan. Modes 5 and 6 additionally request one cooperative grid when the occupancy check permits it. Each odd mode uses the device result directly. Its even companion also materializes scores and compares with the sampler. An unsupported graph keeps the original output operations. Check the trace for `choice_scan` and `choice_finish` or `choice_cooperative`, and for `choice_materialize` on a comparison or miss.

With a deterministic single-client tree, the separate `LLAMA_DFLASH_PROPOSAL=2` checks the device draft sequence against the ordinary transition walk and all node IDs, parents, depths, candidates, ranks and membership masks against the CPU queue. Mode 1 skips the score readback on success. Mode 0 is the default. A draft block has at most 16 positions and uses top-k 8 or 16. The [verification experiments](VERIFICATION.md) vary the target budget separately, up to 64 rows. A miss keeps the ordinary lattice. Check the proposal counters and look for `proposal_prepare` followed by `proposal_walk` or `proposal_wide` before the device-to-host copy of seven 32-bit integers per row. The standalone [proposal probe](proposal_probe.cu) labels this pair `warp` and also benchmarks the older `proposal_select` kernel under `device`.

This is independent of the CPU shortcut. The first token still uses prompt evaluation. The server reports attempts, actual submissions, completed paths, selected tokens and gathers when the slot is released. Check those counters before comparing performance. A backend without the optional procedure keeps the ordinary path.

The GPU evaluates all eligible target rows, follows draft edges in order and gathers features for a branched pass. A compact hit returns one pair of 32-bit row and token IDs per evaluated row, with `(-1, -1)` padding after the accepted path. A comparison or an ambiguous result also transfers the full scores. The host commits sampler history, KV membership and token output. The draft proposal is a separate stage.

Set `GGML_CUDA_SM72_TOP_K_GROUPS=1` separately to try exact group selection on SM72 for 2–32 rows, widths of 32768–262144, and K of 8 or 16. Each group of 128 consecutive columns contributes its highest score. The top K groups contain the top K columns. The second kernel reads at most K × 128 values per row. The result uses descending score order with the lower index first on ties. Existing top-k callers must allow a different ordering of the same set. Check the resulting tree and generated IDs when comparing with radix selection.

Use `LLAMA_DFLASH_TREE=0` with a draft for linear DFlash2. The tree requires all 15 draft positions. The setter for the proposal temperature only changes the branching policy. Leave it independent of the target sampling temperature.

## Single images and longer text contexts

For a single image, download the matching [INT4 projector](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf). Its SHA-256 is `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`. Start from the [manual exports](#reproduce-earlier-experiments) above. The command sends a local JPEG or PNG to the server over the private socket. The projector, target and optional draft all use the same device. A prompt without `--mmproj` keeps the text-only behavior.

```bash
PROJECTOR="$DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
GGML_CUDA_SM72_LT8_OUTLIERS=7 GGML_CUDA_SM72_VISION_HALF=1 \
GGML_CUDA_SM72_VISION_WINDOW=1 GGML_CUDA_SM72_MHA96=64 \
    python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --batch 2048 \
    --mmproj "$PROJECTOR" --image tools/mtmd/tests/test-1-positive.png --timings \
    "Transcribe the article headline, the author's full name and the first sentence. No extra commentary."
```

Use `--image FILE --chat` to attach an image to the first turn. Use `--mmproj "$PROJECTOR" --serve 8095` without `--image` for a loopback API accepting image parts. The multimodal tree requires scalar text positions and disabled context shifting. The ordinary embedding callback handles the image prompt. Branches are created only for greedy text generation. Set `LLAMA_DFLASH_TREE=0` to test linear drafting or omit the draft as well for direct generation.

Each option can be removed independently.

* `GGML_CUDA_SM72_VISION_HALF=1` uses FP16 operands, FP32 accumulation and FP32 output in eligible BF16-precision matrix products on SM72. Mode 2 leaves BF16 weights on the standard path. These switches assume the converted operands fit in FP16. Avoid using them on untested models.
* `GGML_CUDA_SM72_VISION_WINDOW=1` batches equal local windows after applying rotary positions. Uneven windows keep their mask. The global blocks still see the full image.
* `GGML_CUDA_SM72_MHA96=64` uses 64-column Volta attention for eligible 96-wide heads. The value 32 selects a smaller tile. Leave it unset for the original attention math.

On a deterministic 896×896 RGB pattern, median encoder time was 24.67 s originally, 7.83 s with FP16 inputs, 5.86 s with window batching added and 4.48 s with all three switches. The last step changed the mean per-token embedding cosine against the original from 0.99976 to 0.99673 and the minimum from 0.95866 to 0.82211. The underlying traces cover three warm runs plus a separate repeat under Nsight Systems.

On two single-image requests to a loaded server, tree drafting with the three image switches produced the expected newspaper fields and landscape features. The newspaper used 420 image tokens and produced 200 completion tokens at 35.17 tok/s in 12.07 s overall. The landscape used 247 image tokens and produced 203 completion tokens at 19.24 tok/s in 14.84 s. Output lengths include reasoning. These are smoke tests. They give little information about general vision accuracy or video.

For a larger **text** slot, add `--context 65536` to the client. The default is 32,768. With the 3,072 MiB verifier cap, 65,408 input tokens and 128 output tokens filled one slot. The server reported 175.82 prefill and 11.74 decode tok/s. FP16 KV grew from 1,510 to 1,926 MiB including the draft, with about 2.22 GiB of system memory available at the timed low point. This is a capacity check. The large slot and image projector were tested separately.

### Short video clips

Use the same target, draft and projector as for images. The build needs `MTMD_VIDEO=ON` and `LLAMA_SUBPROCESS=ON`. Make both FFmpeg and ffprobe available on PATH, or pass `--video-ffmpeg-dir /path/to/bin`. The directory option also works in server mode. The decoder needs to read `cache:pipe:0` and emit RGB24. Check that it can decode the actual container and video codec.

```bash
# First set MODEL, DRAFT, DIR and the local inference exports above.
PROJECTOR="$DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
export GGML_CUDA_SM72_LT8_OUTLIERS=7 GGML_CUDA_SM72_VISION_HALF=1
export GGML_CUDA_SM72_VISION_WINDOW=1 GGML_CUDA_SM72_MHA96=64 GGML_CUDA_SM72_VISION_GELU=1
export GGML_CUDA_SM72_RESIDENT_MIB=120 GGML_CUDA_SM72_RESIDENT_VECTOR=1
export GGML_CUDA_SM72_VERIFY_MIB=704 GGML_CUDA_SM72_VERIFY_KIND=2
export GGML_CUDA_SM72_VERIFY_WINDOW=1
python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --batch 2048 \
    --mmproj "$PROJECTOR" --video clip.mp4 --timings "Describe the changes in order."
```

Use `--video clip.mp4 --chat` for follow-up questions. The client encodes one local file as a `video_url` data URI in the initial user message. MTMD decodes it, samples frame pairs, adds their timestamps and applies the model's video pooling. This preserves the native video format. It also means the whole clip must fit in a request, and a follow-up can repeat encoding. Start with short clips. Run `python3 -B benches/xavier/test_muse_chat.py` to check message formatting and argument handling without a model.

Two silent 480×270 H.264 clips each showed the same three squares, in opposite orders. Each clip lasted 3 seconds and contained 30 frames. The server processed three pairs of frames with 45 projected tokens per pair. Both responses correctly named the colors and positions in order. The loaded-server times were 9.49 and 8.28 seconds including generation. Encoder time summed to 2.27 and 2.16 seconds. A separate Nsight run reproduced both full responses and showed 150 fused activations per request. These are short, controlled visual tests. Audio, long clips and other codecs are untested.

## Xavier measurements

The prompts contain CUDA source followed by a programming question. The earlier fast preset used 512-token batches. The current version uses 2,048. We measured cold prompt evaluation inside a warm, single-slot server and replayed each test separately with Nsight Systems. The table uses the median of the timing samples. First output can include reasoning. For the two longest prompts only the newer preset was measured.

| Prompt tokens | Earlier fast (tok/s) | Current fast (tok/s) | Change | Current time to first output | Trials per build |
|---:|---:|---:|---:|---:|---:|
| 512 | 237.82 | 253.76 | +6.7% | 2.02 s | 3 |
| 2,048 | 228.12 | 287.72 | +26.1% | 7.12 s | 3 |
| 4,096 | 216.04 | 275.01 | +27.3% | 14.90 s | 1 |
| 8,192 | 196.28 | 264.41 | +34.7% | 30.99 s | 1 |
| 16,384 | — | 248.51 | — | 65.95 s | 1 |
| 32,640 | — | 226.50 | — | 144.14 s | 1 |

At 2,048 tokens the profiled weight conversion time fell from 1.711 s to 0.385 s. The total prefill kernel count fell from 10,123 to 1,728. The two presets emitted the same first 32 tokens at every matched length.

At a 2,048-token prompt, 411 large integer projections reached a median **19.17 TOPS** over three traces. This is **87.5%** of a 21.907 TOPS register-only measurement, and those projections occupied 74.1% of the profiled prefill interval. Feeding those same GEMMs perfectly while everything else stayed unchanged would increase prefill from about 288 to 317 tokens/s. The projection-only speed ceiling drops in importance as attention takes more time at longer contexts. These rates come from matrix dimensions and kernel durations. Hardware counters were unavailable on this driver.

A 16-token verification pass spent 218.9 ms in 417 fused Q4_K projections. Those kernels delivered 3.875 useful TOPS, or 17.7% of the arithmetic ceiling. Even reading 14.91 GB of weights once per pass at the measured 106.59 GB/s would limit them to about 6.06 TOPS. A 4-token pass uses the same 16-column tiles with 12 columns of padding.

The fast preset decoded at 22.08 tokens/s on a short C implementation, 24.97 on a Rust function and 11.03 on an English field report. The three responses totaled 2,818 tokens, including reasoning and stop tokens. They exactly matched the previous tree preset. Its respective rates were 22.43, 25.32 and 11.18 tokens/s. Each full answer was timed once, with its first 128 tokens separately verified under the profiler.

## Reducing rounding error during prefill

The current Balanced launcher already enables all three corrections. To isolate the original change with the historical manual exports, keep the same model, prompt batch and DFlash2 settings and add the following environment variable before starting the server.

```bash
GGML_CUDA_SM72_LT8_OUTLIERS=7 python3 benches/xavier/muse_chat.py \
    --model "$MODEL" --draft "$DRAFT" --batch 2048 --timings --chat
```

The switch is a bitmask over the shared dimension K in eligible, unfused Q4_K projections. It is off by default. Bit 1 covers K from 8,193 through 20,480, bit 2 covers 2,048 through 4,096 and bit 4 covers 4,097 through 8,192. All existing alignment, tiling, device and size checks still apply. On this model, 1 covers feed-forward down, 3 adds attention output, and 7 includes attention query, key, value and gate matrices. Fused gate/up pairs, the alternate cuBLASLt layouts and narrow verification kernels keep their original path.

A large activation can set a coarse INT8 step for an entire token. The correction packs ordinary channels against a smaller bound and stores the large values and their indices in a bounded list. The dense Tensor Core multiply receives a zero for each saved activation. Its output kernel includes each saved value once using FP32 multiply-add with the same quantized weight byte. Weight rounding is still present. If more than 64 values exceed the bound, the whole row falls back to its original scale. This preserves all channels.

The bound is 10 times the row RMS for K above 8,192 and 6 times elsewhere. A positive integer `GGML_CUDA_SM72_LT8_SIGMA` overrides both for experiments. Leave it unset for Balanced. The two-word conversion creates an extra column view while packing the weights. Cached weights and the one-word layout use a separate transpose. Budget up to another M × K bytes for the current matrix plus the activation and correction scratch. Repeated projections of the same normalized input can share an extra packed view within one graph evaluation.

In the [arithmetic check](check_outliers.cpp), each of eight input widths is tested at 129 and 256 tokens, with zero rows, varying weight scales, padding, sparse exceptions and overflow. The program compares sampled outputs with the CPU formula for the selected encoding and verifies deterministic replay. Build it with `benches/xavier/build.sh`, then run it with the prefill switches above.

```bash
for lt in 1 2; do
    GGML_CUDA_SM72_LT8="$lt" GGML_CUDA_SM72_LT8_OUTLIERS=7 \
        GGML_CUDA_SM72_LT8_SIGMA=0 build/bin/check_outliers
done
```

## DFlash2 verification on Xavier

These additional settings keep Balanced prefill and reuse prepared weights during verification. The optimization is opt-in. Use the model paths, draft tree, clocks and other switches above.

```bash
GGML_CUDA_SM72_LT8_OUTLIERS=7 GGML_CUDA_SM72_VERIFY_MIB=3072 GGML_CUDA_SM72_VERIFY_KIND=3 \
    python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --batch 2048 --timings --chat
```

The cap applies **per CUDA weight buffer**. A 3,072 MiB cap cost 3,072 MiB for the target and 1,686 MiB for the draft. The shared output occupies one entry. The 32,768-token tree server also reserved 1,430 MiB of FP16 KV for the target and 80 MiB for the draft. With a 2,048-token microbatch, one slot and 12 paths, the target's sliding cache used 26,624 cells. Extra context above 32K requires 13 KiB per token in the full-attention layers plus any change in workspace. The weight table is separate from KV and from the direct decode option below. A failed allocation or the 2 GiB free-memory guard can leave a buffer on the standard implementation. Check the allocation log and the kernels in the replay.

The table supports contiguous Q4_K matrices with an integral number of 64-row groups. Every 256-weight block must have unit scale multipliers and a single shared minimum. Any exception rejects that entire matrix. Kind 1 keeps two FP32 coefficients per block (8 bytes). Kind 2 adds 128 bytes of codes and stops when the cap is exhausted. Kind 3 reserves space for all coefficients and uses the remaining space for codes. The FP16 fields and the 4-bit weights have the same numerical interpretation as in the ordinary narrow kernel. This changes the order in which a warp loads its inputs. It also removes repeated unpacking of scale fields.

The first eligible graph prepares entries outside capture. A second stream can use a completed entry. Creating a read-only view preserves it. Backend writes to the buffer invalidate it and force dependent graphs to refresh before reuse. Use immutable inference weights and the backend accessors.

| Input tokens | Returned tokens | Balanced decode (tok/s) | With table (tok/s) | Request time before / after |
|---:|---:|---:|---:|---:|
| 176 | 443 | 24.62 | 27.95 | 19.31 / 17.19 s |
| 4,096 | 434 | 22.62 | 25.36, 25.40 | 35.06 / 33.04, 32.87 s |
| 8,192 | 413 | 18.88 | 20.84 | 54.66 / 52.86 s |
| 32,640 | 128 | 14.52 | 15.36 | 159.81 / 160.26 s |

The first three responses ended naturally. The last filled the remaining 128 positions. All IDs matched their corresponding controls. The 4,096-token prompt took 61 verification steps in each run with 372 of 915 proposed tokens accepted. The first timed test went from 314 to 280 ms per step. Its separate 128-token Nsight replay showed 119 fully packed and 345 coefficient-only multiplications per complete step. The matrix kernels went from 244 to 213 ms per step. Short outputs following a long prompt may see little change in overall latency. The measurements exclude loading and the first warmup request.

Use [tile_probe](tile_probe.cu) to test matrix layouts independently. Pass `--narrow` after the model path to compare one, two and four warps per output group with a split over quantization blocks. This mode uses real attention weights, sums contributions in input order and checks every output bit at 4, 7, 13, 15 and 16 columns. Only the 16-column cases are timed. The `--pairs` mode tests two same-input feed-forward projections. It compares register and shared-memory schedules against separate kernels, checks the full activation output and guards unused columns on the short cases. Run [check_stream](check_stream.cpp) on the device to compare all FP32 outputs before and after weight updates. The verifier test includes nonuniform weights, two backends, aliases, and partial output tiles.

For one live query use `tile_probe time MODEL --one`, then run `tile_probe profile MODEL --one` under Nsight Systems. This compares the original 16-column reduction against 11 schedules that keep one column of partial sums in shared memory. Each uses the complete tensor-core fragment, preserves the 26-block sum order and checks all 256 outputs for both key and value projections. The other columns are guarded against writes. The timed loops reuse two matrices, so confirm any gain in a full request.

```bash
out=$(mktemp -d)
export GGML_CUDA_SM72_DA8=32
GGML_CUDA_SM72_VERIFY_MIB=0 build/bin/check_stream "$out/original" --verifier
for mib in 2 16; do
    GGML_CUDA_SM72_VERIFY_MIB=$mib GGML_CUDA_SM72_VERIFY_KIND=3 \
        build/bin/check_stream "$out/packed-$mib" --verifier
    cmp "$out/original" "$out/packed-$mib"
done
```

### Reserve separate DFlash2 graph shapes

For one sequence with a DFlash2 draft, the feature injection and the draft token pass use different shapes. The injection pass reads the target's hidden states for a full microbatch and populates the draft KV cache. The token pass evaluates the draft block with a vocabulary projection and a selector.

Set `LLAMA_DFLASH_SEPARATE_RESERVE=1` before starting a new server to reserve the two shapes independently. The scheduler can reuse its compute buffers for both. This option leaves the batch settings, weight formats and context capacity unchanged. It applies when the draft has a selector and a parent context, the microbatch exceeds the model's draft block size, and the output limit per sequence equals the block size. Training, allocation estimates, pipeline parallelism and multiple sequences keep the standard reservation.

Check the startup log for `DFlash2 reserve feature_rows=` and `token_rows=`. Compare the **last** CUDA compute allocation once the target has set up its feature buffer. When testing, use identical prompt IDs, temperature, output limit and draft settings in separate processes with the switch unset and set. Verify output IDs, proposed and accepted counts, graph reallocations and memory at the same points in each request. Check both a short request and a full microbatch with a remainder. A smaller value of `--spec-draft-n-ubatch` also changes feature processing, so measure it separately.

### Keeping Q4_K weights in verification order

Use the [manual exports](#reproduce-earlier-experiments) and substitute these settings for the 3,072 MiB table. Start a fresh, single-device process with immutable weights. Keep the Balanced prefill correction and the 12-path tree.

```bash
export GGML_CUDA_SM72_LT8_OUTLIERS=7
export GGML_CUDA_SM72_RESIDENT_MIB=120 GGML_CUDA_SM72_RESIDENT_VECTOR=1
export GGML_CUDA_SM72_VERIFY_MIB=704 GGML_CUDA_SM72_VERIFY_KIND=2
export GGML_CUDA_SM72_VERIFY_WINDOW=1
python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --batch 2048 --timings --chat
```

This changes GPU memory only. Eligible Q4_K matrices use their existing storage for lane-ordered codes, coefficients and the bytes needed to reconstruct the original blocks. The loader checks all subscales and minima. `RESIDENT_MIB` specifies scratch per eligible weight buffer, from 1 to 512 MiB. By default a matrix must fit in that scratch to use the layout. The target had 416 such matrices. The separate 704 MiB table held the shared output head. This leaves more system memory for other work than the larger per-buffer tables.

For an opt-in memory experiment set `GGML_CUDA_SM72_RESIDENT_CHUNKS=1`. A larger eligible matrix can then use the same representation in place. Scratch must fit eight header bytes per block for the entire matrix plus 64 rows of original Q4_K blocks. The implementation validates all blocks before writing. It compresses from the first row and restores from the last row to keep unread bytes intact. The output shape with 202,048 rows and 6,656 columns uses ten groups with a 120 MiB budget. Keep the independent verifier setting fixed for comparisons and check the log and kernels to see which representation was used.

To test with synthetic weights, run the same CUDA build in separate processes. Use the Balanced SM72 switches above, with `GGML_CUDA_SM72_DA8=32`, `GGML_CUDA_SM72_DA8_MAX=128` and `GGML_CUDA_SM72_RESIDENT_VECTOR=1`. The 1 MiB case exercises multiple chunks, alias accessors and rejection of a nonuniform block in the last tile. The 120 MiB case includes a large output matrix and a partial write through its alias. Check that the enabled logs show chunked packing. Unset the chunk switch to return to the default.

```bash
out=$(mktemp -d)
export GGML_CUDA_SM72_VERIFY_MIB=0
GGML_CUDA_SM72_RESIDENT_MIB=0 build/bin/check_stream "$out/raw" --chunks
for mib in 1 120; do
    GGML_CUDA_SM72_RESIDENT_MIB=$mib GGML_CUDA_SM72_RESIDENT_CHUNKS=1 \
        build/bin/check_stream "$out/packed-$mib" --chunks 2>"$out/log-$mib"
    cmp "$out/raw" "$out/packed-$mib"
    grep 'packed .* in chunks of' "$out/log-$mib"
done
```

For a dispatch regression check, run `check_stream` with `--resident` in fresh processes with `GGML_CUDA_SM72_VERIFY_MIB=0` and `GGML_CUDA_SM72_LT8_MIN=1`. For each `GGML_CUDA_SM72_LT8` mode from 1 through 4, compare the output files with `GGML_CUDA_SM72_RESIDENT_MIB=0` and `120` using `cmp`. This low threshold lets cuBLASLt run before the vector kernel on one to three tokens. Only mode 2 can read the packed layout. Compare within each mode since modes can differ in arithmetic.

The narrow path prepares a matrix once, outside graph capture. Vector mode 1 reuses prepared data for the last one to three rows. Mode 2 can also prepare weights at one row. The 17–128 row path and the wider two-word COL32 converter can consume the same layout. The backend restores the original bytes for incompatible operations and readback. Mutation disables reuse. Direct access to a raw CUDA weight pointer, concurrent modification, sharded weights and multiple devices are outside this test. Use backend accessors for all reads and writes. Unset `GGML_CUDA_SM72_RESIDENT_MIB`, `GGML_CUDA_SM72_RESIDENT_VECTOR`, `GGML_CUDA_SM72_VERIFY_MIB`, `GGML_CUDA_SM72_VERIFY_KIND` and `GGML_CUDA_SM72_VERIFY_WINDOW` for a fresh Balanced control.

The window switch targets 16-query grouped attention with `GGML_CUDA_SM72_GQA=4`. It retains the split reduction, skips entire tiles of negative infinity in the FP16 mask, and preserves partial masks and finite biases. The tree target allocates 26,624 sliding cache cells for a 2,048-token local window. The draft and single-path configurations have a smaller allocation. Skipping masked keys matters more as this cache fills.

| Workload | Prompt | Generated | Prefill (tok/s) | Balanced decode | With both optimizations | Request time before / after |
|---|---:|---:|---:|---:|---:|---:|
| Code | 176 | 443 | 131.26 | 24.62 | 34.76 | 19.31 / 14.07 s |
| Code | 2,048 | 409 | 266.42 | 23.62 | 32.73 | 24.98 / 20.16 s |
| Code | 4,096 | 434 | 260.03 | 22.62 | 31.59 | 35.06 / 29.48 s |
| Code | 8,192 | 413 | 248.20 | 18.88 | 26.68 | 54.66 / 48.46 s |
| Code, capped | 16,384 | 128 | 237.34 | 13.60 | 20.38 | 78.73 / 75.35 s |
| Code, capped | 32,640 | 128 | 214.84 | 14.52 | 20.21 | 159.81 / 158.24 s |
| Rust | 201 | 1,296 | 147.62 | 23.82 | 33.31 | 55.75 / 40.24 s |
| Prose | 194 | 1,093 | 143.46 | 10.78 | 15.05 | 102.67 / 73.89 s |

In a separate fixed-history check using the same 12-path target allocation, all 210,129,920 FP32 logits at 1,040 positions through 32,768 were bit-identical to Balanced. This tests the target at fixed inputs, independent of the draft's behavior.

All timed continuations, including reasoning tokens, matched their Balanced controls token for token. Each speed run had a separate Nsight Systems replay. Capped runs can change the tree near the output limit. For example, both 128-token Rust replays matched each other and diverged from the full request after 119 tokens. Rates exclude server startup and warmup. The two capped rows are short samples. At 32K, prefill accounts for almost the entire request.

For the image command above, also export `GGML_CUDA_SM72_VISION_GELU=1`. This fuses the bias, GELU_ERF and half conversion before an eligible down projection. The warm 896×896 encoder went from 4.48 to 4.15 seconds with identical projected values. The three original vision switches are still needed to reproduce the fast configuration. With the improved tree and this fusion the newspaper request took 10.70 s at 45.07 decode tok/s, and the landscape took 11.61 s at 27.09 decode tok/s. Both complete messages matched the previous tree run.

To check the reversible layout and the attention optimization separately, use the same local inference exports. The graph check exercises 989 graph evaluations including repeated visits to a width after a write or readback. It covers aliases and partial updates. The attention check compares the complete outputs for 30 shapes and masks, including the 15- and 17-query fallbacks.

```bash
out=$(mktemp -d)
unset GGML_CUDA_DISABLE_GRAPHS
export GGML_CUDA_SM72_LT8_OUTLIERS=7 GGML_CUDA_SM72_RESIDENT_VECTOR=2
export GGML_CUDA_SM72_VERIFY_MIB=0 GGML_CUDA_SM72_VERIFY_KIND=3
for mib in 0 1 16; do
    GGML_CUDA_SM72_RESIDENT_MIB=$mib build/bin/check_stream "$out/weights-$mib" --tails
    cmp "$out/weights-0" "$out/weights-$mib"
done
for flag in 0 1; do
    mkdir "$out/gqa-$flag"
    GGML_CUDA_SM72_VERIFY_WINDOW=$flag build/bin/gqa_lab profile 1 verify "$out/gqa-$flag"
done
for f in "$out/gqa-0"/*.f32; do
    cmp "$f" "$out/gqa-1/${f##*/}"
done
```

## Direct decode with optional compact weights

For one-token generation, the following keeps the Balanced prefill corrections, disables the draft tree and uses the raw GGUF weights for every matrix. This path needs no additional persistent weight cache.

```bash
export LLAMA_DFLASH_TREE=0 GGML_CUDA_SM72_LT8_OUTLIERS=7
export GGML_CUDA_SM72_STREAM=1 GGML_CUDA_SM72_GLU4=1
export GGML_CUDA_SM72_COMPACT_MIB=0
python3 benches/xavier/muse_chat.py --model "$MODEL" --batch 2048 --timings --chat
```

On a 32 GB board running a single target and no draft, the following opts into a **9 GiB** cache of compact Q4_K records.

```bash
export GGML_CUDA_SM72_COMPACT_MIB=9216 GGML_CUDA_SM72_COMPACT_KIND=3
python3 benches/xavier/muse_chat.py --model "$MODEL" --batch 2048 --timings --chat
```

Each eligible CUDA weight buffer gets a separate allocation. The cap is in MiB. Set it to 0 to disable, or 16–10,240 to request a size. Allocation requires more than 2 GiB free beyond that amount at the time of the request. This does not reserve memory for a drafter or other clients. Use 0 with DFlash2. The kind mask selects paired SwiGLU projections (1), single projections (2), or both (3). Paired projections also require `GGML_CUDA_SM72_GLU4=1`. Single projections also require `GGML_CUDA_SM72_STREAM=1`.

The cache stores 128 code bytes, two unmodified half coefficients and one minimum multiplier per 256 weights. The preparation kernel verifies that all subscales equal one and all minimum multipliers are identical within each block. One inconsistent block disqualifies the entire matrix or pair. Preparation runs once per eligible resident entry outside CUDA graph capture. Interleaving the gate and up codes allows the next 128-bit read while the current pair finishes its floating-point correction. The single-vector path uses 64-bit code reads and a short loop. Both keep the original product and reduction order. General operations and cache misses can still use the unmodified GGUF representation.

Only enable this option with immutable inference weights. Backend writes disable the derived cache for the lifetime of that buffer. A generation change forces older graph captures to refresh before use. Directly modifying CUDA pointers outside the backend bypasses those checks.

### Check the projection results

Run the [graph test](check_stream.cpp) in separate processes on an SM72 device. It exercises graph warmup and replay on both sides of writes and checks that writes affect results. Compare the entire saved FP32 buffers.

```bash
out=$(mktemp -d)
unset GGML_CUDA_DISABLE_GRAPHS
GGML_CUDA_SM72_STREAM=0 GGML_CUDA_SM72_GLU4=0 GGML_CUDA_SM72_COMPACT_MIB=0 \
    build/bin/check_stream "$out/original"
GGML_CUDA_SM72_STREAM=1 GGML_CUDA_SM72_GLU4=1 GGML_CUDA_SM72_COMPACT_MIB=0 \
    build/bin/check_stream "$out/stream"
GGML_CUDA_SM72_STREAM=1 GGML_CUDA_SM72_GLU4=1 GGML_CUDA_SM72_COMPACT_MIB=16 \
    GGML_CUDA_SM72_COMPACT_KIND=3 build/bin/check_stream "$out/packed"
cmp "$out/original" "$out/stream"
cmp "$out/original" "$out/packed"
```

Use `nsys profile --cuda-graph-trace=node` to inspect individual launches inside captured graphs. In the test the packed kernel ran 88 times before mutation and zero afterward. All 88,048 floats matched in each output file.

### Measured direct generation

On the 32 GB Xavier these are mean unprofiled server rates with one slot, a 32K context and Balanced prefill. The controls and single-vector version generated 96 tokens in one order and 128 in reverse order. The 9 GiB cache runs generated 128 in each order. There were two measurements per cell. The same inputs were profiled separately, using the first 18 output tokens for a shorter replay.

| Input tokens | Paired SwiGLU control | Plus single-vector kernel | Plus 9 GiB compact cache |
|---:|---:|---:|---:|
| 176 | 6.247 tok/s | 6.427 tok/s | 6.701 tok/s |
| 2,048 | 6.166 tok/s | 6.349 tok/s | 6.601 tok/s |
| 8,192 | 6.064 tok/s | 6.213 tok/s | 6.459 tok/s |

The compact kernels handled 266 of 365 projection launches per token, reducing the nominal matrix payload by 799 MB, to 14.112 GB. For the first row, summed projection time fell from 158.19 to 143.61 ms per generated token in the traces. Each packed run's 384 output IDs matched the control. Mean time from server startup to readiness increased by about two seconds. Minimum available memory across the two packed runs was 2,872 MiB. The 9 GiB cache is a speed and memory trade-off for a long-lived, target-only server. The 16-row DFlash2 verifier uses different kernels.

The 9 GiB configuration was also checked on a fixed source history through position 32,768. At 16 depths the test recorded one prompt endpoint and each of the next 64 direct token positions. The complete FP32 vocabulary output was byte-identical to Balanced at all 1,040 positions, covering 210,129,920 logits. This tests the two kernel paths on the same quantized model and input. It does not compare quantizations or establish accuracy on other prompts.

To repeat the full-vocabulary test, keep the Balanced settings above and compare a control and a candidate with the same sliding-window allocation. Use a source file long enough to supply 32,769 tokens. Check the allocation message, since a failed or refused reservation falls back to raw weights.

```bash
out=$(mktemp -d)
source_file=ggml/src/ggml-cuda/ggml-cuda.cu
GGML_CUDA_SM72_STREAM=0 GGML_CUDA_SM72_COMPACT_MIB=0 \
    build/bin/muse_history direct "$MODEL" "$source_file" 2048 "$out/base" --slot >"$out/base.csv"
GGML_CUDA_SM72_STREAM=1 GGML_CUDA_SM72_COMPACT_MIB=9216 \
    build/bin/muse_history direct "$MODEL" "$source_file" 2048 "$out/cache" --slot >"$out/cache.csv" 2>"$out/cache.log"
grep -F 'using 9216 MiB for compact Q4_K weights' "$out/cache.log"
cmp "$out/base.csv" "$out/cache.csv"
cmp "$out/base" "$out/cache"
```

## Single-token Q4_K kernel probes

The [load sweep](stream_probe.cu) reads real GGUF rows at layer 8 and repeats the sweep in reverse order at layer 41. The [compact layout test](tight_probe.cu) checks several lossless layouts including interleaved gate and up projections. It rejects a deliberately corrupted final block. The inputs are deterministic Q8_1 vectors. The paired reference includes SwiGLU. The single reference isolates the same Q4_K dot and rounding order in a standalone kernel. Use a server comparison to measure the change from the normal llama.cpp dispatch.

```bash
for probe in stream_probe tight_probe; do
    build/bin/"$probe" time "$MODEL" > "$probe.csv"
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$probe" \
        build/bin/"$probe" profile "$MODEL"
done
```

Each timing is the median of eleven CUDA event measurements after three warmups. The separate replay records one launch sequence per NVTX label. Compare only launches within those ranges. Weight conversion in the compact sweep has its own `pack` label. Per-vector activation packing stays in the projection measurement. Rates use the nominal weight bytes for the selected format. A control with no packing reads the original 144-byte blocks. Validation-only `pack0` checks the headers and its nominal byte rate does not measure a full copy.

## Prefill kernels

For these dense Q4_K matrices, the number of columns in the current activation matrix selects the path. It can be smaller than the server batch, especially on a final chunk or when only selected output rows are needed.

| Columns | Computation in this preset |
|---|---|
| 1–3 | Existing short paths, including the opt-in paired feed-forward vector kernel when eligible |
| 4–16 | Fused Q4_K and INT8 Tensor Core product with one activation scale per 32 values |
| 17–128 | Multiple 16-column tiles share the same Q4_K blocks. A common activation scale covers 256 values. Set `GGML_CUDA_SM72_DA8_WIDE=32` to use finer grouping. |
| 129–2048 | Requantize Q4_K to signed INT8 per output row and activations per token. Use packed cuBLASLt INT8 GEMM with INT32 accumulation, then apply the two scales. |

The short paths retain the Q4_K sub-block scales and minima. The wide cuBLASLt path introduces a second rounding of the original weights. Both paths round activations. These options can change logits and greedy output. They only apply to eligible CUDA matrices. Disable the opt-in switches for a stock comparison.

* `GGML_CUDA_SM72_RMS=2` packs INT8 activation data for consumers of an RMS-normalized row. It also combines eligible consecutive normalizations around a residual addition. The original floating-point results stay available. A separate SwiGLU path reuses the packed down-projection input.
* `GGML_CUDA_SM72_WINDOW=1` inspects the actual mask. It skips fully masked tiles, and omits the mask addition for a tile only if every mask bit is zero. Rotated windows, arbitrary finite biases and partial tiles use the appropriate masked operation.
* `GGML_CUDA_SM72_IMMUTABLE_MIB=64` saves per-row conversion scales. Larger budgets also keep packed weights that fit. The budget applies per eligible CUDA weights buffer of at least 4 GiB, subject to 2 GiB of free memory beyond the allocation. A hit requires the same stream and submission thread. Capture bypasses the cache. Use only with immutable inference weights. Leave the cache disabled if weights can be modified outside ggml's buffer APIs.
* `GGML_CUDA_SM72_SWIZZLE=1` asks cuBLASLt to reorder thread blocks on sufficiently large rectangular projections. The selected algorithm is changed only when cuBLASLt validates it without extra workspace. With a 64 MiB budget, the packed matrix still needs conversion on each use.

A 2,048-token tile trades more workspace for fewer weight conversions. The 64 MiB cache and the draft share memory with the target, KV cache, operating system and profiler on this integrated GPU. Check available RAM before increasing the budget.

## How decode works

* Direct generation needs one target pass per token. The optional fused SwiGLU kernel shares input bytes, scales and partial sums between the two Q4_K projections. It keeps the Q8_1 activation format and explicitly rounds the first product before the second multiply-add.
* DFlash2 supplies a lattice of candidate IDs and conditional scores. The linear drafter chooses the most likely token at each position. The tree option spends the same 16 verifier rows on the last emitted token and 15 candidate prefixes. A confident draft can still be one long chain.
* Each leaf gets a temporary sequence ID in the unified KV cache. The membership of an interior node is the union of the IDs below it. A causal query sees its own prefix. The target sampler chooses the next token, including the bonus token after the accepted path. The selected feature rows feed the draft in order. Any padding is trimmed before the next pass.
* The score temperature and depth bias affect which proposals are verified. They leave the target sampling temperature unchanged. The tree requires one non-recurrent text slot, a compatible DFlash2 draft with device feature rows, a complete block, greedy sampling and removable KV suffixes. Short tail batches use the ordinary verifier. The server keeps one sampler history on the host while branching is enabled.
* Verification quantizes activations in groups of 32. The loader pairs adjacent four-byte words on both sides of the integer matrix product. This replaces pairs of 32-bit weight loads with 64-bit loads and leaves every integer sum unchanged. A per-block check retains support for Q4_K tensors with distinct sub-block scales or minima.

## BF16 on Xavier

The BF16 tensors are stored in the draft model. Xavier has compute capability 7.2. BF16 matrix instructions start at 8.0 in the [PTX instruction reference](https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma). This build uses FP16 inputs to `mma.sync.aligned.m8n8k4` and FP32 accumulation. The generated code contains `HMMA.884.F32.F32`. A 16-column projection expands its weights in registers as each warp consumes them.

| `GGML_CUDA_SM72_BF` | Action | Median time per projection | Worst sampled relative L2 error |
|---|---|---:|---:|
| 0 | Original FP32 conversion and product | 1.433 ms | 0.000059% |
| 1 | FP16 operands | 0.320 ms | 0.02173% |
| 2 | Scale weights for 4-to-1 compression | 0.342 ms | 0.02173% |
| 3 | Scaled weights and a second FP16 activation component | 0.568 ms | 0.000105% |

These are medians across four 6656 by 1664 draft matrices with 16 activation columns, with numerical checks against CPU dot products. Modes 2 and 3 multiply the weights of a 4-to-1 compression by 65536 before conversion and undo the factor in FP32. This preserved every one of the 110,755,840 scanned BF16 weights in the ten compression matrices. The unscaled conversion changed 16,619 values, including 93 that became zero. The activation conversion and accumulation still incur rounding. Compression with different ratios and expansion use unscaled FP16. An overflow that produces a nonfinite tile triggers FP32 recomputation from the original operands. Other shapes, unsupported types and explicit precision requests retain the original dispatch.

Use this path only after checking the numerical range on the intended workload. The projection measurements alone say little about overall speed because Q4_K verification consumes most decode time.

## Checking accuracy

Compare an unmodified target build to the optimized target using identical Q4_K weights. The reference here is the released INT4 model. These comparisons say nothing about the accuracy cost of the original quantization.

### Reference code

The scorer reads 164 [HumanEval](https://github.com/openai/human-eval) prompts and their canonical Python continuations. It never runs the Python. It tokenizes the prompt and continuation separately, fixes the history before each prediction and records the rank and probability of the next token. All logits are computed on the target without a draft. Both runs have 512-token batches, a 32K context and up to 96 requested outputs. The largest first batch in this set is under 512 tokens.

Build the base revision separately. Set `STOCK` to its absolute `build/bin` directory. Run the following from the fork root with the optimized options above exported. Change `LD_LIBRARY_PATH` as needed so each command resolves the intended llama and ggml libraries. The Python preparation script checks the upstream data hash. Supply a local `HumanEval.jsonl.gz` as its second argument to work offline.

```bash
out=$(mktemp -d)
python3 benches/xavier/code_reference.py "$out/records.bin"
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" \
    build/bin/generic_loss "$MODEL" "$out/records.bin" >"$out/stock.csv"
build/bin/generic_loss "$MODEL" "$out/records.bin" >"$out/fast.csv"
python3 benches/xavier/code_scores.py "$out/stock.csv" "$out/fast.csv"
```

| Metric | Stock | Optimized |
|---|---:|---:|
| Reference tokens ranked first | 7,727 / 8,849 | 7,726 / 8,849 |
| Top 1 | 87.321% | 87.309% |
| Top 5 | 97.808% | 97.683% |
| Perplexity on the reference answers | 1.54612 | 1.54776 |

The two paths agreed on 98.64% of next-token choices. Of 120 differences, 41 lost a correct prediction, 40 gained one and 39 changed between two incorrect predictions. One of 6,798 stock predictions above 90% confidence changed, and it became correct. With 2,000 paired bootstrap draws over whole problems, the 95% interval for the change in top-1 accuracy was −0.205 to +0.171 percentage points. The corresponding relative change in perplexity was +0.106%, with an interval of −0.182% to +0.379%. Small changes are consistent with these data. A separate generation test measures the effect of feeding sampled tokens back into the model.

### Long context

The history tool reads one text file of more than 32,768 tokens and compares the same positions across two executions. It alternates prompt spans of 2,048 and 1,920 tokens, splitting them at the chosen batch limit. Each span feeds 64 fixed continuation tokens. The direct path advances one token per step. Verification advances by 1, 3, 12, 16, 16 and 16 tokens. The first distribution at each depth is read at the end of the prompt span. The last distribution is read after position 32,768.

Use identical source bytes for both runs. The examples use the base revision's CUDA backend source. Each logit file needs about 802 MiB for Muse. The comparison needs NumPy.

```bash
git show 8142a9c76663bf117b3583eea5c25f170f9e47f6:ggml/src/ggml-cuda/ggml-cuda.cu >"$out/source.cu"
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" build/bin/muse_history direct \
    "$MODEL" "$out/source.cu" 512 "$out/stock.f32" >"$out/stock-history.csv"
build/bin/muse_history verify "$MODEL" "$out/source.cu" 2048 "$out/fast.f32" >"$out/fast-history.csv"
python3 benches/xavier/history_scores.py "$out/stock-history.csv" "$out/stock.f32" \
    "$out/fast-history.csv" "$out/fast.f32"
```

The direct and batched runs agreed on 1,028 of 1,040 sampled top choices, including all 835 choices above 90% confidence and all 520 samples in the second half. Stock got 927 right, fast got 925 and the relative perplexity change was −0.034%. The late samples were easier on this particular file. Unchanged top choices do not imply unchanged probabilities.

For an additional control, leave quantization unchanged and repeat the fast run with `GGML_CUDA_SM72_IMMUTABLE_MIB=0`, `GGML_CUDA_SM72_RMS=0`, `GGML_CUDA_SM72_WINDOW=0` and `GGML_CUDA_SM72_SWIZZLE=0`. Use a fresh logit filename. These two runs produced identical files across all 210,129,920 FP32 values. This isolates just those four switches. The same comparison on the shorter coding prompts produced identical score files.

### CPU and GPU pages

The allocation checks below run on a single Xavier with either 4 KiB or 64 KiB Linux base pages. Both verify every device word after writing on the GPU. The ordinary allocation check includes a partial final page and address reuse. The VMM check uses multiple physical handles inside a CUDA virtual address reservation. It requires CUDA virtual memory management support.

```bash
getconf PAGE_SIZE
nvcc -std=c++17 -O3 -arch=sm_72 benches/xavier/page_gpu_os.cu -lcuda -o build/bin/check_pages
nvcc -std=c++17 -O3 -arch=sm_72 benches/xavier/page_vmm.cu -lcuda -o build/bin/check_vmm
build/bin/check_pages device
build/bin/check_vmm
```

The checks leave boot configuration, GPU parameters and VM policy unchanged. A successful allocation or an aligned virtual address cannot establish GPU page size. The comparison below also traced the final GMMU mapping page index on a GV11B. The 64 KiB kernel used the large index on 50 ordinary allocation mappings, 53 VMM mappings and all 221 mappings observed across a text run and its separate profile. The GPU still used that index with optional Linux transparent huge pages disabled.

| Input tokens | 4 KiB prefill | 64 KiB prefill | 4 KiB DFlash2 | 64 KiB DFlash2 |
|---:|---:|---:|---:|---:|
| 4,096 | 260.03 | 266.28 | 31.59 | 32.40 |
| 8,192 | 248.20 | 255.19 | 26.68 | 27.38 |
| 32,640 | 215.56 | 219.44 | 20.19 | 20.86 |

Rates are tokens/s on a loaded server with Balanced corrections, reversible weights, 2,048-token microbatches, a 12-path tree, greedy sampling and a 32,768-token context. Both boots ran the same binaries. The three responses contained 434, 413 and 128 tokens, respectively. Every output ID and draft count matched across boots. A separate Nsight Systems pass replayed 128 IDs per case. On a 32,640-token prompt the total request time fell from 157.75 to 154.87 seconds. The 7.3.8 kernels also differed in virtual address width (VA39 versus VA48) and device tree. This is a paired comparison of configurations on one board. It cannot isolate the contribution of the GPU TLB.

The 64 KiB configuration supported 512 MiB PMD-sized CPU transparent huge pages. With the CPU policy set to `madvise`, the Linux minimum free target was 1,408 MiB. Temporarily selecting `never` reduced it to about 21 MiB and raised reported available memory by 3.7 GiB at essentially unchanged free memory. This reflects allocator watermarks and reclaim discounts. A repeated 4,096-token request remained within 1% of the original speed. The test restored the original policy. Check free, available and swap counters together before sizing a larger KV cache.

### Draft capacity

A DFlash2 block has an anchor and a fixed set of masks. If the complete block would exceed the draft context, the server finishes the sequence on the target. At the exact context limit llama-server can still mark an answer truncated even when it has emitted the requested count. Check the streamed token IDs, the reported count and the termination reason together.

Use the same CUDA source file as in the history test. The test launches a one-slot server with 512 positions. It checks the last 1, 2, 3, 8, 14, 15, 16, 17, 18, 24, 32, 33, 64 and 128 positions and prints a digest of each response. Keep the switches from the fast preset set. With the patch all 14 requests terminated correctly, without the previous 83 failed draft calls. The 375 emitted tokens were unchanged. In a second test at 32,640 input tokens and 128 output tokens, the patch removed eight failed draft calls and reproduced all the output IDs.

```bash
python3 benches/xavier/check_dflash_limit.py --model "$MODEL" --draft "$DRAFT" --source "$out/source.cu"
```


### How often did generated code pass?

On one greedy run per problem, comparing stock direct sampling to the optimized DFlash2 preset, the results were as follows.

| Checks | Stock | Fast | Passed only by stock | Passed only by fast |
|---|---:|---:|---:|---:|
| HumanEval | 162 / 164 | 163 / 164 | 0 | 1 |
| Local extended tests | 153 / 164 | 154 / 164 | 1 | 2 |

The original tasks and the extended checks used the same 164 generated answers per server. The servers produced 76 identical Python implementations. The 95% paired bootstrap interval on the extended pass rate change was −1.22 to +3.05 percentage points. The measured gain of one problem is too small to infer an advantage. Problem 163 illustrates a real tradeoff. The fast answer filtered a large integer range instead of first bounding the search to the digits 0–9, exceeding the CPU quota on a single test case. Stock failed the triple-counting problem and the extra literal-space sorting tests which fast passed.

These are local checks on familiar, public questions. The evaluator extracted a single final Python block and ran it with the original tests in an offline sandbox. The [HumanEval+ inputs](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) were separately compared with the published functions. The harness used a residual check for polynomial roots and consistent left-to-right floating-point summation for that problem, where native Python 3.15 summation also failed on the reference. The extended check has 124,253 inputs in total. A CPU budget of three seconds applied per isolated process. Groups hitting the limit were divided into smaller groups down to one input. All 164 references passed and deliberately broken functions failed. The reference functions themselves have ambiguous edge cases. These numbers should not be compared directly with an EvalPlus leaderboard.

A second run with the final draft-capacity guard reproduced all 164 optimized answers exactly, including the one incomplete answer. Both servers hit the 1,536-token limit on problem 145. With a 4,096-token cap, stock finished in 1,646 tokens and fast in 2,025. Both passed all checks, with the same 1,536-token prefix as their respective initial runs. The table retains the original limit.

### Greedy task generation

Run the prompt-only collector with an unmodified `llama-server` and the server on this branch. Save the [pinned OpenAI benchmark](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz) as a local gzip file and set `HUMAN` to its path. The preparation step verifies the hash and exports just the problem descriptions. Keep the CUDA settings above for the optimized run. Use the original model and stock libraries for the control. Start from a fresh `out` directory or use the paths from the previous section.

```bash
python3 benches/xavier/muse_answers.py --prepare "$HUMAN" --prompts "$out/questions.json"
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" LLAMA_DFLASH_TREE=0 \
    python3 benches/xavier/muse_answers.py --server "$STOCK/llama-server" --model "$MODEL" \
        --batch 512 --prompts "$out/questions.json" --out "$out/direct"
python3 benches/xavier/muse_answers.py --model "$MODEL" --draft "$DRAFT" \
    --batch 2048 --prompts "$out/questions.json" --out "$out/tree"
```

The collector uses the embedded low-effort chat template, one fresh prompt per task, greedy selection, a default budget of 1,536 tokens and no prompt caching. Use `--tasks 3 7 10` on both runs for a short check. The output directories contain `metadata.jsonl`, `solutions.jsonl` and `trace.ids`. Verify matching prompt hashes before scoring. A complete answer must have one Python code block in the final channel. Missing or truncated responses count as failures. The collector never executes the solutions. Treat the files as untrusted code. Use an offline sandbox for any functional tests.

### Replay generated tokens

To test speculation independently of prompt difficulty, feed the same tree output to each target. Each row of the input contains one increasing case number, the prompt length, the response length, then all prompt IDs and response IDs in order. The scorer forces the saved token on the next step even after a disagreement. Each CSV row reports the emitted token's rank, the difference to the best logit, and the probabilities of both choices. This catches an unexpected preference for a low-probability token even when aggregate task accuracy is similar.

```bash
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" \
    build/bin/replay_tokens "$MODEL" 512 1 "$out/tree/trace.ids" >"$out/stock-direct.csv"
build/bin/replay_tokens "$MODEL" 2048 1 "$out/tree/trace.ids" >"$out/fast-direct.csv"
build/bin/replay_tokens "$MODEL" 2048 16 "$out/tree/trace.ids" >"$out/fast-linear.csv"
```

Replaying every generated token in a complete direct run can be slow. The width-16 command performs batched teacher forcing without any proposals or branches. It shares the target arithmetic with most verifier passes. It does not reproduce the exact branch layout in the server.

### Short English passages

Use the [raw WikiText-2 archive](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip). Set `WIKI` to the path of the ZIP file. The script verifies the archive and selects 164 paragraphs for each split. Each prefix has 80 words and each target 60. Keep the score files for the two splits separate. Compare like for like, with the same tokenizer, sample order and `generic_loss` executable.

```bash
for split in test valid; do
    prefix="$out/wiki-$split"
    python3 benches/xavier/wikitext_checks.py "$WIKI" "$split" --write "$prefix.bin"
    LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" \
        build/bin/generic_loss "$MODEL" "$prefix.bin" >"$prefix-stock.csv"
    GGML_CUDA_SM72_LT8_OUTLIERS=0 \
        build/bin/generic_loss "$MODEL" "$prefix.bin" >"$prefix-fast.csv"
    GGML_CUDA_SM72_LT8_OUTLIERS=7 \
        build/bin/generic_loss "$MODEL" "$prefix.bin" >"$prefix-balanced.csv"
    for mode in fast balanced; do
        python3 benches/xavier/wikitext_checks.py "$WIKI" "$split" \
            --muse --compare "$prefix-stock.csv" "$prefix-$mode.csv"
    done
done
```

The comparison resamples articles as clusters. These short passages are a paired test on identical histories. Their perplexities should only be compared within the same test.

The first sample used 59 articles from the test split. We compared kernel variants there and locked the settings before scoring the 57 articles in the validation sample. Both used 164 passages. These are short, fixed-history comparisons against the same released Q4_K file.

| Target | Test correct of 11,635 | Test perplexity | Validation correct of 11,556 | Validation perplexity |
|---|---:|---:|---:|---:|
| Stock | 6,347 | 8.3772 | 6,166 | 8.4972 |
| Fast | 6,303 | 8.4665 | 6,148 | 8.6064 |
| Balanced | 6,345 | 8.3764 | 6,177 | 8.5222 |
| FP16 | 6,346 | 8.3743 | 6,175 | 8.4972 |

Fast increased held-out perplexity by 1.286% relative to stock, with a paired 95% interval of +0.745% to +1.831%. Balanced reduced the increase to 0.295% (+0.101% to +0.492%). Its top-1 accuracy change was +0.095 percentage points (−0.086 to +0.271). It matched all 2,999 stock choices above 90% confidence. Of the 394 disagreements, stock had the right token 70 times and Balanced had it 81 times.

Balanced also matched 8,788 of 8,849 stock top choices on the reference code, including all 6,798 predictions above 90% confidence. It got 7,728 right against 7,727 on stock and 7,726 on Fast. Code perplexity on Balanced increased by 0.122% (+0.019% to +0.217%) relative to stock. Different probability distributions can have similar top-1 accuracy.

In a direct comparison, FP16 reduced held-out English perplexity by 0.294% relative to Balanced (95% interval −0.476% to −0.113%). On the 8,849 Python labels, FP16 reduced perplexity by 0.130% (−0.222% to −0.036%). Both got 7,728 Python tokens right. Across 57 disagreements, 20 favored each mode and 17 were wrong in both. These short conditional scores say little about whether a complete generated program works.

### Fuse activation correction with RMS

On SM72, `GGML_CUDA_SM72_RMS_TAIL=1` lets a fused RMS and scaling operation produce the corrected INT8 input for a group of Q4_K projections. Use Balanced (`GGML_CUDA_SM72_LT8_OUTLIERS=7`) with the usual cuBLASLt and RMS switches. The dispatcher looks for three nearby matrix readers of the same full normalized input. That hint chooses a packer. The matrix operation still checks the actual input, scratch capacity, stream, graph evaluation and requested encoding. If an ordinary or gated reader cannot use the corrected layout, it repacks from the live FP32 result.

The corrected kernel keeps two independent partial sums in each of 512 threads. The final RMS tree follows the original 1,024-thread order. Each thread then holds the same four vectors as in the separate correction scan. The sparse indices, 64-entry overflow fallback and output scaling stay the same. This targets wide prefill batches. It does not affect single-token generation.

Build the [fan-out regression](check_rms_tail.cpp) against the same backend. This command assumes shared libraries under `build/bin`.

```sh
c++ -O3 -std=c++17 -Iggml/include benches/xavier/check_rms_tail.cpp \
    -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml-cuda -lggml-cpu -lggml-base -lggml -o build/bin/check_rms_tail
export GGML_CUDA_SM72_RMS=2 GGML_CUDA_SM72_LT8=2 GGML_CUDA_SM72_LT8_MIN=129
export GGML_CUDA_SM72_LT8_GLU=1 GGML_CUDA_SM72_LT8_OUTLIERS=7 GGML_CUDA_SM72_LT8_SIGMA=0
results="$(mktemp -d)"
GGML_CUDA_SM72_RMS_TAIL=0 build/bin/check_rms_tail "$results/base.f32"
GGML_CUDA_SM72_RMS_TAIL=1 build/bin/check_rms_tail "$results/fused.f32"
cmp "$results/base.f32" "$results/fused.f32"
```

Check the Nsight symbols for both `sm72_rms_pack<false, true>` and `sm72_rms_pack<true, true>`. The test includes variable inputs, exact replay, a zero-offset view, a mixed gated reader, a partial final tile and a complete 2,048-row block. The two controlled rows have 64 and 65 equal-magnitude peaks after normalization, exercising the last valid count and the overflow fallback. Every projection and each live residual must respond when inputs change.

### Group the corrected INT8 output tiles

`GGML_CUDA_SM72_LT8_EPILOGUE=1` schedules all four eight-token blocks of a COL32 panel next to each other for a given range of 128 output channels. The CUDA kernel pads the shared transpose, shares the channel scales across the eight warps and keeps the original sparse correction order. The caller pads the activation count to 32 rows. Each warp still checks the number of live tokens before writing the result with its full destination stride.

To test independently, hold `GGML_CUDA_SM72_RMS_TAIL` fixed and compare the two `check_rms_tail` files with the epilogue switch off and on. In a profile check the boolean template argument on `sm72_residual_output` and measure whole prompt time separately. The change is opt-in and affects the corrected projection path only.

### Fuse sigmoid multiplication and correction

With `GGML_CUDA_SM72_LT8_GATE_PACK=1` the existing sigmoid and elementwise multiply fusion can also produce the corrected INT8 input for a Q4_K projection. A single block processes each FP32 row of 2,048 through 8,192 elements, in multiples of 256. The original FP32 product stays available to other readers, including split providers. The gate reserves a single corrected view in the graph split. This saves 8,396,800 bytes per live gate at width 4,096 compared with reserving both views. RMS retains room for an ordinary view and a separate correction. Ineligible readers still have the ordinary FP32 path. This option does not require the RMS fusion.

Use the same settings and executable as the RMS test, with the balanced correction threshold and `GGML_CUDA_SM72_LT8_MIN=129`. Run this check in the same shell.

```sh
GGML_CUDA_SM72_LT8_GATE_PACK=0 build/bin/check_rms_tail "$results/gate-base.f32" --gate
GGML_CUDA_SM72_LT8_GATE_PACK=1 build/bin/check_rms_tail "$results/gate-fused.f32" --gate-compact
cmp "$results/gate-base.f32" "$results/gate-fused.f32"
```

Each case reports scratch bytes for the selected tensor and total device workspace reserved by its scheduler. Compare the workspace for matching cases. Reuse of memory between operations can make the change in peak memory smaller than the reduction in scratch.

The test covers both multiply orders, an unchanged 128-row fallback, mixed ordinary and corrected readers, changing inputs, 129-row partial blocks and 2,048-row prefill. In a profile verify that `sm72_sigmoid_pack` appears only at or above the configured minimum. The `--gate-compact` check also requires exactly one corrected view per fixture. To test the fallback, disable `GGML_CUDA_CONVERT_SCRATCH` and compare again with `--gate`.

### Wide prompt precision with constant decode settings

The four modes use the same INT4 Q4_K target and DFlash2 draft. The floating-point controls disable the wide LT8 and fused GLU paths. FP16 here means half operands and FP32 accumulation in the wide projection product. FP32 means conversion to FP32 for those cuBLAS products. Narrow verification still uses the same quantized kernels. These measurements do not compare full-precision weights.

Start from the fast preset in a fresh shell. Run a small control in a subshell so it cannot leak options into another experiment.

```bash
(
    unset GGML_CUDA_SM72_LT8_OUTLIERS GGML_CUDA_CUBLAS_COMPUTE_TYPE
    export GGML_CUDA_SM72_LT8=0 GGML_CUDA_SM72_LT8_GLU=0 GGML_CUDA_SM72_Q4_ACC=3
    python3 benches/xavier/muse_chat.py --model "$MODEL" --draft "$DRAFT" --batch 2048 --tokens 128 "Write a Python iterator that merges two sorted streams."
)
```

To check FP32, add `export GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` inside the subshell. For Balanced use the fast settings with `GGML_CUDA_SM72_LT8_OUTLIERS=7`. Verify the working directory and library paths before timing any new build.

| Prompt | Fast | Balanced | FP16 | FP32 |
|---|---:|---:|---:|---:|
| 512 tokens, tokens/s | 253.31 | 228.28 | 115.39 | 12.45 |
| 2,048 tokens, tokens/s | 288.23 | 270.68 | 124.53 | 12.72 |
| 2,048 tokens, time to first token | 7.11 s | 7.57 s | 16.45 s | 161.01 s |

Fast, Balanced and FP16 each use the median of three unprofiled runs at each length. FP32 has one measurement at each length. Each timing has a separate CUDA trace. The first 32 output IDs agreed across all modes on the 2,048-token input, with differences at 512. At 2,048 the 411 target projections took 5.25 seconds on Balanced and 14.07 seconds on FP16. The latter reached 7.19 TFLOP/s, 68.5% of the board's measured FP16 ceiling. The first draft projection took another 46 or 227 ms respectively. Subsequent verification steps use the same arithmetic in both modes.

### What the INT4 label means

The [Meta model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) describes INT4 weights in groups of 256 and dynamic INT8 activations per token for the main model. It also documents inference with floating-point activations. The draft has a different training scheme, W4A16. This test uses the same main and draft GGUFs throughout, with FP16 KV in all layers.

A [Q4_K block](../../ggml/src/ggml-common.h) contains 128 bytes of codes and 16 bytes of scale and offset information for 256 weights. The [reference decoder](../../ggml/src/ggml-quants.c) reconstructs each weight as its code times a scale minus an offset. The format permits different coefficients within the eight 32-weight groups. In a sample of 32 rows from each of 411 matrices, all 410,496 blocks replicated the same coefficients across all eight groups. The kernel checks the bytes before taking a shortcut.

[NVIDIA's instruction reference](https://docs.nvidia.com/cuda/archive/12.6.3/parallel-thread-execution/index.html) lists integer WMMA starting at SM72, with sub-byte WMMA starting at SM75. The Xavier wide path uses INT8 tensor cores. It maps the Q4_K groups to a common INT8 scale per weight row. This extra rounding step and the optional activation corrections are implementation choices. They differ from directly retaining all the original weight scales.

For a 2,048-token prefill, 153 wide feed-forward products account for 83.29 of 101.21 trillion projection operations when each multiply-add counts twice. The final layer runs only its three Q/K/V products at full width. Median kernel times from three traces follow. Conversion, residual addition, attention score computation and draft work are separate.

| Wide projection group | Products | Balanced | FP16 |
|---|---:|---:|---:|
| FFN up and gate | 102 | 2.93 s | 7.42 s |
| FFN down | 51 | 1.36 s | 4.55 s |
| Attention projections | 258 | 0.96 s | 2.08 s |

The FFN accounts for roughly 87% of the extra matrix time in FP16. Balanced keeps INT8 for all three FFN products and applies its optional correction to the down projection. At 2,048 tokens, the shift to FP16 costs 8.82 seconds in projection kernels alone.

### Long, independently generated answers

The [comparison plan](MUSE_LONG.md) fixes the inputs, the treatment of cutoffs and the decision margins. Use the pinned upstream [HumanEval archive](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf/data) and Google Research's [sanitized MBPP problems](https://github.com/google-research/google-research/tree/master/mbpp). The generator parses the public source text to obtain function interfaces and never executes it. The same 421 exercises appear once each across the 70 requests.

```bash
python3 benches/xavier/muse_groups.py "$out/HumanEval.jsonl.gz" "$out/sanitized-mbpp.json" \
    "$out/questions.json" --index "$out/private-index.json"
```

Send only the generated questions to the model device. Start from the fast runtime and draft configuration above. These examples assume the two subshells begin with that same environment.

```bash
(
    unset GGML_CUDA_SM72_LT8_OUTLIERS GGML_CUDA_CUBLAS_COMPUTE_TYPE
    export GGML_CUDA_SM72_LT8=0 GGML_CUDA_SM72_LT8_GLU=0 GGML_CUDA_SM72_Q4_ACC=3
    python3 benches/xavier/muse_workbook.py --model "$MODEL" --draft "$DRAFT" \
        --prompts "$out/questions.json" --out "$out/fp16.jsonl"
)
(
    unset GGML_CUDA_CUBLAS_COMPUTE_TYPE
    export GGML_CUDA_SM72_LT8_OUTLIERS=7
    python3 benches/xavier/muse_workbook.py --model "$MODEL" --draft "$DRAFT" \
        --prompts "$out/questions.json" --out "$out/balanced.jsonl"
)
```

A short check can use `--start 0 --stop 2`. The long run alternates which configuration goes first across request ranges. Extract blocks on the evaluation host. The extractor accepts multiple nonoverlapping JSONL files for a mode.

```bash
for mode in fp16 balanced; do
    python3 benches/xavier/extract_workbook.py --mode "$mode" --prompts "$out/questions.json" \
        --index "$out/private-index.json" --out "$out/$mode" "$out/$mode.jsonl"
done
```

**Generated code is untrusted.** The tools above do not run any solutions. In a separate isolated grader, join each solution with its task ID and digest. Run one test suite per fresh process with no network, no access to user files, and resource limits. Fill only the pending entries in each `verdicts.csv` with `pass` or a failure reason. Use `hidden` for original unit tests, `extra` for the HumanEval+ differential checker, and `own` for the candidate's example function. The MBPP task named `check` shares a name with the HumanEval test entry point. Save the test runner separately before installing the candidate. Missing entries, syntax errors, ambiguous blocks, and non-EOS responses count as failures. The paired summary requires NumPy.

```bash
python3 benches/xavier/long_scores.py "$out/fp16/verdicts.csv" "$out/balanced/verdicts.csv"
python3 benches/xavier/long_diagnostics.py "$out/fp16/verdicts.csv" "$out/balanced/verdicts.csv"
```

### Full 2,048-token prompt batches

The [window generator](make_windows.py) selects 48 source files from the upstream Git tree and 48 separate articles from the WikiText-2 training split. It skips the first article used for calibration. The source sample includes Python, C++, C and CUDA. Each sequence has its own empty KV cache. The score covers the 1,024 next-token predictions after input positions 1,024 through 2,047, with positions numbered from zero. The first two inputs also run with every input token from position 1,373 changed. The 348 earlier distributions with unchanged inputs and labels must still match byte for byte.

```bash
python3 benches/xavier/make_windows.py . "$WIKI" "$out/windows.bin"
LD_LIBRARY_PATH="$STOCK:${LD_LIBRARY_PATH:-}" \
    build/bin/score_windows "$MODEL" "$out/windows.bin" 512 0 96 >"$out/windows-stock.csv"
for mode in 0 7; do
    GGML_CUDA_SM72_LT8_OUTLIERS="$mode" build/bin/score_windows \
        "$MODEL" "$out/windows.bin" 2048 0 96 >"$out/windows-$mode.csv"
    python3 benches/xavier/window_scores.py "$out/windows.csv" \
        "$out/windows-stock.csv" "$out/windows-$mode.csv"
done
```

For a short smoke test replace `0 96` with `0 2`. The comparison script requires the complete run. Scoring many outputs increases workspace requirements. The throughput table uses ordinary generation with separate timing and tracing.

### Scoring the second half of a continuation

The same 96 source and English excerpts support a different experiment. Each document starts with empty context. The target reads the first 2,048 tokens as a wide prompt, predicts the first continuation label from the last prompt logit, then reads the recorded continuation in batches of 16, stopping one position before its last label. This gives 2,048 next-token comparisons on the same history even if the models previously disagreed. It tests the linear target path without the draft tree. The first two excerpts also repeat the first narrow batch with its later input tokens changed. All earlier tested logits have to match byte for byte.

From the fast environment, use the same model, batch size and input file in both commands. Provide an unused filename for each output. The analyzer checks document IDs, input hashes and every label, then resamples whole articles and source files separately.

```bash
(
    unset GGML_CUDA_SM72_LT8_OUTLIERS GGML_CUDA_CUBLAS_COMPUTE_TYPE
    export GGML_CUDA_SM72_LT8=0 GGML_CUDA_SM72_LT8_GLU=0 GGML_CUDA_SM72_Q4_ACC=3
    build/bin/score_tail "$MODEL" "$out/windows.bin" 2048 0 96 >"$out/tail-fp16.csv"
)
(
    unset GGML_CUDA_CUBLAS_COMPUTE_TYPE
    export GGML_CUDA_SM72_LT8_OUTLIERS=7
    build/bin/score_tail "$MODEL" "$out/windows.bin" 2048 0 96 >"$out/tail-balanced.csv"
)
python3 benches/xavier/tail_scores.py --control "$out/tail-fp16.csv" --candidate "$out/tail-balanced.csv"
```

Each scorer also supports half-open ranges such as `0 2` for a pilot. Supply all the CSVs for each mode after its flag. The analyzer requires all 96 documents by default. Use `--partial` only while checking progress.

## Coding with tools

A small local client sent `/v1/chat/completions` requests with the built-in Muse tool format, greedy sampling and low reasoning effort. The model chose when to read a file, run tests, edit and answer. Calls were serial, and tests stopped at the first failing case on the Python tasks. Both Python fixes passed separate CPython checks. The server was already loaded.

| Task | Before cache fix | With cache fix | Independent checks |
|---|---:|---:|---|
| Python pagination | 51.6 s | 30.4 s | 54,000 inputs |
| Python shipping fee | 55.4 s | 32.1 s | 49,527 inputs |
| C++ sliding-window prefix | | 120.3 s plus 22.8 s for review, transfer and testing | 522 assertions in 80 tests |

Each task took six model requests. The C++ exercise used the original `server_prompt::get_reuse` method, its header excerpt and the relevant tests. The first test call returned the baseline failures. The model read the implementation and tests, proposed a patch, and requested a retest. A reviewer checked the generated edit before the host built and tested it in a disposable checkout. The patch passed on its first try. The fork retains a shorter, independently written fix. The model had a scoped view of the source, so these results do not test navigating a large repository, running unrestricted commands or coordinating edits across files. The benchmark client is separate from the chat launcher.

## Checks and profiling

Run from the repository root. `check_tree` only needs a C++17 compiler.

```bash
c++ -std=c++17 -O2 benches/xavier/check_tree.cpp -o build/bin/check_tree
build/bin/check_tree
build/bin/dense_lab time "$MODEL" 31 \
    blk.0.ffn_up.weight+blk.0.ffn_gate.weight 1 16 \
    blk.0.ffn_down.weight 1 16
build/bin/dense_lab time "$DRAFT" 31 \
    blk.0.attn_conv_proj.weight 16 blk.0.ffn_conv_proj.weight 16
```

The dense tests report median latency and relative L2 error on 256 sampled CPU dot products per case. Use the same arguments in a separate profiler process, switching `time` to `profile`.

```bash
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
    --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o xavier-glu build/bin/dense_lab profile "$MODEL" 31 \
    blk.0.ffn_up.weight+blk.0.ffn_gate.weight 1 16 \
    blk.0.ffn_down.weight 1 16
```

Use maximum clocks for comparisons and monitor thermals. Keep timing separate from profiling. Verify model hashes, launch shapes, kernel names and generated token IDs before interpreting a speedup. A 32K allocation is different from generation behind a 32K prompt. A 32,640-token prompt leaves 128 positions for output.

The full mask tests include 23 ordinary attention cases and nine additional masked cases, including windows at a 32K depth. The cache regression exercises ten CUDA buffer mutation paths with three memory budgets. It needs a 4 GiB device allocation. Run it with the model unloaded.

```bash
build/bin/dense_occupancy 256 222 49152 0
for budget in 0 64 128; do
    GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_SM72_IMMUTABLE_MIB=$budget build/bin/check_cache
done
for scope in full masks; do
    build/bin/gqa_lab time 7 "$scope"
    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
        --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o "gqa-$scope" build/bin/gqa_lab profile 7 "$scope"
done
```

The optional `depths` sweep in `gqa_lab` checks full-history and wrapped masks, branch visibility and padding on both sides of the 32K, 64K and 400K boundaries. It runs a single attention operation at a time with 128 or 129 prompt queries and 16 verification queries. This avoids loading a model. Patterns 4 and 5 share a root and interleave four branches. Pattern 5 wraps the key slots across the end of the allocation. The sliding window counts positions along the selected branch. The double-precision reference walks the ancestors independently of the generated mask. Each case also prints a hash of every output. Use the optional output directory to compare complete matrices across variants. Profile in a separate process after timing.

Use `rates` to measure 2,048-query prompt batches and 16-query verification trees at 4K, 32K, 64K and 128K. Verification uses one additional 256-key allocation unit. The sweep also includes a cold 2,048-token prompt and two circular 2,048-key windows. At 128K the host and device mask copies each occupy 512 MiB. The CPU reference samples query heads before the next case. Only the synchronized GPU calls contribute to the reported times.

Use `build/bin/gqa_lab time 1 uniform` to test the precision of long reductions. The probe sets Q and K to zero and keeps each V channel constant across keys. Every output should equal the corresponding V channel. It checks every component at 16 and 128 queries for ten KV lengths, then repeats both query sizes with a wrapped 2,048-key window at 409,600 slots. These unit-value controls distinguish the number of live keys from the allocated depth. The final four rows test V equal to eight at 409,600 keys to expose overflow in intermediate sums, then alternating positive and negative unit channels at 2,048 keys to check lane signs. A relative L2 error of 0.025 or greater, a maximum absolute error of 0.04 or greater, or any non-finite output causes a nonzero exit after all 26 rows. This synthetic stress test complements the random inputs in `depths`. Use the same environment for a separate `profile 1 uniform` run.

Set `GGML_CUDA_SM72_LONG_WINDOW=1` in a separate process to extend the selected window kernels to 409,600 padded keys. This requires `GGML_CUDA_SM72_GQA=4` and the corresponding prefill or verification window switch. The normal limits are 32,768 keys during prefill and 65,536 during verification. Larger contexts use the regular grouped kernel. The longer specialization budgets up to 12,800 additional shared bytes per block for visibility and mask bits. Test both paths at 131,072 keys and the extra two KV pads used to reserve a 512-token answer.

To try staging keys and values together in the four-query prefill kernel, set `GGML_CUDA_SM72_STAGE_KV=1`. This optional variant loads two independent full tiles into shared memory before the score computation. It keeps one barrier after both loads and one before overwriting the tiles. Total static and dynamic shared storage is 48,224 bytes per block. Compare it to the same window policy with staging disabled. Check the output matrices and the separate profiler capture before comparing latency. This switch leaves the 16-query verifier unchanged.

Use `GGML_CUDA_SM72_VERIFY_STAGE_KV=1` for the corresponding 16-query verifier experiment. The two staging switches are independent.

With `GGML_CUDA_SM72_GQA=4`, try `GGML_CUDA_SM72_PARTIAL_KV=8192` to limit the number of keys in each FP16 value reduction. The limit must be a multiple of 256 from 1,024 through 16,384. It applies only when there are more keys than the limit. The output of each partition carries its own maximum and denominator into the FP32 stream-K reduction. Zero leaves this experiment disabled.

One bounded attention operation requests up to 96 MiB of scratch from its CUDA stream's pool and reuses it across query batches. Unsupported shapes and splits that cannot fit one query tile for every KV head fall back to the existing dispatch. The 96 MiB cap applies to this request only. With CUDA virtual memory management (VMM), the pool maps additional pages as needed and retains them for reuse. The legacy allocator adds about 5% to new allocations and may cache several sizes. Check the backend's VMM setting and measure retained memory after varying context and query lengths before sizing the KV cache.

Add `GGML_CUDA_SM72_SPLIT_MAJOR=1` in a separate process to group neighbouring query tiles by key partition. This changes the scheduling order in the bounded path. Metadata and partial results keep the original tile and split indices, so the FP32 reduction order is unchanged. Compare complete output matrices at the same partition limit before timing the model.

Set `GGML_CUDA_SM72_SKIP_EMPTY_KV=1` to skip K and V reads when every mask entry in a bounded partition is negative infinity. The block writes a zero numerator and row sum for the FP32 merge. Check both empty leading and trailing partitions, wrapped windows, finite biases and partial query tiles.

The bounded path can reuse the K and V tile across eight query rows instead of four. Try `GGML_CUDA_SM72_WIDE_BATCH_KV=1` for batches of at least eight rows, and `GGML_CUDA_SM72_WIDE_VERIFY_KV=1` for the separate 16-row case. The switches use the actual number of queries. The head group stays at 16. Each larger block uses eight warps and combines the values in two strips to stay under the shared-memory limit. Both paths keep the same per-row split and FP32 merge order. Check complete outputs and time both phases separately. Larger blocks can reduce concurrency at shallow depths.

For mixed full and sliding attention, `LLAMA_SWA_CACHE_F16=1` keeps the rolling K and V in FP16 when their requested types are quantized. The default is to follow the ordinary cache arguments for both. To use the [native Muse ggml storage policy](https://github.com/pytorch/executorch/blob/a1430ab3ca05a27b02f90735cb89bc97acd82e18/examples/models/muse-glimmer/README.md#L358-L369), pass `-ctk q4_1 -ctv q4_1 -ctkd f16 -ctvd f16 -fa on` with that switch. Use `LLAMA_ATTN_ROT_DISABLE=1` to test unrotated activations. Check the global, local and draft allocations in the startup log. The separate ExecuTorch `q4_gs32_zpf16` format uses different packing and rounding.

On SM72, set `GGML_CUDA_SM72_GQA=4 GGML_CUDA_SM72_Q4_KV=1` to expand one dense Q4_1 K/V pair per attention call. The existing FP16 kernels reuse these rows across queries, including bounded splits. The CUDA tile path reserves scratch after the output, 1 KiB per padded key for two separate 128-channel KV heads. Expansion uses that reservation when available and falls back to the stream pool for output views or buffers without enough space. Expansion is capped at 512 MiB. Other layouts, types and default settings keep the existing backend dispatch. Check for two conversion launches per applicable layer, or one when K and V share storage. Compare to a run with the same quantized inputs.

The other two `GGML_CUDA_SM72_Q4_KV` modes unpack Q4_1 directly into shared memory. Mode 2 uses packed tile reads for supported window and split kernels. Mode 3 selects them only for 16 queries, with expansion for larger batches. FP16 is still the Tensor Core operand type. These packed reads leave the ordinary tile path’s scratch reservation unused. Unsupported specialized shapes fall back to mode 1 or to the ordinary backend.

With modes 2 and 3, `GGML_CUDA_SM72_Q4_SHORT_KV=2048` also tries packed splits before vector dispatch for 1–15 queries. This switch overrides the query minimum only for this path. It sets the maximum keys per split in multiples of 256 from 1024 to 16384. The input must have at least 2048 padded keys and support at least two splits. Use zero (the default) to disable it. Compare one-row generation, partial verification and full 16-row verification independently, including changed K/V contents on graph replay. Splitting a reduction can change rounding.

For one text-only DFlash2 tree request, `LLAMA_SWA_SHARED_PREFIX=1` allows a unified standard sliding-window cache to reserve one shared window plus a microbatch of temporary rows. Keep context shifting and full SWA storage disabled. The server advances all allocated branch IDs before a pass, including idle branches. This preserves the ability to evict old cells on wraparound. The base cache and the logical sequence count stay unchanged. Do not set this environment variable for independent sequences or other callers that cannot guarantee this shared-prefix lifetime.

Set `XAVIER_GQA_LAB_Q4_1=1` in the lab to prepare K and V with CUDA row stores. The lab checks group scale, minimum and code placement, then uses the decoded cache as input to the CPU reference. Compare full matrices from modes 1 and 2 in separate directories. This tests kernel accuracy for a fixed cache. A comparison to an unquantized model is still needed to measure the effect on generation.

Use the `small` suite for 1, 2, 4, 8, 15 and 16 queries around the first split and up to 128K history. After the timed range the lab replays the same graph with the keys and then the values zeroed separately. Zero keys should produce the same nonzero output across the query heads in each KV group. Zero values should produce zero output. Restoring both caches must reproduce the original output bit for bit. Use the trace to confirm CUDA graph execution and to distinguish last-token paths from full verification steps.

Run the uniform test with and without the limit. The test includes large values, signed channels and short visible windows at high capacity. A passing constant-value test does not bound the error on arbitrary attention distributions. Always compare the random, masked and end-to-end tests too.

```bash
mkdir -p gqa-depths
GGML_CUDA_SM72_GQA=4 GGML_CUDA_SM72_WINDOW=1 GGML_CUDA_SM72_VERIFY_WINDOW=1 \
    build/bin/gqa_lab time 5 depths gqa-depths
GGML_CUDA_SM72_GQA=4 GGML_CUDA_SM72_WINDOW=1 GGML_CUDA_SM72_VERIFY_WINDOW=1 \
    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
        --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o gqa-depths/attention build/bin/gqa_lab profile 1 depths gqa-depths
```

The occupancy utility takes threads per block, registers per thread, static shared bytes and dynamic shared bytes from a recorded kernel. A 2,048-token projection on this system used 222 registers per thread in a 256-thread block. CUDA's allocator reserves 57,344 registers per block out of 65,536 per SM. That caps resident warps at eight out of 64. Multiple independent accumulations can keep Tensor Cores busy at that occupancy. The [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) describes the distinction between occupancy and throughput.

The forward-ported Xavier driver used here faulted when enabling CUPTI hardware range profiling. The results use separate Nsight Systems launch traces and unprofiled server timings. Avoid hardware-counter capture on the affected driver.

### Checking verification projection rates

Run these probes from the repository root on Xavier. Set `NVTX_INCLUDE` to the directory containing `nvtx3/nvToolsExt.h` and `MODEL` to a Glimmer text GGUF with uniform Q4_K blocks. These commands use the shared `libggml-base` from `build/bin`.

```bash
nvcc -O3 --use_fast_math -arch=sm_72 -std=c++17 -Iggml/include -I"$NVTX_INCLUDE" \
    benches/xavier/tile_probe.cu -Lbuild/bin -lggml-base -lcublas -ldl \
    -Xlinker -rpath -Xlinker "$PWD/build/bin" -o tile_probe
./tile_probe time "$MODEL" --cache
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx --sample=none -o weight-cache ./tile_probe profile "$MODEL" --cache
```

[The cache sweep](weight_cache.cuh) varies how each warp loads the packed weight codes. It compares five load policies, L2 prefetches one, two or four blocks ahead and two combined policies. Coefficients and arithmetic stay fixed. Inspect the SASS to see which load policies produce distinct instructions. `read_bytes` counts logical weight table bytes. Actual DRAM traffic depends on cache hits and prefetches.

At layers 8 and 41, the sweep checks the paired up and gate projections with SwiGLU, down, attention query and output projections, and the first 65,536 rows of the vocabulary projection. It reverses trial order on the second sweep. Each of the ten fixtures should report `checked=60` across 4, 7, 13, 15 and 16 input columns, including production controls before and after each sweep. Only the 16-column launches with synthetic activations are timed. Check the `load_` ranges in the separate trace.

### Persistent verification experiment

Run `tile_probe time MODEL --grid` and then `tile_probe profile MODEL --grid` under Nsight Systems with CUDA graph node tracing. This checks a full dense feed-forward block (two input projections, SwiGLU, activation packing and the down projection) on real Q4_K weights. The control replays four kernels in a CUDA graph. The compact control omits per-group sums only for verified full tables. The single-kernel trials keep a fixed set of blocks resident, alternating packing and matrix work through three grid synchronizations.

To reproduce the independent reference, pipe `git show ae995e9:ggml/src/ggml-cuda/mm.cu` to a temporary source file. Pass that file and an unused output path to `make_dense_layout.py`, then compare the generated header to `layout_ref.cuh`. Keep separate rounding of both scaled sums when removing the per-group stores. The SM72 compiler can otherwise contract one multiplication with the following addition.

The probe requires CUDA cooperative launch and limits its grid using the runtime occupancy of each compiled specialization. It checks a signed input, a zero input and the restored signed input with fresh scratch sentinels at 16, 4 and 13 columns. The two sweeps use reversed order and different layers. Only 16 columns are timed. This experiment uses synthetic activations and excludes model routing, cache updates, sampling and CPU work.

Use `--grid-even` in both commands to restrict each grid to the largest resident block count that evenly divides the work at all four stages. The two additional launch bounds try 13 warps per SM in one block or in 13 separate blocks. For the 6656 × 19968 matrices on an eight-SM GPU, 104 active warps divide both 416 and 1248. A smaller grid can also leave some SMs with less work. Check the measured block count and register use for each build.

### Device verification probe

From the repository root, add the Nsight NVTX include directory for named ranges when profiling.

```bash
nvcc -O3 --use_fast_math -arch=sm_72 -std=c++17 -Iinclude -Icommon -Ivendor -Iggml/include \
    -I"$NVTX_INCLUDE" benches/xavier/choice_probe.cu -ldl -o choice_probe
./choice_probe time
nsys profile --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx --sample=none ./choice_probe profile
```

This isolates the boundary after the output projection. Use the host wall times from `time` and the kernel and copy counts from the independent `profile` replay. The host control reads the full scores and returns row IDs before the feature gather. The GPU controls return only pairs of row and token IDs. The cooperative variant uses one grid barrier and the split variant can issue more blocks. The data are synthetic. The timing excludes building the proposal, updating KV membership, serving the tokens and subsequent draft layers.

Changing inputs on captured graphs exercise exact per-row decisions, tie handling after the soft cap, non-finite scores, terminal edges, padding, and out-of-place and in-place feature selection. An invalid selected row requires fallback before any feature write.

Pass `--raw` to both probe commands to time the alternative reduction layouts on already transformed scores. This covers one through 32 rows at six selected widths, with and without 33,280-column feature gathering. The in-place tests restore device state outside the measured interval and the named profile range for each replay. Transposing the partial maxima makes adjacent lanes read adjacent records. A separate variant splits the reduction over two lanes for up to 16 rows.

### Wide top-k selection

```bash
nvcc -O3 -std=c++17 -arch=sm_72 -I"$NVTX_INCLUDE" benches/xavier/topk_probe.cu -ldl -o topk_probe
./topk_probe time
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx --sample=none -o wide-topk ./topk_probe profile
```

[The standalone probe](topk_probe.cu) compares ordered column IDs to a CPU reference for K of 8 and 16. The full run checks tails, concentrated winners, ties, signed zeros, nonfinite bit patterns and both ends of the dispatch range. Expect `verified=602`. The profile replay checks only the 14 timed cases, each with 16 synthetic rows of 202,048 scores. Look for `top_k_peak_groups` followed by `top_k_select_groups`. The opt-in backend uses groups of 128 and 256 threads in the second kernel. Confirm tree membership and generated IDs separately when changing selection order.

### Full Glimmer target pass

[The cooperative probe](mega_probe.cu) requires cooperative launch on SM72 and checks for at least 19 GiB of free device memory before loading the model. Set `TOKEN_IDS` to a text file with 32 to 8,208 whitespace-separated Glimmer token IDs in complete blocks of 16. The probe builds a real FP16 KV history from all but the last block. It then processes the first token of that block and the whole block in separate trials at the same history depth. The supplied tokens are fixed. The measurements exclude prompt processing, drafting, tree acceptance and serving.

```bash
nvcc -O3 --use_fast_math -arch=sm_72 -std=c++17 -Iggml/include -I"$NVTX_INCLUDE" \
    benches/xavier/mega_probe.cu -Lbuild/bin -lggml-base -ldl \
    -Xlinker -rpath -Xlinker "$PWD/build/bin" -o mega_probe
./mega_probe time "$MODEL" "$TOKEN_IDS"
nsys profile --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx --sample=none -o full-target ./mega_probe profile "$MODEL" "$TOKEN_IDS"
```

| Path | Work submitted for each pass |
| --- | --- |
| `graph` | CUDA graph of 524 kernels with a separate grid size for each stage |
| `grid` | Same stages with the cooperative grid size throughout |
| `tuned` | CUDA graph of 681 kernels using the specialized projection kernels |
| `mega3` | One cooperative kernel with 523 grid barriers |

Before timing, compare all four paths at each width. The probe checks scratch, scores, greedy IDs, new KV rows and preservation of earlier and unused KV slots. Changing only the last 15 inputs must leave the first row of scores and the first new row of all 104 KV planes unchanged while affecting later scores. Expect eight `verified` and four `causal` lines. The paths share arithmetic. To compare capped scores against an independent reference, append an unused filename prefix such as `check-` to the time command. It writes `check-1.f32` and `check-16.f32` in row-major order with 202,048 floats per row.

Use `gpu_ms` for the CUDA event median. The host times also include copying the chosen IDs and waiting for the stream. Filter the profile by path, width and iteration in NVTX to separate measured passes from validation and warm-up. Each width also has a diagnostic cooperative pass that prints `stage` rows with width, stage index, first start, last end, mean warp duration and longest warp duration in nanoseconds. The timestamps are relative to the start of that replay. Instrumentation can change register use and grid size.

### Device-fed greedy continuation

The default attention kernel uses FP16 tensor cores across the 16 query heads that share a KV head. It accumulates the softmax statistics and output in FP32. Compile with `-DXAVIER_MEGA_STRIPES=1` for the original scalar loop or 2, 4 or 8 for independent histories in each warp. Compare scores on the same prefixes. Conversion and reduction order can affect logits near a tie.

Use `PROMPT_IDS` for just the prompt in this mode (32 through 8,192 IDs in complete 16-token blocks). The prompt predicts the first ID. Each subsequent forward pass consumes the last choice, advances the position and writes the next ID on the GPU. The benchmark always takes 32 steps, including past any end marker. It excludes tokenization and prompt time.

```bash
./mega_probe roll "$MODEL" "$PROMPT_IDS" continuation
nsys profile --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx --sample=none -o greedy ./mega_probe roll-profile "$MODEL" "$PROMPT_IDS" replay
cmp continuation.ids replay.ids
```

Both optional file prefixes must be unused. The ID files include the initial prediction followed by all 32 steps. A host-controlled loop supplies explicit positions and chooses the maximum score on the CPU. The captured graph and the cooperative kernel must reproduce every score, ID and final KV byte from that loop. They share projection and attention code with the control. Compare to an independent model separately.

* In `bulk` mode the host enqueues all 32 passes, reads 128 bytes and waits once. In `stream` mode it reads each 4-byte ID and waits for it. Both modes feed back the ID internally.
* Four counterbalanced, unprofiled rounds supply the median elapsed time and token rate. Both the stream events and the wall clock include the ID copies. Reset, validation and file I/O are excluded.
* Each NVTX range covers a separate 32-step replay. Expect 21,792 GPU kernels for `tuned` and 32 for `mega3`. Check submission counts and copies separately. A GPU executing a kernel can still be waiting for memory or barriers.

### Projection switches

#### One-row target experiment

To test single-token generation in a fresh process, start with the resident group-32 configuration above and set `GGML_CUDA_SM72_DIRECT_IMMA=1`. Each eligible packed Q4_K matrix uses only the live column of the projection tile. Compatible gate and up pairs share an activation pack and a register-resident result. Short matrices can split the reduction across warps. The one-row path controls these choices independently of the switches for 4–16 rows. It requires SM72, `GGML_CUDA_SM72_DA8=32` and a valid resident table. Other matrices keep their existing dispatch.

`GGML_CUDA_SM72_RESIDENT_VECTOR=1` permits one-row reads from tables that already exist. Set it to `2` to let those reads also request a table. On this direct workload the last layer reduces to one token after attention. Admitting that case brought six additional weights into the packed layout, including the output vocabulary. Check startup conversion time on short requests.

| Resident Q4_K matrices | Direct target | 4,096 input | 8,192 input |
| ---: | --- | ---: | ---: |
| 411 | Vector | 6.05 | 6.07 |
| 411 | One-column IMMA | 6.68 | 6.66 |
| 417 | Vector | 6.14 | 6.09 |
| 417 | One-column IMMA | 6.78 | 6.74 |

Each cell is one unprofiled server result in tok/s with a separate traced replay. The same two coding prompts used Balanced prefill, FP16 KV, a 131,584-token slot, 2,048-row batches, no draft, and greedy output capped at 64 tokens. The server counts 63 timed steps. The one-row IMMA path uses different activation scaling and accumulation from the vector path. Greedy answers first differed at output 54 and 36 respectively. Treat this as a speed experiment pending task validation. The default dispatch is unchanged.

#### Multi-row verification

For narrow projections, `GGML_CUDA_SM72_VERIFY_SPLIT_K=1` distributes the 256-weight blocks among 13 warps and retires their contributions in order. It applies to packed group-32 projections with at most 256 outputs, 13–32 blocks and 4–16 input rows. Each CTA uses 1 KiB of shared memory per block. Verify the `sm72_split_q4` grid has one CTA per 16 outputs.

Use a fresh process for each setting. `GGML_CUDA_SM72_VERIFY_SWIGLU=1` opts into sharing a group-32 activation pack between two resident Q4_K feed-forward projections at 4 to 16 rows. The second projection applies SiLU and multiplies by the first result. Graph eligibility, weight layout and the activation policy still have to match. The toggle is independent of the cuBLASLt prefill setting. Add `GGML_CUDA_SM72_VERIFY_PAIR=1` to keep both projections in registers and write only the final product. A qualifying pair then has one `sm72_dense_pack` and one `sm72_pair_q4` launch. In both modes the global KV cache can independently use FP16 or Q4_1.

Use an Nsight Systems SQLite export with CUDA graph node tracing and an NVTX interval around generation. Substitute the exact interval name. Time the request without tracing first. Check output token IDs and target and draft pass counts against the separate replay.

```sh
python3 benches/xavier/tile_profile.py window.sqlite long_generate
```

The report groups full-table launches by the input and output widths derived from the producer grid and the projection tile. The grid stays fixed for a partial 16-token tile.

Streaming table loads appear under producer `pack_stream`. The default report covers the single 16-column tile. For verification kernels that use additional fragments or a wider grid, pass `--verification` as described in the [verification guide](VERIFICATION.md#reading-a-verification-trace). Register-capped microbenchmarks have their own timing and resource logs.

Use the request log for the live token count and confirm which weight tables are resident at startup. A fused gate row with producer `up` reuses the activation pack of its immediate predecessor. Each input pack is counted once. For a given shape compare the total time across both projections, packing, activation and gaps. The stream-local delay column may overlap other work. Logical GB/s divides the minimum packed weight bytes by kernel duration. A memory clock sweep or counters are needed to establish bandwidth sensitivity.
