"""Compare every text tensor of a Glimmer 1.5 Q4_K GGUF with Meta's packed INT4.

Requires the three language model shards, config.json and a complete GGUF.
The two decoders use different layouts. No third-party model code is loaded.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

from check_glimmer_int4 import LAYERS, bf16, logical_shape, measure, summarize, tensor_index, trained_blocks, unpack_gguf


def schema(cfg):
    """Return (GGUF name, source, rotary heads, optional norm transform) in model order."""
    yield "token_embd", "model.language_model.embed_tokens", 0, None
    yield "output", "lm_head", 0, None
    yield "output_norm", "model.language_model.norm", 0, 0
    for i in range(cfg["num_hidden_layers"]):
        layer = f"{LAYERS}{i}."
        gg = f"blk.{i}."
        for short, hf, heads in (
                ("attn_q", "self_attn.q_proj", cfg["num_attention_heads"]),
                ("attn_k", "self_attn.k_proj", cfg["num_key_value_heads"]),
                ("attn_v", "self_attn.v_proj", 0),
                ("attn_output", "self_attn.o_proj", 0),
                ("attn_gate", "self_attn.gate_proj", 0),
                ("ffn_gate", "mlp.gate_proj", 0),
                ("ffn_up", "mlp.up_proj", 0),
                ("ffn_down", "mlp.down_proj", 0)):
            yield gg+short, layer+hf, heads, None
        for short, hf in (("attn_norm", "input_layernorm"),
                          ("post_attention_norm", "post_attention_layernorm"),
                          ("ffn_norm", "pre_feedforward_layernorm"),
                          ("post_ffw_norm", "post_feedforward_layernorm")):
            yield gg+short, layer+hf, 0, 1
        yield gg+"attn_q_norm", None, 0, cfg["qk_scale_factor"]
        yield gg+"attn_k_norm", None, 0, 1


def validate_metadata(reader, cfg):
    def get(key, default=None):
        field = reader.get_field("muse-glimmer."+key)
        return field.contents() if field is not None else default

    swa = [x == "sliding_attention" for x in cfg["layer_types"]]
    if (len(swa) != cfg["num_hidden_layers"] or
            get("attention.sliding_window_pattern") != swa or
            get("attention.sliding_window") != cfg["sliding_window"]):
        raise ValueError("attention pattern mismatch")
    base = get("rope.freq_base_swa", get("rope.freq_base"))
    rotary = get("rope.dimension_count", get("attention.key_length"))
    if [base if flag else 0 for flag in swa] != cfg["layer_rope_theta"] or rotary != cfg["head_dim"]:
        raise ValueError("rotary geometry mismatch")
    # The loader inherits the global widths before applying any SWA
    # overrides. Glimmer uses RoPE on precisely those sliding layers.
    if any(swa):
        for key, default in (("rope.dimension_count_swa", rotary),
                             ("attention.key_length_swa", get("attention.key_length")),
                             ("attention.value_length_swa", get("attention.value_length"))):
            if get(key, default) != cfg["head_dim"]:
                raise ValueError("metadata mismatch "+key)
    for field, source in (("block_count", "num_hidden_layers"), ("embedding_length", "hidden_size"),
                          ("attention.head_count", "num_attention_heads"), ("attention.head_count_kv", "num_key_value_heads"),
                          ("attention.key_length", "head_dim"), ("attention.value_length", "head_dim"),
                          ("feed_forward_length", "intermediate_size"), ("logit_scale", "output_multiplier"),
                          ("final_logit_softcapping", "final_logit_softcapping"),
                          ("attention.layer_norm_rms_epsilon", "rms_norm_eps")):
        if get(field) != float(np.float32(cfg[source])):
            raise ValueError("metadata mismatch "+field)
    if cfg["post_norm_eps"] != 1e-8 or len(reader.get_field("tokenizer.ggml.tokens").data) != cfg["vocab_size"]:
        raise ValueError("post-normalization epsilon or vocabulary size mismatch")


def reference_norm(get, module, transform, cfg):
    if module is None:
        return np.full(cfg["head_dim"], transform, dtype="<f4")
    data = get(module+".weight")
    if data.shape != (cfg["hidden_size"],) or data.dtype != np.dtype("<u2"):
        raise ValueError("expected a BF16 normalization vector")
    return (data.astype("<u4") << 16).view("<f4") + np.float32(transform)


def audit_matrix(tensor, get, module, heads, chunk):
    import gguf
    codes = get(module+".weight_packed")
    scales = get(module+".weight_scale")
    offsets = get(module+".weight_offset")
    if (tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K or
            logical_shape(tensor) != (codes.shape[1]*2, codes.shape[0])):
        raise ValueError("incompatible target tensor "+tensor.name)
    data = tensor.data.reshape(-1, 144)
    if len(data) != scales.size:
        raise ValueError("incomplete Q4_K data "+tensor.name)
    stats = Counter()
    for start in range(0, len(data), chunk):
        part = data[start:start+chunk]
        trained = trained_blocks(codes, scales, offsets, heads, len(part), start)
        stats.update(measure(trained, part))
        # Independently cross-check both ends of each GGUF matrix.
        if start == 0 or start+len(part) == len(data):
            q, d, m = unpack_gguf(part)
            manual = (q*d[:, :, None]-m[:, :, None]).astype(np.float32)
            if not np.array_equal(manual.ravel(), gguf.dequantize(part, tensor.tensor_type).ravel()):
                raise ValueError("decoder mismatch "+tensor.name)
    return summarize(stats)


FIELDS = ("tensor", "kind", "weights", "blocks", "code_differences", "scale_differences",
          "suboptimal_offsets", "bf16_differences", "relative_rms_pct", "norm_differences", "max_norm_error")


def scan(root, gguf_path, chunk=2048, workers=1):
    import gguf
    cfg = json.loads((root/"config.json").read_text())["text_config"]
    reader = gguf.GGUFReader(gguf_path, mode="r")
    validate_metadata(reader, cfg)
    tensors = {t.name: t for t in reader.tensors}
    sources = list(schema(cfg))
    if len(reader.tensors) != len(sources) or set(tensors) != {s[0]+".weight" for s in sources}:
        raise ValueError("unexpected tensor names or count")
    get = tensor_index(root)

    def check(entry):
        name, module, heads, transform = entry
        tensor = tensors[name+".weight"]
        if transform is None:
            stats = audit_matrix(tensor, get, module, heads, chunk)
            return dict(tensor=name, kind="Q4_K", weights=stats.pop("codes"), **stats)
        ref = reference_norm(get, module, transform, cfg)
        value = tensor.data.ravel()
        if (tensor.tensor_type != gguf.GGMLQuantizationType.F32 or logical_shape(tensor) != ref.shape or value.shape != ref.shape or
                not np.isfinite(value).all() or not np.isfinite(ref).all()):
            raise ValueError("invalid norm "+name)
        return dict(tensor=name, kind="F32", weights=value.size, norm_differences=np.count_nonzero(value != ref),
                    bf16_differences=np.count_nonzero(bf16(value) != bf16(ref)),
                    max_norm_error=float(np.max(np.abs(value-ref))))

    if not 1 <= workers <= 8 or not 1 <= chunk <= 8192:
        raise ValueError("expected 1 to 8 workers and 1 to 8192 blocks per slice")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(check, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=2048)
    args = parser.parse_args()
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in scan(args.packed, args.gguf, args.chunk, args.workers):
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
