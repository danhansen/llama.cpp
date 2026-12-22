"""Compare Glimmer text geometry, tokenizer and embedded chat template before scoring."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_glimmer_text import validate_metadata
from check_glimmer_int4 import logical_shape


def digest(field):
    """Hash the on-disk GGUF field, including the string lengths and element types."""
    h = hashlib.sha256()
    for part in field.parts:
        h.update(part.tobytes())
    return h.digest()


def inspect(reader, cfg):
    validate_metadata(reader, cfg)
    # llama.cpp's BPE reader initializes add_eos to false. Meta writes it
    # explicitly, whereas other packages can omit the false flag.
    explicit = reader.get_field("tokenizer.ggml.add_eos_token")
    if explicit is not None and explicit.contents() is not False:
        raise ValueError("unexpected automatic EOS")
    fields = {k: digest(v) for k, v in reader.fields.items()
              if k.startswith("tokenizer.") and k != "tokenizer.ggml.add_eos_token"}
    for k in ("chat_template", "ggml.tokens", "ggml.merges", "ggml.token_type",
              "ggml.model", "ggml.pre", "ggml.add_bos_token", "ggml.bos_token_id", "ggml.eos_token_id"):
        if "tokenizer." + k not in fields:
            raise ValueError("missing tokenizer field " + k)
    shapes = {t.name: logical_shape(t) for t in reader.tensors}
    if len(shapes) != len(reader.tensors):
        raise ValueError("duplicate tensor names")
    return fields, shapes


def compare(left, right):
    for a, b in zip(left, right, strict=True):
        if a != b:
            changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            raise ValueError("incompatible inputs: " + ", ".join(changed[:8]))


def run(packed, paths):
    import gguf
    cfg = json.loads((packed / "config.json").read_text())["text_config"]
    if len(paths) < 2:
        raise ValueError("expected at least two GGUFs")
    # Only retain the digests and shapes. Each GGUF reader can have a large token table.
    ref = inspect(gguf.GGUFReader(paths[0]), cfg)
    for path in paths[1:]:
        compare(ref, inspect(gguf.GGUFReader(path), cfg))
    print(len(paths), "packages matched on", len(ref[0]), "tokenizer fields plus effective EOS and",
          len(ref[1]), "tensor shapes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.packed, args.models)
