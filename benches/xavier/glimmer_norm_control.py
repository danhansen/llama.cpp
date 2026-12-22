"""Isolate the centered RMSNorm addition in a separate Glimmer 1.5 text GGUF.

No model code is imported. The input is read-only. Without --write this only
reports aggregate differences. The optional output must not already exist.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from audit_glimmer_text import reference_norm, schema, validate_metadata
from check_glimmer_int4 import bf16, logical_shape, tensor_index

META_Q4 = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"


def expanded_bf16(x):
    return (bf16(x).astype("<u4") << 16).view("<f4")


def replacements(packed, source):
    """Visit the four shifted norms in each layer. Never touch final or Q/K norms."""
    import gguf
    cfg = json.loads((packed / "config.json").read_text())["text_config"]
    get = tensor_index(packed)
    reader = gguf.GGUFReader(source)
    validate_metadata(reader, cfg)
    tensors = {t.name: t for t in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise ValueError("duplicate tensor names")
    for name, module, _, shift in schema(cfg):
        if module is None or shift != 1:
            continue
        t = tensors[name + ".weight"]
        ref = reference_norm(get, module, shift, cfg)
        actual = t.data.ravel()
        if (t.tensor_type != gguf.GGMLQuantizationType.F32 or logical_shape(t) != ref.shape or
                ref.nbytes != t.n_bytes or not np.isfinite(actual).all() or not np.isfinite(ref).all()):
            raise ValueError("invalid norm " + name)
        yield int(t.data_offset), actual.copy(), ref


def summarize(rows):
    stored = np.concatenate([x for _, x, _ in rows])
    shifted = np.concatenate([y for _, _, y in rows])
    delta = stored.astype(np.float64) - shifted
    energy = np.linalg.norm(shifted.astype(np.float64))
    if not energy > 0:
        raise ValueError("empty reference")
    return dict(vectors=len(rows), elements=len(stored),
                differ_fp32=int(np.count_nonzero(stored != shifted)),
                differ_bf16=int(np.count_nonzero(stored != expanded_bf16(shifted))),
                max_abs=float(np.abs(delta).max()),
                relative_rms_pct=float(100 * np.linalg.norm(delta) / energy))


def write_control(source, dest, rows, expected_sha):
    """Stream unmodified bytes around exact F32 ranges, publishing only after validation."""
    sha_in, sha_out = hashlib.sha256(), hashlib.sha256()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with source.open("rb") as src, tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        size = os.fstat(src.fileno()).st_size

        def transfer(stop):
            if not src.tell() <= stop <= size:
                raise ValueError("overlapping or invalid norm range")
            while src.tell() < stop:
                block = src.read(min(4 << 20, stop - src.tell()))
                if not block:
                    raise ValueError("truncated file")
                sha_in.update(block)
                sha_out.update(block)
                tmp.write(block)

        for offset, before, after in sorted(rows, key=lambda r: r[0]):
            transfer(offset)
            if before.dtype != np.dtype("<f4") or before.dtype != after.dtype or before.shape != after.shape:
                raise ValueError("incompatible norm arrays")
            old, new = before.tobytes(), after.tobytes()
            if src.read(len(old)) != old:
                raise ValueError("source norm does not match")
            sha_in.update(old)
            sha_out.update(new)
            tmp.write(new)
        transfer(size)
        if src.read(1) or tmp.tell() != size or sha_in.hexdigest() != expected_sha:
            raise ValueError("unexpected source file")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, dest)
    return sha_out.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    rows = list(replacements(args.packed, args.source))
    result = summarize(rows)
    if result["vectors"] != 208 or result["elements"] != 1384448:
        raise ValueError("unexpected centered norm count")
    print(json.dumps(result, sort_keys=True), flush=True)
    if args.write:
        if result["differ_bf16"] or not result["differ_fp32"]:
            raise ValueError("expected a BF16-rounded centered norm source")
        print("FP32-centered derivative", write_control(args.source, args.write, rows, META_Q4))


if __name__ == "__main__":
    main()
