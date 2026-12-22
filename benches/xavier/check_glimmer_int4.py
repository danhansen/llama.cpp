"""Audit sampled Q4_K blocks against Muse Glimmer's trained INT4 tensors.

Run with PYTHONPATH=gguf-py. Requires NumPy and the GGUF Python dependencies.
The two files are read-only. Only aggregate counts and errors go to stdout.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np


# GGUF name, HF prefix, number of rotary heads to interleave.
LAYERS = "model.language_model.layers."
SAMPLES = (
    ("output", "lm_head", 0),
    ("token_embd", "model.language_model.embed_tokens", 0),
    ("blk.0.attn_q", LAYERS+"0.self_attn.q_proj", 32),
    ("blk.22.ffn_down", LAYERS+"22.mlp.down_proj", 0),
    ("blk.51.ffn_gate", LAYERS+"51.mlp.gate_proj", 0),
    ("blk.3.attn_gate", LAYERS+"3.self_attn.gate_proj", 0),
    ("blk.44.ffn_up", LAYERS+"44.mlp.up_proj", 0),
    ("blk.35.attn_v", LAYERS+"35.self_attn.v_proj", 0),
)


def logical_shape(tensor):
    """GGML implicitly pads slow axes with ones. Some writers store all four."""
    shape = tuple(map(int, tensor.shape))
    if not 1 <= len(shape) <= 4 or min(shape) < 1:
        raise ValueError("invalid GGUF shape")
    while len(shape) > 1 and shape[-1] == 1:
        shape = shape[:-1]
    return shape


def trained_blocks(packed, scales, offsets, heads, count, start=0):
    if packed.ndim != 2 or scales.ndim != 2 or offsets.shape != scales.shape:
        raise ValueError("invalid source dimensions")
    rows, width = scales.shape
    if (rows, width*128) != packed.shape or start < 0 or not 0 < count <= scales.size-start:
        raise ValueError("inconsistent source packing or sample size")
    if packed.dtype != np.uint8 or scales.dtype != np.dtype("<f2") or offsets.dtype != scales.dtype:
        raise ValueError("expected U8 codes and two F16 coefficient tables")
    row, group = np.divmod(np.arange(start, start+count), width)
    if heads:
        # HF pairs rows separated by half a head. GGUF interleaves them.
        if heads < 1 or rows % (heads*2):
            raise ValueError("unpaired rotary rows")
        half = rows//(heads*2)
        row = row//(2*half)*(2*half) + row%2*half + row//2%half
    pairs = packed.reshape(rows, width, 128)[row, group, :]
    codes = np.stack((pairs & 15, pairs >> 4), axis=-1).reshape(count, 256)
    return codes, scales[row, group, None].astype(np.float64), offsets[row, group, None].astype(np.float64)


def unpack_gguf(raw):
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 144:
        raise ValueError("expected whole Q4_K blocks")
    coeff = raw[:, 4:16]
    gains = np.column_stack((coeff[:, :4] & 63, (coeff[:, 8:] & 15) | ((coeff[:, :4] >> 6) << 4)))
    mins = np.column_stack((coeff[:, 4:8] & 63, (coeff[:, 8:] >> 4) | ((coeff[:, 4:8] >> 6) << 4)))
    d = raw[:, :2].view("<f2").astype(np.float64)*gains
    m = raw[:, 2:4].view("<f2").astype(np.float64)*mins
    packed = raw[:, 16:].reshape(-1, 4, 32)
    q = np.stack((packed & 15, packed >> 4), axis=2).reshape(-1, 8, 32)
    return q, d, m


def bf16(x):
    # Finite data only. Resolve ties toward the even high half.
    f = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((f+0x7fff+((f >> 16) & 1)) >> 16).astype("<u2")


def measure(source, raw):
    q, d, z = source
    codes, scale, minimum = unpack_gguf(raw)
    count = raw.shape[0]
    if not count or q.shape != (count, 256) or d.shape != (count, 1) or z.shape != (count, 1):
        raise ValueError("incompatible block counts")
    want = ((q+z)*d).ravel()
    got = (codes*scale[:, :, None]-minimum[:, :, None]).ravel()
    if not (np.isfinite(want).all() and np.isfinite(got).all() and (d>0).all()):
        raise ValueError("invalid sample")
    # The additive constant is a product of a half and a 6-bit integer.
    # Enumerate the nearest half for all nonzero choices and include zero.
    coeff = np.arange(1, 64)
    target = -d*z
    # The product of two finite source halves can exceed the half range.
    # Infinity would discard a valid endpoint, including for multiplier 63.
    limit = float(np.finfo(np.float16).max)
    nearest = np.clip(target/coeff, -limit, limit).astype("<f2").astype(np.float64)
    errors = np.abs(nearest*coeff-target)
    best = np.minimum(np.abs(target[:, 0]), errors.min(axis=1))
    return dict(blocks=count, codes=q.size,
                code_differences=np.count_nonzero(q != codes.reshape(count, 256)),
                scale_differences=np.count_nonzero(scale != d),
                suboptimal_offsets=np.count_nonzero(np.abs(minimum-target) > best[:, None]),
                bf16_differences=np.count_nonzero(bf16(want) != bf16(got)),
                squared_error=np.sum((want-got)**2), squared_norm=np.sum(want**2))


def summarize(stats):
    data = dict(stats)
    norm = data.pop("squared_norm")
    if not norm > 0:
        raise ValueError("empty sample")
    data["relative_rms_pct"] = round(100*math.sqrt(data.pop("squared_error")/norm), 7)
    return data


def compare(source, raw):
    return summarize(measure(source, raw))


def tensor_index(root):
    # Read the shards in place. Slow storage and split coefficient tables
    # need only the sample pages. No framework or model code is executed.
    index = {}
    for path in sorted(root.glob("model-*.safetensors")):
        size = path.stat().st_size
        with path.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            start = 8+length
            if start > size or length > 100_000_000:
                raise ValueError("invalid header size")
            fields = json.loads(f.read(length))
        for name, spec in fields.items():
            if name == "__metadata__" or not name.endswith((".weight_packed", ".weight_scale", ".weight_offset",
                                                            ".weight")):
                continue
            if name in index:
                raise ValueError("duplicate source tensor "+name)
            index[name] = (path, start, size, spec)

    def get(name):
        path, start, size, spec = index[name]
        shape = spec["shape"]
        a, b = spec["data_offsets"]
        rank = 1 if name.endswith(".weight") else 2
        expected = "BF16" if rank == 1 else "U8" if name.endswith("_packed") else "F16"
        dtype = np.dtype({"F16":"<f2", "U8":"u1", "BF16":"<u2"}[expected])
        if not (spec["dtype"] == expected and 0 <= a < b <= size-start and len(shape)==rank and min(shape)>0 and
                math.prod(shape)*dtype.itemsize == b-a):
            raise ValueError("invalid tensor extent "+name)
        return np.memmap(path, mode="r", offset=start+a, dtype=dtype, shape=tuple(shape))
    return get


def run(root, path, count):
    import gguf
    source = tensor_index(root)
    reader = gguf.GGUFReader(path, mode="r")
    tensors = {t.name:t for t in reader.tensors}
    for name, module, heads in SAMPLES:
        t = tensors[name+".weight"]
        raw = source(module+".weight_packed")
        if t.tensor_type != gguf.GGMLQuantizationType.Q4_K or logical_shape(t) != (raw.shape[1]*2, raw.shape[0]):
            raise ValueError("incompatible target tensor "+name)
        sample = trained_blocks(raw, source(module+".weight_scale"), source(module+".weight_offset"), heads, count)
        data = t.data.reshape(-1, 144)[:count]
        scores = compare(sample, data)
        q, d, m = unpack_gguf(data)
        manual = (q*d[:, :, None]-m[:, :, None]).astype(np.float32)
        reference = gguf.dequantize(data, t.tensor_type)
        if not np.array_equal(manual.ravel(), reference.ravel()):
            raise ValueError("Q4_K decoder mismatch "+name)
        yield dict(tensor=name, **scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packed", type=Path, help="directory with Meta INT4 safetensors")
    ap.add_argument("gguf", type=Path, help="Glimmer 1.5 Q4_K text GGUF")
    ap.add_argument("--blocks", type=int, default=1280, help="prefix blocks per matrix")
    args = ap.parse_args()
    if not 1 <= args.blocks <= 16384:
        ap.error("sample between 1 and 16384 blocks")
    rows = list(run(args.packed, args.gguf, args.blocks))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
