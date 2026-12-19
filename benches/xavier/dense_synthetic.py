"""Create small synthetic Q4_K matrices to exercise nonuniform sub-blocks and tile tails.

The GGUF contains raw tensors for dense_lab only. It is not a language model.
"""
import argparse
from pathlib import Path
import random
import struct


def group(rng, index, row, kind):
    # Include negative block multipliers, zero scales, large coefficients, and
    # one odd row in a 16-row tile that would otherwise have shared scales.
    shared = kind == "shared" or (kind == "mixed" and (index % 2 == 0 or row % 16 != 9))
    if shared:
        a = [1]*8
        m = [rng.randrange(64)]*8
        d = rng.uniform(.00025, .003)
        off = d/4
    else:
        a = [rng.randrange(64) for _ in range(8)]
        m = [rng.randrange(64) for _ in range(8)]
        d = rng.uniform(.00002, .00008)
        off = d*7
        if row%5 == 0:
            a[0], a[7], m[2], m[5] = 0, 63, 63, 0
        if row%7 == 0:
            d = -d
    if row%17 == 4 and index%3 == 0:
        d = off = 0
    u = bytes(a[i] | (a[i+4]>>4)<<6 for i in range(4))
    v = bytes(m[i] | (m[i+4]>>4)<<6 for i in range(4))
    w = bytes((a[i]&15) | (m[i]&15)<<4 for i in range(4,8))
    return struct.pack("<ee", d, off) + u + v + w + rng.randbytes(128)


def write(path):
    rng = random.Random(72)
    tensors = [
        ("tail", 768, 144, "mixed"),
        ("tiny", 256, 16, "varied"),
        ("varied", 1280, 256, "varied"),
        ("mixed", 4096, 512, "mixed"),
        ("shared", 2048, 384, "shared"),
        ("wide_tail", 768, 1104, "mixed"),
        ("wide_varied", 1280, 2048, "varied"),
        ("wide_shared", 2048, 1344, "shared"),
    ]
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
    data = bytearray()
    for name, k, m, kind in tensors:
        header += struct.pack("<Q", len(name)) + name.encode()
        header += struct.pack("<IQQIQ", 2, k, m, 12, len(data))
        for row in range(m):
            for i in range(k//256):
                data += group(rng, i, row, kind)
        data += bytes(-len(data) % 32)
    with path.open("xb") as f:
        f.write(header)
        f.write(bytes(-len(header) % 32))
        f.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    write(p.parse_args().output)
