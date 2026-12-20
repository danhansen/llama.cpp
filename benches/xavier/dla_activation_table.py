"""Build three additional DLA test cases from a known identity + sigmoid.

Use only local output from dla_activation_build.cpp. This small experiment
requires an exact match to the Xavier compiler's 64 KiB test program.
Only reproduced sample words are changed. No instruction, endpoint,
pointer or file size changes. Other program layouts are deliberately rejected.
"""
import hashlib
import math
from pathlib import Path
import struct
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def symbol_bounds(blob):
    """Read the symbol table shared by our v0.8 and v0.9 test files.

    Field numbers follow the public NVDLA loadable.fbs schema.
    https://github.com/nvdla/sw/blob/79538ba1b52b040a4a4645f630e457fa01839e90/umd/core/src/common/loadable.fbs
    """
    def integer(pos, fmt="I"):
        require(pos >= 0, "negative offset")
        return struct.unpack_from("<" + fmt, blob, pos)[0]

    def field(table, index):
        vt = table - integer(table, "i")
        require(integer(vt, "H") >= 6 + index * 2, "missing field")
        off = integer(vt + 4 + index * 2, "H")
        require(4 <= off < integer(vt + 2, "H"), "bad field")
        return table + off

    def follow(pos):
        return pos + integer(pos)

    def region(table, index):
        ptr = follow(field(table, index))
        start, size = ptr + 4, integer(ptr)
        require(start + size <= len(blob), "out of bounds")
        return start, start + size

    require(blob[4:8] == b"NVDA", "expected a standalone DLA file")
    root = integer(0)
    version = field(root, 0)
    require(blob[version:version+3] in (bytes([0, 8, 0]), bytes([0, 9, 0])), "format")
    table = follow(field(root, 5))
    count = integer(table)
    require(0 < count < 100, "unexpected symbol count")
    symbols = {}
    for i in range(count):
        sym = follow(table + 4 + 4*i)
        lo, hi = region(sym, 0)
        name = blob[lo:hi].decode("ascii")
        require(name not in symbols, "duplicate symbol")
        symbols[name] = region(sym, 5)
    return symbols


def word(y):
    # The FP16 sample is sign-extended to a 32-bit word.
    half, = struct.unpack("<h", struct.pack("<e", y))
    return struct.pack("<i", half)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def variant(blob, activation):
    symbols = symbol_bounds(blob)
    required = {
        "task-0-db": "23ce6f4a1e2a40928ef2a398b495cc4596fd7609ac9123483ac6e7ba78ef640d",
        "task-0-ib": "3ad783da5840e84f1654825f79beaddbd952d42d905fb6e8c87d1af2be3b26e1",
    }
    for name, digest in required.items():
        a, b = symbols[name]
        require(hashlib.sha256(blob[a:b]).hexdigest() == digest, "unknown " + name)
    lo, hi = symbols["task-0-db"]
    require(all(end <= lo or start >= hi for name, (start, end) in symbols.items()
                if name != "task-0-db"), "overlapping symbols")
    table = blob[lo:hi]
    updated = bytearray(blob)
    for block in range(4):
        grid = [(block*64 + j - 128)/8 for j in range(64)]
        expected = b"".join(word(sigmoid(x)) for x in grid)
        off = 3584 + 512 * block
        require(table[off:off+256] == expected, "unexpected sigmoid grid")
        replacement = b"".join(word(min(1, max(-1, activation(x)/8))) for x in grid)
        updated[lo+off:lo+off+256] = replacement
    require(len(updated) == len(blob) and symbol_bounds(updated) == symbols, "layout changed")
    return bytes(updated)


def generate(root):
    data = (root / "sigmoid-65536.dla").read_bytes()
    ops = {
        "gelu": lambda x: 0.5*x * math.erfc(-x/math.sqrt(2)),
        "silu1": lambda x: x * sigmoid(x),
        "quick": lambda x: x * sigmoid(1.702*x),
    }
    for tag, op in ops.items():
        path = root / (tag + "-65536.dla")
        encoded = variant(data, op)
        if path.exists():
            require(path.read_bytes() == encoded, "stale " + path.name)
        else:
            with path.open("xb") as stream:
                stream.write(encoded)
        print(hashlib.sha256(encoded).hexdigest(), path)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
