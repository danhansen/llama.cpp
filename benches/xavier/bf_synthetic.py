"""Make synthetic BF16 projection matrices for dense_lab. No model weights required."""
import argparse
from pathlib import Path
import random
import struct


def write(path):
    rng = random.Random(72)
    # Test one or more outliers in each 8-row tile, with a mix of
    # positive and negative values. Include zeros and tiny BF16 numbers.
    cases = [
        ("normal", 1024, 256, 0.0),
        ("boundary", 1024, 256, 0.99609375),
        ("scaled", 1024, 256, 1.0),
        ("large", 1024, 256, 131072.0),
        ("expand", 256, 512, 8.0),
        ("misfit", 768, 80, 0.0),
        ("short", 640, 160, 0.0),
        ("uneven", 768, 192, 0.0),
    ]
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(cases), 0))
    data = bytearray()
    for name, k, m, spike in cases:
        header += struct.pack("<Q", len(name)) + name.encode()
        header += struct.pack("<IQQIQ", 2, k, m, 30, len(data))
        for row in range(m):
            for i in range(k):
                value = rng.uniform(-.12, .12)
                if i == 31:
                    value = 0.0
                if i == 61:
                    value = 2.0**-32
                if spike and i in (52, k-1) and row%8 == 5:
                    value = spike if i == 52 else -spike
                data += struct.pack("<f", value)[2:]
        data += bytes(-len(data) % 32)
    with path.open("xb") as f:
        f.write(header)
        f.write(bytes(-len(header) % 32))
        f.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    write(p.parse_args().output)
