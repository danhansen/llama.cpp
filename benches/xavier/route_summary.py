#!/usr/bin/env python3
"""Summarize the fused Qwen4 routing CSV and optional matching candidate."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import re
import sys


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_file(path):
    data = {}
    experts = [f"x{i}" for i in range(256)]
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == ["prompt", "position", "batch", "layer", "rows", "id_hash"] + experts,
              f"unexpected header in {path}")
        for row in reader:
            n, pos, batch, layer, count = (int(row[k]) for k in ("prompt", "position", "batch", "layer", "rows"))
            key = n, pos, layer
            check(0 < n <= 32768 and pos in range(0, n, 2048) and batch == min(2048, n-pos),
                  f"invalid chunk at {key}")
            check(0 <= layer <= 39 and (layer < 39 or pos + batch == n), f"layer at {key}")
            check(count == (1 if layer == 39 else batch), f"row count at {key}")
            check(key not in data and None not in row and re.fullmatch(r"[0-9a-f]{16}", row["id_hash"]), f"duplicate or invalid row at {key}")
            hist = tuple(int(row[k]) for k in experts)
            check(sum(hist) == count*8 and min(hist) >= 0 and max(hist) <= count, f"invalid expert count at {key}")
            data[key] = hist, row["id_hash"]
    check(data, f"no routing records in {path}")
    expected = {(n, pos, layer) for n in {k[0] for k in data} for pos in range(0, n, 2048)
                for layer in range(39 + int(pos + 2048 >= n))}
    check(set(data) == expected, f"incomplete layer coverage in {path}")
    return data


def summarize(data, n):
    histograms = [v[0] for k, v in data.items() if k[0] == n and k[2] < 39]
    counts = sorted(t for h in histograms for t in h)
    check(sum(counts) == n*8*39, "assignment total")
    rounded = Counter((v+7)//8*8 for v in (x % 32 for x in counts) if v)
    wide = sum(x//32 for x in counts) + rounded[24] + rounded[32]
    narrow = rounded[8] + rounded[16]
    used = sum(counts)
    tiled = 16*narrow + 32*wide
    top = sum(sum(sorted(h)[-8:]) for h in histograms)
    return dict(tokens=n, layers=len(histograms), mean=round(used/len(counts), 4),
                median=counts[(len(counts)-1)//2], p90=counts[(9*len(counts)-1)//10],
                peak=counts[-1], busiest_eight_pct=round(100*top/used, 2),
                fill_pct=round(100*used/tiled, 2), tiles16=narrow, tiles32=wide,
                tails_1_to_8=rounded[8], tails_17_to_24=rounded[24],
                removable_columns_pct=round(800*(rounded[8]+rounded[24])/tiled, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    data = read_file(args.capture)
    if args.candidate:
        other = read_file(args.candidate)
        check(data == other, "different expert count vectors, ordered ID hashes or coverage")
        print(f"Matched {len(data)} routing records", file=sys.stderr)
    records = [summarize(data, n) for n in sorted({k[0] for k in data})]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
