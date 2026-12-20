"""Summarize the independent round-trip timing run. Expect one raw CSV per file."""
import argparse
import csv
import math
import statistics
from collections import defaultdict

def summarize(source):
    cases = defaultdict(list)
    for row in csv.DictReader(source):
        if int(row["errors"]) or not 0 < float(row["enqueue_us"]) <= float(row["wall_us"]):
            raise ValueError(f"failed run {row['tag']}")
        cases[row["tag"]].append(row)
    if not cases:
        raise ValueError("no timing samples")
    for tag, samples in cases.items():
        row = samples[0]
        fields = ["storage", "mode", "bytes", "layers", "sram_kib", "cores", "slots", "batch"]
        if not all(int(r["trial"]) == i and all(r[k] == row[k] for k in fields)
                   for i, r in enumerate(samples)):
            raise ValueError(f"inconsistent samples in {tag}")
        values = sorted(float(r["wall_us"]) for r in samples)
        med = statistics.median(values)
        moved = 2 * int(row["cores"]) * int(row["bytes"])
        if row["mode"] in ("gpu", "noop"):
            moved = 0
        yield dict(tag=tag, **{key: row[key] for key in fields}, trials=len(values),
                   median_us=round(med, 3), p95_us=round(values[math.ceil(.95 * len(values))-1], 3),
                   mad_us=round(statistics.median(abs(x-med) for x in values), 3),
                   logical_GB_per_s=round(moved / med / 1000, 3))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=argparse.FileType("r"))
    args = parser.parse_args()
    data = list(summarize(args.samples))
    import sys
    dest = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
    dest.writeheader()
    dest.writerows(data)

if __name__ == "__main__":
    main()
