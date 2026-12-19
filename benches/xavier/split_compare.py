"""Check expert_split on one device and estimate ideal overlap of the two halves.

The slower half sets the critical path in each layer. Transport, partitioning,
synchronization between boards and output gathering are excluded.
"""
import argparse
import csv
import math
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import mean

from route_compare import FORMATS, PREFILL, check, check_replay, read_timing


def methods(n):
    return ("stripe", "greedy", "slots") + (("packed", "tokens") if n in PREFILL else ())


def validate(path, control):
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    keyed = {}
    for r in data:
        n, layer, side, turn = (int(r[k]) for k in ("n", "layer", "side", "pass"))
        method = r["method"]
        ref = f"l{layer}n{n}"
        name = f"{ref}_{method}{side}p{turn}"
        check(name not in keyed and r["case"] == name, name + " label")
        check((r["gate"], r["down"]) == FORMATS[layer][:2], name + " format")
        check(0 < float(r["median_us"]) <= float(r["p90_us"]) < math.inf, name + " timing")
        check(0 <= float(r["rel_l2"]) < 1e-5, name + " reconstruction error")
        for k in ("mask_hash", "id_hash", "output_hash"):
            check(re.fullmatch("[0-9a-f]{16}", r[k]), name + " hash")
        rows = n // 2 if method == "tokens" else n
        routes = 4 if method == "packed" else 8
        check((int(r["rows"]), int(r["routes"])) == (rows, routes), name + " sizes")
        live, active, inputs = (int(r[k]) for k in ("live", "active", "inputs"))
        check(0 <= inputs <= rows and inputs <= live <= inputs * routes and
              0 <= active <= min(256, live), name + " routing")
        if method == "full":
            check(r["mask_hash"] == r["id_hash"] and live == n * 8, name + " full routes")
            if control:
                check(all(r[k] == control[ref][k] for k in ("id_hash", "output_hash", "active")), name + " control")
        elif method in ("greedy", "stripe"):
            check(active <= 128, name + " expert count")
        else:
            check(live == 4 * n, name + " half of assignments")
        keyed[name] = r
    expected = set()
    for layer in FORMATS:
        for n in (1, 3, *PREFILL):
            ref = f"l{layer}n{n}"
            for method in ("full", *methods(n)):
                for side in range(1 if method == "full" else 2):
                    names = [f"{ref}_{method}{side}p{p}" for p in (0, 1)]
                    expected.update(names)
                    a, b = [keyed[name] for name in names]
                    check(a["id_hash"] == keyed[ref + "_full0p0"]["id_hash"] and
                          list(a.values())[6:-2] == list(b.values())[6:-2], ref + " reversed pass")
                if method != "full":
                    pair = [keyed[f"{ref}_{method}{s}p0"] for s in (0, 1)]
                    check(sum(int(z["live"]) for z in pair) == 8 * n, ref + " assignment count")
    check(keyed.keys() == expected, "test coverage")
    return keyed


def report(data):
    def duration(layer, n, method, side):
        return mean(float(data[f"l{layer}n{n}_{method}{side}p{p}"]["median_us"]) for p in (0, 1))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("n", "method", "one_device_us", "slower_side_us", "ideal_speedup"))
    for n in (1, 3, *PREFILL):
        for method in methods(n):
            total = critical = 0.
            for layer, (_, _, count) in FORMATS.items():
                weight = count + int(layer == 34 and n < 32)
                total += weight * duration(layer, n, "full", 0)
                critical += weight * max(duration(layer, n, method, s) for s in (0, 1))
            writer.writerow((n, method, f"{total:.3f}", f"{critical:.3f}", f"{total / critical:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("replay_log", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--chain", type=Path, help="control CSV from chain_lab with the same weights and inputs")
    args = parser.parse_args()
    data = validate(args.timing, read_timing(args.chain) if args.chain else None)
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        total, graphs = check_replay(data, args.replay_log, db)
    changes = sum(int(r["changed"]) for r in data.values())
    print(f"{len(data)} cases, {total} launches, {graphs} graph nodes, {changes} bit changes", file=sys.stderr)
    report(data)


if __name__ == "__main__":
    main()
