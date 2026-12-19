"""Check a Qwen4 XL route_lab or chain_lab run and its Nsight Systems replay.

The weighted summaries are proxies for 39 full projections in the XL GGUF.
Only one layer per gate/down format is sampled. Use an end-to-end timing
for speed estimates on a full prompt.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import sqlite3
import sys
from contextlib import closing
from statistics import mean

# layer -> (gate/up type, down type, layers with that pair in the first 39)
FORMATS = {0: ("q4_K", "q5_K", 16), 20: ("q4_K", "q6_K", 8), 34: ("q5_K", "q6_K", 15)}
PREFILL = (512, 1024, 2048)
SAME = ("actual", "repeat", "first", "shuffle")
MODES = (*SAME, "flat", "aligned", "uniform", "hot64", "hot8")


def check(value, message):
    if not value:
        raise ValueError(message)


def read_timing(path):
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    check(data and list(data[0])[-2:] == ["median_us", "p90_us"], "timing header")
    keyed = {}
    route = "mode" in data[0]
    for row in data:
        layer, n = int(row["layer"]), int(row["n"])
        mode = row.get("mode", "actual")
        tag = f"l{layer}n{n}"
        if route:
            tag += f"_{mode}_{row['pass']}"
            check(int(row["matched"]) == int(mode in SAME), "unexpected correctness field")
        gate, down, _ = FORMATS[layer]
        check((row["gate"], row["down"]) == (gate, down), "unexpected XL weight formats")
        check(row["case"] == tag and tag not in keyed, "wrong or duplicate label")
        check(0 < float(row["median_us"]) <= float(row["p90_us"]) < math.inf, tag + " timing")
        check(0 < float(row["norm2"]) < math.inf, tag + " output norm")
        check(8 <= int(row["active"]) <= 256, tag + " expert count")
        for field in ("id_hash", "output_hash"):
            check(re.fullmatch("[a-f0-9]{16}", row[field]), tag + " hash")
        keyed[tag] = row
    if route:
        expected = {f"l{l}n{n}_{m}_{p}" for l in FORMATS for n in PREFILL for m in MODES for p in (0, 1)}
    else:
        expected = {f"l{l}n{n}" for l in FORMATS for n in (*PREFILL, 128, 3, 1)}
    check(set(keyed) == expected, "missing or extra cases")
    if route:
        for row in data:
            key = row["case"].split("_")[0]
            same = keyed[f"{key}_{row['mode']}_0"]
            ref = keyed[f"{key}_actual_0"]
            for field in ("id_hash", "output_hash", "peak", "active", "w16", "w32"):
                check(same[field] == row[field], key + " changed in reverse order")
                if row["mode"] in ("actual", "repeat") or row["mode"] in SAME and not field.endswith("_hash"):
                    check(ref[field] == row[field], key + " changed after permutation")
    return keyed


def check_replay(data, log, db):
    lines = [line for line in log.read_text().splitlines() if re.match(r"^l[0-9]+n[0-9]+[_,]", line)]
    check(len(lines) == len(data), "replay row count")
    for values, row in zip(csv.reader(lines), data.values(), strict=True):
        check(len(values) == len(row) and values[:-2] == list(row.values())[:-2], row["case"] + " replay")
    windows = db.execute("""
        select coalesce(s.value, n.text), n.start, n.end
        from NVTX_EVENTS n left join StringIds s on n.textId = s.id
        where n.eventType in (59, 60, 70, 71) order by n.start""")
    ranges = [(name, a, b) for name, a, b in windows if name in data]
    check([r[0] for r in ranges] == list(data), "missing, reordered or duplicate NVTX intervals")
    count = graphs = 0
    end = 0
    for label, a, b in ranges:
        check(end <= a < b, "overlapping capture windows")
        end = b
        row = data[label]
        n = int(row["n"])
        kernels = db.execute("""
            select s.value, d.value, k.graphNodeId
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id
            join StringIds d on k.demangledName = d.id
            where k.start >= ? and k.end <= ? order by k.start""", (a, b)).fetchall()
        check(kernels, label + " no GPU kernels")
        count += len(kernels)
        graphs += sum(bool(k[2]) for k in kernels)
        names = [k[0] for k in kernels]
        if n < 32:
            check("sm72_imma_moe" not in names, label + " unexpected grouped kernel")
            continue
        widths = (16, 32) if int(row.get("rows", n)) > 256 else (16,)
        prefix = ["mm_ids_helper", "sm72_imma_token", "sm72_imma_gather"]
        if "sm72_split_tiles" in names:
            prefix.append("sm72_split_tiles")
        check(names == prefix + ["sm72_imma_moe"] * (2 * len(widths)), label + " launch sequence")
        for j, (_, func, _) in enumerate(kernels[len(prefix):]):
            a = re.search(r"block_(q[456]_K), \(int\)(\d+), \(bool\)(\d), \(bool\)(\d)", func)
            pair = str(1 - j % 2)
            gate_down = row["gate" if pair == "1" else "down"]
            check(a and a.groups() == (gate_down, str(widths[j // 2]), pair, pair), label + " product")
    return count, graphs


def report(data, control, out):
    if control is not None:
        check(control.keys() == data.keys(), "incompatible reference")
        for name, r in data.items():
            check(list(r.values())[:-2] == list(control[name].values())[:-2], name + " differs from reference")
    rows = list(data.values())
    route = "mode" in rows[0]

    def select(records, n, modes):
        return [r for r in records if int(r["n"]) == n and r.get("mode", "actual") in modes]

    def weighted(records, get):
        return sum(info[2] * mean(get(r) for r in records if int(r["layer"]) == layer)
                   for layer, info in FORMATS.items()) / sum(info[2] for info in FORMATS.values())

    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("n", "mode", "same_routes", "weighted_us", "baseline_us", "latency_change_pct", "fill_pct"))
    time = lambda r: float(r["median_us"])
    fill = lambda r: int(r["n"]) * 800 / (16 * int(r["w16"]) + 32 * int(r["w32"]))
    for n in PREFILL:
        ref = select(control.values() if control else rows, n, ("actual", "repeat"))
        baseline = weighted(ref, time)
        for m in MODES if route else ("actual",):
            sample = select(rows, n, (m,))
            us = weighted(sample, time)
            writer.writerow((n, m, int(m in SAME), f"{us:.3f}", f"{baseline:.3f}",
                             f"{100 * (us / baseline - 1):.3f}", f"{weighted(sample, fill):.2f}" if route else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timing", type=Path)
    p.add_argument("replay_log", type=Path, help="combined stdout and stderr under nsys")
    p.add_argument("database", type=Path, help="nsys export --type=sqlite result")
    p.add_argument("--control", type=Path, help="timing CSV for the same tests, model and inputs")
    args = p.parse_args()
    data = read_timing(args.timing)
    url = args.database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(url, uri=True)) as db:
        count, graphs = check_replay(data, args.replay_log, db)
    print(f"Checked {len(data)} cases and {count} launches inside NVTX ranges, {graphs} graph nodes.", file=sys.stderr)
    report(data, read_timing(args.control) if args.control else None, sys.stdout)


if __name__ == "__main__":
    main()
