#!/usr/bin/env python3
"""Estimate expert weight reuse from Qwen4 routing data.

Report the traffic under one fetch per active expert and per issued tile.
Neither traffic figure measures DRAM. The Q4_K_XL layout assumes the
published layer assignments documented in QWEN_PREFILL.md.
"""
import argparse
import csv
import math
from pathlib import Path
import sys

from route_summary import check, read_file

BLOCK_BYTES = {"payload4": 128, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
ELEMENTS = 2048 * 512
LAYERS = 39


def expert_bytes(layer, layout):
    gate = down = layout
    if layout == "Q4_K_XL":
        gate = "Q4_K" if layer < 24 else "Q5_K"
        down = "Q5_K" if layer < 16 else "Q6_K"
    return ELEMENTS // 256 * (2 * BLOCK_BYTES[gate] + BLOCK_BYTES[down])


def estimate(data, prompt, layout, bandwidth, peak):
    check(math.isfinite(bandwidth) and bandwidth > 0 and math.isfinite(peak) and peak > 0, "rates must be positive")
    balance = 1000 * peak / bandwidth
    sizes = [expert_bytes(layer, layout) for layer in range(LAYERS)]
    bits = 8 * sum(sizes) / (3 * LAYERS * ELEMENTS)
    once = tiled = rows = count = 0
    for (n, pos, layer), (hist, _) in data.items():
        if n != prompt or layer >= LAYERS:
            continue
        # Only the default 16- and 32-column policy is modeled here.
        check(min(2048, n - pos) > 256, "16-only microbatch requires a different tile model")
        active = sum(x > 0 for x in hist)
        tiles = sum((x + 31) // 32 for x in hist)
        once += sizes[layer] * active
        tiled += sizes[layer] * tiles
        rows += sum(hist)
        count += 1
    check(count == LAYERS * math.ceil(prompt / 2048) and rows == 8 * prompt * LAYERS, "prompt coverage")
    check(0 < once <= tiled, "weight bytes")
    ops = 2 * 3 * ELEMENTS * rows
    intensity_once, intensity_tile = ops / once, ops / tiled
    # If only repeated reads can be saved, >100% means perfect reuse is insufficient.
    need = max(0.0, tiled - ops / balance)
    avoid = 100 * need / (tiled - once) if tiled > once else (0 if need == 0 else "unreachable")
    return dict(tokens=prompt, layout=layout, bits=bits, useful_ops=ops, active_weight_bytes=once,
                tile_weight_bytes=tiled, ops_per_byte_once=intensity_once, ops_per_byte_tiled=intensity_tile,
                bandwidth_gbs=bandwidth, int8_tops=peak, crossover_ops_per_byte=balance,
                uniform_batch_at_crossover=2 * bits * balance, repeat_reads_to_avoid_pct=avoid,
                ideal_once_tops=min(peak, intensity_once * bandwidth / 1000),
                ideal_tiled_tops=min(peak, intensity_tile * bandwidth / 1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--layout", choices=list(BLOCK_BYTES) + ["Q4_K_XL"], required=True)
    parser.add_argument("--bandwidth", type=float, default=136.5, help="Decimal GB/s")
    parser.add_argument("--peak", type=float, default=22, help="Signed INT8 TOPS, two operations per multiply-add")
    args = parser.parse_args()
    data = read_file(args.capture)
    records = [estimate(data, n, args.layout, args.bandwidth, args.peak) for n in sorted({k[0] for k in data})]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
