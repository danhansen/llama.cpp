#!/usr/bin/env python3
"""Measure full-table Q4 projection shapes from an exported Nsight Systems range.

Use one explicit NVTX interval on a single GPU. The byte count is a logical
minimum for the lane-ordered weight table. It excludes activations and any
reloads. The same grid covers every live token count in the 16-column
tile. A stream-local delay can overlap work in other streams. Wide and
rectangular verification schedules need separate shape accounting.
"""
import argparse
import csv
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


def flag(values, index, label):
    # Older builds omit later default-false template parameters.
    if index >= len(values) or values[index] in ("0", "false"):
        return False
    if values[index] in ("1", "true"):
        return True
    raise ValueError(f"unrecognized {label}")


def projections(db, label):
    intervals = db.execute("""
        select n.start, n.end from NVTX_EVENTS n left join StringIds s on s.id=n.textId
        where coalesce(n.text,s.value)=? and n.end>n.start
    """, (label,)).fetchall()
    if len(intervals) != 1:
        raise ValueError("select one unique complete NVTX range")
    start, end = intervals[0]
    # Keep unnamed launches in the timeline. They still separate a pack
    # from a later projection on the same stream.
    rows = db.execute("""
        select k.contextId, k.streamId, k.start, k.end, s.value, d.value,
               k.gridX, k.gridY, k.blockX, k.blockY, k.registersPerThread, k.graphNodeId
        from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on s.id=k.shortName
        left join StringIds d on d.id=k.demangledName
        where k.start>=? and k.end<=? order by k.start,k.end
    """, (start, end))
    previous = {}
    for ctx, stream, a, b, name, symbol, gx, gy, bx, by, regs, graph in rows:
        prev = previous.get((ctx, stream))
        previous[ctx, stream] = None
        if (name == "sm72_dense_pack" and (gy, bx, by) == (4, 32, 4) and gx > 0 and b > a
                and re.search(r"sm72_dense_pack<\s*(?:\(int\)\s*)?32\s*>", symbol or "")):
            previous[ctx, stream] = ("pack", gx*256, a, b, 0)
        if name in ("sm72_n8_q4", "sm72_m8_q4", "sm72_multi_q4", "sm72_mixed_q4", "sm72_bounded_q4",
                    "capped_projection"):
            # Do not silently report just the ordinary projections in a mixed range.
            raise ValueError(f"unsupported {name} in the single-tile projection report")
        if name not in ("sm72_tile_q4", "sm72_split_q4", "sm72_pair_q4"):
            continue
        params = re.search(r"\b"+name+r"<([^>]+)>", symbol or "")
        if not params:
            raise ValueError("missing template parameters")
        values = re.sub(r"\((int|bool)\)|\s", "", params[1]).split(",")
        single_index = 8 if name == "sm72_tile_q4" else 3
        flag(values, single_index, "column flag")
        if flag(values, single_index + 1, "wide flag"):
            raise ValueError(f"unsupported {name} with Wide=true in the single-tile projection report")
        if int(values[0]) != by or bx != 32 or gy != 1 or min(gx, by) <= 0:
            raise ValueError("unexpected projection geometry")
        if b <= a:
            raise ValueError("nonpositive projection duration")
        m = gx * by * 16
        tables = 1
        gate = False
        streaming = False
        if name == "sm72_tile_q4":
            if not 7 <= len(values) <= 11:
                raise ValueError("unexpected tile parameters")
            if int(values[2]) != 15:
                continue   # header-only and partial tables read the original codes
            gate = flag(values, 7, "epilogue")
            streaming = flag(values, 10, "streaming flag")
            if gate and streaming:
                raise ValueError("unsupported streaming gate")
        elif name == "sm72_split_q4":
            if not 3 <= len(values) <= 5 or not 1 <= by <= 16 or int(values[2]) not in (1, 2, 4):
                raise ValueError("unexpected split schedule")
            m = gx * 16
        else:
            if not 3 <= len(values) <= 5 or by % 2 or int(values[2]) not in (0, 1, 2):
                raise ValueError("unexpected pair schedule")
            # In sibling mode each pair of warps shares one output tile.
            if int(values[2]) == 2:
                m //= 2
            tables = 2
        if not prev or prev[0] != ("up" if gate else "pack") or prev[3] > a:
            raise ValueError("missing producer in range")
        kind, k, producer_begin, producer_end, prior_m = prev
        if gate and prior_m != m:
            raise ValueError("gate and up dimensions differ")
        if name == "sm72_tile_q4" and not gate:
            previous[ctx, stream] = ("up", k, a, b, m)
            if streaming:
                kind = "pack_stream"
        elif name == "sm72_split_q4":
            kind = "pack_split"
        elif name == "sm72_pair_q4":
            kind = "pack_pair"
        # One table tile covers 16 output channels by 256 input channels.
        # Four 32-lane uint4 code blocks and eight float4 coefficient vectors.
        weight_bytes = tables * (m//16) * (k//256) * (4*32 + 8) * 16
        yield (m, k, by, regs, kind), (b-a, 0 if gate else producer_end-producer_begin,
                                      a-producer_end, weight_bytes, int(bool(graph)))


def summarize(db, label):
    groups = defaultdict(list)
    for key, event in projections(db, label):
        groups[key].append(event)
    if not groups:
        raise ValueError("no full-table projections")
    for (m, k, warps, regs, producer), events in sorted(groups.items()):
        times, packing, delays, weights, replay = zip(*events)
        yield dict(outputs=m, inputs=k, warps=warps, registers=regs, producer=producer,
                   launches=len(events), in_graph=sum(replay), tile_ms=sum(times)/1e6,
                   median_us=median(times)/1000, input_pack_ms=sum(packing)/1e6,
                   stream_delay_ms=sum(delays)/1e6, median_delay_us=median(delays)/1000,
                   logical_GB=sum(weights)/1e9, effective_GBs=sum(weights)/sum(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("range")
    args = parser.parse_args()
    uri = args.database.resolve(strict=True).as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("pragma temp_store=memory")
        rows = list(summarize(db, args.range))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
