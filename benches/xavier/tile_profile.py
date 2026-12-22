#!/usr/bin/env python3
"""Measure full-table Q4 projection shapes from an exported Nsight Systems range.

Use one explicit NVTX interval on a single GPU. The byte count is a logical
minimum for the lane-ordered weight table. It excludes activations and any
reloads. The same grid covers every live token count in the 16-column
tile. A stream-local delay can overlap work in other streams. Use --verification
for wide or rectangular schedules. Panel counts give the allocated
capacity, not the number of live positions.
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


# Full-table entry points that issue multiple fragments inside a warp.
_SHARED = {"sm72_multi_q4", "sm72_bounded_q4", "sm72_mixed_q4", "sm72_n8_q4", "sm72_m8_q4"}
_INDEPENDENT = {"sm72_tile_q4", "sm72_pair_q4", "sm72_split_q4"}


def shared_geometry(name, values, warps):
    """Return output channels per block, table count and column capacity.

    The first template argument counts fragments except in the mixed
    layout, where it names the capacity directly. Each pair of sibling
    warps in a paired projection shares its output channel range.
    """
    fragments = int(values[0])
    tables = 2 if flag(values, 1, "paired projection") else 1
    channels = 16
    if name in ("sm72_multi_q4", "sm72_bounded_q4"):
        bounded = name == "sm72_bounded_q4"
        if (len(values) != (3 if bounded else 2) or warps != 4 or not 2 <= fragments <= 4
                or (bounded and not 1 <= int(values[2]) <= 16)):
            raise ValueError("unexpected shared square schedule")
        columns = 16 * fragments
    else:
        m8 = name == "sm72_m8_q4"
        if (len(values) != (5 if m8 else 4) or warps not in (2, 4) or int(values[-2]) != warps
                or not 1 <= int(values[-1]) <= 64 or int(values[-1]) % warps):
            raise ValueError("unexpected rectangular block geometry")
        if m8:
            # The server uses two halves per warp. One-half probes need separate traffic accounting.
            if fragments not in (1, 2) or int(values[2]) != 2:
                raise ValueError("unsupported 8x32 schedule")
            columns = 32 * fragments
        elif name == "sm72_n8_q4":
            if not 1 <= fragments <= 4:
                raise ValueError("unexpected 32x8 schedule")
            columns = 8 * fragments
            channels = 32
        else:
            if fragments not in (24, 48):
                raise ValueError("unexpected mixed schedule")
            columns = fragments
            channels = 32 if columns == 24 else 16
    return channels * warps // tables, tables, columns


def projections(db, label, *, verification=False):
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
        if (name == "sm72_dense_pack" and (bx, by) == (32, 4) and gx > 0 and b > a
                and (gy == 4 or (verification and gy in (8, 12, 16)))
                and re.search(r"sm72_dense_pack<\s*(?:\(int\)\s*)?32\s*>", symbol or "")):
            previous[ctx, stream] = ("pack", gx*256, a, b, 0, gy//4)
        if (name in _SHARED and not verification) or name in ("capped_projection", "bounded_projection", "mixed_projection"):
            # Never silently omit a recognized, unsupported launch.
            raise ValueError(f"unsupported {name} in the projection report")
        if name not in _INDEPENDENT and name not in _SHARED:
            continue
        params = re.search(r"\b"+name+r"<([^>]+)>", symbol or "")
        if not params:
            raise ValueError("missing template parameters")
        values = re.sub(r"\((int|bool)\)|\s", "", params[1]).split(",")
        if bx != 32 or min(gx, by) <= 0 or not 1 <= gy <= 4:
            raise ValueError("unexpected projection geometry")
        if b <= a:
            raise ValueError("nonpositive projection duration")
        gate = streaming = False
        if name in _SHARED:
            if gy != 1:
                raise ValueError("shared projection should not repeat the grid")
            stride, tables, columns = shared_geometry(name, values, by)
            m = gx * stride
        else:
            single_index = 8 if name == "sm72_tile_q4" else 3
            single = flag(values, single_index, "column flag")
            wide = flag(values, single_index + 1, "wide flag")
            if wide and not verification:
                raise ValueError(f"unsupported {name} with Wide=true in the single-tile projection report")
            if int(values[0]) != by or wide != (gy > 1) or (single and wide):
                raise ValueError("unexpected projection geometry")
            columns = 16 * gy
            m = gx * by * 16
            tables = 1
            if name == "sm72_tile_q4":
                if not 7 <= len(values) <= 11:
                    raise ValueError("unexpected tile parameters")
                if int(values[2]) != 15:
                    continue   # header-only and partial tables read the original codes
                gate = flag(values, 7, "epilogue")
                streaming = flag(values, 10, "streaming flag")
                if gate and streaming:
                    raise ValueError("unsupported streaming gate")
                if wide and (gate or streaming):
                    raise ValueError("unsupported wide gate or streaming schedule")
            elif name == "sm72_split_q4":
                if not 3 <= len(values) <= 5 or not 1 <= by <= 16 or int(values[2]) not in (1, 2, 4):
                    raise ValueError("unexpected split schedule")
                m = gx * 16
            else:
                if not 3 <= len(values) <= 5 or by % 2 or int(values[2]) not in (0, 1, 2):
                    raise ValueError("unexpected pair schedule")
                if int(values[2]) == 2:
                    m //= 2
                tables = 2
        if not prev or prev[0] != ("up" if gate else "pack") or prev[3] > a:
            raise ValueError("missing producer in range")
        kind, k, producer_begin, producer_end, prior_m, panels = prev
        if (columns + 15) // 16 != panels:
            raise ValueError("projection and activation panels differ")
        if gate and prior_m != m:
            raise ValueError("gate and up dimensions differ")
        if name == "sm72_tile_q4" and not gate:
            previous[ctx, stream] = ("up", k, a, b, m, panels)
            if streaming:
                kind = "pack_stream"
        elif name == "sm72_split_q4":
            kind = "pack_split"
        elif tables == 2:
            kind = "pack_pair"
        # One table tile covers 16 output channels by 256 input channels.
        # Four 32-lane uint4 code blocks and eight float4 coefficient vectors.
        weight_bytes = tables * (m//16) * (k//256) * (4*32 + 8) * 16
        key = (m, k, by, regs, kind)
        if verification:
            key += (name, columns, panels, gy)
        yield key, (b-a, 0 if gate else producer_end-producer_begin,
                    a-producer_end, weight_bytes, int(bool(graph)))


def summarize(db, label, *, verification=False):
    groups = defaultdict(list)
    for key, event in projections(db, label, verification=verification):
        groups[key].append(event)
    if not groups:
        raise ValueError("no full-table projections")
    for key, events in sorted(groups.items()):
        m, k, warps, regs, producer, *schedule = key
        times, packing, delays, weights, replay = zip(*events)
        row = dict(outputs=m, inputs=k, warps=warps, registers=regs, producer=producer,
                   launches=len(events), in_graph=sum(replay), tile_ms=sum(times)/1e6,
                   median_us=median(times)/1000, input_pack_ms=sum(packing)/1e6,
                   stream_delay_ms=sum(delays)/1e6, median_delay_us=median(delays)/1000,
                   logical_GB=sum(weights)/1e9, effective_GBs=sum(weights)/sum(times))
        if verification:
            name, columns, panels, grids = schedule
            # A second grid dimension reprocesses the same table per
            # panel. Shared fragments cover their panels in one grid.
            row.update(kernel=name, column_capacity=columns, input_panels=panels,
                       grid_y=grids, grid_table_GB=grids*sum(weights)/1e9)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("range")
    parser.add_argument("--verification", action="store_true",
                        help="include SM72 verification schedules and separate repeated table reads")
    args = parser.parse_args()
    uri = args.database.resolve(strict=True).as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("pragma temp_store=memory")
        rows = list(summarize(db, args.range, verification=args.verification))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
