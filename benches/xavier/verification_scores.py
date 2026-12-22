"""Paired document-level quality estimates for two q8_quality.cpp runs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from code_scores import require
from window_scores import read

LENGTH = 257
VOCAB = 202048
SEED = 9175


def read_set(paths):
    docs = defaultdict(list)
    for path in paths:
        for r in read(path):
            require(0 <= r["doc"] < 96 and max(r["top"], r["label"]) < VOCAB and
                    r["rank"] <= VOCAB and r["p_top"] >= 1 / VOCAB - 1e-9 and
                    (r["top"] != r["label"] or
                     (r["rank"] == 1 and abs(r["nll"] + math.log(r["p_top"])) < 1e-6)),
                    "invalid prediction")
            docs[r["doc"]].append(r)
    require(set(docs) == set(range(96)), "expected all 96 documents")
    start = docs[0][0]["pos"]
    require(start in (512, 1024), "prefix length")
    for doc in docs.values():
        require(len(doc) == LENGTH and len({r["token_hash"] for r in doc}) == 1 and
                [r["pos"] for r in doc] == list(range(start, start + LENGTH)),
                "duplicate, missing or out-of-order labels")
    return docs


def metrics(doc):
    return [
        math.fsum(t["nll"] for t in doc) / LENGTH,
        sum(t["top"] == t["label"] for t in doc) / LENGTH * 100,
        sum(t["rank"] <= 5 for t in doc) / LENGTH * 100,
    ]


def compare(data_a, data_b, ids):
    """Positive perplexity changes mean worse. Positive accuracy changes mean better."""
    require(len(ids) > 0 and len(set(ids)) == len(ids), "pass distinct document IDs")
    levels = []
    for i in ids:
        a, b = data_a[i], data_b[i]
        require(len(a) == len(b) == LENGTH and
                all((x["token_hash"], x["label"], x["pos"]) == (y["token_hash"], y["label"], y["pos"])
                    for x, y in zip(a, b, strict=True)), "input IDs differ")
        pairs = list(zip(a, b, strict=True))
        levels.append(metrics(a) + metrics(b) + [
            sum(x["top"] == y["top"] for x, y in pairs) / LENGTH * 100,
            sum(x["p_top"] > .9 and x["top"] != y["top"] for x, y in pairs),
            sum(y["p_top"] > .9 and x["top"] != y["top"] for x, y in pairs),
            sum(x["top"] == x["label"] and y["top"] != y["label"] for x, y in pairs),
            sum(y["top"] == y["label"] and x["top"] != x["label"] for x, y in pairs),
        ])

    # Equal-length excerpts. Resample matched document pairs, never individual tokens.
    v = np.asarray(levels, dtype=np.float64)
    mean = v.mean(0)
    delta = v[:, 3:6] - v[:, :3]
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(20000, len(ids)))
    estimates = delta[draws].mean(axis=1)
    lo, hi = np.quantile(estimates, [.025, .975], axis=0)

    def rnd(value):
        return round(float(value), 6)

    # Compute the ratio from mean losses. Averaging document perplexities biases the estimate.
    return dict(
        docs=len(ids), labels=len(ids) * LENGTH,
        ref_nll=rnd(mean[0]), alt_nll=rnd(mean[3]), nll_delta=rnd(mean[3] - mean[0]),
        ref_ppl=rnd(math.exp(mean[0])), alt_ppl=rnd(math.exp(mean[3])),
        ppl_delta_pct=rnd(100 * math.expm1(mean[3] - mean[0])),
        ppl_lo=rnd(100 * math.expm1(lo[0])), ppl_hi=rnd(100 * math.expm1(hi[0])),
        ref_top1=rnd(mean[1]), alt_top1=rnd(mean[4]), top1_pp=rnd(mean[4] - mean[1]),
        top1_lo=rnd(lo[1]), top1_hi=rnd(hi[1]),
        ref_top5=rnd(mean[2]), alt_top5=rnd(mean[5]), top5_pp=rnd(mean[5] - mean[2]),
        top5_lo=rnd(lo[2]), top5_hi=rnd(hi[2]),
        agreement_pct=rnd(mean[6]),
        ref_confident_changes=int(v[:, 7].sum()), alt_confident_changes=int(v[:, 8].sum()),
        ref_only_correct=int(v[:, 9].sum()), alt_only_correct=int(v[:, 10].sum()),
        alt_better_docs=int((delta[:, 0] < 0).sum()), ref_better_docs=int((delta[:, 0] > 0).sum()),
    )



def report(ref, alt):
    a, b = read_set(ref), read_set(alt)
    return {name: compare(a, b, range(i, 96, 2)) for i, name in enumerate(("source", "English"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, nargs="+", required=True)
    parser.add_argument("--alt", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.ref, args.alt), indent=2, allow_nan=False))
