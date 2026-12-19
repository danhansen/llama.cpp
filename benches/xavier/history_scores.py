"""Compare 1,040 fixed next-token distributions through a 32,768-token history."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(path, matrix):
    with path.open(newline="") as stream:
        data = list(csv.DictReader(stream))
    require(len(data) == 1040, "expected 16 groups of 65 positions")
    vocabulary = int(data[0]["vocab"])
    require(vocabulary > 0 and all(int(row["vocab"]) == vocabulary for row in data), "vocabulary")
    require(len({r["input_hash"] for r in data}) == 1, "input token hash")
    require(matrix.stat().st_size == len(data) * vocabulary * 4, "logit file size")
    logits = np.memmap(matrix, dtype="<f4", mode="r").reshape(len(data), vocabulary)
    pos = 0
    for i in range(16):
        pos += 1920 if i % 2 else 2048
        for k, row in enumerate(data[i*65:(i+1)*65]):
            require(int(row["depth"]) == i and int(row["offset"]) == k, "group order")
            require(int(row["position"]) == pos+k, "position")
            require(0 <= int(row["next"]) < vocabulary, "reference token")
        pos += 64
    require(pos == 32768, "context")
    return data, logits


def logp(logits):
    x = np.asarray(logits, dtype=np.float64)
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return x


def compare(a, b):
    base, x = a
    test, y = b
    require(x.shape == y.shape and base[0]["input_hash"] == test[0]["input_hash"], "different inputs")
    compared=[]
    for i in range(0,len(test),8):
        ap=logp(x[i:i+8])
        bp=logp(y[i:i+8])
        wa=np.exp(ap)
        kl=(wa*(ap-bp)).sum(axis=1)
        tv=np.abs(wa-np.exp(bp)).sum(axis=1)*.5
        require(np.isfinite(kl).all() and kl.min()>-1e-8,"probability")
        for j in range(len(wa)):
            a0=base[i+j]
            b0=test[i+j]
            t=int(a0["next"])
            require(t==int(b0["next"]),"token")
            win=int(ap[j].argmax())
            now=int(bp[j].argmax())
            require((win,now)==(int(a0["top1"]),int(b0["top1"])),"argmax")
            for lp,row in ((ap[j],a0),(bp[j],b0)):
                require(abs(lp[t]+float(row["nll"]))<.00002,"likelihood")
            compared.append(dict(position=int(a0["position"]),group=int(a0["depth"]),width=int(b0["width"]),
                 reference=int(win==t),test=int(now==t),agree=int(win==now),conf=float(wa[j,win]),
                 kl=float(kl[j]),tv=float(tv[j]),nll0=float(-ap[j,t]),nll=float(-bp[j,t])))
    return compared


def group(result,ref,test):
    for name,items in [("all",result)]+[(str(i+1),result[65*i:65*i+65]) for i in range(16)]:
        def total(k): return math.fsum(r[k] for r in items)
        n=len(items)
        d=(total("nll")-total("nll0"))/n
        yield dict(reference=ref,candidate=test,block=name,first=items[0]["position"],last=items[-1]["position"],
                   tokens=n,correct_reference=int(total("reference")),correct_candidate=int(total("test")),
                   agree=int(total("agree")),confident=sum(r["conf"]>.9 for r in items),
                   confident_changed=sum(r["conf"]>.9 and not r["agree"] for r in items),
                   mean_kl=round(total("kl")/n,8),max_kl=round(max(r["kl"] for r in items),8),
                   mean_tv=round(total("tv")/n,8),delta_nll=round(d,8),
                   relative_ppl_percent=round(math.expm1(d)*100,4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "reference_logits", "candidate", "candidate_logits"):
        p.add_argument(arg, type=Path)
    opt = p.parse_args()
    control = load(opt.reference, opt.reference_logits)
    candidate = load(opt.candidate, opt.candidate_logits)
    result = compare(control, candidate)
    for record in group(result, opt.reference.name, opt.candidate.name):
        print(json.dumps(record))
