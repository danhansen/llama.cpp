"""Compare two score_windows CSVs with a paired bootstrap over documents."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from code_scores import compare, require, summarize


def read(path):
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            require(re.fullmatch("[0-9a-f]{16}",r["token_hash"]), "token digest")
            d = {k:int(r[k]) for k in ("doc", "pos", "label", "top", "rank")}
            d.update(token_hash=r["token_hash"], nll=float(r["nll"]), p_top=float(r["p_top"]),
                     margin=float(r["top_margin"]))
            require(min(d["label"],d["top"])>=0 and d["rank"]>=1 and 0<d["p_top"]<=1 and
                    0<=d["nll"]<math.inf and 0<=d["margin"]<math.inf and
                    math.exp(-d["nll"])<=d["p_top"]+1.e-8, "invalid score")
            yield d


def score(doc, ref, run, i):
    return dict(run=run, problem=i, labels=len(doc), loss=math.fsum(a["nll"] for a in doc),
                correct=sum(a["top"]==a["label"] for a in doc), top5=sum(a["rank"]<=5 for a in doc),
                same_top=sum(a["top"]==b["top"] for a,b in zip(doc,ref,strict=True)),
                high_confidence_changes=sum(a["top"]!=b["top"] and b["p_top"]>.9
                                            for a,b in zip(doc,ref,strict=True)))


def report(index, control, candidate):
    with index.open(newline="") as f:
        samples = list(csv.DictReader(f))
    require(len(samples)==96, "manifest")
    a,b = read(control), read(candidate)
    domains = {"source":([],[]), "English":([],[])}
    for i, sample in enumerate(samples):
        require(int(sample["id"])==i and (sample["language"]=="English")==bool(i%2), "document order")
        left, right = domains["English" if i%2 else "source"]
        ref, test = [], []
        for pos in range(1025,2049):
            x,y = next(a), next(b)
            require(x["doc"]==y["doc"]==i and x["pos"]==y["pos"]==pos and x["label"]==y["label"]
                    and x["token_hash"]==y["token_hash"] and
                    (not ref or ref[0]["token_hash"]==x["token_hash"]), "input mismatch")
            ref.append(x)
            test.append(y)
        left.append(score(ref,ref,"stock",i))
        right.append(score(test,ref,"candidate",i))
    require(next(a,None) is None and next(b,None) is None, "extra rows")
    return {kind:dict(stock=summarize("stock",left), candidate=summarize("candidate",right),
                      paired=compare(right,left)) for kind,(left,right) in domains.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("stock",type=Path)
    parser.add_argument("candidate",type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.manifest,args.stock,args.candidate),indent=2))
