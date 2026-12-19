"""Derived comparisons of correctness by slot, including all graded responses.

This is a secondary analysis. Length thresholds apply to both visible replies,
so a length-stratified table should not replace the complete request sample.
"""
import argparse
import json
from pathlib import Path

from long_scores import bootstrap, read, passed, robust, strict, paired, check


def compare(a,b):
    results={}
    for length in (0,1024,2048,3072,4096):
        ids=[i for i in sorted(set(a)&set(b))
             if min(int(d[i][0]["visible"]) for d in (a,b))>=length]
        if not ids:
            continue
        for rule in (passed,robust,strict):
            data={}
            def subset(start,stop):
                group=[]
                for i in ids:
                    for x,y in zip(a[i][start:stop],b[i][start:stop],strict=True):
                        check(x["task"]==y["task"] and x["input_hash"]==y["input_hash"],"pairing")
                        group.append((i,rule(x),rule(y)))
                return paired(group)
            data["early"]=subset(None,3)
            data["late"]=subset(-3,None)
            data["overall"]=subset(None,None)
            data["final"]=paired([(i,rule(a[i][-1]),rule(b[i][-1])) for i in ids],True)
            data["complete"]=paired([(i,all(map(rule,a[i])),all(map(rule,b[i]))) for i in ids],True)
            def decay(d,i):
                return sum(map(rule,d[i][-3:]))-sum(map(rule,d[i][:3]))
            totals=[(decay(b,i)-decay(a,i),3) for i in ids]
            lo,hi,bound=bootstrap(totals)
            d=data["late"]["difference_pp"]-data["early"]["difference_pp"]
            check(abs(100*sum(x for x,n in totals)/(3*len(ids))-d)<1.e-8,"delta")
            data["late_minus_early"]=dict(change_pp=d,lo95_pp=100*lo,hi95_pp=100*hi,lower95_pp=100*bound)
            results[f"{rule.__name__}_{length}"]=data
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",type=Path)
    p.add_argument("candidate",type=Path)
    a=p.parse_args()
    print(json.dumps(compare(read(a.control),read(a.candidate)),indent=2))
