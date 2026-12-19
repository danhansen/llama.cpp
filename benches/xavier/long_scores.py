"""Paired diagnostics for independently generated multi-function answers. No code execution.

The input is two CSVs with a row per requested function, including failures.
This program uses whole requests as the sampling units. A positive difference
means higher test pass rates for the second input.
"""
import argparse
from collections import Counter,defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


def check(ok,what):
    if not ok:
        raise ValueError(what)


def score_interval(n,wins,losses,confidence=.95):
    """Invert the score test for the mean of a single paired outcome in {-1,0,1}.

    With delta fixed and q the discordance probability, the probabilities
    are (q+delta)/2, 1-q, (q-delta)/2. The larger root of the likelihood
    equation, clamped to [abs(delta),1], is the constrained MLE of q.
    """
    check(n>0 and 0<=wins<=n-losses and losses>=0 and .5<confidence<1,"counts")
    d=(wins-losses)/n
    s=(wins+losses)/n

    def edge(outer,probability):
        z=NormalDist().inv_cdf(probability)
        inner=d
        for _ in range(64):
            delta=(outer+inner)/2
            b=s+d*delta
            q=(b+math.sqrt(max(0,b*b-4*(d*delta-(1-s)*delta**2))))/2
            variance=min(1,max(abs(delta),q))-delta**2
            if n*(d-delta)**2 <= z*z*max(0,variance):
                inner=delta
            else:
                outer=delta
        return inner

    return [edge(-1,(1+confidence)/2),edge(1,(1+confidence)/2),edge(-1,confidence)]


def bootstrap(totals,reps=60000):
    """Paired bootstrap for a ratio of sums, one row per request."""
    data=np.asarray(totals,dtype=np.float64)
    check(data.ndim==2 and data.shape[1]==2 and (data[:,1]>0).all(),"cluster totals")
    rng=np.random.default_rng(720421)
    n=len(data)
    out=[]
    for start in range(0,reps,2000):
        idx=rng.integers(0,n,(min(2000,reps-start),n))
        sums=data[idx].sum(axis=1)
        out.append(sums[:,0]/sums[:,1])
    return np.quantile(np.concatenate(out),[.025,.975,.05]).tolist()


def paired(triples,binary=False):
    n=len(triples)
    wins=sum(y and not x for i,x,y in triples)
    losses=sum(x and not y for i,x,y in triples)
    correct=sum(x for i,x,y in triples)
    clusters=defaultdict(lambda:[0,0])
    for i,x,y in triples:
        clusters[i][0]+=int(y)-int(x)
        clusters[i][1]+=1
    check(n and (not binary or len(clusters)==n),"paired sample")
    interval=score_interval(n,wins,losses) if binary else bootstrap(list(clusters.values()))
    return dict(total=n,requests=len(clusters),control=correct,candidate=correct+wins-losses,
                wins=wins,losses=losses,both_pass=correct-losses,both_fail=n-correct-wins,
                difference_pp=100*(wins-losses)/n,lo95_pp=100*interval[0],hi95_pp=100*interval[1],
                lower95_pp=100*interval[2],method="score" if binary else "paired request bootstrap")


def read(path):
    data=defaultdict(list)
    seen=set()
    with path.open(newline="") as src:
        for row in csv.DictReader(src):
            i=int(row["request"])
            check(row["task"] not in seen and row["hidden"] and row["extra"],"missing or repeated task")
            check(all(row[key] not in ("","pending") for key in ("hidden","own","extra")),"unfinished verdicts")
            seen.add(row["task"])
            data[i].append(row)
    for i,rows in data.items():
        check([int(r["slot"]) for r in rows]==list(range(1,len(rows)+1)),"slots")
        for key in ("input_hash","reply_hash","prefill","generated","visible","stop","blocks","size","mode"):
            check(len({r[key] for r in rows})==1,"inconsistent "+key)
        check(len(rows)==int(rows[0]["size"]) and len(rows)>=6,"missing slot")
        check(all(r["stop"]=="eos" or r["hidden"]!="pass" for r in rows),"truncation")
    return data


def passed(r):
    return r["hidden"]=="pass"


def robust(r):
    return passed(r) and (r["extra"]=="pass" if r["task"].startswith("HE") else r["extra"]=="na")


def strict(r):
    return passed(r) and r["block"]==r["slot"] and r["blocks"]==r["size"] and r["docstring"]=="1" and \
        int(r["assertions"])>=3 and r["own"]=="pass"


def summary(a,b,partial=False):
    ids=sorted(set(a)&set(b))
    check(ids and (partial or ids==sorted(a)==sorted(b)),"different request sets")
    items=[]
    for i in ids:
        for x,y in zip(a[i],b[i],strict=True):
            for key in ("task","input_hash","slot","entry","size","prefill"):
                check(x[key]==y[key],"pair mismatch "+key)
            items.append((i,x,y))
    def answers(rule):
        return paired([(i,all(map(rule,a[i])),all(map(rule,b[i]))) for i in ids],True)
    def functions(take=lambda r:True,rule=passed):
        return paired([(i,rule(x),rule(y)) for i,x,y in items if take(x)])
    group=dict(whole=answers(passed),functions=functions(),early=functions(lambda x:int(x["slot"])<=3),
               late=functions(lambda x:int(x["slot"])>int(x["size"])-3),
               humaneval=functions(lambda x:x["task"].startswith("HE")),
               mbpp=functions(lambda x:x["task"].startswith("MB")),
               extended_humaneval=functions(lambda x:x["task"].startswith("HE"),robust),
               extended_whole=answers(robust),extended=functions(rule=robust),
               strict_whole=answers(strict),strict=functions(rule=strict))
    overall={}
    for table,label in [(a,"control"),(b,"candidate")]:
        r=[table[i][0] for i in ids]
        u=[row for i in ids for row in table[i]]
        counts=dict(stop=Counter(x["stop"] for x in r),name=r[0]["mode"],hidden=Counter(x["hidden"] for x in u),
                    examples=Counter(x["own"] for x in u),ordered=sum(all(t["slot"]==t["block"] and
                    t["size"]==t["blocks"] for t in table[i]) for i in ids))
        for key in ("prefill","generated","visible"):
            v=[int(x[key]) for x in r]
            counts[key]=dict(total=sum(v),minimum=min(v),median=float(np.median(v)),maximum=max(v))
        overall[label]=counts
    both={str(k):sum(min(int(a[i][0]["visible"]),int(b[i][0]["visible"]))>=k for i in ids)
          for k in (1024,2048,3072,4096)}
    return dict(n=len(ids),both_visible_at_least=both,counts=overall,effects=group,
                same_answers=sum(a[i][0]["reply_hash"]==b[i][0]["reply_hash"] for i in ids),
                same_functions=sum(x["code_hash"]==y["code_hash"]!="" for _,x,y in items),
                losses=[x["task"] for i,x,y in items if passed(x) and not passed(y)],
                wins=[x["task"] for i,x,y in items if not passed(x) and passed(y)],
                lost_answers=[i for i in ids if all(map(passed,a[i])) and not all(map(passed,b[i]))],
                gained_answers=[i for i in ids if not all(map(passed,a[i])) and all(map(passed,b[i]))])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    print(json.dumps(summary(read(args.control),read(args.candidate),args.partial),indent=2))
