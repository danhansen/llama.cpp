"""Paired continuation diagnostics for score_tail CSVs. Uses NumPy, no llama binding."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def check(ok,what):
    if not ok:
        raise ValueError(what)


def read(paths):
    seen={}
    for path in paths:
        with path.open(newline="") as f:
            data=iter(csv.DictReader(f))
            while (first:=next(data,None)) is not None:
                i=int(first["doc"])
                start=int(first["pos"])
                check(i not in seen and 0<=i<96 and start in range(256,2049,256),"document or prefix")
                series=np.empty((2048,6),dtype=np.float64)
                for j in range(2048):
                    row=first if not j else next(data)
                    check(int(row["doc"])==i and int(row["pos"])==start+j and
                          row["token_hash"]==first["token_hash"],"moved prompt or label")
                    label,top,rank=(int(row[k]) for k in ("label","top","rank"))
                    nll,prob,margin=(float(row[k]) for k in ("nll","p_top","top_margin"))
                    check(min(label,top)>=0 and 1<=rank and 0<=nll and 0<prob<=1 and 0<=margin and
                          math.isfinite(nll+prob+margin) and (top!=label or rank==1) and
                          math.exp(-nll)<=prob+1.e-8 and
                          (top!=label or abs(math.exp(-nll)-prob)<1.e-8),"invalid score")
                    series[j]=label,top,rank,nll,prob,margin
                seen[i]=(start,first["token_hash"],series)
    return seen


def bootstrap(diffs,ids,draws=60000):
    # Preserve the number of English articles and source files. All documents
    # contain equally many labels. The same resample supplies both predictors.
    random=np.random.default_rng(720096)
    groups=[np.flatnonzero(np.asarray(ids)%2==i) for i in (0,1)]
    chunks=[]
    for begin in range(0,draws,2000):
        m=min(2000,draws-begin)
        idx=np.concatenate([g[random.integers(len(g),size=(m,len(g)))] for g in groups if len(g)],axis=1)
        chunks.append(diffs[idx].mean(axis=1))
    return np.quantile(np.concatenate(chunks,axis=0),[.025,.975,.95],axis=0)


def compare(x,y,ids):
    n=x.shape[0]*x.shape[1]
    correct=x[:,:,0]==x[:,:,1]
    candidate=y[:,:,0]==y[:,:,1]
    changed=x[:,:,1]!=y[:,:,1]
    high=x[:,:,4]>.9
    loss_x=x[:,:,3].mean(axis=1)
    loss_y=y[:,:,3].mean(axis=1)
    d=loss_y-loss_x
    acc=candidate.mean(axis=1)-correct.mean(axis=1)
    bounds=bootstrap(np.column_stack((d,acc)),ids)
    low,upper,limit=100*np.expm1(bounds[:,0])
    return dict(documents=len(ids),labels=n,ppl_control=math.exp(loss_x.mean()),ppl_candidate=math.exp(loss_y.mean()),
                nll_delta=float(d.mean()),ppl_change_pct=100*math.expm1(d.mean()),lo95_pct=low,hi95_pct=upper,
                upper95_pct=limit,correct_control=int(correct.sum()),correct_candidate=int(candidate.sum()),
                correct_delta_pp=100*acc.mean(),accuracy_lo_pp=100*bounds[0,1],accuracy_hi_pp=100*bounds[1,1],
                same=n-int(changed.sum()),changed=int(changed.sum()),lost=int((correct&~candidate).sum()),
                gained=int((candidate&~correct).sum()),confident=int(high.sum()),confident_changed=int((high&changed).sum()),
                max_changed=float(x[:,:,4][changed].max(initial=0)),
                documents_with_higher_loss=int((d>0).sum()),worst_document=int(ids[int(np.argmax(d))]),
                worst_change_pct=100*math.expm1(d.max()))


def summary(a,b,partial=False):
    ids=sorted(set(a)&set(b))
    check(ids and (partial or ids==sorted(a)==sorted(b)==list(range(96))),"expected 96 matched documents")
    prefix=a[ids[0]][0]
    for i in ids:
        check(a[i][:2]==b[i][:2] and a[i][0]==prefix and
              np.array_equal(a[i][2][:,0],b[i][2][:,0]),"token IDs or sequence hash")
    check(len({a[i][1] for i in ids})==len(ids),"duplicate input")
    out={"prompt":prefix,"documents":len(ids),"effects":{}}
    for kind in ("all","source","English"):
        ix=[i for i in ids if kind=="all" or (i%2==1)==(kind=="English")]
        if not ix:
            continue
        x,y=(np.stack([table[i][2] for i in ix]) for table in (a,b))
        for phase,start,end in (("full",0,2048),("first",0,1024),("last",1024,2048),
                                ("last256",1792,2048)):
            out["effects"][kind+"_"+phase]=compare(x[:,start:end,:],y[:,start:end,:],ix)
        d=y[:,:,3]-x[:,:,3]
        diff=d[:,1024:].mean(axis=1)-d[:,:1024].mean(axis=1)
        lo,hi,_=100*np.expm1(bootstrap(diff,ix))
        out[kind+"_late_over_early"]=dict(ratio_change_pct=100*math.expm1(diff.mean()),lo95_pct=lo,hi95_pct=hi)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control",type=Path,nargs="+",required=True)
    p.add_argument("--candidate",type=Path,nargs="+",required=True)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    print(json.dumps(summary(read(args.control),read(args.candidate),args.partial),indent=2))
