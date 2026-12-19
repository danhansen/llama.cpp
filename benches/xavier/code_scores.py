"""Score matching HumanEval reference tokens from two generic_loss CSVs.

Each input comes from a separate forward run. Use the same GGUF and the same
tokenizer in both runs. Bootstrap problem IDs together with all their tokens.
The result concerns teacher-forced likelihood, not unit test performance.
"""
import argparse
import csv
import json
import math
import random
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(records,problems=164):
    rows=[]
    for src in records:
        r={k:int(src[k]) for k in ('problem','prompt','length','position','token','top','rank')}
        r.update({k:float(src[k]) for k in ('nll','p_true','p_top','margin')})
        r['sequence_hash']=src['sequence_hash']
        require(r['prompt']>0 and r['length']>0 and r['prompt']+r['length']<=32768 and
                0<=r['position']<r['length'] and min(r['token'],r['top'])>=0 and r['rank']>=1 and 0<=r['margin']<=r['nll']<math.inf and
                0<=r['p_true']<=r['p_top']<=1 and re.fullmatch('[0-9a-f]{16}',r['sequence_hash']),
                'Invalid probability row')
        require(math.isclose(r['p_true'],math.exp(-r['nll']),rel_tol=1e-6,abs_tol=1e-16) and
                math.isclose(r['p_top'],math.exp(r['margin']-r['nll']),rel_tol=1e-6) and
                (r['rank']==1)==(r['margin']==0) and (r['top']!=r['token'] or r['rank']==1),
                'Mismatched score')
        if r['position']==0:
            require(r['problem']==len(rows),'Problem order')
            rows.append([])
        require(rows and r['problem']==len(rows)-1 and r['position']==len(rows[-1]),
                'Nonconsecutive labels')
        rows[-1].append(r)
    require(len(rows)==problems and len({p[0]['sequence_hash'] for p in rows})==problems,
            'Missing or duplicate solutions')
    for p in rows:
        require({r['length'] for r in p}=={len(p)} and
                len({(r['prompt'],r['sequence_hash']) for r in p})==1,'Incomplete solution')
    return rows


def measure(info,reference,test):
    output=[]
    for a,b in zip(reference,test,strict=True):
        for x,y in zip(a,b,strict=True):
            require(all(x[k]==y[k] for k in ('prompt','problem','position','token','sequence_hash')),
                    'Changed prompt or solution')
        n=len(b)
        ref_loss=math.fsum(t['nll'] for t in a)
        loss=math.fsum(t['nll'] for t in b)
        correct=sum(t['top']==t['token'] for t in b)
        same=sum(x['top']==y['top'] for x,y in zip(a,b,strict=True))
        confident=sum(x['p_top']>.9 and x['top']!=y['top'] for x,y in zip(a,b,strict=True))
        output.append(dict(run=info['run'],problem=b[0]['problem'],prompt=b[0]['prompt'],labels=n,
                           correct=correct,top5=sum(t['rank']<=5 for t in b),same_top=same,
                           high_confidence_changes=confident,reference_loss=ref_loss,loss=loss))
    return output


def compare(rows,control):
    """Bootstrap whole problems. Keep all solution tokens within each draw."""
    total=sum(x['labels'] for x in rows)
    require(len(rows)==len(control) and all(a['labels']==b['labels'] and a['problem']==b['problem']
            for a,b in zip(rows,control,strict=True)),'Mismatched coding controls')
    diff=[(x['labels'],x['loss']-y['loss'],x['correct']-y['correct'])
          for x,y in zip(rows,control,strict=True)]
    def aggregate(s):
        count,delta,acc=map(sum,zip(*s))
        return (100*math.expm1(delta/count),100*acc/count)
    ppl,top=aggregate(diff)
    rng=random.Random(720164)
    draws=2000
    samples=[aggregate(rng.choices(diff,k=len(diff))) for i in range(draws)]
    a,b=(sorted(k) for k in zip(*samples))
    return dict(control=control[0]['run'],test=rows[0]['run'],labels=total,
                ppl_pct=round(ppl,5),p025=round(a[49],5),p975=round(a[1949],5),
                accuracy_points=round(top,5),acc025=round(b[49],5),acc975=round(b[1949],5),
                lower_loss_tasks=sum(loss<0 for n,loss,k in diff))



def read(path):
    with path.open(newline="") as f:
        return parse(csv.DictReader(f))


def summarize(name, values):
    def total(k):
        return sum(r[k] for r in values)
    n = total("labels")
    mean = total("loss")/n
    return dict(run=name, problems=len(values), labels=n, nll=round(mean,8),
                ppl=round(math.exp(mean),6), correct=total("correct"),
                top1=round(100*total("correct")/n,5), top5=round(100*total("top5")/n,5),
                changed=n-total("same_top"), confident_changes=total("high_confidence_changes"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    args = p.parse_args()
    reference = read(args.reference)
    candidate = read(args.candidate)
    a = measure({"run":"reference"},reference,reference)
    b = measure({"run":"candidate"},reference,candidate)
    print(json.dumps(dict(reference=summarize("reference",a),
                          candidate=summarize("candidate",b),paired=compare(b,a)),indent=2))
