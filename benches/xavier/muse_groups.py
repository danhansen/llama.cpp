"""Construct a fixed suite of multi-function Python requests offline."""
import hashlib
import json
from pathlib import Path

import argparse
import ast
import gzip
import warnings

from code_reference import convert

MB_SHA = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
PROMPT_SHA = "e8ec808300a4502d662451880fd06f93b045d8c1690f3206ccfe73e4859fb178"
HEADER="""I am preparing a small Python programming workbook. Please deliver a complete solution for each of the independent exercises below, in the given order.
For each exercise, give a short numbered heading and a single self-contained fenced python code block. Use the requested function name and interface. Include all imports in that block and use the standard library only. Add a helpful docstring with an example, and explain the approach and its time and auxiliary space complexity briefly in comments. Include a separate function named test_<function_name> in the same block with at least three meaningful assertions, including a valid edge case. Do not run any code at import time. Each block must work as a separate Python file.
"""


def key(label):
    return hashlib.sha256(("Xavier-Muse-72-v1/"+label).encode()).digest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def groups(humaneval, sanitized):
    data = humaneval.read_bytes()
    convert(data)
    he = sorted(map(json.loads, gzip.decompress(data).splitlines()),
                key=lambda t: int(t["task_id"].split("/")[1]))
    data = sanitized.read_bytes()
    require(hashlib.sha256(data).hexdigest() == MB_SHA, "sanitized MBPP hash")
    mb = {}
    for row in json.loads(data):
        i = row["task_id"]
        if not 11 <= i <= 510:
            continue
        # Read only the signature. Never execute a reference implementation.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            defs = {n.name: n for n in ast.parse(row["code"]).body if isinstance(n, ast.FunctionDef)}
            names = {n.id for t in row["test_list"] for n in ast.walk(ast.parse(t)) if isinstance(n, ast.Name)}
        name, = names.intersection(defs)
        interface = f"Use the interface def {name}({ast.unparse(defs[name].args)})."
        mb[i] = dict(entry=name, user=row["prompt"].strip()+"\n"+interface)
    items={"HE%d"%i:dict(entry=t["entry_point"],user=t["prompt"].strip())
           for i,t in enumerate(he)}
    items.update({"MB%d"%i:row for i,row in mb.items()})
    require(len(items)==421,"universe")
    # 24 requests with 3 HE, 46 with 2 HE. One group contains one extra MBPP task.
    bins=[[] for _ in range(70)]
    order=sorted(range(70),key=lambda i:key("bin%d"%i))
    sizes=[6+int(i==order[0]) for i in range(70)]
    for family in ("HE","MB"):
        ids=sorted((x for x in items if x.startswith(family)),key=key)
        for p,i in enumerate(order):
            n=2+int(p<24) if family=="HE" else sizes[i]-len(bins[i])
            for _ in range(n):
                j=next(j for j,x in enumerate(ids)
                       if items[x]["entry"] not in [items[t]["entry"] for t in bins[i]])
                bins[i].append(ids.pop(j))
        require(not ids,"all tasks assigned")
    result=[]
    for i,ids in enumerate(bins):
        ids.sort(key=lambda x:key("slot/"+x))
        parts=["Exercise %d\n%s"%(j+1,items[x]["user"]) for j,x in enumerate(ids)]
        require(len(ids)==len(set(items[x]["entry"] for x in ids))==sizes[i],"slots")
        prompt=HEADER+"\n"+"\n\n".join(parts)+"\n"
        require("<|" not in prompt and len(prompt)<30000,"message framing")
        result.append((prompt,[(x,items[x]) for x in ids]))
    return result


def serialize(req):
    data = (json.dumps([prompt for prompt, _ in req], ensure_ascii=False, indent=1)+"\n").encode()
    require(hashlib.sha256(data).hexdigest() == PROMPT_SHA, "workbook digest")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("humaneval", type=Path)
    p.add_argument("sanitized", type=Path)
    p.add_argument("prompts", type=Path)
    p.add_argument("--index", type=Path, help="optional private exercise map for grading on a separate host")
    args = p.parse_args()
    requests = groups(args.humaneval, args.sanitized)
    with args.prompts.open("xb") as f:
        f.write(serialize(requests))
    if args.index:
        index = [[dict(task=k, entry=t["entry"]) for k, t in group] for _, group in requests]
        with args.index.open("x") as f:
            json.dump(index, f, indent=2)
    print(PROMPT_SHA, len(requests), "prompts")
