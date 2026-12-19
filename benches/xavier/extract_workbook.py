"""Map Muse workbook answers to testable blocks on an isolated evaluation host.

No benchmark or model code is run. Assign hidden, extra and own verdicts
in a separate sandbox before passing the CSV to long_scores.py. Do not
paste untrusted blocks into a shell or import them into this process.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import warnings

from muse_workbook import LIMIT, PROMPTS, fingerprint, require

BLOCK = re.compile(r"^[ \t]*\x60{3}(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)^[ \t]*\x60{3}[ \t]*\r?$", re.I|re.M|re.S)


def extract(r):
    if r["stop"]!="eos":
        return "truncated",[]
    _,sep,final=r["text"].rpartition(" to=user<|message|>")
    if not sep:
        return "missing_final",[]
    result=[]
    for block in BLOCK.findall(final):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",SyntaxWarning)
                body=ast.parse(block).body
            names=[f.name for f in body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef))]
            tests={f.name:sum(isinstance(x,ast.Assert) for x in ast.walk(f))
                   for f in body if isinstance(f,ast.FunctionDef) and f.name.startswith("test_")}
            docs={f.name for f in body if isinstance(f,ast.FunctionDef) and ast.get_docstring(f)}
            result.append((block,names,tests,docs))
        except (SyntaxError,ValueError,RecursionError,OverflowError):
            result.append((block,[],{},set()))
    return "missing_block",result


def split(mode, prompts, index, files):
    seen = set()
    for file in files:
        with file.open() as src:
            for line in src:
                answer = json.loads(line)
                i = answer["index"]
                require(0 <= i < len(index) and i not in seen and answer["limit"] == LIMIT and
                        answer["prompt"] == fingerprint(prompts[i]), "request drift or overlap")
                seen.add(i)
                failed, blocks = extract(answer)
                for j, item in enumerate(index[i]):
                    name, task = item["entry"], item["task"]
                    matches = [k for k, b in enumerate(blocks) for f in b[1] if f == name]
                    pos = count = doc = 0
                    code = ""
                    hidden = "ambiguous" if len(matches) > 1 else failed
                    extra, own = "na", "missing"
                    if len(matches) == 1:
                        pos = matches[0]+1
                        code, _, examples, docs = blocks[pos-1]
                        hidden = "pending"
                        if task.startswith("HE"):
                            extra = "pending"
                        doc = int(name in docs)
                        if "test_"+name in examples:
                            count = examples["test_"+name]
                            own = "pending"
                    row = dict(mode=mode, request=i, task=task, slot=j+1, size=len(index[i]), entry=name,
                               input_hash=answer["model_input"], reply_hash=fingerprint(answer["text"]),
                               code_hash=fingerprint(code) if code else "", prefill=answer["prefill"],
                               stop=answer["stop"], generated=answer["generated"], visible=answer["visible"],
                               blocks=len(blocks), block=pos, docstring=doc, assertions=count, own=own,
                               hidden=hidden, extra=extra)
                    yield row, code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--out", type=Path, required=True, help="new private output directory")
    p.add_argument("answers", type=Path, nargs="+")
    args = p.parse_args()
    raw = args.prompts.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROMPTS, "questions")
    questions, index = json.loads(raw), json.loads(args.index.read_bytes())
    require(len(index) == len(questions) == 70 and sum(map(len, index)) == 421 and
            len({t["task"] for group in index for t in group}) == 421, "workbook index")
    args.out.mkdir(mode=0o700)
    with (args.out/"solutions.jsonl").open("x") as out, (args.out/"verdicts.csv").open("x", newline="") as f:
        writer = None
        for row, source in split(args.mode, questions, index, args.answers):
            if source:
                print(json.dumps(dict(task=row["task"], code_hash=row["code_hash"], source=source)), file=out)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
        require(writer is not None, "no responses")


if __name__ == "__main__":
    main()
