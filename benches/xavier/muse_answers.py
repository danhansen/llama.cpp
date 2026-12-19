"""Create greedy Muse answer records and next-token replay inputs for HumanEval.

Model output is untrusted. No generated source or benchmark test is executed
by this script. For functional evaluation use a separate isolated grader.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

from code_reference import convert
from muse_chat import serve, request

PROMPTS = "eb2a2b2910a647f5a3f42a4cffba0ceb7909410a6ab0894d9b290e142b66cc8b"
INSTRUCTION = (
    "Solve the Python programming task below. Return one complete implementation in a "
    "single fenced Python code block, with any necessary imports, the specified function "
    "signature and function body. Include no tests, sample calls, explanations or other text.\n\n"
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def prepare(src, dst):
    data = src.read_bytes()
    convert(data)
    tasks = sorted(map(json.loads, gzip.decompress(data).splitlines()),
                   key=lambda t: int(t["task_id"].split("/")[1]))
    questions = json.dumps([t["prompt"] for t in tasks]).encode()
    require(hashlib.sha256(questions).hexdigest() == PROMPTS, "prompt checksum")
    with dst.open("xb") as f:
        f.write(questions)


def extract(text, stop):
    if stop != "eos":
        return "truncated", ""
    _, sep, final = text.rpartition(" to=user<|message|>")
    if not sep:
        return "missing_final", ""
    blocks = re.findall(r"(?ms)^[ \t]*\x60{3}(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)^[ \t]*\x60{3}[ \t]*\r?$",
                        final, flags=re.I)
    if len(blocks) != 1:
        return "format", ""
    return "block", blocks[0]


def fetch(sock, url, body):
    with request(sock, url, body) as f:
        return json.load(f)


def answer(sock, question, limit):
    msg = [dict(role="user", content=INSTRUCTION + question)]
    rendered = fetch(sock, "/apply-template", dict(messages=msg, reasoning_effort="low"))["prompt"]
    require("Reasoning strength: 8." in rendered, "unexpected reasoning effort")
    body = dict(content=rendered, parse_special=True, add_special=not rendered.startswith("<|begin_of_text|>"))
    prompt = fetch(sock, "/tokenize", body)["tokens"]
    require(prompt[0] == 200000 and prompt.count(200000) == 1, "begin token")
    require(len(prompt) + limit < 32768, "maximum context")
    body = dict(prompt=prompt, n_predict=limit, temperature=0, seed=72,
                cache_prompt=False, stream=False, return_tokens=True)
    result = fetch(sock, "/completion", body)
    tokens = result["tokens"]
    t = result["timings"]
    require(result["tokens_evaluated"] == t["prompt_n"] == len(prompt)
            and t.get("cache_n", 0) == 0 and not result["truncated"], "prefill")
    require(0 < len(tokens) == result["tokens_predicted"] == t["predicted_n"] <= limit, "generation")
    kind, solution = extract(result["content"], result["stop_type"])
    meta = dict(input_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                response_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                text_sha256=hashlib.sha256(json.dumps(result["content"], ensure_ascii=False).encode()).hexdigest(),
                extraction=kind, limit=limit, prompt=len(prompt), generated=len(tokens), draft=t.get("draft_n", 0),
                accepted=t.get("draft_n_accepted", 0))
    return prompt, tokens, solution, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="create the prompt file from this pinned HumanEval.jsonl.gz")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--server", type=Path, default=Path("build/bin/llama-server"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=1536, help="maximum generated tokens, including reasoning")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(164)))
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.prompts)
        return
    require(0 < args.tokens and args.model and args.out and args.tasks == sorted(set(args.tasks))
            and min(args.tasks) >= 0 and max(args.tasks) < 164, "model, output and ordered task IDs")
    raw = args.prompts.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROMPTS, "unexpected prompt file")
    data = json.loads(raw)
    args.chat, args.effort, args.draft_tokens = False, "low", 15
    args.out.mkdir(mode=0o700)
    with serve(args) as sock, (args.out / "solutions.jsonl").open("x") as answers, \
            (args.out / "metadata.jsonl").open("x") as info, (args.out / "trace.ids").open("x") as trace:
        for i in args.tasks:
            inputs, ids, solution, result = answer(sock, data[i], args.tokens)
            require(bool(result["draft"]) == bool(args.draft), "unexpected draft behavior")
            name = f"HumanEval/{i}"
            print(json.dumps(dict(task_id=name, solution=solution)), file=answers, flush=True)
            print(json.dumps(dict(task_id=name, **result)), file=info, flush=True)
            print(i, len(inputs), len(ids), *inputs, *ids, file=trace, flush=True)
            print(name, result["extraction"], len(ids), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
