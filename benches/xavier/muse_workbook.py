"""Generate the fixed Muse multi-function workbook. Never run model-created code.

Use muse_groups.py to create the prompt file on the evaluation host. Do
not copy the grader, solutions or unit tests to the inference machine.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from muse_answers import fetch, require
from muse_chat import serve

PROMPTS = "e8ec808300a4502d662451880fd06f93b045d8c1690f3206ccfe73e4859fb178"
LIMIT = 6144


def fingerprint(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False).encode()).hexdigest()


def answer(sock, i, question):
    body = dict(messages=[dict(role="user", content=question)], reasoning_effort="low")
    prompt = fetch(sock, "/apply-template", body)["prompt"]
    require("Reasoning strength: 8." in prompt, "template effort")
    raw = dict(content=prompt, parse_special=True, add_special=not prompt.startswith("<|begin_of_text|>"))
    ids = fetch(sock, "/tokenize", raw)["tokens"]
    require(ids[0] == 200000 and ids.count(200000) == 1 and 0 < len(ids) <= 2048, "prompt IDs")
    request = dict(prompt=ids, n_predict=LIMIT, temperature=0.0, seed=72, cache_prompt=False,
                   stream=False, return_tokens=True)
    reply = fetch(sock, "/completion", request)
    t = reply["timings"]
    require(t["prompt_n"] == len(ids) == reply["tokens_evaluated"] and t.get("cache_n", 0) == 0 and
            not reply["truncated"] and 0 < t["predicted_n"] <= LIMIT+16, "response boundary")
    text = reply["content"]
    _, sep, final = text.rpartition(" to=user<|message|>")
    visible = 0
    if sep and final:
        raw = dict(content=final, parse_special=False, add_special=False)
        visible = len(fetch(sock, "/tokenize", raw)["tokens"])
    return dict(visible=visible, index=i, model_input=fingerprint(ids), prompt=fingerprint(question),
                text=text, stop=reply["stop_type"], limit=LIMIT, prefill=len(ids), generated=t["predicted_n"],
                draft=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, default=Path("build/bin/llama-server"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new JSONL file")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=70)
    args = p.parse_args()
    raw = args.prompts.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROMPTS, "prompt file changed")
    questions = json.loads(raw)
    require(0 <= args.start < args.stop <= len(questions) == 70, "request range")
    args.batch, args.effort, args.draft_tokens, args.chat = 2048, "low", 15, False
    with args.out.open("x") as out, serve(args) as sock:
        for i in range(args.start, args.stop):
            row = answer(sock, i, questions[i])
            require(row["draft"] > 0, "missing draft work")
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(i, row["stop"], row["generated"], row["visible"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
