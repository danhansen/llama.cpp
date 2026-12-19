"""Check retrieval of six current service ports in synthetic configuration files.

The final projection and the drafter can be tested together with a real chat
request. The labels are local. Do not give the computed answers to the server.
Use the same --start and --stop ranges in the two runs being compared.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from muse_chat import request, serve

DEPTHS = (1024, 2048, 4160, 8320, 16416, 31744)
WORDS = "ash brick cane dusk elm fern grape hill iris jade kite lake mint north oak pine".split()
NAMES = "bird cave dawn edge frost glow house lake mill pond rain reed rock sand tree wind".split()
N_TARGET = 6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(o):
    return hashlib.sha256(json.dumps(o, separators=(",", ":")).encode()).hexdigest()


def choices(task):
    # Sorted indices make the data and the labels independent of Python's RNG.
    def keys(kind, size):
        tag = f"routes-v1/{task}/{kind}/"
        return sorted(range(size), key=lambda x: hashlib.sha256((tag + str(x)).encode()).digest())

    names = [f"{WORDS[x % 16]}-{NAMES[x // 16 % 16]}-{100 + x // 256}"
             for x in keys("name", 51200)[:4096]]
    ports = [11000 + x for x in keys("port", 48000)[:4096]]
    return names, ports, keys("query", N_TARGET)


def make(task, data, n):
    names, ports, order = data
    require(24 <= n <= len(ports), "line count")
    source = names[:n]
    positions = [n*k // 100 for k in (2, 16, 32, 50, 70, 94)]
    targets = [source[positions[i]] for i in order]
    if task % 2:
        for old, new in zip((0, 1, 2), (56, 78, 98)):
            source[n*new // 100] = source[positions[old]]
    values = list(zip(source, ports[:n]))
    answers = [dict(values)[key] for key in targets]
    indices = [[i for i, x in enumerate(source) if x == key] for key in targets]
    require(len(set(answers)) == N_TARGET and sum(len(i)-1 for i in indices) == 3*(task % 2),
            "distinct targets")
    lines = "\n".join(f'    ("{key}", {port}),' for key, port in values)
    question = (
        "Read the following Python service registry. A later record for a name overrides "
        "any earlier port for that exact name.\n\n" + chr(96)*3 + "python\n"
        "ports = dict([\n" + lines + "\n])\n" + chr(96)*3 + "\n\n"
        "Return the final integer port values for the following service names, in the exact "
        "given order. Use the last value if a name repeats. Return only one JSON array "
        "of six integers. Do not include code fences or explanation.\n" + json.dumps(targets))
    return question, answers, indices


def fetch(sock, path, body):
    with request(sock, path, body) as r:
        return json.load(r)


def render(sock, question):
    params = dict(messages=[dict(role="user", content=question)], reasoning_effort="low")
    prompt = fetch(sock, "/apply-template", params)["prompt"]
    body = dict(content=prompt, add_special=not prompt.startswith("<|begin_of_text|>"), parse_special=True)
    return fetch(sock, "/tokenize", body)["tokens"]


def solve(sock, task):
    cap = DEPTHS[task // 2]
    data = choices(task)
    low, high = 24, min(4096, cap // 10)
    best = None
    while low <= high:
        n = (low + high) // 2
        query, _, _ = make(task, data, n)
        tokens = render(sock, query)
        if len(tokens) <= cap:
            best = n, tokens, digest(query)
            low = n + 1
        else:
            high = n - 1
    require(best and cap - 128 < len(best[1]) <= cap, "prompt budget")
    n, tokens, source_sha = best
    body = dict(prompt=tokens, temperature=0, n_predict=1024, seed=72, cache_prompt=False,
                stream=False, return_tokens=True)
    reply = fetch(sock, "/completion", body)
    t = reply["timings"]
    require(reply["tokens_evaluated"] == t["prompt_n"] == len(tokens) and
            t.get("cache_n", 0) == 0 and 0 < t["predicted_n"] <= 1024, "invalid token count")
    require(not reply["truncated"] or len(tokens) + t["predicted_n"] == 32768, "truncation")
    _, separator, answer = reply["content"].rpartition(" to=user<|message|>")
    return dict(task=task, lines=n, prompt=len(tokens), input_hash=digest(tokens), text_hash=source_sha,
                generated=t["predicted_n"], draft=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0),
                stop=reply["stop_type"], answer=answer.strip() if separator else None)


def grade(row):
    task = row["task"]
    question, expected, positions = make(task, choices(task), row["lines"])
    cap = DEPTHS[task // 2]
    require(row["text_hash"] == digest(question) and cap-128 < row["prompt"] <= cap, "source drift")
    try:
        values = json.loads(row["answer"]) if row["answer"] else None
    except (ValueError, RecursionError):
        values = None
    ok = (row["stop"] == "eos" and type(values) is list and len(values) == len(expected) and
          all(type(x) is int for x in values))
    correct = [bool(ok and values[i] == x) for i, x in enumerate(expected)]
    return ok, correct, expected, positions


def read(path):
    records = [json.loads(x) for x in path.read_text().splitlines()]
    index = {r["task"]: r for r in records}
    require(len(index) == len(records) and index and set(index) <= set(range(2*len(DEPTHS))), "tasks")
    return index


def compare(control, trial):
    a, b = read(control), read(trial)
    require(a.keys() == b.keys(), "coverage")
    summary = []
    for task in sorted(a):
        x, y = a[task], b[task]
        require(all(x[k] == y[k] for k in ("lines", "prompt", "input_hash", "text_hash")), "prompt mismatch")
        u, v = grade(x), grade(y)
        summary.append(dict(task=task, update=task % 2, prompt=x["prompt"], lines=x["lines"],
                            control=sum(u[1]), test=sum(v[1]), lost=sum(p and not q for p, q in zip(u[1], v[1])),
                            gained=sum(q and not p for p, q in zip(u[1], v[1])), control_json=int(u[0]),
                            test_json=int(v[0])))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("CONTROL", "TEST"))
    parser.add_argument("--server", type=Path, default=Path("build/bin/llama-server"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=2*len(DEPTHS))
    args = parser.parse_args()
    if args.compare:
        import csv
        data = compare(*args.compare)
        w = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
        return
    require(args.model and 0 <= args.start < args.stop <= 2*len(DEPTHS), "model and range")
    args.chat, args.draft_tokens, args.effort = False, 15, "low"
    with serve(args) as sock:
        for task in range(args.start, args.stop):
            row = solve(sock, task)
            require(bool(row["draft"]) == bool(args.draft), "unexpected draft count")
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
