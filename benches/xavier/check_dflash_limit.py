"""DFlash2 exact-fill regression on a 512-position Muse server.

Run with the target, DFlash2 draft and CUDA source file specified in MUSE.md.
The check never runs model output. Each case records a digest of all token IDs.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import tempfile
import time

from muse_chat import command, request


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(sock, path, payload=None):
    with request(sock, path, payload) as res:
        return json.load(res)


def inputs(sock, source):
    def tokenize(text, special=True, add=False):
        body = dict(content=text, parse_special=special, add_special=add)
        return fetch(sock, "/tokenize", body)["tokens"]

    marker = "XAVIER_SOURCE_MARKER"
    message = ("Here is background source code for reference.\n" + marker +
               "\nEnd of source.\nWrite a C function to count set bits in a 32-bit unsigned integer. "
               "Include a test for the high bit.")
    params = dict(messages=[dict(role="user", content=message)], reasoning_effort="low")
    text = fetch(sock, "/apply-template", params)["prompt"]
    ids = tokenize(text, add=not text.startswith("<|begin_of_text|>"))
    key = tokenize(marker, special=False)
    k, = [i for i in range(len(ids)) if ids[i:i+len(key)] == key]
    corpus = tokenize(source, special=False)
    size = 512 - len(ids) + len(key)
    check(k <= 248 and k + size >= 376 and size <= len(corpus), "unexpected chat template")
    return ids[:k] + corpus[:size] + ids[k+len(key):]


def run(sock, source):
    tokens = inputs(sock, source)
    paths = []
    for budget in (1, 2, 3, 8, 14, 15, 16, 17, 18, 24, 32, 33, 64, 128):
        prompt = tokens[:248] + tokens[248+budget:]
        body = dict(prompt=prompt, n_predict=budget, temperature=0, seed=72, cache_prompt=False,
                    return_tokens=True, stream=True)
        out = []
        last = None
        with request(sock, "/completion", body) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                part = line[5:].strip()
                if part == b"[DONE]":
                    break
                chunk = json.loads(part)
                out.extend(chunk.get("tokens", []))
                if chunk.get("stop"):
                    last = chunk
                    break
        check(last and last["stop_type"] == "limit" and last["truncated"], "expected context limit")
        check(len(out) == budget == last["tokens_predicted"], "incomplete output")
        check(last["tokens_evaluated"] == 512 - budget and last["timings"].get("cache_n", 0) == 0, "prompt")
        check((last["timings"].get("draft_n", 0) > 0) == (budget >= 16), "draft block selection")
        print(budget, hashlib.sha256(json.dumps(out).encode()).hexdigest(), flush=True)
        paths.append([budget, len(prompt), len(out), *prompt, *out])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=Path("build/bin/llama-server"))
    for arg in ("model", "draft", "source"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="write prompt and output IDs for the replay_tokens checker")
    args = parser.parse_args()
    args.batch, args.draft_tokens, args.chat, args.effort = 512, 15, False, "low"
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "test.sock"
        cmd = command(args, sock)
        cmd[cmd.index("-c") + 1] = "512"
        cmd += ["-lv", "4"]
        log = Path(tmp) / "server.log"
        with log.open("wb") as stream:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline:
                    check(proc.poll() is None, "server exited")
                    if sock.exists():
                        try:
                            if fetch(sock, "/health")["status"] == "ok":
                                break
                        except (OSError, RuntimeError, http.client.HTTPException):
                            pass
                    time.sleep(.1)
                else:
                    raise TimeoutError("server startup")
                paths = run(sock, args.source.read_text())
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        check(proc.returncode == 0, f"server failed on shutdown ({proc.returncode})")
        text = log.read_text(errors="replace")
        check("draft: llama_process returned" not in text and "failed to find a memory slot" not in text,
              "draft exceeded available capacity")
    if args.trace:
        with args.trace.open("x") as f:
            for row in paths:
                print(*row, file=f)


if __name__ == "__main__":
    main()
