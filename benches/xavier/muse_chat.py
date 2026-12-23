#!/usr/bin/env python3
"""Single-user Muse chat with an optional vision projector and DFlash2 draft."""
import argparse
from base64 import b64encode
import contextlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import glimmer_profile


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = os.fspath(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


@contextlib.contextmanager
def request(sock, uri, body=None, timeout=1800):
    with contextlib.closing(UnixHTTP(sock, timeout)) as conn:
        if body is None:
            conn.request("GET", uri)
        else:
            conn.request("POST", uri, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} {response.read(1024).decode(errors='replace')}")
            yield response


def command(args, sock):
    cmd = [
        str(args.server), "--host", str(sock), "--no-ui", "--no-slots", "--threads-http", "2",
        "-m", str(args.model), "-ngl", "99", "-lm", "dio", "-lzm", "on", "-fit", "off",
        "-np", "1", "-c", str(getattr(args, "context", 32768)), "-b", str(args.batch), "-ub", str(args.batch), "-fa", "on", "-t", "4",
        "--ctx-checkpoints", "0", "--cache-ram", "0", "--no-context-shift", "--no-mmproj",
        "--jinja", "--reasoning-effort", args.effort, "--temp", "0", "-s", "72",
    ]
    projector = getattr(args, "mmproj", None)
    if projector:
        i = cmd.index("--no-mmproj")
        cmd[i:i+1] = ["--mmproj", str(projector)]
        if getattr(args, "video_ffmpeg_dir", None):
            cmd.extend(("--video-ffmpeg-dir", str(args.video_ffmpeg_dir)))
    profile = getattr(args, "profile", None)
    if profile and profile.name == "balanced":
        cmd.extend(profile.args)
    elif not projector and os.environ.get("LLAMA_DFLASH_TREE", "0") in ("0", "1"):
        cmd.append("--backend-sampling")
    if args.draft:
        cmd += ["--spec-type", "draft-dflash2", "-md", str(args.draft), "-ngld", "99",
                "--spec-draft-n-max", str(args.draft_tokens), "--spec-draft-n-min", "1",
                "--spec-draft-p-min", "0"]
    if not args.chat or projector:
        cmd.append("--no-cache-prompt")
    return cmd


def environment(args):
    # The registry and scoring scripts supply their own manual environment
    # and use command() and serve() without going through this CLI parser.
    profile = getattr(args, "profile", None)
    return {**os.environ, **profile.env} if profile else os.environ.copy()


@contextlib.contextmanager
def serve(args):
    with tempfile.TemporaryDirectory(prefix="sm72-text-") as d:
        sock = Path(d) / "chat.sock"
        with (Path(d) / "server.log").open("w+b") as log:
            proc = subprocess.Popen(command(args, sock), stdin=subprocess.DEVNULL,
                                    env=environment(args),
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                started = time.monotonic()
                while True:
                    if proc.poll() is not None:
                        log.seek(max(0, log.tell()-2000))
                        raise RuntimeError(f"llama-server exited ({proc.returncode})\n{log.read().decode(errors='replace')}")
                    if time.monotonic()-started > 360:
                        raise TimeoutError("llama-server did not become ready")
                    if sock.exists():
                        try:
                            with request(sock, "/health", timeout=2) as response:
                                if json.load(response).get("status") == "ok":
                                    break
                        except (OSError, RuntimeError, http.client.HTTPException):
                            pass
                    time.sleep(.2)
                yield sock
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def answer(sock, history, args):
    data = dict(messages=history, max_tokens=args.tokens, temperature=0.0, seed=72, stream=True,
                reasoning_effort=args.effort, stream_options=dict(include_usage=True))
    parts = []
    ended = False
    stats = None
    reason = None
    with request(sock, "/v1/chat/completions", data) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                ended = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if event.get("timings"):
                stats = event["timings"]
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    parts.append(text)
                    print(text, end="", flush=True)
                if choice.get("finish_reason"):
                    reason = choice["finish_reason"]
    if not ended:
        raise RuntimeError("The server stopped mid-response")
    if not parts:
        raise RuntimeError("No final text received. Try a higher --tokens limit.")
    result = "".join(parts)
    if not result.endswith("\n"):
        print()
    if reason == "length":
        print("Generation reached the token limit.", file=sys.stderr)
    if args.timings:
        if stats is None:
            print("Server omitted token timings.", file=sys.stderr)
        else:
            rates = []
            for key, name in (("prompt", "Prefill"), ("predicted", "Decode")):
                n = stats.get(f"{key}_n", 0)
                rate = stats.get(f"{key}_per_second")
                if n and rate is not None:
                    rates.append(f"{name} {rate:.2f} tok/s ({n} tokens)")
            draft = stats.get("draft_n", 0)
            if draft:
                rates.append(f"Accepted {stats.get('draft_n_accepted', 0)}/{draft} drafts")
            if rates:
                print("  |  ".join(rates), file=sys.stderr)
    return result


def image_url(path):
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("Expected a PNG or JPEG image")
    return "data:" + mime + ";base64," + b64encode(data).decode("ascii")


def video_url(path):
    # The server probes and decodes this buffer using the MTMD video path.
    # Pass one local clip as a single media part, preserving temporal pooling.
    data = path.read_bytes()
    if len(data) >= 12 and data[4:8] == b"ftyp":
        mime = "video/mp4"
    elif data.startswith(b"\x1a\x45\xdf\xa3"):
        mime = "video/webm" if path.suffix.lower() == ".webm" else "video/x-matroska"
    else:
        raise ValueError("Expected an MP4, MOV, WebM or Matroska clip")
    return "data:" + mime + ";base64," + b64encode(data).decode("ascii")


def user_turn(text, image=None, video=None):
    if image and video:
        raise ValueError("Use a single image or video")
    if image or video:
        attachment = (dict(type="video_url", video_url=dict(url=video)) if video else
                      dict(type="image_url", image_url=dict(url=image)))
        text = [attachment, dict(type="text", text=text)]
    return dict(role="user", content=text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, default=Path("build/bin/llama-server"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--mmproj", type=Path, help="Enable the matching vision projector.")
    p.add_argument("--video-ffmpeg-dir", type=Path, help="Directory with ffmpeg and ffprobe (default: PATH).")
    media = p.add_mutually_exclusive_group()
    media.add_argument("--video", type=Path, help="Attach one local MP4, MOV, WebM or MKV clip to the first message.")
    media.add_argument("--image", type=Path, help="Attach a local PNG or JPEG to the initial user message.")
    p.add_argument("--context", type=int, choices=(32768, 65536, 131072, 131584), default=32768)
    p.add_argument("--preset", choices=("auto", "balanced", "manual"), default="auto",
                   help="Auto tunes the known text GGUFs on Xavier when no manual tuning is set.")
    p.add_argument("--global-kv", choices=("auto", "f16", "q4_1"), default="auto",
                   help="Balanced uses F16 at every context. Q4_1 packs only the target global cache.")
    p.add_argument("--dla-dir", type=Path, help="Use a trusted local directory of verified Glimmer DLA programs.")
    p.add_argument("--dla-layers", type=int, choices=(28, 39), help="Number of warm expansion layers.")
    p.add_argument("--dla-short", action="store_true", help="Also use verified 1024-token expansions with the 28-layer bank.")
    p.add_argument("--draft", type=Path, help="DFlash2 GGUF. Omit for direct generation.")
    p.add_argument("--draft-tokens", type=int, choices=range(1, 16), default=15)
    p.add_argument("--batch", type=int, choices=(256, 512, 1024, 2048))
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--effort", choices=("low", "medium", "high"), default="low")
    p.add_argument("--timings", action="store_true", help="Print server rates, including reasoning tokens, to stderr.")
    p.add_argument("--chat", action="store_true", help="Enter one turn per line. Use /clear or /quit.")
    p.add_argument("--serve", type=int, metavar="PORT", help="Run the local OpenAI-compatible API on 127.0.0.1.")
    p.add_argument("prompt", nargs="?", help="Use - to read the prompt from stdin.")
    args = p.parse_args()
    if sum((args.prompt is not None, args.chat, args.serve is not None)) != 1:
        p.error("Provide exactly one of a prompt, --chat or --serve PORT")
    if args.serve is not None and not 1024 <= args.serve <= 65535:
        p.error("Expected a local port in 1024..65535")
    if not 1 <= args.tokens < args.context:
        p.error(f"Expected a generation limit in 1..{args.context-1}")
    if args.image and (not args.mmproj or args.serve is not None):
        p.error("--image needs --mmproj and a prompt or --chat")
    if args.video and (not args.mmproj or args.serve is not None):
        p.error("--video needs --mmproj and a prompt or --chat")
    if args.video_ffmpeg_dir:
        if not args.mmproj or not args.video_ffmpeg_dir.is_dir():
            p.error("--video-ffmpeg-dir needs --mmproj and an existing directory")
        args.video_ffmpeg_dir = args.video_ffmpeg_dir.resolve()
    if args.video or args.video_ffmpeg_dir:
        search = str(args.video_ffmpeg_dir) if args.video_ffmpeg_dir else None
        for tool in ("ffmpeg", "ffprobe"):
            if not shutil.which(tool, path=search):
                p.error(f"Missing {tool} for video. Check PATH or pass --video-ffmpeg-dir")
    for path in (args.model, args.server, args.draft, args.mmproj, args.image, args.video):
        if path is not None and not path.is_file():
            p.error(f"Missing {path}")
    try:
        image = image_url(args.image) if args.image else None
        video = video_url(args.video) if args.video else None
    except ValueError as exc:
        p.error(str(exc))
    args.server = args.server.resolve()
    try:
        args.profile = glimmer_profile.select(args)
        args.batch = args.profile.batch
        if args.dla_dir:
            layers = int(args.profile.env["LLAMA_XAVIER_GLIMMER_BANK"])
            glimmer_profile.verify_provider(args.server)
            glimmer_profile.verify_assets(args.model, args.dla_dir, layers, short=args.dla_short)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.timings:
        print(f"Xavier preset {args.profile.name}, batch {args.batch}", file=sys.stderr)
    if args.serve is not None:
        args.chat = True
        cmd = command(args, "127.0.0.1")
        cmd.extend(("--port", str(args.serve), "--alias", "muse-glimmer"))
        os.execve(cmd[0], cmd, environment(args))
    if args.prompt == "-":
        args.prompt = sys.stdin.read()
    if not args.chat and not args.prompt.strip():
        p.error("Empty prompt")
    with serve(args) as sock:
        if not args.chat:
            answer(sock, [user_turn(args.prompt, image, video)], args)
            return
        history = []
        while True:
            if sys.stdin.isatty():
                print("You > ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip() == "/quit":
                break
            if not line.strip():
                continue
            if line.strip() == "/clear":
                history.clear()
                continue
            turn = user_turn(line.rstrip("\n"), image, video)
            try:
                text = answer(sock, history+[turn], args)
            except RuntimeError as e:
                print(f"{e}\nUse /clear to reset the conversation.", file=sys.stderr)
                continue
            image = video = None
            history.extend((turn, dict(role="assistant", content=text)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError, http.client.HTTPException) as exc:
        sys.exit(str(exc))
