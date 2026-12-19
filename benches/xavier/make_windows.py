"""Build reproducible, separate source-file and English samples for score_windows.

Inputs are the upstream llama.cpp Git checkout and a local WikiText-2 archive.
Only filenames, hashes and scores belong in a shared report.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import zipfile

UPSTREAM = "8142a9c76663bf117b3583eea5c25f170f9e47f6"
TRAIN = "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def order(name):
    return sha(("xavier-muse-2048-v1/" + name).encode())


def code(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    entries = git("ls-tree", "-r", "--long", "-z", UPSTREAM).split(b"\0")
    files = []
    for entry in entries:
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, blob, size = meta.split()
        if kind != b"blob" or mode not in (b"100644", b"100755") or not 32000 <= int(size) <= 700000:
            continue
        name = path.decode()
        if any(v in name for v in ("vendor", "3rdparty", "third_party", "template-instances", "ggml-cuda.cu")):
            continue
        files.append((name, blob.decode()))
    seen = set()
    for lang, count, suffixes in [("Python", 16, (".py",)), ("C++", 16, (".cpp",)),
                                  ("C", 8, (".c",)), ("CUDA", 8, (".cu", ".cuh"))]:
        picked = 0
        for name, blob in sorted(files, key=lambda z: order(z[0])):
            if name.endswith(suffixes) and blob not in seen:
                data = git("cat-file", "blob", blob)
                try:
                    data.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if b"\0" in data:
                    continue
                seen.add(blob)
                yield lang, name, data
                picked += 1
                if picked == count:
                    break
        check(picked == count, "insufficient files for " + lang)


def prose(archive):
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo("wikitext-2-raw/wiki.train.raw")
        check(info.file_size == 10940747, "training split size")
        raw = z.read(info)
    check(sha(raw) == TRAIN, "unexpected WikiText-2 training split")
    starts = [m.start() for m in re.finditer(rb"(?m)^ = (?![=])", raw)] + [len(raw)]
    # The first article supplied the kernel calibration excerpt.
    names = [("train/%03d" % i, raw[starts[i]:starts[i+1]]) for i in range(1, len(starts)-1)
             if starts[i+1] - starts[i] >= 30000]
    check(len(names) >= 48, "insufficient English samples")
    for name, data in sorted(names, key=lambda z: order(z[0]))[:48]:
        yield "English", name, data


def build(repo, archive):
    samples, stream = [], bytearray(b"MSWIN001")
    # Interleave the two domains so a short test run covers both.
    for pair in zip(code(repo), prose(archive), strict=True):
        for lang, name, source in pair:
            # Keep a region around the middle to avoid common file headers.
            pos = int(order("middle/" + name)[:8], 16) % (len(source)-24000)
            offset = source.rfind(b"\n", 0, pos)+1
            data = source[offset:offset+24000].decode("utf-8", errors="ignore").encode()
            check(23996 <= len(data) <= 24000, "UTF-8 length")
            samples.append(dict(id=len(samples), language=lang, name=name, offset=offset,
                                document_sha256=sha(source), excerpt_sha256=sha(data)))
            stream.extend(struct.pack("<I", len(data)))
            stream.extend(data)
    check(len(samples)==96 and len({x["excerpt_sha256"] for x in samples})==96, "duplicate excerpt")
    return samples, bytes(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples, data = build(args.repo, args.archive)
    with args.output.open("xb") as f:
        f.write(data)
    with args.output.with_suffix(".csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0]))
        w.writeheader()
        w.writerows(samples)
    print(sha(data), len(samples), "documents")
