"""Check a CUDA 12.x sm_72 mm.cu.o against a known-good object built with the same flags."""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path


def key(name):
    # The verification experiments append default-false template parameters.
    # Match only the three affected kernel families. Fail on any collision.
    if re.match(r"_Z\d+sm72_(?:pair|split|tile)_q4I", name):
        return re.sub(r"(?:Lb0E)+(?=Ev)", "", name)
    return name


def read(tool, obj):
    sass = subprocess.check_output([tool, "-arch", "sm_72", "-sass", obj], text=True)
    entries = {}
    for part in re.split(r"(?m)^\s*Function\s*:\s*", sass)[1:]:
        name = part.split()[0]
        body = re.findall(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/", part)
        slots = re.findall(r"(?m)^\s*/\*([0-9a-fA-F]{4,})\*/", part)
        if not slots or len(body) != 2 * len(slots) or any(int(s, 16) != i*16 for i, s in enumerate(slots)):
            raise ValueError(f"Unrecognized instruction encoding for {name} in {obj}")
        label = key(name)
        if label in entries:
            raise ValueError(f"Ambiguous name {label} in {obj}")
        digest = hashlib.sha256(bytes.fromhex("".join(body))).hexdigest()
        # Local accesses are static instructions. Check ptxas to distinguish
        # stack objects from spills. Counts include padding and dead paths.
        local = len(re.findall(r"\b(?:STL|LDL)(?:\.|\s)", part))
        entries[label] = (digest, len(slots), local)
    if not any("sm72_tile_q4I" in name for name in entries):
        raise ValueError(f"No SM72 Q4 verification code in {obj}")
    return entries


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("control", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--cuobjdump", default="cuobjdump")
    args = cli.parse_args()
    control = read(args.cuobjdump, args.control)
    new = read(args.cuobjdump, args.candidate)
    changed = 0
    for name, (_, slots, local) in control.items():
        if name not in new:
            print("missing", name)
        elif control[name] != new[name]:
            print(f"changed {name} slots={slots}->{new[name][1]} local_ops={local}->{new[name][2]}")
        else:
            continue
        changed += 1
    print(f"{len(control)-changed}/{len(control)} original bodies match, {len(new.keys()-control.keys())} added")
    return int(changed != 0)


if __name__ == "__main__":
    sys.exit(main())
