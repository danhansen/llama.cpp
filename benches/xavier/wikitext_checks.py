"""Create or compare fixed WikiText-2 excerpts for the generic_loss utility."""
import argparse
import json
from code_scores import measure, read, compare, summarize, require
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import struct
import zipfile

H=hashlib.sha256


def prepare(archive, split):
    hashes = {"test":"173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08",
              "valid":"4cd0f6876d07a413aa911261ff6d363c72d757d47f0fdd6015702014c89cb9c7"}
    if split not in hashes:
        raise ValueError("Unknown split")
    if H(archive.read_bytes()).hexdigest()!="ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11":
        raise ValueError("Unexpected WikiText-2 archive")
    source=zipfile.ZipFile(archive).read(f"wikitext-2-raw/wiki.{split}.raw")
    if H(source).hexdigest()!=hashes[split]:
        raise ValueError("Unexpected test set")
    by_article=defaultdict(list)
    article=-1
    for ix,line in enumerate(source.decode().splitlines()):
        if line.startswith(" = ") and not line.startswith(" = = "):
            article+=1
        if article<0 or line.strip().startswith("="):
            continue
        tokens=list(re.finditer(r"\S+",line))
        if len(tokens)<140:
            continue
        # Keep original Unicode, case, punctuation and word separators.
        prefix=line[tokens[0].start():tokens[79].end()]
        piece=line[tokens[79].end():tokens[139].end()]
        h=H(("xavier72/"+str(ix)).encode()).digest()
        by_article[article].append((h,ix,prefix,piece))
    # Round-robin by article. The hash is a reproducible tie breaker and is
    # independent of all model results.
    order=sorted((k,h,ix,i,q,a) for i,group in by_article.items()
                 for k,(h,ix,q,a) in enumerate(sorted(group)))[:164]
    if len(order)!=164:
        raise ValueError("Missing cases")
    data=bytearray(b"HENLLv01")
    meta=[]
    for problem,(_,_,ix,article,q,a) in enumerate(order):
        meta.append((problem,article,ix))
        for s in [q,a]:
            raw=s.encode()
            require(0<len(raw)<=4096,"excerpt length")
            data.extend(struct.pack("<I",len(raw))+raw)
    return data,meta


def clustered(scores, indices):
    groups = defaultdict(list)
    for (index, article, _), score in zip(indices, scores, strict=True):
        require(score["problem"] == index, "sample order")
        groups[article].append(score)
    return [dict(run=scores[0]["run"], problem=article,
                 **{k:sum(r[k] for r in groups[article]) for k in ("labels", "correct", "loss")})
            for article in sorted(groups)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("split", choices=("test", "valid"))
    parser.add_argument("--muse", action="store_true", help="Verify the released Muse tokenizer and sample order")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", type=Path)
    action.add_argument("--compare", type=Path, nargs=2, metavar=("STOCK", "CANDIDATE"))
    options = parser.parse_args()
    data, meta = prepare(options.archive, options.split)
    if options.write:
        with options.write.open("xb") as f:
            f.write(data)
        print(H(data).hexdigest(), len(meta), "paragraphs,", len({x[1] for x in meta}), "articles")
    else:
        ref, candidate = map(read, options.compare)
        if options.muse:
            expected = {"test":"42aeda4c04cca1bf0bcdedae0c3de4829ca2cad652e1ae79292032ce45a89e56",
                        "valid":"46df6acd30118a42731b3c0c87d1e26de35de697f42be1211005f405d4a8af68"}
            hashes = "".join(doc[0]["sequence_hash"] + "\n" for doc in ref)
            require(H(hashes.encode()).hexdigest() == expected[options.split], "wrong split, tokenizer or sample order")
        a = measure({"run":"reference"}, ref, ref)
        b = measure({"run":"candidate"}, ref, candidate)
        print(json.dumps(dict(input_sha256=H(data).hexdigest(), split=options.split,
                              articles=len({x[1] for x in meta}), reference=summarize("reference", a),
                              candidate=summarize("candidate", b),
                              paired=compare(clustered(b,meta), clustered(a,meta))), indent=2))
