"""Prepare a non-executable prompt and solution stream from pinned HumanEval data."""
from pathlib import Path
import gzip
import hashlib
import json
import struct
import sys
import urllib.request

REV='b9453e8f1865df0a0057a1383767caa400acfbcf'
URL=f'https://raw.githubusercontent.com/openai/human-eval/{REV}/data/HumanEval.jsonl.gz'
SOURCE='b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef'
RECORDS='8382eb6b7cea7a261e250369712f587b7ab6ac0060536925d1031e8d685df73c'


def convert(raw):
    if hashlib.sha256(raw).hexdigest()!=SOURCE:
        raise ValueError('Changed HumanEval data')
    items=[json.loads(s) for s in gzip.decompress(raw).splitlines()]
    items.sort(key=lambda d:int(d['task_id'].split('/')[1]))
    data=bytearray(b'HENLLv01')
    for i,row in enumerate(items):
        if row['task_id']!=f'HumanEval/{i}':
            raise ValueError('Wrong problem order')
        for k in ('prompt','canonical_solution'):
            value=row[k].encode('utf-8')
            if not 0<len(value)<=4096:
                raise ValueError('Bad text size')
            data+=struct.pack('<I',len(value))+value
    if len(items)!=164 or hashlib.sha256(data).hexdigest()!=RECORDS:
        raise ValueError('Incorrect record stream')
    return bytes(data)


if __name__=='__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('Usage: code_reference.py records.bin [HumanEval.jsonl.gz]')
    file=Path(sys.argv[1])
    if file.exists():
        if hashlib.sha256(file.read_bytes()).hexdigest()!=RECORDS:
            raise ValueError('Unrecognized existing file')
    else:
        if len(sys.argv)==3:
            raw=Path(sys.argv[2]).read_bytes()
        else:
            with urllib.request.urlopen(URL,timeout=90) as r:
                raw=r.read(100000)
        stream=convert(raw)
        with file.open('xb') as f:
            f.write(stream)
    print(RECORDS,file)
