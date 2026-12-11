"""Frozen four-domain protocol and signed manifests. No services are contacted here."""
import gzip
import hashlib
import itertools
import json
import os
from collections import Counter
from pathlib import Path
from uuid import uuid4

from heldout_table import PROTOCOL_SHA, sha
from sft_warmstart import DOMAINS, digest, select_pool

POOL='32a980d616494f327785e71ee956ea98af19abcb7abbdfd9061bbeaac515362e'
WEIGHTS='4ee0cdd3fc3e347e8328845752d7c865754b0b97ccadfa5a2f0eba210f34618f'
PROTOCOL='step2-4dom-v1'
ALPHAS=(0.,.05,.15,.30)
KAPPAS=(5,10)


def save(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
    os.replace(tmp,path)


def read_rows(path):
    with gzip.open(path,'rt') as file:
        return [json.loads(line) for line in file]


def validate(parts):
    intersections={}
    for a,b in itertools.combinations(parts,2):
        ids={r['id'] for r in parts[a]} & {r['id'] for r in parts[b]}
        ta={' '.join(r['question'].split()) for r in parts[a]}
        tb={' '.join(r['question'].split()) for r in parts[b]}
        intersections[a+'/'+b]={'id':len(ids),'question':len(ta&tb)}
        if ids or ta&tb:raise ValueError(f'leakage between {a} and {b}')
    for name,rows in parts.items():
        if len({r['id'] for r in rows})!=len(rows):raise ValueError(f'duplicate ID in {name}')
    return intersections


def splits(train_file,frozen):
    if sha(frozen/'protocol.json')!=PROTOCOL_SHA:raise ValueError('changed heldout manifest')
    meta=json.loads((frozen/'protocol.json').read_text())
    if sha(train_file)!=meta['train_sha256'] or sha(frozen/'test.jsonl.gz')!=meta['test_sha256']:
        raise ValueError('dataset checksum changed')
    train,blind=read_rows(train_file),read_rows(frozen/'test.jsonl.gz')
    pool=select_pool(train,blind)
    if len(train)!=3840 or len(blind)!=385 or digest([r['id'] for r in pool])!=POOL:
        raise ValueError('unexpected frozen split')
    parts=dict(rl_prefix=train[:960],sft_pool=pool,graft_train=[],graft_val=[],blind=blind)
    used={r['id'] for r in train[:960]+pool}
    count=Counter()
    for row in train:
        if row['id'] in used:continue
        d=row['domain'];i=count[d];count[d]+=1
        if i<150:parts['graft_train' if i<100 else 'graft_val'].append(row)
    if count!=dict.fromkeys(DOMAINS,570):raise ValueError('unexpected eligible population')
    audit=dict(overlap=validate(parts),train_sha=meta['train_sha256'],test_sha=meta['test_sha256'],
               sets={k:dict(n=len(v),domains=Counter(r['domain'] for r in v),ids_sha=digest([r['id'] for r in v])) for k,v in parts.items()})
    return parts,audit


def checkpoint(path):
    weights=sorted(path.glob('*.safetensors'))
    hashes={p.name:sha(p) for p in weights}
    actual=hashlib.sha256(''.join(n+h for n,h in hashes.items()).encode()).hexdigest()
    if actual!=WEIGHTS:raise ValueError('not the locked sft-drgrpo-s60 checkpoint')
    return dict(directory=str(path),sha256=hashes,fingerprint=actual)
