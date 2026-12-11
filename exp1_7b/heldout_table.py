"""Frozen-panel joins and paired comparisons for the four P0.1 control policies."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HISTORICAL=('pure','diversity')
SINGLES={'single-devstral':0,'single-gemma':1,'single-qwen3':2}
NEW=('step-0',*SINGLES)
PROTOCOL_SHA='fdc8354aa9ab2d57ffa867946d854a50492acff8c969f0cafd78b484f3ce8909'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):
            digest.update(block)
    return digest.hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def panel(root):
    root=Path(root)
    if sha(root/'protocol.json')!=PROTOCOL_SHA:raise ValueError('changed reference protocol')
    p=json.loads((root/'protocol.json').read_text())
    result=[]
    for filename,key in [('test.jsonl.gz','test_sha256'),('prompts.jsonl.gz','prompts_sha256')]:
        if sha(root/filename)!=p[key]:raise ValueError(f'changed {filename}')
        with gzip.open(root/filename,'rt') as f:result.append([json.loads(l) for l in f])
    tasks,prompts=result
    if (len(tasks)!=p['questions'] or len(prompts)!=len(tasks) or
        len({t['id'] for t in tasks})!=len(tasks) or Counter(t['domain'] for t in tasks)!=p['counts']):
        raise ValueError('invalid frozen panel')
    for i,(t,r) in enumerate(zip(tasks,prompts)):
        if (r['id']!=t['id'] or r['index']!=i or r['domain']!=t['domain'] or
            r['worker_seed']!=70000+10*i or r['planner_seed']!=7+i or ids_hash(r['tokens'])!=r['prompt_sha256']):
            raise ValueError(f'prompt mismatch at {i}')
    return p,tasks,prompts


def read_outcomes(root,arm,tasks,test_hash):
    folder=Path(root)/arm/'outcomes'
    expected={f'{i:03d}.json' for i in range(len(tasks))}
    if {p.name for p in folder.glob('*.json')}!=expected:raise ValueError(f'incomplete outcomes for {arm}')
    metrics=[]
    for i,t in enumerate(tasks):
        r=json.loads((folder/f'{i:03d}.json').read_text())
        if (r['index']!=i or r['arm']!=arm or r['domain']!=t['domain'] or r['task_id']!=t['id']
            or r['test_sha256']!=test_hash or type(r['valid']) is not bool or type(r['correct']) is not bool
            or (r['correct'] and not r['valid'])):raise ValueError(f'{arm} mismatched at {i}')
        route=[c['worker'] for c in r['calls']]
        metrics.append(dict(correct=int(r['correct']),valid=int(r['valid']),calls=len(route),route=route,
                            service_seconds=sum(c['seconds'] for c in r['calls'])))
    return metrics


def historical(root,tasks,protocol,paired_csv=None):
    path=Path(paired_csv) if paired_csv else Path(root)/'paired-results.csv'
    if not path.exists() and paired_csv is None:
        return {a:read_outcomes(root,a,tasks,protocol['test_sha256']) for a in HISTORICAL}
    with path.open(newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=len(tasks):raise ValueError('incomplete reference CSV')
    by_id={r['task_id']:r for r in rows}
    if len(by_id)!=len(rows) or set(by_id)!={t['id'] for t in tasks}:raise ValueError('reference IDs do not match')
    result={a:[] for a in HISTORICAL}
    for i,t in enumerate(tasks):
        r=by_id[t['id']]
        if int(r['index'])!=i or r['domain']!=t['domain']:raise ValueError('reference index or domain mismatch')
        for a in HISTORICAL:
            correct,valid,calls=(int(r[a+'_'+k]) for k in ('correct','valid','calls'))
            route=[int(x) for x in r[a+'_route'].split('-') if x]
            if not 0<=correct<=valid<=1 or len(route)!=calls or any(x not in range(3) for x in route):
                raise ValueError('invalid historical metric')
            result[a].append(dict(correct=correct,valid=valid,calls=calls,route=route,service_seconds=None))
    for a in HISTORICAL:
        if (Path(root)/a/'outcomes').is_dir():
            raw=read_outcomes(root,a,tasks,protocol['test_sha256'])
            for x,y in zip(result[a],raw):
                if any(x[k]!=y[k] for k in ('valid','correct','route','calls')):raise ValueError('reference CSV disagrees with raw')
            result[a]=raw
    return result


def paired_stats(by_domain, macro=False):
    """One bootstrap draw resamples whole question pairs within each domain."""
    rng=np.random.default_rng(7); draws=np.zeros(10000); point=0.
    size=sum(len(ds) for ds in by_domain)
    wins=losses=0
    for ds in by_domain:
        n=len(ds); weight=1/len(by_domain) if macro else n/size
        c=Counter(ds);w,l=c[1],c[-1];wins+=w;losses+=l
        sim=rng.multinomial(n,[l/n,c[0]/n,w/n],size=len(draws))
        draws+=weight*(sim[:,2]-sim[:,0])/n;point+=weight*(w-l)/n
    # McNemar is always a question-weighted test; do not label it a macro test.
    p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(delta=point,ci95=np.quantile(draws,[.025,.975]).tolist(),
                wins=wins,losses=losses,question_mcnemar_p=p)


def make_table(tasks, arms):
    observed={t['domain'] for t in tasks}
    domains=[d for d in ('taco','musique','dapo','logiqa') if d in observed]
    if set(domains)!=observed:raise ValueError('unexpected evaluation domain')
    groups={d:[i for i,t in enumerate(tasks) if t['domain']==d] for d in domains}
    result=[]
    for arm,values in arms.items():
        if len(values)!=len(tasks):raise ValueError('incomplete comparison arm')
        for domain in ('overall','macro',*domains):
            strata=list(groups.values()) if domain in ('overall','macro') else [groups[domain]]
            indices=[i for ix in strata for i in ix];macro=domain=='macro'
            def avg(key):
                if any(values[i][key] is None for i in indices):return None
                if macro:return float(np.mean([np.mean([values[i][key] for i in ix]) for ix in strata]))
                return float(np.mean([values[i][key] for i in indices]))
            row=dict(arm=arm,domain=domain,n=len(indices),correct=sum(values[i]['correct'] for i in indices),
                     accuracy=avg('correct'),valid_rate=avg('valid'),calls_per_question=avg('calls'),
                     worker_service_seconds_per_question=avg('service_seconds'))
            counts=Counter(w for i in indices for w in values[i]['route'])
            row['worker_step_shares']={str(w):counts[w]/sum(counts.values()) if counts else 0 for w in range(3)}
            for ref in HISTORICAL:
                ds=[[values[i]['correct']-arms[ref][i]['correct'] for i in ix] for ix in strata]
                row['vs_'+ref]=paired_stats(ds,macro)
            result.append(row)
    return result
