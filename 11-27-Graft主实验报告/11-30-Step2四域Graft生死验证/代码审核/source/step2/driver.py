import argparse
import itertools
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

from executor import Engine,Transport
from experiment import adapt,blind,load_locked,unique_calls
from fugu_ultra_repro.conductor import parse_workflow
from fugu_ultra_repro.graft.features import FrozenEncoder
from fugu_ultra_repro.graft.fork import eligible
from heldout_baselines import DIRECT_TASK
from method import dataset
from planner import generate,load_plans
from protocol import checkpoint,read_rows,save,splits
from responses import Responses

OPS=Path('/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations')
OP=OPS/'exp1-pure-grpo-base'
V2=OPS/'p05-lineb-v2-00CD1k41/lineb-v2-2SukcU7w'
BASE=V2/'update/policy-step-60'
FROZEN=OP/'paired-heldout-9b-s240-98imOOJs'
ENC=Path('/mnt/shared-storage-user/solution/tangjia/models/sentence-transformers--all-MiniLM-L6-v2')
LIMITS={'base':0,'aa':0,'probe':800,'bandit':1000,'validation':1000,
        'rloo-zero':400,'rloo-main':400,'continued':1000,'blind':2600}


def budget_audit():
    # Past workflow structure only, never previous correctness, rewards or answers as selection features.
    folder=V2/'heldout-final/sft-drgrpo-s60/outcomes'
    hist=[];direct=0;rows=[]
    for p in sorted(folder.glob('*.json')):
        r=json.loads(p.read_text())
        try:steps=parse_workflow(r['workflow'],range(3))
        except ValueError:steps=[]
        route=[s.worker for s in steps]
        rows.append(dict(task=dict(id=p.stem),seed=7,steps=steps,old=route))
        ancestors=[]
        for s in steps:
            a=set(s.access)
            for j in s.access:a.update(ancestors[j])
            ancestors.append(a)
        lat=sum(2**len(a) for a in ancestors)
        same=bool(steps and steps[0].subtask==DIRECT_TASK)
        direct+=len(steps)==1 and same
        upstream=[k for k in range(len(steps)-1) if eligible(steps,k)]
        pr=int(bool(steps))+bool(upstream)
        # Last and the chosen singleton upstream probe already exist; all-API may reuse more.
        all_extra=sum(bool(ancestors[k]) or k not in ([len(steps)-1]+upstream[:1]) for k in range(len(steps)))
        hist.append((len(steps),pr,all_extra,lat,int(not same)))
    if len(hist)!=385:raise ValueError('incomplete historical plan metadata')
    avg=lambda col:sum(r[col] for r in hist)/len(hist)
    from method import control
    base=[r['old'] for r in rows]
    arms={name:[control(route,name) for route in base] for name in ('base','last','all')}
    # Sweep the unknown fraction of multistep plans producing a distinct mixed route.
    # Register two opposite downstream choices for the same upstream switch.
    order=[i for i,route in enumerate(base) if len(route)>1]
    random.Random(731).shuffle(order)
    def scenario(fraction):
        extra=[v.copy() for v in base];extra_last=[v.copy() for v in arms['last']]
        for i in order[:math.ceil(len(order)*fraction)]:
            first=i%(len(base[i])-1)
            extra[i][first]=3;extra_last[i][first]=3
        grid={0:dict(arms,mixed=extra,mixed_last=extra_last)}
        val=unique_calls(rows,grid,None,include_direct=False)
        return dict(validation=math.ceil(200*val/len(rows)),blind_shared=unique_calls(rows,grid,None))
    probe=math.ceil(400*avg(1));bandit=math.ceil(400*avg(2))
    main=min(1000,probe+400)
    fixed=probe+bandit+800+main
    scenarios={}
    for f in (0,.25,.5,1):
        result=scenario(f)
        subtotal=fixed+sum(result.values())
        result.update(total_without_continued_blind=subtotal,
                      total_with_385_continued_and_3pct_failures=math.ceil(1.03*(subtotal+385)))
        scenarios[str(f)]=result
    full=math.ceil(200*avg(3))+sum(r[3]+r[4] for r in hist)
    bounds=[scenarios['0']['total_without_continued_blind'],scenarios['0.5']['total_with_385_continued_and_3pct_failures']]
    return dict(stage_limits=LIMITS,global_max=5000,protocol='historical structure with explicit hypothetical route-mix sensitivity',
                historical=dict(n=len(hist),lengths=Counter(r[0] for r in hist),exact_direct_single=direct),
                probe=probe,bandit=bandit,continued_train_ceiling=main,stage3_each=400,
                scenarios=scenarios,expected_total_range=bounds,estimated_headroom=5000-bounds[1],
                range_assumptions='0 to 50% of multistep plans add a paired mixed upstream route with/without last swap; continued blind adds 0 to 385 unique calls; 3% attempted failures in high scenario. Fractions are assumptions, not measured frequencies.',
                all_masks_stress_total=math.ceil(1.03*(fixed+full+385)),
                worst_without_reuse=dict(probe=800,bandit_controls=2400,validation_all_distinct_masks=200*80,
                    stage3=800,continued_train=1000,blind_all_distinct_masks_plus_direct_and_continued=385*(80+1+5)),
                sensitivity='Frozen k5/k10 route union is acquired once. k10-only routes can increase acquisition; offline utility rescoring adds zero.',
                preflight='Global and stage balances must both cover the symbolic locked union before the first blind paid request.')


INTERRUPTED_LOCK_SHA='247fe7e250a9b17ac595705f12b4550e96910d0d8675f1578cd674fb79b059f5'


def interrupted_continued(run,ledger):
    from heldout_table import sha
    lock=run/'locked.json'
    if sha(lock)!=INTERRUPTED_LOCK_SHA or sha(run/'policies.pt')!=json.loads(lock.read_text())['policy_hash']:
        raise ValueError('frozen lock or policy digest changed')
    steps=[json.loads(line) for line in (run/'continued/steps.jsonl').read_text().splitlines()]
    paid=ledger.count('continued')
    if ([r['step'] for r in steps]!=list(range(1,13)) or paid!=601 or (run/'continued-budget.json').exists()
            or any(r['policy_before']==r['policy_after'] or r['master_before']==r['master_after'] for r in steps)):
        raise ValueError('unexpected interrupted Continued state')
    return dict(steps_completed=len(steps),paid_attempts=paid)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['audit','plans','adapt','blind-plans','blind'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--max-api-calls',type=int,required=True)
    p.add_argument('--stage-cap',action='append',default=[],metavar='STAGE=N')
    p.add_argument('--allow-missing-continued',action='store_true')
    a=p.parse_args()
    if a.allow_missing_continued and a.action not in ('blind-plans','blind'):p.error('missing-arm mode is for blind evaluation')
    missing=None
    run=a.run.resolve();run.mkdir(exist_ok=True,parents=True)
    limits=LIMITS.copy()
    for entry in a.stage_cap:
        name,sep,value=entry.partition('=')
        if not sep or name not in LIMITS or not value.isdecimal() or int(value)>LIMITS[name]:
            p.error('stage cap must lower a known stage limit')
        limits[name]=min(limits[name],int(value))
    if not 0<=a.max_api_calls<=5000:p.error('global hard cap must be between 0 and 5000')
    if a.action=='audit' and a.max_api_calls!=0:p.error('CPU audit requires zero API budget')
    read_spec=OP/'formal-qwen35-9b-16x8-s240-JwrjZtNS/train.jsonl.gz'
    if a.action=='audit':
        parts,audit=splits(read_spec,FROZEN)
        from heldout_table import sha
        audit['training_files']={}
        for name in ('graft_train','graft_val'):
            path=run/(name+'.jsonl')
            path.write_text(''.join(json.dumps(t)+'\n' for t in parts[name]))
            audit['training_files'][name]=sha(path)
        save(run/'split-audit.json',audit);save(run/'checkpoint.json',checkpoint(BASE))
        save(run/'budget-audit.json',budget_audit());return
    # Adaptation reads only the two audited adaptation files. The frozen test
    # data is opened for execution only after the independent policy lock.
    from heldout_table import sha
    manifest=json.loads((run/'preflight/split-audit.json').read_text())
    parts={}
    if a.action in ('plans','adapt'):
        for name,expected in manifest['training_files'].items():
            path=run/'preflight'/(name+'.jsonl')
            if sha(path)!=expected:raise ValueError('audited adaptation data changed')
            parts[name]=[json.loads(l) for l in path.read_text().splitlines()]
    else:
        ledger=Responses(run/'responses',a.max_api_calls,limits)
        if a.allow_missing_continued:
            missing=interrupted_continued(run,ledger)
        else:
            if not (run/'locked.json').exists() or not (run/'continued-budget.json').exists():
                raise RuntimeError('missing validation or matched-training receipt')
            from continued import verified_receipt
            ceiling=json.loads((run/'locked.json').read_text())['matched_calls']
            actual=verified_receipt(run,ledger.count('continued'),ceiling)
            if actual!=json.loads((run/'continued-budget.json').read_text()):raise ValueError('continued receipt mismatch')
        if sha(FROZEN/'test.jsonl.gz')!=manifest['test_sha']:raise ValueError('test panel changed')
        parts['blind']=read_rows(FROZEN/'test.jsonl.gz')
    if a.action=='plans':
        base=checkpoint(BASE)
        for split in ('graft_train','graft_val'):
            generate(parts[split],BASE,False,run/'plans'/split,base['fingerprint'])
        path=run/'graft_train.jsonl'
        path.write_text(''.join(json.dumps(t)+'\n' for t in parts['graft_train']))
        return
    if a.action=='blind-plans':
        if not (run/'locked.json').exists():raise RuntimeError('missing validation lock')
        base=checkpoint(BASE)
        if missing is not None:
            generate(parts['blind'],BASE,False,run/'plans/blind',base['fingerprint'])
            return
        status=json.loads((run/'continued/status.json').read_text())
        ck=Path(status['policy_checkpoint'])
        if not status['completed'] or not ck.is_dir():raise ValueError('missing continued checkpoint')
        generate(parts['blind'],BASE,False,run/'plans/blind',base['fingerprint'])
        signature={p.name:sha(p) for p in sorted(ck.glob('*.safetensors'))}
        if not signature:raise ValueError('missing continued weights')
        generate(parts['blind'],ck,True,run/'plans/continued',signature)
        return
    if a.action=='adapt':
        if sha(run/'graft_train.jsonl')!=manifest['training_files']['graft_train']:
            raise ValueError('continued training input differs from preflight')
        ck=json.loads((run/'preflight/checkpoint.json').read_text())['fingerprint']
        for split,tasks in parts.items():
            plans=load_plans(tasks,run/'plans'/split)
            if any(p['id']!=t['id'] or p['expanded'] or p['checkpoint']!=ck
                   for p,t in zip(plans,tasks)):
                raise ValueError('saved plan differs from audited contract')
    spec=dict(max_api_calls=a.max_api_calls,limits=limits)
    if (run/'budget.json').exists() and json.loads((run/'budget.json').read_text())!=spec:raise ValueError('budget changed')
    save(run/'budget.json',spec)
    cache=Responses(run/'responses',a.max_api_calls,limits)
    transport=Transport(OP,cache);engine=Engine(transport)
    try:
        encoder=FrozenEncoder(ENC)
        def data(split,folder=None,defer=False):
            return dataset(parts[split],load_plans(parts[split],run/'plans'/(folder or split)),engine,'base',defer=defer)
        if a.action=='adapt':
            adapt(run,engine,data('graft_train'),data('graft_val'),encoder,cache)
        else:
            if (run/'blind-results.json').exists():raise FileExistsError('blind results already committed')
            cont=None if missing is not None else data('blind','continued',True)
            blind(run,engine,data('blind'),cont,load_locked(run,encoder),cache,missing_summary=missing)
    finally:transport.close()


if __name__=='__main__':main()
