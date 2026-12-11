"""P0.1. Audit the frozen panel, generate step-0 plans, execute controls, or summarize."""
import argparse
import csv
import fcntl
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from heldout_table import (HISTORICAL, NEW, SINGLES, historical, ids_hash, make_table,
                           panel, read_outcomes, sha)

DIRECT_TASK='Solve the original question directly and give the final answer.'
STEP0_SHA256='c53a0ec77d6e0508dabf06b05837a5afb1b936f270755917185a278028ea26d9'


def direct_plan(role):
    return f'model_id = [{role}]\nsubtasks = {[DIRECT_TASK]!r}\naccess_list = [[]]'


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def verify_sources(root):
    for line in (root/'source-sha256.txt').read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        if sha(root/name)!=expected:raise ValueError(f'production source changed: {name}')


def step0_checkpoint(root,protocol,verify_weights=True):
    reference=Path(protocol['checkpoints']['pure'])
    source=json.loads((reference.parent/'config.json').read_text())
    checkpoint=Path(source['model']).resolve()
    if not checkpoint.is_dir() or source['dataset_sha256']!=protocol['train_sha256']:
        raise ValueError('unverified step-0 initialization')
    if verify_weights and sha(checkpoint/'model.safetensors')!=STEP0_SHA256:
        raise ValueError('initial policy weights changed')
    for name in ('tokenizer.json','chat_template.jinja'):
        if sha(checkpoint/name)!=sha(reference/name):raise ValueError(f'changed tokenizer or template: {name}')
    configs=[json.loads((d/'tokenizer_config.json').read_text()) for d in (checkpoint,reference)]
    for c in configs:c.pop('pad_token',None)
    if configs[0]!=configs[1]:raise ValueError('step-0 tokenizer differs beyond the padding alias')
    return checkpoint


def generate_one(client,tokenizer,ck,p,r,arm='step-0',weight_hash=STEP0_SHA256):
    body=dict(model=arm,prompt=r['tokens'],n=1,temperature=p['planner_temperature'],
              seed=r['planner_seed'],top_p=p['top_p'],top_k=p['top_k'],max_tokens=p['planner_max_new_tokens'],
              stop_token_ids=p['planner_stop_token_ids'],return_token_ids=True,stream=False)
    response=client.post('/v1/completions',json=body).raise_for_status().json()
    ch,=response['choices'];ids=ch['token_ids']
    if (response['model']!=arm or not ids or len(ids)!=response['usage']['completion_tokens']
        or len(r['tokens'])!=response['usage']['prompt_tokens'] or ch['finish_reason'] not in ('length','stop')
        or len(ids)>p['planner_max_new_tokens']):raise ValueError('inconsistent planner receipt')
    return dict(arm=arm,index=r['index'],task_id=r['id'],checkpoint=str(ck),checkpoint_sha256=weight_hash,test_sha256=p['test_sha256'],
                prompt_sha256=r['prompt_sha256'],planner_seed=r['planner_seed'],token_ids=ids,plan_sha256=ids_hash(ids),
                workflow=tokenizer.decode(ids,skip_special_tokens=True),finish_reason=ch['finish_reason'])


def plan_at(output, p, r, ck,arm='step-0',weight_hash=STEP0_SHA256):
    record=json.loads((output/arm/'plans'/f"{r['index']:03d}.json").read_text())
    match=dict(index=r['index'],arm=arm,task_id=r['id'],checkpoint=str(ck),checkpoint_sha256=weight_hash,test_sha256=p['test_sha256'],
               prompt_sha256=r['prompt_sha256'],planner_seed=r['planner_seed'])
    if any(record[k]!=v for k,v in match.items()) or ids_hash(record['token_ids'])!=record['plan_sha256']:
        raise ValueError('incompatible step-0 plan')
    return record


def generate(output, p, prompts, ck, socket,arm='step-0',weight_hash=STEP0_SHA256):
    import httpx
    from transformers import AutoTokenizer
    # Training aliased PAD to EOS. Use the exact s240 decoder and already-packed
    # per-question token IDs. Only the served policy weights come from step zero.
    tokenizer=AutoTokenizer.from_pretrained(p['checkpoints']['pure'],local_files_only=True)
    limits=httpx.Limits(max_connections=80,max_keepalive_connections=64)
    transport=httpx.HTTPTransport(uds=str(socket),limits=limits)
    with httpx.Client(transport=transport,base_url='http://localhost',timeout=360,trust_env=False) as client:
        model,=client.get('/v1/models').raise_for_status().json()['data']
        if model['id']!=arm or Path(model['root']).resolve()!=ck or model['max_model_len']!=8192:
            raise ValueError('server is not the original 9B checkpoint with the frozen context window')
        def one(r):
            path=output/arm/'plans'/f"{r['index']:03d}.json"
            if path.exists():plan_at(output,p,r,ck,arm,weight_hash)
            else:atomic(path,generate_one(client,tokenizer,ck,p,r,arm,weight_hash))
        with ThreadPoolExecutor(max_workers=48) as pool:list(pool.map(one,prompts))


def run_workers(root,output,p,tasks,prompts,ck,arms,concurrency,planner_arm='step-0',weight_hash=STEP0_SHA256):
    # Use the exact rollout source and production grader that produced the s240 files.
    sys.path.insert(0,str(root/'source'))
    from rollout import Workers
    context=threading.local();log_lock=threading.Lock()
    def emit(name,row):
        if name=='trajectories':context.row=row;return
        with log_lock,(output/(name+'.jsonl')).open('a') as f:
            f.write(json.dumps(dict(row,arm=context.arm,task_id=context.id,attempt=context.attempt))+'\n')
    plans={}
    if planner_arm in arms:
        plans={r['index']:plan_at(output,p,r,ck,planner_arm,weight_hash) for r in prompts}
    w=Workers(root.parent,emit,loop_guard=True,taco_max_tokens=p['worker_max_tokens']['taco'],diversity_reward=False)
    try:
        if ({str(k):v for k,v in w.models.items()}!=p['workers'] or
            {str(k):v for k,v in w.context_windows.items()}!=p['worker_context_windows'] or
            w.max_tokens!=p['worker_max_tokens']):raise ValueError('worker pool differs from frozen protocol')
        def one(job):
            arm,i=job;t=tasks[i];r=prompts[i]
            text=plans[i]['workflow'] if arm==planner_arm else direct_plan(SINGLES[arm])
            marker=dict(index=i,arm=arm,task_id=t['id'],domain=t['domain'],test_sha256=p['test_sha256'],
                        worker_seed=r['worker_seed'],workflow=text)
            path=output/arm/'outcomes'/f'{i:03d}.json'
            if path.exists():
                cached=json.loads(path.read_text())
                if any(cached[k]!=v for k,v in marker.items()):raise ValueError('stale worker outcome')
                return
            context.arm,context.id,context.attempt,context.row=arm,t['id'],uuid.uuid4().hex,None
            start=time.time()
            result,_=w.execute(0,i,t,text,False,worker_seed=r['worker_seed'])
            row=context.row
            if (row is None or row['task_id']!=t['id'] or row['workflow']!=text or
                result['correct']!=row['correct'] or row['reward']!=float(row['correct'])):
                raise ValueError('unmatched production result')
            if arm in SINGLES and (not row['valid'] or [c['worker'] for c in row['calls']]!=[SINGLES[arm]]):
                raise ValueError('single worker failed to execute exactly once')
            atomic(path,dict(row,**marker,attempt=context.attempt,seconds=time.time()-start))
        jobs=[(a,i) for i in range(len(tasks)) for a in (arms if i%2==0 else arms[::-1])]
        with ThreadPoolExecutor(max_workers=concurrency) as pool:list(pool.map(one,jobs))
    finally:w.close()


def dry_run(root,p,tasks,prompts,refs):
    verify_sources(root)
    ck=step0_checkpoint(root,p)
    sys.path[:0]=[str(root.parent/'code/src'),str(root.parent/'smoke-four-domains')]
    from fugu_ultra_repro.conductor import parse_workflow
    from score import grade
    for role in SINGLES.values():
        steps=parse_workflow(direct_plan(role),range(3))
        if len(steps)!=1 or steps[0].worker!=role:raise ValueError('incorrect direct route')
    controls=0
    for row in tasks:
        if row['domain']!='taco':
            if not grade(row,'<answer>'+row['answer']+'</answer>') or grade(row,'<answer>INVALID_CONTROL_70691</answer>'):
                raise ValueError('production text grader control failed')
            controls+=1
    taco=dict(domain='taco',tests=[['2\n','4'],['3\n','6']])
    if not grade(taco,'print(int(input())*2)') or grade(taco,'print(4)'):
        raise ValueError('production TACO multicase control failed')
    return dict(aligned_ids=len(tasks),planner_token_hashes=len(prompts),domain_counts=p['counts'],step0=str(ck),step0_sha256=STEP0_SHA256,
                verified_text_positive_negative=controls,taco_multicase_control=True,
                historical_correct={a:sum(r['correct'] for r in refs[a]) for a in HISTORICAL})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('audit','generate','execute','summarize'))
    ap.add_argument('--frozen',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--paired-csv',type=Path);ap.add_argument('--socket',type=Path)
    ap.add_argument('--arms',choices=NEW,nargs='+',default=list(NEW));ap.add_argument('--concurrency',type=int,default=96)
    a=ap.parse_args(); root=a.frozen.resolve();output=a.output.resolve()
    if root==output or root in output.parents:ap.error('use a separate output directory')
    if len(set(a.arms))!=len(a.arms) or not 1<=a.concurrency<=128:ap.error('invalid arms or concurrency')
    p,tasks,prompts=panel(root);refs=historical(root,tasks,p,a.paired_csv)
    if a.action=='audit':
        print(json.dumps(dry_run(root,p,tasks,prompts,refs),indent=2));return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.baseline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='summarize':
            arms={**refs,**{name:read_outcomes(output,name,tasks,p['test_sha256']) for name in NEW}}
            table=make_table(tasks,arms)
            atomic(output/'comparison.json',dict(test_sha256=p['test_sha256'],rows=table))
            flat=[]
            for row in table:
                v={k:n for k,n in row.items() if not isinstance(n,dict)}
                for ref in HISTORICAL:
                    for k,n in row['vs_'+ref].items():v[ref+'_'+k]=json.dumps(n) if isinstance(n,list) else n
                v.update({'worker_'+k:x for k,x in row['worker_step_shares'].items()});flat.append(v)
            temp=output/'comparison.csv.tmp'
            with temp.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
            temp.replace(output/'comparison.csv');return
        verify_sources(root)
        ck=step0_checkpoint(root,p,verify_weights=(a.action=='generate'))
        if a.action=='generate':
            if a.socket is None:ap.error('--socket is required for step-0 generation')
            generate(output,p,prompts,ck,a.socket)
        else:run_workers(root,output,p,tasks,prompts,ck,a.arms,a.concurrency)


if __name__=='__main__':main()
