"""Run the released full-parameter update with four-worker rewards and matched attempts."""
import hashlib
import math
import json
import os
import time
from pathlib import Path

import train
from executor import Engine,Transport,rl_reward
from fugu_ultra_repro.conductor import parse_workflow
from fugu_ultra_repro.workflow import InvalidWorkflow
from planner import content,seed_for
from protocol import DOMAINS
from responses import BudgetExceeded,Responses


def cycle(path,steps):
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    groups=[[r for r in rows if r['domain']==d] for d in DOMAINS]
    if len({r['id'] for r in rows})!=400 or any(len(g)!=100 for g in groups):
        raise ValueError('continued training requires the 400 unique graft training tasks')
    ordered=[r for group in zip(*groups) for r in group]
    return [dict(ordered[i%400]) for i in range(steps*16)]


def prompts(rows,tokenizer,op,mode):
    for r in rows:
        r['planner_prompt']=tokenizer.apply_chat_template([dict(role='user',content=content(r,True))],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)


class RLWorkers(Transport):
    def __init__(self,op,emit,cache,ceiling):
        super().__init__(op,cache)
        self.emit=emit;self.engine=Engine(self);self.ceiling=ceiling;self.diversity_reward=False

    def execute(self,step,idx,row,plan,stream):
        try:steps=parse_workflow(plan,range(4))
        except InvalidWorkflow:steps=[]
        value=self.engine.branch(row,steps,[s.worker for s in steps],seed_for(row),'continued',ceiling=self.ceiling)
        record=dict(step=step,candidate=idx,task_id=row['id'],domain=row['domain'],valid=value['valid'],
                    correct=bool(value['correct']),route=value['calls'],reward=rl_reward(value))
        self.emit('trajectories',dict(record,workflow=plan))
        return record,time.monotonic()


MAX_STEPS=40


def lr_at_budget(peak,step,max_steps,paid,ceiling):
    progress=max(step/max_steps,paid/max(1,ceiling))
    if progress<.03:return peak*progress/.03
    return peak*.5*(1+math.cos(math.pi*(progress-.03)/.97))


def training_receipt(records,status,paid,ceiling):
    updates=len(records)
    if not 0<=paid<=ceiling<=1000 or not status['completed'] or status['optimizer_steps']!=updates:
        raise ValueError('invalid continued ledger or checkpoint status')
    if not 1<=updates<=MAX_STEPS or [r['step'] for r in records]!=list(range(1,updates+1)):
        raise ValueError('missing or invalid optimizer steps')
    if paid<ceiling and updates!=MAX_STEPS:raise ValueError('neither stopping condition reached')
    changes=sum(r['policy_before']!=r['policy_after'] and r['master_before']!=r['master_after'] for r in records)
    if not changes:raise ValueError('no verified nonzero policy update')
    return dict(matched_calls=ceiling,actual_paid_calls=paid,completed_updates=updates,
                nonzero_policy_changes=changes,stop_reason='matched_paid_budget' if paid==ceiling else 'step_horizon')


def verified_receipt(run,paid,ceiling):
    folder=run/'continued'
    records=[json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
    status=json.loads((folder/'status.json').read_text())
    if Path(status['policy_checkpoint']).resolve()!=(folder/f'policy-step-{len(records)}').resolve():
        raise ValueError('unexpected continued checkpoint')
    if not Path(status['policy_checkpoint']).is_dir():raise ValueError('missing continued checkpoint')
    return training_receipt(records,status,paid,ceiling)


def main():
    run=Path(os.environ['STEP2_RUN'])
    spec=json.loads((run/'budget.json').read_text())
    cache=Responses(run/'responses',spec['max_api_calls'],spec['limits'])
    receipt=json.loads((run/'locked.json').read_text())
    ceiling=min(1000,receipt['matched_calls'])
    replay=None
    if os.environ.get('STEP2_REPLAY')=='1':
        from recovery import Recovery
        folder=run/'continued'
        archive=run/'continued-interrupted'
        if (archive.exists() or (folder/'status.json').exists() or spec['max_api_calls']!=5000
                or cache.count()!=1681 or cache.count('continued')!=72 or ceiling!=618):
            raise ValueError('unexpected state for this recovery')
        if (hashlib.sha256((run/'locked.json').read_bytes()).hexdigest()!='247fe7e250a9b17ac595705f12b4550e96910d0d8675f1578cd674fb79b059f5'
                or hashlib.sha256((run/'policies.pt').read_bytes()).hexdigest()!=receipt['policy_hash']):
            raise ValueError('frozen policies changed')
        cfg=json.loads((folder/'config.json').read_text())
        if hashlib.sha256((run/'graft_train.jsonl').read_bytes()).hexdigest()!=cfg['dataset_sha256']:
            raise ValueError('train input changed')
        replay=Recovery(folder)
        first_paid=replay.prior_paid(cache)
        folder.rename(archive)
    def worker(op,emit,**kw):return RLWorkers(op,emit,cache,ceiling)
    def schedule(peak,step,horizon):
        if horizon!=MAX_STEPS:raise ValueError('expected 40-step horizon')
        if replay is not None and step==1:return replay.first['lr']
        paid=first_paid if replay is not None and step==2 else cache.count('continued')
        return lr_at_budget(peak,step,horizon,paid,ceiling)
    train.main(rows_reader=cycle,worker_factory=worker,prompt_builder=prompts,budget_error=BudgetExceeded,
               budget_done=lambda:cache.count('continued')>=ceiling,budget_lr=schedule,replay=replay,
               contract=dict(matched_ceiling=ceiling,schedule='3% warmup then cosine by max(step fraction, paid-budget fraction)',
               ids=[0,1,2,3],reward='valid: (1-alpha)*R-alpha*normalized_cost; invalid: -alpha-0.1',
               alpha=.15,kappa=5,planner='balanced-v2 four-role rotation'))
    from protocol import save
    save(run/'continued-budget.json',verified_receipt(run,cache.count('continued'),ceiling))


if __name__=='__main__':main()
