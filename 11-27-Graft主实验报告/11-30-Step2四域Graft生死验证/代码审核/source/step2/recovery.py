"""Replay the interrupted two-step prefix without resampling either batch."""
import json
import math
import time

from train import BATCH,G,MICRO


def records(folder,name):
    return [json.loads(line) for line in (folder/(name+'.jsonl')).read_text().splitlines()]


class Recovery:
    def __init__(self,folder):
        steps=records(folder,'steps')
        if len(steps)!=1 or steps[0]['step']!=1:
            raise ValueError('expected one completed update')
        self.first=steps[0]
        self.micro_order=[r['microbatch'] for r in records(folder,'microbatches') if r['step']==1]
        if sorted(self.micro_order)!=list(range(BATCH//MICRO)):
            raise ValueError('incomplete first-step backward order')
        self.plans=self.index(folder,'sampled-plans')
        self.outcomes=self.index(folder,'trajectories')
        ids=set(range(BATCH))
        if set(self.plans[1])!=ids or set(self.plans[2])!=ids or set(self.outcomes[1])!=ids or ids-set(self.outcomes[2])!={82}:
            raise ValueError('unexpected interrupted candidate set')
        self.matched=False

    @staticmethod
    def index(folder,name):
        batches={1:{},2:{}}
        for r in records(folder,name):
            i=r['candidate'];batch=batches[r['step']]
            if not 0<=i<BATCH or i in batch:raise ValueError('duplicate or invalid candidate')
            batch[i]=r
        return batches

    def verify_update(self,before,master_before,after,master_after,lr):
        for field,value in [('policy_before',before),('master_before',master_before),
                            ('policy_after',after),('master_after',master_after),('lr',lr)]:
            if self.first[field]!=value:raise RuntimeError('reconstructed first update differs: '+field)
        self.matched=True

    def dispatch(self,client,worker,events,tok,rows,prompts,step,seed,stream,emit,*unused):
        try:
            if step==2 and not self.matched:raise RuntimeError('unverified first update')
            plans=self.plans[step];saved=self.outcomes[step]
            tokens=[plans[i]['token_ids'] for i in range(BATCH)]
            for i,ids in enumerate(tokens):
                plan=plans[i];row=rows[i//G]
                if row['id']!=plan['task_id'] or not ids:raise ValueError('misaligned saved plan')
                if i in saved:
                    r=saved[i]
                    if (r['task_id']!=row['id'] or r['domain']!=row['domain'] or not math.isfinite(r['reward'])
                            or r['workflow']!=tok.decode(ids,skip_special_tokens=True)):
                        raise ValueError('saved trajectory differs from sampled plan')
            events.put(('sampled',(time.monotonic(),tokens)))
            for i,ids in enumerate(tokens):
                emit('sampled-plans',plans[i])
                if i in saved:
                    result=saved[i]
                    emit('trajectories',result)
                else:
                    result,_=worker.execute(step,i,rows[i//G],tok.decode(ids,skip_special_tokens=True),stream)
                events.put(('score',(i,ids,result,time.monotonic())))
        except BaseException as exc:
            events.put(('error',exc))

    def prior_paid(self,cache):
        # Batches have disjoint tasks. The original scheduler read this count before sampling step 2.
        task_steps={p['task_id']:step for step,plans in self.plans.items() for p in plans.values()}
        if len(task_steps)!=2*BATCH//G:raise ValueError('replay batches overlap')
        with cache.connection() as con:
            keys=con.execute("select key from attempts where stage='continued' order by rowid").fetchall()
        order=[]
        for key, in keys:
            response=json.loads((cache.root/key[:2]/(key+'.json')).read_text())
            order.append(task_steps[response['request'][1]])
        if order!=sorted(order):raise ValueError('cannot establish historical paid prefix')
        return order.count(1)
