import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
from collections import Counter,defaultdict

import numpy as np
import torch
from fugu_ultra_repro.conductor import parse_workflow
from fugu_ultra_repro.graft.certify import BettingLowerCS
from fugu_ultra_repro.graft.features import FrozenPCAFeatures,HashedFeatures,Standardizer
from fugu_ultra_repro.graft.fork import eligible
from fugu_ultra_repro.graft.head import BayesianHead
from fugu_ultra_repro.graft.residual import Residual
from fugu_ultra_repro.graft.rl import apply_batch,task_loss
from fugu_ultra_repro.graft.utility import Utility

from planner import seed_for
from responses import BudgetExceeded


def ordered_map(fn,items):
    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(fn,items))


def dataset(tasks,plans,engine,stage,*,defer=False):
    if len(tasks)!=len(plans):raise ValueError('incomplete plans')
    def build(pair):
        task,plan=pair
        if plan['id']!=task['id']:raise ValueError('misaligned plan')
        steps=parse_workflow(plan['text'],range(4 if plan['expanded'] else 3)) if plan['valid'] else []
        if len(steps)!=len(plan['probs']):raise ValueError('missing role logprobs')
        old=[s.worker for s in steps];seed=seed_for(task)
        base=None if defer else engine.branch(task,steps,old,seed,stage)
        return dict(task=task,steps=steps,old=old,probs=plan['probs'],base=base,seed=seed)
    return ordered_map(build,zip(tasks,plans))


def gain(u,stay,swap):
    return u.difference(stay['correct'],stay['calls'],swap['correct'],swap['calls'])


def branch(engine,row,route,stage,ceiling=None):
    return engine.branch(row['task'],row['steps'],route,row['seed'],stage,row['base'],ceiling)


def probes(engine,rows):
    def probe_one(item):
        i,r=item
        labs=[]
        steps=r['steps'];old=r['old']
        if not old:return []
        upstream=[k for k in range(len(old)-1) if eligible(steps,k)]
        ks=[len(old)-1]
        if upstream:ks.append(upstream[r['seed']%len(upstream)])
        for k in ks:
            new=old.copy();new[k]=3
            swap=branch(engine,r,new,'probe')
            aa=None
            if int.from_bytes(hashlib.sha256(f"{r['task']['id']}:{k}".encode()).digest()[:4],'big')%100<15:
                repeat=engine.branch(r['task'],steps,old,r['seed']+100000000,'aa')
                aa=repeat['correct']-r['base']['correct']
            labs.append((i,k,swap,aa))
        return labs
    return [lab for group in ordered_map(probe_one,enumerate(rows)) for lab in group]


def features(train,encoder):
    texts=[text for r in train for text in [r['task']['question'],*[s.subtask for s in r['steps']]]]
    pca=FrozenPCAFeatures(encoder,range(3),16).fit_train(texts,split='train')
    pca.schema='grouped'
    return {'struct-only':HashedFeatures(range(3),0,'grouped'),'frozen-pca-16':pca}


def matrix(f,r):
    return np.asarray([f(r['task']['question'],r['steps'],k,p) for k,p in enumerate(r['probs'])])


def fit(train,labs,f,u):
    f=copy.copy(f);f.delta_cost=(u.kappa-1)/u.maximum
    raw=[matrix(f,r) for r in train]
    x=np.stack([raw[i][k] for i,k,_,_ in labs])
    scaler=Standardizer().fit(x)
    aa=[(1-u.alpha)*a for _,_,_,a in labs if a is not None]
    noise=np.var(aa,ddof=1) if len(aa)>1 else 0.
    head=BayesianHead.grouped(f,noise,empirical_bayes=True)
    head.fit(scaler.transform(x),[gain(u,train[i]['base'],swap) for i,_,swap,_ in labs])
    model=Residual(x.shape[1],(3,),.5,.1,{3:head})
    return f,scaler,model,head.evidence_params


def rewrite(policy,row,theta):
    if not row['steps'] or theta==1e6:return list(row['old'])
    f,scaler,model,_=policy
    with torch.no_grad():
        return model.rewrite(scaler.transform(matrix(f,row)),row['old'],threshold=theta)[0]


class RouteTable(dict):
    """Evaluate a requested route once, sharing its worker responses with all arms."""
    def __init__(self,engine,row,stage):
        super().__init__({tuple(row['old']):row['base']})
        self.engine,self.row,self.stage=engine,row,stage

    def __missing__(self,route):
        value=branch(self.engine,self.row,list(route),self.stage)
        self[route]=value
        return value


def select(policy,rows,tables,u):
    candidates=[]
    for theta in (-.10,-.025,0.,.025,.10,.25,1e6):
        plans=[tuple(rewrite(policy,r,theta)) for r in rows]
        diffs=[gain(u,r['base'],t[a]) for r,t,a in zip(rows,tables,plans)]
        # Validation is for tuning. The independent fixed blind order provides the certificate.
        mean=float(np.mean(diffs));sd=float(np.std(diffs))
        cs=BettingLowerCS(delta=.05)
        for d,a,r in zip(diffs,plans,rows):
            if a!=tuple(r['old']):cs.update(d)
        stats=cs.result()
        # Validation-only forecast of log growth at 385 tasks. No validation
        # observation is repeated as evidence in the independent certificate.
        projected_log=stats['log_capital_null']*385/len(rows)
        candidates.append(dict(theta=theta,mean=mean,sd=sd,validation_lb=stats['final_lb'],
                               n_swaps=stats['n_s'],projected_log=projected_log,
                               projected_crossing=bool(projected_log>np.log(1/.05))))
    eligible=[v for v in candidates if v['projected_crossing'] and v['mean']>0]
    best=max(eligible,key=lambda v:(v['mean'],v['validation_lb'],v['theta'])) if eligible else candidates[-1]
    return best,candidates


def matched(rows,target,seed=7):
    buckets=defaultdict(list);quota=Counter()
    for i,(r,a) in enumerate(zip(rows,target)):
        for k,(w,new) in enumerate(zip(r['old'],a)):
            slot=(w,k==len(a)-1)
            buckets[slot].append((i,k))
            quota[slot]+=new==3
    rng=np.random.default_rng(seed)
    out=[list(r['old']) for r in rows]
    for slot,items in sorted(buckets.items()):
        for j in rng.permutation(len(items))[:quota[slot]]:
            i,k=items[j];out[i][k]=3
    return out


def control(route,action):
    if action=='base' or not route:return route
    if action=='last':return [*route[:-1],3]
    if action=='all':return [3]*len(route)
    raise ValueError(action)


def bandit(train,train_choices,val,tables,u):
    # Estimate all three arms on train; choose between its best action and fallback on validation.
    policy={};train_scores={}
    for domain in sorted({r['task']['domain'] for r in train}):
        scores={a:np.mean([u.value(v[a]['correct'],v[a]['calls']) for r,v in zip(train,train_choices)
                           if r['task']['domain']==domain]) for a in ('base','last','all')}
        order=sorted(scores,key=lambda a:-scores[a])
        def vscore(a):
            subset=[t[tuple(control(r['old'],a))] for r,t in zip(val,tables) if r['task']['domain']==domain]
            return np.mean([u.value(x['correct'],x['calls']) for x in subset])
        policy[domain]=max(order,key=vscore)
        train_scores[domain]={k:float(v) for k,v in scores.items()}
    return policy,train_scores


def refine(engine,train,state,u,stage,cap,cache,checkpoint=None):
    torch.manual_seed(71)
    f,sc,m,h=state
    pol=copy.deepcopy(m);ref=copy.deepcopy(m).eval().requires_grad_(False)
    opt=torch.optim.Adam(pol.parameters(),lr=.003)
    rng=np.random.default_rng(409)
    valid=[r for r in train if r['old']]
    log=[]
    if checkpoint is not None and checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['cap']!=cap or saved['stage']!=stage:raise ValueError('incompatible RLOO resume')
        pol.load_state_dict(saved['policy']);opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng']);rng.bit_generator.state=saved['task_rng'];log=saved['log']
    for attempt in range(len(log),400):
        if cache.count(stage)>=cap:break
        losses=[]
        try:
            for i in rng.choice(len(valid),size=8,replace=len(valid)<8):
                r=valid[i];x=sc.transform(matrix(f,r))
                def evaluate(a):
                    v=branch(engine,r,a,stage,cap)
                    return u.value(v['correct'],v['calls'])
                base=r['base']
                loss,_=task_loss(pol,ref,x,r['old'],u.value(base['correct'],base['calls']),evaluate,G=4)
                losses.append(loss)
        except BudgetExceeded:
            if cache.count(stage)<cap:raise
            break
        apply_batch(opt,losses)
        log.append(dict(update=len(log)+1,paid=cache.count(stage)))
        if checkpoint is not None:
            temp=checkpoint.with_suffix('.tmp')
            torch.save(dict(policy=pol.state_dict(),optimizer=opt.state_dict(),log=log,torch_rng=torch.get_rng_state(),
                            task_rng=rng.bit_generator.state,stage=stage,cap=cap),temp)
            temp.replace(checkpoint)
    return (f,sc,pol,h),log
