"""Fit on train, lock on validation, then compare all frozen policies on the blinded panel."""
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from fugu_ultra_repro.graft.certify import BettingLowerCS
from fugu_ultra_repro.graft.utility import Utility
from method import (ordered_map,RouteTable,bandit,branch,control,features,fit,gain,matched,probes,refine,rewrite,select)
from planner import seed_for
from protocol import ALPHAS,KAPPAS,save


def point(alpha,kappa):
    return f'a{alpha:g}-k{kappa}'


def adapt(run,engine,train,val,encoder,cache,rloo_cap=400):
    if (run/'locked.json').exists():raise FileExistsError('policy lock already exists')
    torch.manual_seed(7)
    labs=probes(engine,train)
    modes=features(train,encoder)
    def choices_for_row(r):
        return {a:branch(engine,r,control(r['old'],a),'bandit') for a in ('base','last','all')}
    train_choices=ordered_map(choices_for_row,train)
    validation=[RouteTable(engine,r,'validation') for r in val]
    models={};choices={};locks={};actions={}
    for alpha,k in itertools.product(ALPHAS,KAPPAS):
        p=point(alpha,k);u=Utility(alpha,k)
        actions[p],train_scores=bandit(train,train_choices,val,validation,u)
        locks[p]={'bandit_train_utility':train_scores,'bandit':actions[p]}
        for name,f in modes.items():
            state=fit(train,labs,f,u)
            winner,curve=select(state,val,validation,u)
            models[p,name]=(state,winner['theta'])
            locks[p][name]=dict(selected=winner,curve=curve,hyperparameters=state[3])
        choose=max(modes,key=lambda m:(locks[p][m]['selected']['projected_crossing'],
                   locks[p][m]['selected']['mean'],locks[p][m]['selected']['validation_lb'],m=='struct-only'))
        choices[p]=choose
        locks[p]['selected_features']=choose
    for alpha,stage in [(0.,'rloo-zero'),(.15,'rloo-main')]:
        p=point(alpha,5)
        state,log=refine(engine,train,models[p,choices[p]][0],Utility(alpha,5),stage,rloo_cap,cache,run/(stage+'.pt'))
        if rloo_cap>=400 and not log:raise RuntimeError('RLOO produced no complete task minibatch')
        winner,curve=select(state,val,validation,Utility(alpha,5))
        models[p,'rloo']=(state,winner['theta'])
        locks[p]['rloo']=dict(selected=winner,curve=curve,updates=log,attempts=cache.count(stage))
    tmp=run/'policies.tmp'
    packed={}
    for key,((f,sc,model,h),theta) in models.items():
        packed[key]=dict(features=f.state(),mean=sc.mean,scale=sc.scale,params=model.state_dict(),head=h,theta=theta)
    torch.save(dict(models=packed,choices=choices,actions=actions),tmp)
    tmp.replace(run/'policies.pt')
    save(run/'locked.json',dict(points=locks,matched_calls=min(1000,cache.count('probe')+cache.count('rloo-main')),
        probe_labels=len(labs),aa_samples=sum(a is not None for _,_,_,a in labs),
        policy_hash=hashlib.sha256((run/'policies.pt').read_bytes()).hexdigest()))
    return models,choices,actions


def load_locked(run,encoder):
    from fugu_ultra_repro.graft.features import restore_features,Standardizer
    from fugu_ultra_repro.graft.residual import Residual
    path=run/'policies.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((run/'locked.json').read_text())['policy_hash']:
        raise ValueError('policy checkpoint changed after validation')
    packed=torch.load(path,map_location='cpu',weights_only=False);models={}
    for key,r in packed['models'].items():
        f=restore_features(r['features'],encoder=encoder)
        sc=Standardizer();sc.mean,sc.scale=r['mean'],r['scale']
        model=Residual(len(sc.mean),(3,),.5,.1)
        model.load_state_dict(r['params'])
        models[key]=((f,sc,model,r['head']),r['theta'])
    return models,packed['choices'],packed['actions']


def routes(data,models,choices,actions,alpha,kappa):
    p=point(alpha,kappa);arms={'Base':[r['old'] for r in data]}
    for a in ('last','all'):
        arms[a+'-API']=[control(r['old'],a) for r in data]
    arms['Domain-Bandit']=[control(r['old'],actions[p][r['task']['domain']]) for r in data]
    for mode in ('struct-only','frozen-pca-16','rloo'):
        if (p,mode) not in models:continue
        state,theta=models[p,mode]
        arms[mode]=[rewrite(state,r,theta) for r in data]
    arms['val-selected']=arms[choices[p]]
    arms['Rate-Matched']=matched(data,arms['val-selected'])
    if 'rloo' in arms:arms['Rate-Matched-RLOO']=matched(data,arms['rloo'])
    return arms


def summary(rows,u):
    return dict(n=len(rows),accuracy=float(np.mean([r['correct'] for r in rows])),
        cost=float(np.mean([u.cost(r['calls']) for r in rows])),
        utility=float(np.mean([u.value(r['correct'],r['calls']) for r in rows])),
        valid=sum(r['valid'] for r in rows),paid_steps=sum(r['calls'].count(3) for r in rows))


def certificates(base,proposed,u,order):
    cs=BettingLowerCS(delta=.05)
    for i in order:
        # Condition only on the pre-outcome routing decision, never on realized correctness.
        if proposed[i]['route']!=base[i]['route']:
            cs.update(gain(u,base[i],proposed[i]))
    return cs.result()


def unique_calls(data,tables,continued,*,include_direct=True):
    """Symbolic preflight upper bound: equal dependency trees imply equal payloads/results."""
    paid=set()
    from heldout_baselines import DIRECT_TASK
    def keys(r,route,steps):
        prev=[]
        for k,(w,s) in enumerate(zip(route,steps)):
            deps=tuple((steps[i].subtask,prev[i]) for i in s.access)
            key=(r['task']['id'],r['seed'],k,w,s.subtask,deps)
            prev.append(key)
            if w==3:paid.add(key)
    from fugu_ultra_repro.workflow import Step
    for i,r in enumerate(data):
        if include_direct:keys(r,[3],[Step(DIRECT_TASK,3,())])
        for arms in tables.values():
            for seq in arms.values():keys(r,seq[i],r['steps'])
        if continued:keys(r,continued[i]['old'],continued[i]['steps'])
    return len(paid)


def blind(run,engine,data,continued,states,cache,*,missing_summary=None):
    if (continued is None)!=(missing_summary is not None):raise ValueError('missing Continued requires explicit interruption summary')
    if continued is not None and (len(continued)!=len(data) or any(a['task']['id']!=b['task']['id'] for a,b in zip(data,continued))):
        raise ValueError('continued policy blind IDs differ')
    models,choices,actions=states
    grid={(a,k):routes(data,models,choices,actions,a,k) for a,k in itertools.product(ALPHAS,KAPPAS)}
    bound=unique_calls(data,grid,continued)
    nominal=unique_calls(data,{p:v for p,v in grid.items() if p[1]==5},continued)
    marker=dict(upper=bound,ids=[r['task']['id'] for r in data],
                lock_sha256=hashlib.sha256((run/'locked.json').read_bytes()).hexdigest())
    metadata={}
    if missing_summary is not None:
        metadata=dict(continued_arm='missing_interrupted_step13_http429',continued_training=missing_summary)
        marker.update(metadata)
    if not (run/'blind-start.json').exists():
        available=min(cache.maximum-cache.count(),cache.limits['blind']-cache.count('blind'))
        save(run/'blind-budget-preflight.json',dict(global_remaining=cache.maximum-cache.count(),
             stage_remaining=cache.limits['blind']-cache.count('blind'),upper=bound,k5_upper=nominal,
             k10_only_symbolic_keys=bound-nominal,sufficient=bound<=available,**metadata))
        if bound>available:raise RuntimeError(f'blind preflight requires at most {bound} attempts, only {available} available; no blind calls dispatched')
        save(run/'blind-start.json',marker)
    elif json.loads((run/'blind-start.json').read_text())!=marker:
        raise ValueError('blind lock or panel changed')
    def acquire(item):
        i,row=item
        direct=engine.direct(row['task'],row['seed'],'blind')
        cont=None
        if continued is not None:
            c=continued[i]
            cont=engine.branch(c['task'],c['steps'],c['old'],c['seed'],'blind')
        wanted={tuple(seqs[i]) for arms in grid.values() for seqs in arms.values()}
        unique={route:branch(engine,row,list(route),'blind') for route in sorted(wanted)}
        return direct,cont,unique
    direct,cont,unique=zip(*ordered_map(acquire,enumerate(data)))
    order=np.random.default_rng(731).permutation(len(data))
    outputs={}
    after_acquisition=cache.count()
    for (alpha,k),arms in grid.items():
        u=Utility(alpha,k);rows_by_arm={'Single-API':direct}
        if continued is not None:rows_by_arm['Continued-DrGRPO']=cont
        for name,seqs in arms.items():
            values=[]
            for i,(r,a) in enumerate(zip(data,seqs)):
                key=tuple(a)
                values.append(unique[i][key])
            rows_by_arm[name]=values
        score={name:summary(v,u) for name,v in rows_by_arm.items()}
        frontier=[n for n,s in score.items() if not any(t['accuracy']>=s['accuracy'] and t['cost']<=s['cost']
                  and (t['accuracy']>s['accuracy'] or t['cost']<s['cost']) for t in score.values())]
        def paired(v):
            return [dict(id=r['id'],route=r['route'],calls=r['calls'],valid=r['valid'],correct=r['correct']) for r in v]
        outputs[point(alpha,k)]=dict(scores=score,pareto=frontier,
            by_domain={d:{name:summary([x for r,x in zip(data,v) if r['task']['domain']==d],u)
                       for name,v in rows_by_arm.items()} for d in sorted({r['task']['domain'] for r in data})},
            certification={name:certificates(rows_by_arm['Base'],rows_by_arm[name],u,order)
                           for name in ('val-selected','rloo') if name in rows_by_arm},
            paired={name:paired(v) for name,v in rows_by_arm.items()})
    if cache.count()!=after_acquisition:raise RuntimeError('paid call during offline sensitivity analysis')
    save(run/'blind-results.json',dict(points=outputs,primary='a0.15-k5/rloo',order=order.tolist(),
              certificate_scope='pointwise per prelocked policy; primary prespecified',budget=cache.audit(),
              sensitivity_relabel_paid_attempts=cache.count()-after_acquisition,**metadata))
    return outputs
