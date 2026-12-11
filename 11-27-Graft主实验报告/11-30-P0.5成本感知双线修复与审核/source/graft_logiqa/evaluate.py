import argparse
import math
import random
import numpy as np
import torch
from scipy.stats import binomtest
from adapt import read_plan, load, Utility
from runtime import *
from fugu_ultra_repro.graft.certify import bounds, betting_sequential_certify, exact_mcnemar_certify

def paired(a,b):
    if len(a)!=len(b) or not len(a):raise ValueError('paired vectors must align')
    wins=sum(int(x>y) for x,y in zip(a,b));losses=sum(int(x<y) for x,y in zip(a,b))
    return dict(n=len(a),wins=wins,losses=losses,accuracy=sum(a)/len(a),gain=(wins-losses)/len(a),p=binomtest(wins,wins+losses,.5,alternative='greater').pvalue if wins+losses else 1.)

def holm(stats):
    keys=sorted(stats,key=lambda k:stats[k]['p'])
    prev=0.
    for i,k in enumerate(keys):
        prev=max(prev,min(1.,(len(keys)-i)*stats[k]['p']))
        stats[k]['p_holm']=prev

def gate_measure(scores, base, swapped, horizon, delta, criterion, certificate):
    if not len(scores)==len(base)==len(swapped) or not len(scores):raise ValueError('unaligned gate inputs')
    if horizon<=0 or not 0<delta<1:raise ValueError('invalid certification design')
    if any(x!=y for x,y,s in zip(scores,base,swapped) if not s):
        raise ValueError('untouched tasks must use the coupled baseline')
    diffs=np.array([a-b for a,b,s in zip(scores,base,swapped) if s],dtype=float)
    p=len(diffs)/len(base);gain=float(diffs.mean()) if len(diffs) else 0.
    expected=int(np.floor(horizon*p))
    feasible=False
    if expected and gain>0:
        if criterion=='corollary' or certificate=='legacy':
            feasible=p*gain**2*horizon >= 2*math.log(1/delta)
        elif certificate=='exact':
            wins=math.floor(expected*float(np.mean(diffs>0)))
            losses=min(expected-wins,math.ceil(expected*float(np.mean(diffs<0))))
            feasible=exact_mcnemar_certify([1]*wins+[-1]*losses,delta)['passed']
        elif certificate=='betting':
            # Validation-only expected log capital at the intended horizon,
            # using Eq. 26 and the plug-in variance; no certification labels.
            variance=float(np.var((diffs+1)/2))
            t=np.arange(1,expected+1)
            stakes=np.minimum(1.,np.sqrt(2*np.log(2/delta)/((.25+(t-1)*variance)*np.log1p(t))))
            feasible=sum(float(np.log1p(.5*stakes*d).sum())*n/len(diffs)
                         for d,n in zip(*np.unique(diffs,return_counts=True)))>math.log(1/delta)
        else:raise ValueError('unknown certificate')
    return dict(correct=sum(scores),p=p,conditional_gain=gain,p_times_gain=p*gain,
                projected_swaps=expected,feasible=bool(feasible))

def select_gate(curve, criterion):
    if criterion=='accuracy':return max(curve,key=lambda t:(curve[t]['correct'],t))
    eligible=[t for t,row in curve.items() if row['feasible']]
    return max(eligible,key=lambda t:(curve[t]['p_times_gain'],t)) if eligible else 1e30

def main(split,first_budget=None,criterion='certifiable',certificate='exact',horizon=600,delta=.05,utility=Utility()):
    torch.set_num_threads(1)
    tasks=rows(OUT/(split+'.jsonl'));is_val=split=='validation'
    root=OUT/'evaluation';root.mkdir(exist_ok=True)
    locked=root/'lock.json'
    if utility.alpha:
        if criterion!='certifiable':raise ValueError('continuous utility requires the certifiable validation gate')
        certificate='betting'
    encoders={}
    design=dict(criterion=criterion,certificate=certificate,horizon=horizon,delta=delta)
    if utility.alpha:design['utility']=vars(utility)
    if is_val and locked.exists():
        existing=json.loads(locked.read_text())
        if existing.get('design',{'criterion':'accuracy','certificate':'legacy','horizon':600,'delta':.05})!=design:
            raise ValueError('validation design changed; use a separate run directory')
        return
    if not is_val and not locked.exists():raise RuntimeError('Gates must be frozen before blind evaluation')
    w=Workers('eval-'+split)
    old=[read_plan(t,OUT/'plans/base'/split) for t in tasks]
    def base_run(item):
        t,plan=item
        if plan is None:return None
        steps,a,_=plan
        return w.branch(t,steps,a,'base')
    caches=parallel(base_run,zip(tasks,old))
    base=[correct(t,c) if c else 0 for t,c in zip(tasks,caches)]
    def evaluate(assignments):
        def job(j):
            if old[j] is None:return 0
            t=tasks[j];steps,a,_=old[j];new=assignments[j]
            if new==a:return base[j]
            cache=w.branch(t,steps,new,'rewrite-'+''.join(map(str,new)),caches[j])
            return correct(t,cache)
        return parallel(job,range(len(tasks)))
    def gate(model,sc,theta,plans):
        with torch.no_grad():
            return [model.rewrite(sc.transform(p[2]),p[1],threshold=theta)[0] if p else [] for p in plans]
    curves={};lock={} if is_val else json.loads(locked.read_text());pred={'base':base};routes={}
    if is_val:lock['design']=design
    else:
        locked_design=lock.get('design',dict(certificate='legacy',delta=.05))
        if locked_design.get('utility',vars(Utility()))!=vars(utility):raise ValueError('utility differs from locked validation design')
        certificate=locked_design['certificate'];delta=locked_design['delta']
    base_u=[utility.value(s,p[1] if p else []) for s,p in zip(base,old)]
    def utilities(scores,routes):return [utility.value(s,r) for s,r in zip(scores,routes)]
    for b in LEVELS:
        sc,_,m=load(OUT/'graft'/f'model-{b}.pt',encoder_cache=encoders)
        if (sc.utility.alpha or utility.alpha) and sc.utility!=utility:raise ValueError('checkpoint utility differs from evaluation design')
        feature_plans=[read_plan(t,OUT/'plans/base'/split,encoder=sc.features) for t in tasks]
        if is_val:
            vals={}
            for theta in ((0.,.025,.05,.1,.25,.5,1.,1e30) if sc.features.schema=='grouped' else (0.,.1,.25,.5,1.,1e30)):
                a=gate(m,sc,theta,feature_plans);scores=evaluate(a)
                vals[theta]=gate_measure(utilities(scores,a),base_u,[3 in v for v in a],horizon,delta,criterion,certificate)
                vals[theta]['utility_sum']=sum(utilities(scores,a))
                vals[theta]['correct']=sum(scores)
            best=select_gate(vals,criterion)
            curves[b]=vals;lock[str(b)]=best
        else:best=lock[str(b)]
        key=f'graft-{b}';routes[key]=gate(m,sc,best,feature_plans);pred[key]=evaluate(routes[key])
    if is_val:
        totals={b:sum(utilities(pred[f'graft-{b}'],routes[f'graft-{b}'])) for b in LEVELS}
        candidates=[b for b in LEVELS if totals[b]-sum(base_u)>=.05*len(base)]
        lock['candidate']=min(candidates) if candidates else max(LEVELS,key=lambda b:(totals[b],-b))
        save(root/'validation.json',dict(curves=curves,base=sum(base),n=len(tasks)))
        save(locked,lock);return
    def grpo(j,b):
        t=tasks[j];p=read_plan(t,OUT/'plans'/f'grpo-{b}'/split)
        if p is None:return 0,[]
        steps,a,_=p
        return correct(t,w.branch(t,steps,a,f'grpo-{b}')),a
    order=[0,*LEVELS]
    if first_budget is not None:
        order.remove(first_budget)
        order.insert(0,first_budget)
    for b in order:
        key=f'grpo-{b}'
        vals=parallel(lambda j:grpo(j,b),range(len(tasks)))
        pred[key]=[v for v,_ in vals];routes[key]=[a for _,a in vals]
        if b==first_budget:
            graft=f'graft-{b}'
            save(root/f'blind-comparison-{b}.json',dict(
                ids=[t['id'] for t in tasks],base=base,graft=pred[graft],grpo=pred[key],
                assignments={graft:routes[graft],key:routes[key]},
                graft_vs_grpo=paired(pred[graft],pred[key])))
    routes['last-glm']=[p[1][:-1]+[3] if p else [] for p in old]
    key=f"graft-{lock['candidate']}"
    shuffled=[p[1].copy() if p else [] for p in old]
    rng=random.Random(7)
    for role in range(3):
        for last in (False,True):
            places=[(j,k) for j,p in enumerate(old) if p for k,v in enumerate(p[1]) if v==role and (k==len(p[1])-1)==last]
            count=sum(routes[key][j][k]==3 for j,k in places)
            for j,k in rng.sample(places,count):shuffled[j][k]=3
    routes['rate-matched']=shuffled
    for name in ('last-glm','rate-matched'):pred[name]=evaluate(routes[name])
    stat={k:paired(v,base) for k,v in pred.items() if k.startswith(('graft-','grpo-'))}
    holm(stat)
    hits={}
    for arm in ('graft','grpo'):
        hits[arm]=next((b for b in (0,*LEVELS) if (s:=stat.get(f'{arm}-{b}')) and s['gain']>=.05 and s['p_holm']<.05),None)
    diffs=[utility.difference(base[j],p[1],pred[key][j],routes[key][j]) for j,p in enumerate(old) if 3 in routes[key][j]]
    comparisons={name:paired(pred[key],pred[name]) for name in ('last-glm','rate-matched')}
    holm(comparisons)
    save(root/'blind-paired.json',dict(ids=[t['id'] for t in tasks],correct=pred,assignments=routes))
    usage={name:sum(a.count(3) for a in values)/len(tasks) for name,values in routes.items()}
    ratio=(hits['grpo']/hits['graft']) if hits['graft'] and hits['grpo'] is not None else None
    legacy=bounds(diffs,delta)
    chosen={'exact':exact_mcnemar_certify,'betting':betting_sequential_certify,'legacy':bounds}[certificate](diffs,delta)
    certification=dict(method=certificate,**chosen)
    if certificate=='exact':
        certification.update(lb=None,bound_scope='conditional_win_lb is on discordant-pair win probability')
    elif certificate=='betting':
        certification['lb']=chosen['stop_lb'] if chosen['passed'] else chosen['final_lb']
    utility_summary={name:dict(accuracy=float(np.mean(pred[name])),cost=float(np.mean([utility.cost(a) for a in rr])),utility=float(np.mean(utilities(pred[name],rr)))) for name,rr in routes.items()}
    save(root/'results.json',dict(utility_design=vars(utility),utility_summary=utility_summary,candidate=key,base_accuracy=float(np.mean(base)),budget_points=stat,first_target=hits,call_speedup_on_grid=ratio,meets_twofold=(ratio>=2 if ratio is not None else None),glm_calls_per_question=usage,controls=comparisons,certification=certification,certification_legacy=legacy))
    print(json.dumps(hits))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['validation','blind'])
    p.add_argument('--first-budget',type=int,choices=LEVELS)
    p.add_argument('--gate-selection',choices=('certifiable','corollary','accuracy'),default='certifiable')
    p.add_argument('--certificate',choices=('exact','betting','legacy'),default='exact')
    p.add_argument('--cert-horizon',type=int,default=600);p.add_argument('--delta',type=float,default=.05)
    p.add_argument('--alpha',type=float,default=0.);p.add_argument('--kappa',type=float,default=5.);p.add_argument('--cmax',type=float)
    args=p.parse_args();main(args.split,args.first_budget,args.gate_selection,args.certificate,args.cert_horizon,args.delta,Utility(args.alpha,args.kappa,ceiling=args.cmax))
