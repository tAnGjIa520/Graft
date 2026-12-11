"""CPU-only paired replay. A missing dependency never becomes a fabricated answer."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from adapt import HashedFeatures, FrozenPCAFeatures, FrozenEncoder, Standardizer, BayesianHead
from fugu_ultra_repro.graft.residual import Residual
from evaluate import gate_measure, select_gate
from runtime import parse_workflow, correct, worker_messages, options, INSTRUCTION, MODEL, WORKERS, rows, save
from fugu_ultra_repro.graft.utility import Utility
from fugu_ultra_repro.graft.certify import betting_sequential_certify
from fugu_ultra_repro.graft.fork import affected


def files(source,split):
    result=[]
    for t in rows(source/(split+'.jsonl')):
        p=json.loads((source/'plans/base'/split/(t['id']+'.json')).read_text())
        steps=parse_workflow(p['text'],range(3)) if p['valid'] else []
        result.append((t,steps,p['probs']))
    return result


def summary(values):
    x=np.asarray(values)
    return dict(n=len(x),mean=float(x.mean()),sample_sd=float(x.std(ddof=1)) if len(x)>1 else None,
                positive=int((x>0).sum()),negative=int((x<0).sum()),zero=int((x==0).sum()))


class Cache:
    def __init__(self,source,split,appendix):
        self.roots=[source/('eval-'+split)]
        if split=='blind':self.roots.append(appendix/'eval-blind')
        self.memo={}
    def run(self,item,route):
        t,steps,_=item;key=(t['id'],tuple(route))
        if key in self.memo:return self.memo[key]
        old=[s.worker for s in steps]
        branch='base' if old==route else 'rewrite-'+''.join(map(str,route))
        changed=affected(steps,{i for i,(a,b) in enumerate(zip(old,route)) if a!=b})
        answers=[]; missing=blocked=0
        for k,(s,w) in enumerate(zip(steps,route)):
            if any(answers[j] is None for j in s.access):
                blocked+=1;answers.append(None);continue
            ctx=[dict(step=j,subtask=steps[j].subtask,answer=answers[j]['answer']) for j in s.access]
            model=MODEL if w==3 else WORKERS[w]
            params=dict(model=model,messages=[dict(role='system',content=INSTRUCTION)]+worker_messages(t['question'],s.subtask,ctx),
                        temperature=.2,max_tokens=4096,**options(model))
            if w==3:params['reasoning_effort']='low'
            digest=hashlib.sha256(json.dumps([t['id'],branch if k in changed else 'base',k,params],sort_keys=True).encode()).hexdigest()
            candidates=[r/'responses'/digest[:2]/(digest+'.json') for r in self.roots]
            p=next((p for p in candidates if p.is_file()),None)
            answers.append(json.loads(p.read_text()) if p else None)
            missing+=p is None
        value=None if missing+blocked else correct(t,answers) if answers else 0
        self.memo[key]=(value,missing,blocked)
        return self.memo[key]


class TextCache:
    def __init__(self,path):
        self.encoder=FrozenEncoder(path);self.path=self.encoder.path;self.fingerprint=self.encoder.fingerprint;self.values={}
    def __call__(self,texts):
        uncached=list(dict.fromkeys(t for t in texts if t not in self.values))
        for j in range(0,len(uncached),24):
            keys=uncached[j:j+24];self.values.update(zip(keys,self.encoder(keys)))
        return np.stack([self.values[t] for t in texts])


def certify(d):
    if not len(d):return dict(passed=False,n_used=0)
    assert max(map(abs,d))<=1+1e-12
    s=betting_sequential_certify(d,.05)
    return {k:v for k,v in s.items() if not isinstance(v,list)}


def run(source,appendix,out,encoder_path):
    torch.set_num_threads(2)
    training=files(source,'train');lookup={t['id']:(t,s,p) for t,s,p in training}
    labels=[json.loads(f.read_text()) for f in sorted((source/'graft/labels').glob('*.json'))]
    groups=defaultdict(list);cases=[]
    for r in labels:
        t,s,p=lookup[r['task']];k=r['step'];w=s[k].worker;last=int(k==len(s)-1)
        for key in (f'last={last}',f'worker={w}',f'last={last},worker={w}'):
            groups[key].append(r['swap']-r['stay'])
        old=[z.worker for z in s];new=old.copy();new[k]=3
        cases.append((t,s,p,k,old,new,r))
    archive=json.loads((source/'evaluation/blind-paired.json').read_text())
    blind=files(source,'blind');val=files(source,'validation')
    assert [t['id'] for t,*_ in blind]==archive['ids']
    assert not(set(lookup)&{t['id'] for t,*_ in val+blind})
    assert not({t['id'] for t,*_ in val}&set(archive['ids']))
    heads={}
    for b in (1024,2048):
        d=torch.load(source/'graft'/f'model-{b}.pt',map_location='cpu',weights_only=False);head=d['head']
        assert len(head.m)==138
        route=archive['assignments'][f'graft-{b}']
        freq={str(last):[a[k]==3 for a in route for k in range(len(a)) if (k==len(a)-1)==last] for last in (True,False)}
        heads[b]=dict(groups={name:dict(weight_norm=float(np.linalg.norm(head.m[ix])),posterior_trace_share=float(head.S.diagonal()[ix].sum()/np.trace(head.S))) for name,ix in [('text',slice(0,128)),('structure',slice(128,-1)),('bias',slice(-1,None))]},
                      replace={k:dict(n=len(v),swapped=sum(v),rate=np.mean(v)) for k,v in freq.items()})
    save(out/'A1.json',dict(labels=len(labels),groups={k:summary(v) for k,v in groups.items()},heads=heads))
    controls=json.loads((appendix/'strong-controls.json').read_text())['arms']
    ref=archive['correct']['base'];old=[[s.worker for s in steps] for _,steps,_ in blind]
    bv=Cache(source,'validation',appendix);bb=Cache(source,'blind',appendix)
    vold=[[s.worker for s in steps] for _,steps,_ in val];vbase=[bv.run(i,r)[0] for i,r in zip(val,vold)]
    assert None not in vbase and [bb.run(i,r)[0] for i,r in zip(blind,old)]==ref
    def metrics(scores,routes,u):
        known=[j for j,s in enumerate(scores) if s is not None]
        delta=[u.difference(ref[j],old[j],scores[j],routes[j]) for j in known]
        return dict(n=len(scores),complete=len(known),correct_known=sum(scores[j] for j in known),accuracy=sum(scores)/len(scores) if len(known)==len(scores) else None,
            local_calls=np.mean([sum(w!=3 for w in r) for r in routes]),glm_calls=np.mean([r.count(3) for r in routes]),cost=np.mean([u.cost(r) for r in routes]),
            utility=np.mean([u.value(scores[j],routes[j]) for j in known]) if len(known)==len(scores) else None,
            accuracy_on_hits=float(np.mean([scores[j] for j in known])) if known else None,base_accuracy_on_hits=float(np.mean([ref[j] for j in known])) if known else None,
            certificate=certify(delta) if len(known)==len(scores) else None)
    baselines=[];sweep=[];fixed=[('base',ref,old)]+[(key,archive['correct'][key],archive['assignments'][key]) for key in ('rate-matched','last-glm')]+[(key,[r['correct'] for r in a['rows']],[[3]*r['steps'] for r in a['rows']]) for key,a in controls.items()]
    for kappa in (5.,10.):
        for alpha in (0.,.05,.15,.30):
            u=Utility(alpha,kappa)
            for name,scores,routes in fixed:baselines.append(dict(kappa=kappa,alpha=alpha,policy=name,**metrics(scores,routes,u)))
    save(out/'baselines.json',baselines)
    encoders={'struct-only':HashedFeatures(range(3),0,'grouped'),'hashed':HashedFeatures(range(3),64,'grouped')}
    if encoder_path:
        enc=TextCache(encoder_path)
        texts=[text for t,s,ps in training for text in [t['question']]+[z.subtask for z in s]]
        f=FrozenPCAFeatures(enc,range(3),32).fit_train(texts,split='train');f.schema='grouped';encoders['frozen-pca']=f
        for split in (val,blind):
            enc([text for t,s,ps in split for text in [t['question']]+[z.subtask for z in s]])
    for name,f in encoders.items():
        x=np.array([f(t['question'],s,k,p[k]) for t,s,p,k,*_ in cases])
        def matrices(items):
            return [np.stack([f(t['question'],s,k,p[k]) for k in range(len(s))]) if s else np.empty((0,x.shape[1])) for t,s,p in items]
        vx=matrices(val);bx=matrices(blind)
        for kappa in (5.,10.):
            for alpha in (0.,.05,.15,.30):
                u=Utility(alpha,kappa);delta_cost=(kappa-1)/u.maximum
                for matrix in [x,*vx,*bx]:matrix[:,-2]=delta_cost
                y=[u.difference(r['stay'],oldr,r['swap'],newr) for _,_,_,_,oldr,newr,r in cases]
                aa=[r['aa']*(1-alpha) for *_,r in cases if r['aa'] is not None]
                noise=max(.001,np.var(aa,ddof=1))
                sc=Standardizer().fit(x);head=BayesianHead.grouped(f,noise).fit(sc.transform(x),y)
                # Out-of-fold step-level errors hold out whole training tasks.
                folds=np.array([int(hashlib.sha256(t['id'].encode()).hexdigest()[:8],16)%5 for t,*_ in cases]);oof=np.zeros(len(x))
                for i in range(5):
                    fold=folds==i;scl=Standardizer().fit(x[~fold]);hd=BayesianHead.grouped(f,noise).fit(scl.transform(x[~fold]),np.asarray(y)[~fold])
                    oof[fold]=hd.predict(scl.transform(x[fold]))[0]
                policy=Residual(x.shape[1],(3,),.5,.1,{3:head}).eval()
                def warm_scores(data):
                    # The stage-2 MLP's final layer is identically zero. Compute
                    # the deployed float32 logits once and reuse them across thresholds.
                    with torch.no_grad():
                        return [[float(policy.logits(z)[1])*policy.alpha for z in sc.transform(m)] for m in data]
                vscores=warm_scores(vx);bscores=None
                def routes(scores,oldroutes,threshold):
                    return [[3 if z>threshold else w for z,w in zip(v,r)] for v,r in zip(scores,oldroutes)]
                curves={};cover={}
                for tau in (0.,.025,.05,.10,.25,.5,1.,1e30):
                    a=routes(vscores,vold,tau);results=[bv.run(t,r)[0] for t,r in zip(val,a)]
                    cover[tau]=sum(r is not None for r in results)
                    # Pessimistic validation completion for cache misses, preserving the fixed denominator.
                    curves[tau]=gate_measure([u.value(r or 0,route) for r,route in zip(results,a)],[u.value(r,route) for r,route in zip(vbase,vold)],[3 in route for route in a],600,.05,'certifiable','betting')
                tau=select_gate(curves,'certifiable');bscores=warm_scores(bx);rs=routes(bscores,old,tau)
                # Keep a fixed pre-gate diagnostic even when validation mandates a full fallback.
                rawroutes=routes(bscores,old,0.);raw=[bb.run(t,r) for t,r in zip(blind,rawroutes)]
                rawdiag=dict(missing_signatures=sum(r[1] for r in raw),dependent_steps_unknown=sum(r[2] for r in raw),
                    **metrics([r[0] for r in raw],rawroutes,u))
                outc=[bb.run(t,r) for t,r in zip(blind,rs)]
                sweep.append(dict(policy=name,alpha=alpha,kappa=kappa,threshold=tau,validation_hits=cover[tau],validation_curve=curves,validation_coverage=cover,ungated_tau_zero=rawdiag,
                    training_task_oof_rmse=float(np.sqrt(np.mean((oof-y)**2))),missing_signatures=sum(r[1] for r in outc),dependent_steps_unknown=sum(r[2] for r in outc),
                    **metrics([r[0] for r in outc],rs,u)))
                save(out/'sweep.json',sweep)
    print('labels, baseline rows, fitted policies',len(labels),len(baselines),len(sweep))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('source','appendix','out','encoder_path'):p.add_argument(arg,type=Path)
    a=p.parse_args();run(a.source,a.appendix,a.out,a.encoder_path)

