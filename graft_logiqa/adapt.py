import copy
import argparse
import numpy as np
import torch
from runtime import *
from fugu_ultra_repro.graft.features import HashedFeatures, Standardizer, FrozenEncoder, FrozenPCAFeatures, restore_features
from fugu_ultra_repro.graft.fork import eligible
from fugu_ultra_repro.graft.head import BayesianHead
from fugu_ultra_repro.graft.residual import Residual
from fugu_ultra_repro.graft.rl import task_loss, apply_batch

features=HashedFeatures(range(3))

def read_plan(task,folder,wait=False,encoder=None):
    file=folder/(task['id']+'.json')
    deadline=time.monotonic()+3600
    while wait and not file.exists() and time.monotonic()<deadline:time.sleep(2)
    p=json.loads(file.read_text())
    if not p['valid']:return None
    ids=range(4) if 'grpo-' in str(folder) else range(3)
    steps=parse_workflow(p['text'],ids)
    if len(p['probs'])!=len(steps):raise ValueError('step probabilities do not match workflow')
    extract=encoder if encoder is not None else features
    x=np.stack([extract(task['question'],steps,k,pr) for k,pr in enumerate(p['probs'])])
    return steps,[s.worker for s in steps],x

def fit(labels,encoder=None):
    x=np.stack([r['x'] for r in labels])
    scaler=Standardizer().fit(x)
    scaler.features=encoder if encoder is not None else features
    aa=[r['aa'] for r in labels if r['aa'] is not None]
    noise=max(.001,float(np.var(aa,ddof=1)) if len(aa)>1 else .001)
    head=BayesianHead(x.shape[1],noise).fit(scaler.transform(x),[r['gain'] for r in labels])
    return scaler,head,Residual(x.shape[1],(3,),.5,.1,{3:head})

def dump(path,scaler,head,model):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(mean=scaler.mean,scale=scaler.scale,head=head,model=model.state_dict(),
                    features=scaler.features.state()),tmp)
    tmp.replace(path)

def load(path,encoder=None):
    d=torch.load(path,map_location='cpu',weights_only=False)
    sc=Standardizer();sc.mean=d['mean'];sc.scale=d['scale']
    sc.features=restore_features(d.get('features',features.state()),encoder=encoder)
    m=Residual(len(sc.mean),(3,),.5,.1,{3:d['head']});m.load_state_dict(d['model'])
    return sc,d['head'],m

def collect(workers,tasks,ceiling,previous,encoder=None):
    root=workers.path
    folder=OUT/'plans/base/train'
    sc,head=(previous[:2] if previous else (None,None))
    def sample(job):
        i,t=job
        plan=read_plan(t,folder,wait=True,encoder=encoder)
        if plan is None:return
        steps,old,x=plan
        paths=[root/'labels'/(t['id']+f'-{k}.json') for k in range(len(old))]
        upstream=[k for k in range(len(old)-1) if eligible(steps,k)]
        choices=[len(old)-1]
        if upstream:choices.append(upstream[np.random.default_rng(7+i).integers(len(upstream))])
        if previous:
            choices=[k for k,p in enumerate(paths) if not p.exists() and eligible(steps,k)]
            choices=sorted(choices,key=lambda k:head.active_scores(sc.transform(x[[k]]))[0])[:1]
        for k in choices:
            if paths[k].exists():continue
            try:
                base=workers.branch(t,steps,old,'stay')
                new=old.copy();new[k]=3
                swap=workers.branch(t,steps,new,f'swap-{k}',base)
                u=correct(t,base);v=correct(t,swap)
                aa=None
                if np.random.default_rng(2981*i+k+7).random()<.15:
                    repeated=workers.branch(t,steps,old,f'aa-{k}',base,{k})
                    aa=correct(t,repeated)-u
                save(paths[k],dict(task=t['id'],step=k,x=x[k].tolist(),stay=u,swap=v,gain=v-u,aa=aa))
            except Exhausted:return
    workers.limit=ceiling
    for offset in range(0,len(tasks),8):
        if workers.count>=ceiling:break
        parallel(sample,list(enumerate(tasks))[offset:offset+8])
    labels=[json.loads(p.read_text()) for p in sorted((root/'labels').glob('*.json'))]
    if workers.count<ceiling:raise RuntimeError('Insufficient eligible training positions')
    save(root/f'collect-{ceiling}.json',dict(calls=workers.count,labels=len(labels),positive=sum(r['gain']>0 for r in labels),negative=sum(r['gain']<0 for r in labels)))
    state=fit(labels,encoder);dump(root/f'model-{ceiling}.pt',*state)
    return state

def training_encoder(tasks, root, kind, path, dims, batch_size):
    config_path=root/'training-config.json'
    spec=dict(features=kind,encoder_path=str(Path(path).resolve()) if path else None,
              dimensions=dims,batch_size=batch_size,advantage='paired_leave_one_out',
              training_tasks_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest())
    if config_path.exists() and json.loads(config_path.read_text())!=spec:
        raise ValueError('incompatible training resume; use a separate run directory')
    if not config_path.exists() and (any(root.glob('model-*.pt')) or (root/'labels').exists() or (root/'rl-state.pt').exists()):
        raise ValueError('historical training state lacks this optimizer/feature protocol; use a fresh run directory')
    save(config_path,spec)
    if kind=='hashed':return HashedFeatures(range(3),dims)
    if not path:raise ValueError('frozen PCA requires --encoder-path')
    model=FrozenEncoder(path)
    pca_file=root/'pca-train.pt'
    if pca_file.exists():return restore_features(torch.load(pca_file,map_location='cpu',weights_only=False),encoder=model)
    texts=[]
    for t in tasks:
        source=OUT/'plans/base/train'/(t['id']+'.json')
        until=time.monotonic()+3600
        while not source.is_file() and time.monotonic()<until:time.sleep(2)
        p=json.loads(source.read_text())
        texts.append(t['question'])
        if p['valid']:texts.extend(s.subtask for s in parse_workflow(p['text'],range(3)))
    extractor=FrozenPCAFeatures(model,range(3),dims).fit_train(texts,split='train')
    tmp=pca_file.with_suffix('.tmp');torch.save(extractor.state(),tmp);tmp.replace(pca_file)
    return extractor

def main(feature_kind='hashed', encoder_path=None, dims=64, batch_size=8):
    if batch_size<1 or dims<1:raise ValueError('positive batch size and feature dimensions required')
    torch.set_num_threads(1);torch.manual_seed(7)
    tasks=rows(OUT/'train.jsonl'); workers=Workers('graft');root=workers.path
    encoder=training_encoder(tasks,root,feature_kind,encoder_path,dims,batch_size)
    state=None
    for level in LEVELS[:2]:
        file=root/f'model-{level}.pt'
        state=load(file,getattr(encoder,'encoder',None)) if file.exists() else collect(workers,tasks,level,state,encoder)
    scaler,head,model=state
    reference=copy.deepcopy(model).requires_grad_(False)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    ids={p.name.rsplit('-',1)[0] for p in (root/'labels').glob('*.json')}
    pool=[t for t in tasks if t['id'] in ids]
    rng=np.random.default_rng(7); resume=root/'rl-state.pt';iteration=0;pending_explore=None
    if resume.exists():
        d=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(d['model']);optimizer.load_state_dict(d['optimizer'])
        rng.bit_generator.state=d['rng'];torch.set_rng_state(d['torch']);iteration=d['iteration']
        pending_explore=d.get('pending_explore')
    def save_optimizer():
        temp=resume.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,
                        torch=torch.get_rng_state(),iteration=iteration,pending_explore=pending_explore),temp)
        temp.replace(resume)
    for level in LEVELS[2:]:
        if (root/f'model-{level}.pt').exists():continue
        workers.limit=level
        while workers.count<level:
            if pending_explore is None:
                pending_explore=workers.count<4096
                save_optimizer()
            before=(iteration,copy.deepcopy(rng.bit_generator.state),torch.get_rng_state())
            losses=[]; completed=[]
            for _ in range(batch_size):
                t=pool[rng.integers(len(pool))]
                steps,old,x=read_plan(t,OUT/'plans/base/train',encoder=encoder)
                iteration+=1
                try:
                    base=workers.branch(t,steps,old,'stay')
                    def evaluate(slot,a):
                        return workers.branch(t,steps,a,f'rl-{iteration}-{slot}-'+''.join(map(str,a)),base)
                    loss,metrics=task_loss(model,reference,scaler.transform(x),old,correct(t,base),evaluate,
                        4,.01,model.posterior_offset({3:head},rng) if pending_explore else None,
                        concurrency=4,score=lambda c:correct(t,c),indexed=True)
                except Exhausted:break
                losses.append(loss);completed.append(dict(iteration=iteration,task=t['id'],**metrics))
            if len(losses)<batch_size:
                # A call ceiling can cut through a task. Restore the sampling
                # state and carry the whole on-policy minibatch across the
                # budget boundary. Completed requests replay from stable keys.
                iteration,rng.bit_generator.state,torch_before=before
                torch.set_rng_state(torch_before)
                break
            apply_batch(optimizer,losses)
            pending_explore=None
            save_optimizer()
            with (root/'rl.jsonl').open('a') as f:
                f.write(json.dumps(dict(iteration=iteration,calls=workers.count,batch_tasks=len(losses),tasks=completed))+'\n')
        dump(root/f'model-{level}.pt',scaler,head,model)
    save(root/'completed.json',dict(calls=workers.count,iterations=iteration))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--features',choices=('hashed','frozen-pca'),default='hashed')
    p.add_argument('--encoder-path',type=Path)
    p.add_argument('--dims',type=int,default=64)
    p.add_argument('--batch-size',type=int,default=8)
    a=p.parse_args();main(a.features,a.encoder_path,a.dims,a.batch_size)
