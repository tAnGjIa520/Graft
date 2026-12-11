"""Coupled REINFORCE with leave-one-out baselines and task minibatches."""
from concurrent.futures import ThreadPoolExecutor

import torch


def task_loss(policy, reference, features, assignment, base_utility, evaluate, G=4,
              beta_kl=.01, offset=None, concurrency=1, score=None, indexed=False):
    if G < 1: raise ValueError('at least one sample is required')
    samples=[policy.rewrite(features,assignment,reference=reference,offset=offset) for _ in range(G)]
    active=[i for i,(a,_,_) in enumerate(samples) if a!=assignment]
    def run(i):
        value=evaluate(i,samples[i][0]) if indexed else evaluate(samples[i][0])
        return (score(value) if score else value)-base_utility
    advantages=[0.]*G
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i,value in zip(active,pool.map(run,active)):
            advantages[i]=float(value)
    total=sum(advantages)
    # The baseline for sample i is independent of its own action. A stay
    # has zero paired reward, but can have nonzero centered advantage.
    terms=[]
    for adv,(_,logp,kl) in zip(advantages,samples):
        loo=(total-adv)/(G-1) if G>1 else 0.
        terms.append(-(adv-loo)*logp+beta_kl*kl)
    loss=torch.stack(terms).mean()
    return loss,dict(loss=float(loss.detach()),mean_A=total/G,swap_rate=len(active)/G)


def apply_batch(optimizer, losses):
    if not losses: raise ValueError('empty task minibatch')
    optimizer.zero_grad()
    torch.stack(losses).mean().backward()
    optimizer.step()


def update(policy,reference,optimizer,features,assignment,base_utility,evaluate,G=4,
           beta_kl=.01,offset=None,concurrency=1,score=None):
    loss,metrics=task_loss(policy,reference,features,assignment,base_utility,evaluate,
                           G,beta_kl,offset,concurrency,score)
    apply_batch(optimizer,[loss])
    return metrics
