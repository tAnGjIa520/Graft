import numpy as np
import torch
from torch import nn

class Residual(nn.Module):
    def __init__(self,dim,candidates=(2,),c=.5,alpha=.1,heads=None):
        super().__init__()
        if alpha<=0 or c<=0: raise ValueError('Positive temperature and cost required')
        self.candidates=tuple(candidates); self.c=c; self.alpha=alpha
        self.linear=nn.Linear(dim,len(candidates)); self.mlp=nn.Sequential(nn.Linear(dim+1,32),nn.Tanh(),nn.Linear(32,len(candidates)))
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        if heads:
            with torch.no_grad():
                self.linear.weight.copy_(torch.tensor(np.stack([heads[j].m for j in candidates]),dtype=torch.float32)); self.linear.bias.fill_(c)
    def logits(self,phi,prev_swapped=False,offset=None):
        x=torch.as_tensor(phi,dtype=torch.float32)
        r=self.linear(x)+self.mlp(torch.cat([x,x.new_tensor([float(prev_swapped)])]))
        if offset is not None:r=r+torch.as_tensor(offset,dtype=x.dtype)@x
        return torch.cat([r.new_zeros(1),(r-self.c)/self.alpha])
    def rewrite(self,features,assignment,threshold=None,reference=None,offset=None):
        chosen=[]; logs=[]; kls=[]; prev=False
        for x,old in zip(features,assignment):
            logits=self.logits(x,prev,offset); dist=torch.distributions.Categorical(logits=logits)
            if threshold is None: action=dist.sample()
            else:
                best=int(torch.argmax(logits[1:])); action=logits.new_tensor(best+1 if float(logits[best+1].detach())*self.alpha>threshold else 0,dtype=torch.long)
            idx=int(action); chosen.append(old if idx==0 else self.candidates[idx-1]); logs.append(dist.log_prob(action))
            if reference is not None:
                with torch.no_grad(): ref=torch.distributions.Categorical(logits=reference.logits(x,prev))
                local_kl=torch.distributions.kl_divergence(dist,ref)
                # Later conditional KL is evaluated at a policy-sampled prefix.
                if threshold is None and len(logs)>1:
                    prefix=sum(logs[:-1])
                    local_kl=local_kl+(prefix-prefix.detach())*local_kl.detach()
                kls.append(local_kl)
            prev=prev or idx!=0
        return chosen,torch.stack(logs).sum(),torch.stack(kls).sum() if kls else logs[0].new_zeros(())
    def posterior_offset(self,heads,rng):
        return np.stack([rng.multivariate_normal(heads[j].m,heads[j].S)-heads[j].m for j in self.candidates])
