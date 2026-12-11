import hashlib,re
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .fork import affected

class HashedFeatures:
    def __init__(self, old_ids=(0,1), dims=64): self.old_ids=tuple(old_ids); self.dims=dims
    def state(self):
        return dict(kind='hashed', old_ids=list(self.old_ids), dims=self.dims)
    def encode(self,text):
        x=np.zeros(self.dims)
        for word in re.findall(r'\w+',text.lower()):
            h=int.from_bytes(hashlib.sha256(word.encode()).digest()[:8],'little'); x[h%self.dims]+=1
        return x/max(np.linalg.norm(x),1)
    def __call__(self,question,steps,k,logprob=0.):
        s=steps[k]
        return np.concatenate([self.encode(question),self.encode(s.subtask),[k,k==len(steps)-1,len(steps),len(s.access),len(affected(steps,{k}))-1], [s.worker==i for i in self.old_ids],[logprob,1.]])

class Standardizer:
    def fit(self,x):
        x=np.asarray(x); self.mean=x.mean(0); self.scale=x.std(0); self.scale[self.scale<1e-8]=1
        self.mean[-1]=0; self.scale[-1]=1
        return self
    def transform(self,x): return (np.asarray(x)-self.mean)/self.scale


class FrozenEncoder:
    """Local frozen Transformer with attention-mask mean pooling on CPU."""
    def __init__(self, path):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.path = str(Path(path).resolve())
        files = sorted(p for p in Path(self.path).iterdir() if p.is_file() and
                       p.suffix in {'.safetensors','.bin','.json','.txt','.model','.tiktoken'})
        if not any(p.suffix in {'.safetensors','.bin'} for p in files):
            raise ValueError('a local frozen encoder snapshot with weights is required')
        digest = hashlib.sha256()
        for file in files:
            digest.update(file.name.encode()+b'\0')
            part=hashlib.sha256()
            with file.open('rb') as stream:
                for block in iter(lambda: stream.read(4*1024**2), b''):
                    part.update(block)
            digest.update(part.digest())
        self.fingerprint=digest.hexdigest()
        self.tok=AutoTokenizer.from_pretrained(self.path,local_files_only=True)
        self.model=AutoModel.from_pretrained(self.path,local_files_only=True).to('cpu').eval().requires_grad_(False)
        self.torch=torch

    def __call__(self, texts):
        with self.torch.inference_mode():
            enc=self.tok(list(texts),padding=True,truncation=True,max_length=512,return_tensors='pt')
            h=self.model(**enc).last_hidden_state.float()
            mask=enc.attention_mask.unsqueeze(-1)
            return ((h*mask).sum(1)/mask.sum(1).clamp_min(1)).numpy()


class FrozenPCAFeatures(HashedFeatures):
    def __init__(self, encoder, old_ids, dims):
        super().__init__(old_ids,dims)
        self.encoder=encoder

    def fit_train(self, texts, *, split):
        if split!='train' or hasattr(self,'components'):
            raise ValueError('PCA must be fitted once on training texts only')
        unique=sorted(set(texts))
        if len(unique) <= self.dims or self.dims < 1:
            raise ValueError('insufficient distinct training texts for PCA')
        x=np.vstack([self.encoder(unique[i:i+32]) for i in range(0,len(unique),32)])
        if x.shape[1]<self.dims: raise ValueError('PCA exceeds encoder width')
        self.center=x.mean(axis=0)
        _,_,v=np.linalg.svd(x-self.center,full_matrices=False)
        self.components=v[:self.dims].copy()
        pivot=np.argmax(np.abs(self.components),axis=1)
        self.components*=np.where(self.components[np.arange(self.dims),pivot]<0,-1,1)[:,None]
        self.train_hash=hashlib.sha256(json.dumps(unique,ensure_ascii=False).encode()).hexdigest()
        return self

    @lru_cache(maxsize=8192)
    def encode(self, text):
        return (self.encoder([text])[0]-self.center)@self.components.T

    def state(self):
        return dict(kind='frozen-pca',old_ids=list(self.old_ids),dims=self.dims,path=self.encoder.path,
                    encoder_sha256=self.encoder.fingerprint,training_texts_sha256=self.train_hash,
                    pooling='attention_mask_mean',max_tokens=512,center=self.center,components=self.components)


def restore_features(state, *, encoder=None):
    if state['kind']=='hashed':
        return HashedFeatures(state['old_ids'],state['dims'])
    if state['kind']!='frozen-pca': raise ValueError('unknown features')
    encoder=encoder or FrozenEncoder(state['path'])
    if encoder.fingerprint!=state['encoder_sha256']:
        raise ValueError('frozen encoder snapshot changed')
    features=FrozenPCAFeatures(encoder,state['old_ids'],state['dims'])
    features.center=state['center'];features.components=state['components']
    features.train_hash=state['training_texts_sha256']
    return features
