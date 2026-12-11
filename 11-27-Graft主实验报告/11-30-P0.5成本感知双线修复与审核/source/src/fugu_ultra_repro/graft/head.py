import numpy as np

class BayesianHead:
    def __init__(self,dim,noise=1e-3,prior=1.,precision=None):
        self.noise=noise; self.prior=prior; self.m=np.zeros(dim); self.S=np.eye(dim)*prior
        self.precision=None if precision is None else np.asarray(precision,dtype=float)
        if self.precision is not None:
            if self.precision.shape!=(dim,) or not np.all(np.isfinite(self.precision)&(self.precision>0)):
                raise ValueError('expected a positive diagonal precision')
            self.S=np.diag(1/self.precision)

    @classmethod
    def grouped(cls,features,noise,struct=.5,text=None):
        precision=np.full(features.bias_index+1,struct,dtype=float)
        precision[features.text_slice]=text if text is not None else struct*max(1,features.text_slice.stop/2)
        precision[-1]=1e-4
        return cls(len(precision),noise,precision=precision)

    def fit(self,x,y,grid=(.01,.1,1.,10.)):
        x=np.asarray(x,dtype=float).reshape(-1,len(self.m)); y=np.asarray(y,dtype=float)
        if len(y)==0:return self
        def evidence(prior):
            cov=self.noise*np.eye(len(y))+prior*(x@x.T)
            return np.linalg.slogdet(cov)[1]+y@np.linalg.solve(cov,y)
        if getattr(self,'precision',None) is None:
            self.prior=min(grid,key=evidence)
            prior_precision=np.eye(x.shape[1])/self.prior
        else:
            prior_precision=np.diag(self.precision)
        precision=prior_precision+x.T@x/self.noise
        self.S=np.linalg.solve(precision,np.eye(x.shape[1])); self.m=np.linalg.solve(precision,x.T@y/self.noise)
        return self
    def predict(self,x):
        x=np.asarray(x); return x@self.m,np.sqrt(np.maximum(np.einsum('...i,ij,...j->...',x,self.S,x),0))
    def active_scores(self,x):
        mu,sigma=self.predict(x); return np.abs(mu)/np.maximum(sigma,1e-12)
    def select_active(self,x,n): return np.argsort(self.active_scores(x),kind='stable')[:n]
