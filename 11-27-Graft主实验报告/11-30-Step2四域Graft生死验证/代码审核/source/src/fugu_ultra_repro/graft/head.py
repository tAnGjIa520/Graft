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
    def grouped(cls,features,noise,struct=.5,text=None,*,empirical_bayes=False):
        precision=np.full(features.bias_index+1,struct,dtype=float)
        precision[features.text_slice]=text if text is not None else struct*max(1,features.text_slice.stop/2)
        precision[-1]=1e-4
        model=cls(len(precision),noise,precision=precision)
        model.text_slice=features.text_slice
        model.noise_floor=max(.02,float(noise))
        model.empirical_bayes=empirical_bayes
        return model

    def _select_hyperparameters(self,x,y):
        # Matrix determinant lemma in feature space; fit using training labels only.
        gram,xy=x.T@x,x.T@y
        width=self.text_slice.stop-self.text_slice.start
        best=np.inf
        for noise in sorted({max(self.noise_floor,v) for v in (.02,.05,.10,.20,.35)}):
            for struct in (.25,.5,1.):
                for mult in ((1.,4.,16.,64.) if width else (1.,)):
                    diag=np.full(x.shape[1],struct)
                    diag[self.text_slice]=struct*max(1.,width/2)*mult
                    diag[-1]=1e-4
                    system=gram/noise+np.diag(diag)
                    chol=np.linalg.cholesky(system)
                    mean=np.linalg.solve(system,xy/noise)
                    # Equivalent stable quadratic form of y' C^-1 y.
                    residual=y-x@mean
                    objective=(len(y)*np.log(noise)+2*np.log(np.diag(chol)).sum()
                               -np.log(diag).sum()+residual@residual/noise+(mean*diag)@mean)
                    if objective < best:
                        best=objective
                        self.noise,self.precision=noise,diag
                        self.evidence_params=dict(noise=noise,struct_prec=struct,text_mult=mult,
                                                  log_evidence=float(-.5*(objective+len(y)*np.log(2*np.pi))))

    def fit(self,x,y,grid=(.01,.1,1.,10.),*,empirical_bayes=None):
        x=np.asarray(x,dtype=float).reshape(-1,len(self.m)); y=np.asarray(y,dtype=float)
        if len(y)==0:return self
        use_evidence=getattr(self,'empirical_bayes',False) if empirical_bayes is None else empirical_bayes
        if use_evidence:
            if not hasattr(self,'text_slice'):raise ValueError('empirical Bayes requires a grouped head')
            if y.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError('invalid training observations')
            self._select_hyperparameters(x,y)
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
