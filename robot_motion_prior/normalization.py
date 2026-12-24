import numpy as np

class Normalizer:
    def __init__(self,mean,std):
        self.mean=np.asarray(mean,dtype=np.float32); self.std=np.asarray(std,dtype=np.float32)
        if self.mean.shape!=(40,) or self.std.shape!=(40,) or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or (self.std<=0).any(): raise ValueError('Invalid normalization')
    @classmethod
    def fit(cls,states):
        x=np.concatenate(states,axis=0)
        return cls(x.mean(0,dtype=np.float64),np.maximum(x.std(0,dtype=np.float64),1e-6))
    def encode(self,x): return (x-self.mean)/self.std
    def decode(self,x): return x*self.std+self.mean
    def to_dict(self): return dict(mean=self.mean.tolist(),std=self.std.tolist())
