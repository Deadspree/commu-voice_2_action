import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .normalization import Normalizer
from .state import schema_digest

class MotionDataset(Dataset):
    def __init__(self,root,split):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'dataset_manifest.json').read_text())
        self.schema=json.loads((self.root/'state_schema.json').read_text())
        if schema_digest(self.schema)!=self.manifest['schema_hash']:raise ValueError('Schema hash mismatch')
        self.normalizer=Normalizer(**json.loads((self.root/'normalization.json').read_text()))
        names=[n for values in self.manifest['splits'].values() for n in values]
        if len(set(names))!=len(names):raise ValueError('Split overlap/duplicate trajectory')
        self.trajectories=[];self.previous=[];self.next=[]
        for name in self.manifest['splits'][split]:
            if Path(name).name!=name:raise ValueError('Invalid trajectory path')
            if hashlib.sha256((self.root/name).read_bytes()).hexdigest()!=self.manifest['prepared_sha256'][name]:raise ValueError('Prepared trajectory hash mismatch')
            with np.load(self.root/name,allow_pickle=False) as d:
                x=d['states'].copy(); t=d['timestamps'].copy(); meta=json.loads(str(d['metadata']))
            self.trajectories.append(dict(name=name,states=x,timestamps=t,metadata=meta))
            z=self.normalizer.encode(x)
            self.previous.append(z[:-1]); self.next.append(z[1:])
        if not self.previous:raise ValueError('Empty split')
        self.previous=torch.from_numpy(np.concatenate(self.previous));self.next=torch.from_numpy(np.concatenate(self.next))
    def __len__(self):return len(self.previous)
    def __getitem__(self,i):return self.previous[i],self.next[i]


class MotionSequenceDataset(Dataset):
    """Every valid L+1-state window, with no padding or trajectory crossings."""
    def __init__(self, source, rollout_steps=8):
        if not isinstance(rollout_steps, int) or rollout_steps < 1:
            raise ValueError('rollout_steps must be a positive integer')
        self.source = source
        self.rollout_steps = rollout_steps
        self.states = [torch.from_numpy(source.normalizer.encode(t['states']))
                       for t in source.trajectories]
        counts = [max(0, len(x) - rollout_steps) for x in self.states]
        self.offsets = np.cumsum([0] + counts)
        if not self.offsets[-1]:
            raise ValueError(f'No trajectories have {rollout_steps + 1} consecutive states')

    def __len__(self):
        return int(self.offsets[-1])

    def location(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        trajectory = int(np.searchsorted(self.offsets, index, side='right') - 1)
        return trajectory, int(index - self.offsets[trajectory])

    def __getitem__(self, index):
        trajectory, start = self.location(index)
        return self.states[trajectory][start:start + self.rollout_steps + 1]
