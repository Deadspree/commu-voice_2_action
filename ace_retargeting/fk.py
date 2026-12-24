"""Differentiable FK for the existing Unity controller, calibrated against Unity."""
import json
import numpy as np
import torch
from torch import nn

def euler_zxy(a):
    """Unity Euler: z first, then x, then y; matrices multiply Ry Rx Rz."""
    x,y,z=a.unbind(-1);cx,sx=x.cos(),x.sin();cy,sy=y.cos(),y.sin();cz,sz=z.cos(),z.sin()
    return torch.stack([cy*cz+sy*sx*sz,-cy*sz+sy*sx*cz,sy*cx,
                        cx*sz,cx*cz,-sx,
                        -sy*cz+cy*sx*sz,sy*sz+cy*sx*cz,cy*cx],-1).reshape(*a.shape[:-1],3,3)

class UnityFK(nn.Module):
    def __init__(self,calibration,limits):
        super().__init__();self.c=calibration
        self.register_buffer('limits',torch.as_tensor(limits,dtype=torch.float32))
        self.register_buffer('positions',torch.tensor([n['position'] for n in calibration['nodes']]))
        self.register_buffer('rotations',torch.tensor([n['rotation'] for n in calibration['nodes']]).reshape(-1,3,3))
        self.register_buffer('scales',torch.tensor([n['scale'] for n in calibration['nodes']]))
        self.register_buffer('canonical',torch.tensor([[0.,0.,1.],[-1.,0.,0.],[0.,1.,0.]]))
    def forward(self,angles,clamp=True):
        q=angles
        if clamp:q=torch.maximum(self.limits[:,0],torch.minimum(self.limits[:,1],q))
        p=[];r=[];affine=[]
        for j,node in enumerate(self.c['nodes']):
            ch=node['channels'];local=self.rotations[j].expand(*q.shape[:-1],3,3)
            if max(ch)>=0:
                a=torch.stack([q[...,k] if k>=0 else torch.zeros_like(q[...,0]) for k in ch],-1)
                local=euler_zxy(a)
            scale=self.scales[j];lp=self.positions[j];k=node['parent']
            if k<0:
                p.append(lp.expand(*q.shape[:-1],3));r.append(local);affine.append(local*scale)
            else:
                p.append(p[k]+(affine[k]@lp[...,None]).squeeze(-1));r.append(r[k]@local);affine.append(affine[k]@(local*scale))
        base=self.c['baseNode'];torso=self.c['torsoNode'];length=self.c['referenceLength']
        tp=((r[base].transpose(-1,-2)@(p[torso]-p[base])[...,None]).squeeze(-1)@self.canonical.T)/length
        ep=[]
        for j in self.c['endpointNodes']:
            ep.append(((r[torso].transpose(-1,-2)@(p[j]-p[torso])[...,None]).squeeze(-1)@self.canonical.T)/length)
        return torch.stack(ep,-2),tp

def validate(calibration,limits):
    fk=UnityFK(calibration,limits)
    q=torch.tensor([s['angles'][:9] for s in calibration['samples']])*torch.pi/180
    e,p=fk(q);gold=torch.tensor([s['endpoints'] for s in calibration['samples']]).reshape(-1,3,3)
    error=float((e-gold).abs().max());torso=float((p-torch.tensor([s['torso'] for s in calibration['samples']])).abs().max())
    if max(error,torso)>1e-5:raise AssertionError(f'FK differs from Unity: endpoint={error} torso={torso}')
    q=q[:2].clone().requires_grad_(True);(fk(q)[0]**2).sum().backward()
    if q.grad is None or not torch.isfinite(q.grad).all():raise AssertionError('Invalid FK gradient')
    return dict(max_endpoint_error=error,max_torso_error=torso,samples=len(gold))
