import torch
from torch import nn

class TransitionEncoder(nn.Module):
    def __init__(self,state_dim=40,latent_dim=32,width=512,layers=4):
        super().__init__();blocks=[];n=state_dim*2
        for _ in range(layers):blocks.extend([nn.Linear(n,width),nn.LeakyReLU(.01)]);n=width
        self.body=nn.Sequential(*blocks);self.mean=nn.Linear(n,latent_dim);self.logvar=nn.Linear(n,latent_dim)
    def forward(self,previous,next_state):
        h=self.body(torch.cat([previous,next_state],dim=-1))
        return self.mean(h),self.logvar(h).clamp(-10,5)
