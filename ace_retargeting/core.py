"""ACE equations 3-10. Prior parameters freeze; gradients through its input remain."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs, activation):
    layers=[]
    for _ in range(3):
        layers.extend([nn.Linear(inputs,512),activation()]);inputs=512
    layers.append(nn.Linear(inputs,outputs))
    return nn.Sequential(*layers)


class ACE(nn.Module):
    def __init__(self, prior, human_dim):
        super().__init__()
        self.prior=prior
        self.prior.eval()
        self.prior.requires_grad_(False)
        self.generator=mlp(human_dim+40,32,nn.LeakyReLU)
        # Logits provide numerically stable equivalents of the paper's sigmoid BCE.
        self.discriminator=mlp(80,1,nn.SiLU)

    def generate(self,human,previous):
        latent=self.generator(torch.cat([human,previous],-1))
        predicted,_=self.prior(previous,latent)
        return predicted,latent

    def discriminate(self,previous,current):
        return self.discriminator(torch.cat([previous,current],-1)).squeeze(-1)


def discriminator_loss(model,real_previous,real_next,fake_previous,fake_next,gp_weight=.1):
    real=torch.cat([real_previous,real_next],-1).detach().requires_grad_(True)
    logits=model.discriminator(real).squeeze(-1)
    fake=model.discriminate(fake_previous.detach(),fake_next.detach())
    bce=F.softplus(-logits).mean()+F.softplus(fake).mean()
    # ACE Eq5: gradient of probability D, on real transitions, with w_gp / 2.
    probability=logits.sigmoid()
    grad=torch.autograd.grad(probability.sum(),real,create_graph=True)[0]
    penalty=grad.square().sum(-1).mean()
    return bce+.5*gp_weight*penalty,dict(discriminator_bce=bce,gradient_penalty=penalty,
                                     real_probability=probability.mean(),fake_probability=fake.sigmoid().mean())


def features(state,offset):
    """Shared torso + endpoints layout, in unstandardized reference-length units.

    Ground-root terms are absent. Torso translation replaces ground height for
    our hierarchical CommU/Spine3 correspondence. Endpoint velocities are state
    inputs but are not part of ACE's feature-loss list (Sec6.3).
    """
    return torch.cat([state[...,offset:offset+13],state[...,offset+13:offset+22]],-1)


def feature_loss(human_physical,robot_physical,human_offset):
    h=features(human_physical,human_offset)
    r=features(robot_physical,9)
    # Quaternion double cover: q and -q represent the same orientation.
    h=h.clone()
    sign=torch.where((h[...,3:7]*r[...,3:7]).sum(-1,keepdim=True)<0,-1.,1.)
    h[...,3:7]=h[...,3:7]*sign
    return torch.linalg.vector_norm(h-r,dim=-1).mean()


def endpoint_velocity_errors(human_physical,robot_physical,human_offset=66):
    """Per-endpoint Euclidean errors, in body reference lengths / second."""
    h=human_physical[...,human_offset+22:human_offset+31].reshape(-1,3,3)
    r=robot_physical[...,31:40].reshape(-1,3,3)
    return torch.linalg.vector_norm(h-r,dim=-1)

def endpoint_velocity_loss(human_physical,robot_physical,human_offset=66):
    h=human_physical[...,human_offset+22:human_offset+31]
    return torch.linalg.vector_norm(h-robot_physical[...,31:40],dim=-1).mean()


def generator_loss(model,human,previous,human_physical,robot_mean,robot_std,human_offset,
                   adversarial_weight=1.,feature_weight=10.,endpoint_velocity_weight=0.):
    predicted,latent=model.generate(human,previous)
    adversarial=F.softplus(-model.discriminate(previous,predicted)).mean()
    physical=predicted*robot_std+robot_mean
    semantic=feature_loss(human_physical,physical,human_offset)
    velocity=endpoint_velocity_loss(human_physical,physical,human_offset)
    per_endpoint=endpoint_velocity_errors(human_physical,physical,human_offset).mean(0)
    total=adversarial_weight*adversarial+feature_weight*semantic+endpoint_velocity_weight*velocity
    return total,dict(generator_adversarial=adversarial,feature_norm=semantic,
                      endpoint_velocity_norm=velocity,endpoint_velocity_weighted=endpoint_velocity_weight*velocity,
                      left_hand_velocity_error=per_endpoint[0],right_hand_velocity_error=per_endpoint[1],head_velocity_error=per_endpoint[2],
                      latent_rms=latent.square().mean().sqrt()),predicted
