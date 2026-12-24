import torch
from torch import nn
from .encoder import TransitionEncoder
from .mann import MANN


class MotionPrior(nn.Module):
    def __init__(self, latent_dim=32, width=512, experts=8, gate_width=256,
                 decoder_version=2):
        super().__init__()
        self.architecture = dict(latent_dim=latent_dim, width=width, experts=experts,
                                 gate_width=gate_width, decoder_version=decoder_version)
        self.encoder = TransitionEncoder(40, latent_dim, width)
        self.prior = MANN(40, latent_dim, width, experts, gate_width, decoder_version)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, previous, next_state, sample=True):
        mean, logvar = self.encoder(previous, next_state)
        z = mean + torch.randn_like(mean) * torch.exp(.5 * logvar) if sample else mean
        prediction, gates = self.prior(previous, z)
        return dict(prediction=prediction, mean=mean, logvar=logvar, z=z, gates=gates)
