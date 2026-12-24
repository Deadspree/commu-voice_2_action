"""Layer-wise parameter blending, with a latent input to every expert layer."""
import torch
import torch.nn.functional as F
from torch import nn


class BlendedLinear(nn.Module):
    def __init__(self, input_dim, output_dim, experts):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(experts, output_dim))
        for weight in self.weight:
            nn.init.xavier_uniform_(weight)

    def forward(self, x, gates):
        # Distributivity evaluates blended parameters without a B x out x in tensor.
        out = F.linear(x, self.weight[0], self.bias[0]) * gates[:, 0:1]
        for i in range(1, len(self.weight)):
            out = out + F.linear(x, self.weight[i], self.bias[i]) * gates[:, i:i + 1]
        return out


class MANN(nn.Module):
    def __init__(self, state_dim=40, latent_dim=32, width=512, experts=8,
                 gate_width=256, decoder_version=2):
        super().__init__()
        if decoder_version not in (1, 2):
            raise ValueError('Unsupported decoder version')
        self.decoder_version = decoder_version
        n = state_dim + latent_dim
        self.gate = nn.Sequential(
            nn.Linear(n, gate_width), nn.ELU(),
            nn.Linear(gate_width, gate_width), nn.ELU(),
            nn.Linear(gate_width, experts),
        )
        hidden_input = width + latent_dim if decoder_version == 2 else width
        self.layers = nn.ModuleList([
            BlendedLinear(n, width, experts),
            BlendedLinear(hidden_input, width, experts),
            BlendedLinear(hidden_input, state_dim, experts),
        ])

    def forward(self, previous, z):
        if self.decoder_version == 1:
            # Preserve the exact old input ordering and operations for old checkpoints.
            h = torch.cat([previous, z], dim=-1)
            gates = self.gate(h).softmax(-1)
            for layer in self.layers[:-1]:
                h = F.elu(layer(h, gates))
            return self.layers[-1](h, gates), gates

        gates = self.gate(torch.cat([z, previous], dim=-1)).softmax(-1)
        h = previous
        for i, layer in enumerate(self.layers):
            # Includes the output layer: 72 -> 512; 544 -> 512; 544 -> 40.
            h = layer(torch.cat([z, h], dim=-1), gates)
            if i < len(self.layers) - 1:
                h = F.elu(h)
        return h, gates
