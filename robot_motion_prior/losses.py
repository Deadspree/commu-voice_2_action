"""Versioned reconstruction and KL reductions; V2 follows Motion VAE training."""
import torch
import torch.nn.functional as F


def loss_terms(output, target, beta, reconstruction='mse', kl_reduction='mean'):
    if reconstruction == 'mse':
        recon = F.mse_loss(output['prediction'], target)
    elif reconstruction == 'norm':
        recon = torch.linalg.vector_norm(output['prediction'] - target, dim=-1).mean()
    else:
        raise ValueError('Unknown reconstruction loss')
    terms = -.5 * (1 + output['logvar'] - output['mean'].square() - output['logvar'].exp())
    if kl_reduction == 'mean':
        kl = terms.mean()  # Author code averages across batch AND latent channels.
    elif kl_reduction == 'sum':
        kl = terms.sum(-1).mean()
    else:
        raise ValueError('Unknown KL reduction')
    return recon + beta * kl, recon, kl
