"""Motion VAE scheduled sampling with detached feedback and per-step updates."""
import numpy as np
import torch
from torch.utils.data import Subset
from .dataset import MotionSequenceDataset
from .losses import loss_terms


def curriculum_phase(epoch, teacher_epochs, ramping_epochs):
    if epoch <= teacher_epochs:
        return 'teacher'
    if epoch <= teacher_epochs + ramping_epochs:
        return 'scheduled'
    return 'autoregressive'


def teacher_probability(epoch, batch, offset, batches, steps, teacher_epochs=20,
                        ramping_epochs=20):
    """Linear ramp over optimizer iterations; all indices except epoch are zero based."""
    if epoch < 1 or batches < 1 or steps < 1 or teacher_epochs < 0 or ramping_epochs < 0:
        raise ValueError('Invalid curriculum indices/settings')
    phase = curriculum_phase(epoch, teacher_epochs, ramping_epochs)
    if phase == 'teacher':
        return 1.0
    if phase == 'autoregressive':
        return 0.0
    index = ((epoch - 1 - teacher_epochs) * batches + batch) * steps + offset
    denominator = max(1, ramping_epochs * batches * steps - 1)
    return max(0.0, min(1.0, 1.0 - index / denominator))


def learning_rate(step, decay_steps, initial=1e-4, final=0.0):
    fraction = min(1.0, max(0.0, step / max(1, decay_steps - 1)))
    return initial + (final - initial) * fraction


def train_sequence(model, optimizer, sequence, probability, beta=.2, clip_norm=1.,
                   reconstruction='mse', kl_reduction='mean', before_step=None):
    """Yield one completed update per transition, matching the reference trainer.

    The encoder sees the SAME current feedback condition as the decoder. Feedback
    is detached, so this is not backpropagation through the whole eight-step chain.
    A single Bernoulli decision is shared by the batch, as in the author's code.
    """
    if sequence.ndim != 3 or sequence.shape[1] < 2 or sequence.shape[2] != 40:
        raise ValueError('Expected [batch, rollout_steps + 1, 40] sequence')
    condition = sequence[:, 0]
    for offset in range(sequence.shape[1] - 1):
        p = probability(offset) if callable(probability) else float(probability)
        if not 0 <= p <= 1:
            raise ValueError('Teacher probability must lie in [0, 1]')
        if before_step is not None:
            before_step(offset)
        use_prediction = bool(torch.rand(()).item() < 1.0 - p)
        target = sequence[:, offset + 1]
        optimizer.zero_grad(set_to_none=True)
        output = model(condition, target, sample=True)
        total, recon, kl = loss_terms(output, target, beta, reconstruction, kl_reduction)
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite sequence training loss')
        next_condition = (output['prediction'] if use_prediction else target).detach()
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite sequence gradient')
        optimizer.step()
        yield dict(
            output={k: v.detach() for k, v in output.items()},
            previous=condition.detach(), target=target.detach(),
            total_loss=total.item(), reconstruction=recon.item(), kl=kl.item(),
            gradient_norm=norm.item(), teacher_probability=p,
            used_prediction=use_prediction,
        )
        condition = next_condition


@torch.no_grad()
def evaluate_sequences(model, loader, device, beta=.2, reconstruction='mse',
                       kl_reduction='mean'):
    """Deterministic posterior reconstruction, always using predicted feedback."""
    model.eval()
    totals = dict(total_loss=0., reconstruction_mse=0., reconstruction_norm=0., kl=0.)
    count = 0
    for sequence in loader:
        sequence = sequence.to(device)
        condition = sequence[:, 0]
        for offset in range(sequence.shape[1] - 1):
            target = sequence[:, offset + 1]
            output = model(condition, target, sample=False)
            total, _, kl = loss_terms(output, target, beta, reconstruction, kl_reduction)
            if not torch.isfinite(total):
                raise FloatingPointError('Nonfinite feedback validation loss')
            error = output['prediction'] - target
            n = len(sequence)
            totals['total_loss'] += total.item() * n
            totals['reconstruction_mse'] += error.square().mean().item() * n
            totals['reconstruction_norm'] += error.norm(dim=-1).mean().item() * n
            totals['kl'] += kl.item() * n
            count += n
            condition = output['prediction']
    if not count:
        raise ValueError('Empty feedback validation loader')
    return {name: value / count for name, value in totals.items()}


def validation_windows(source, tc, seed):
    windows = MotionSequenceDataset(source, tc['rollout_steps'])
    cap = tc.get('validation_sequence_windows')
    indices = np.arange(len(windows))
    if cap is not None and cap < len(indices):
        indices = np.sort(np.random.default_rng(seed).choice(indices, cap, replace=False))
    protocol = dict(
        rollout_steps=tc['rollout_steps'], posterior='mean', feedback='predicted',
        encoder_condition='current predicted state', seed=seed,
        windows=[dict(trajectory=source.trajectories[i]['name'], start=start)
                 for i, start in (windows.location(int(index)) for index in indices)],
    )
    return Subset(windows, indices.tolist()), protocol


