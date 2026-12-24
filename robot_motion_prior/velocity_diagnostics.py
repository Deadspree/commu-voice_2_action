"""Read-only predicted-feedback velocity accuracy and temporal-consistency audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.utils.data import DataLoader, Subset

from .checkpoint import data_identity, load
from .dataset import MotionDataset, MotionSequenceDataset
from .logging import RunLogger

GROUPS = ('torso_translation', 'torso_rotation', 'left_hand', 'right_hand', 'head')
VELOCITY_CHANNELS = np.r_[16:22, 31:40]


def central_velocities(states, timestamps):
    """Return [batch, interior time, 15] derivatives, in prepared-state units.

    Angular components use log(R_after R_before^-1)/elapsed in base axes.
    Endpoint components differentiate coordinates in the rotating torso frame.
    Invalid quaternion pairs produce NaNs, which are counted in the report.
    """
    x, t = np.asarray(states, dtype=np.float64), np.asarray(timestamps, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 40 or x.shape[1] < 3:
        raise ValueError('Expected [batch, at least three states, 40]')
    if t.ndim == 1:
        t = np.broadcast_to(t, x.shape[:2])
    if t.shape != x.shape[:2] or not np.isfinite(t).all() or np.any(np.diff(t, axis=1) <= 0):
        raise ValueError('Invalid per-window timestamps')
    # Prepared trajectories have uniform sampling. Reject a different stencil.
    if not np.allclose(np.diff(t, axis=1), np.diff(t, axis=1)[:, :1], atol=1e-6, rtol=1e-5):
        raise ValueError('Expected uniformly sampled windows')
    elapsed = (t[:, 2:] - t[:, :-2])[..., None]
    linear = (x[:, 2:, 9:12] - x[:, :-2, 9:12]) / elapsed
    endpoints = (x[:, 2:, 22:31] - x[:, :-2, 22:31]) / elapsed
    a, b = x[:, :-2, 12:16], x[:, 2:, 12:16]
    valid = (np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
             & (np.linalg.norm(a, axis=-1) >= 1e-8) & (np.linalg.norm(b, axis=-1) >= 1e-8))
    angular = np.full(a.shape[:-1] + (3,), np.nan)
    if valid.any():
        angular[valid] = (Rotation.from_quat(b[valid]) * Rotation.from_quat(a[valid]).inv()).as_rotvec()
    angular /= elapsed
    return np.concatenate([linear, angular, endpoints], axis=-1)


def velocity_error_report(error, velocity_std):
    """Aggregate unstandardized signed errors; NaNs remain explicitly counted."""
    original = np.asarray(error, dtype=np.float64)
    error = original.reshape(-1, 15)
    std = np.asarray(velocity_std, dtype=np.float64)
    if std.shape != (15,) or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Expected 15 positive velocity scales')
    valid = np.isfinite(error)
    count = valid.sum(0)
    square = np.where(valid, error, 0) ** 2
    mse = np.divide(square.sum(0), count, out=np.full(15, np.nan), where=count > 0)
    standardized = mse / std ** 2
    groups = {}
    for i, name in enumerate(GROUPS):
        sl = slice(i * 3, i * 3 + 3)
        groups[name] = dict(
            standardized_mse=float(np.mean(standardized[sl])),
            standardized_axis_mse_xyz=standardized[sl].tolist(),
            axis_rmse_original_units_xyz=np.sqrt(mse[sl]).tolist(),
            valid_axis_samples_xyz=count[sl].tolist(),
            invalid_axis_samples_xyz=(len(error) - count[sl]).tolist(),
            units='radians / second' if i == 1 else 'reference lengths / second',
        )
    result = dict(groups=groups, standardized_mse=float(np.mean(standardized)),
                  invalid_component_samples=int((~valid).sum()))
    if original.ndim == 3:
        finite = np.isfinite(original)
        summed = np.where(finite, original / std, 0) ** 2
        counts = finite.sum(axis=(0, 2))
        result['step_standardized_mse'] = np.divide(
            summed.sum(axis=(0, 2)), counts, out=np.full(len(counts), np.nan), where=counts > 0).tolist()
    return result


def compare_velocities(predicted, recorded, timestamps, normalizer):
    """Keep target accuracy separate from internal temporal consistency."""
    p, r = np.asarray(predicted, dtype=np.float64), np.asarray(recorded, dtype=np.float64)
    if p.shape != r.shape:
        raise ValueError('Predicted and recorded windows must have identical shapes')
    std = normalizer.std[VELOCITY_CHANNELS]
    pd, rd = central_velocities(p, timestamps), central_velocities(r, timestamps)
    pv, rv = p[:, 1:-1, VELOCITY_CHANNELS], r[:, 1:-1, VELOCITY_CHANNELS]
    return dict(
        output_vs_recorded=velocity_error_report(
            p[:, 1:, VELOCITY_CHANNELS] - r[:, 1:, VELOCITY_CHANNELS], std),
        output_vs_recorded_interior=velocity_error_report(pv - rv, std),
        output_vs_own_derivative=velocity_error_report(pv - pd, std),
        own_derivative_vs_recorded_velocity=velocity_error_report(pd - rv, std),
        recorded_stencil_check=velocity_error_report(rv - rd, std),
    )


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _scalars(report, prefix=''):
    result = {}
    for key, value in report.items():
        name = f'{prefix}/{key}' if prefix else key
        if isinstance(value, dict):
            result.update(_scalars(value, name))
        elif isinstance(value, list) and len(value) == 3 and all(isinstance(x, (int, float)) for x in value):
            result.update({f'{name}/{axis}': x for axis, x in zip('xyz', value)})
        elif isinstance(value, (int, float)):
            result[name] = value
    return result


def diagnose(checkpoint, data=None, output=None, split='validation', windows=0,
             steps=8, batch_size=256, device='cpu', seed=2026):
    """No optimizer, checkpoint changes, or modification of the prepared data."""
    checkpoint = Path(checkpoint)
    model, normalizer, ck = load(checkpoint, device)
    torch.set_num_threads(2)
    root = Path(data or ck['config']['data'])
    source = MotionDataset(root, split)
    if data_identity(root) != ck['data_identity']:
        raise ValueError('Checkpoint/dataset identity mismatch')
    if steps < 2 or batch_size < 1 or windows < 0:
        raise ValueError('Need at least two predicted steps and nonnegative window cap')
    sequences = MotionSequenceDataset(source, steps)
    indices = np.arange(len(sequences))
    if windows and windows < len(indices):
        indices = np.sort(np.random.default_rng(seed).choice(indices, windows, replace=False))
    loader = DataLoader(Subset(sequences, indices.tolist()), batch_size=batch_size,
                        generator=torch.Generator().manual_seed(seed))
    predictions, recordings, times = [], [], []
    standardized_error, means, logvars = [], [], []
    cursor = 0
    with torch.inference_mode():
        for sequence in loader:
            sequence = sequence.to(device)
            current = sequence[:, 0]
            batch = []
            for offset in range(steps):
                result = model(current, sequence[:, offset + 1], sample=False)
                current = result['prediction']
                if not torch.isfinite(current).all():
                    raise FloatingPointError('Nonfinite predicted state')
                batch.append(current.cpu().numpy())
                means.append(result['mean'].cpu().numpy())
                logvars.append(result['logvar'].cpu().numpy())
            z = np.stack(batch, axis=1)
            standardized_error.append(z.astype(np.float64) - sequence[:, 1:].cpu().numpy())
            truth, timestamps = [], []
            for index in indices[cursor:cursor + len(sequence)]:
                trajectory, start = sequences.location(int(index))
                tr = source.trajectories[trajectory]
                truth.append(tr['states'][start:start + steps + 1])
                timestamps.append(tr['timestamps'][start:start + steps + 1])
            truth = np.asarray(truth, dtype=np.float64)
            decoded = z.astype(np.float64) * normalizer.std + normalizer.mean
            predictions.append(np.concatenate([truth[:, :1], decoded], axis=1))
            recordings.append(truth)
            times.append(timestamps)
            cursor += len(sequence)
    p, r, t = [np.concatenate(values) for values in (predictions, recordings, times)]
    e = np.concatenate(standardized_error)
    mu, lv = np.concatenate(means), np.concatenate(logvars)
    channels = np.mean(e ** 2, axis=(0, 1))
    qnorm = np.linalg.norm(p[:, 1:, 12:16], axis=-1)
    report = dict(
        checkpoint=str(checkpoint.resolve()), checkpoint_epoch=ck['epoch'],
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        global_step=ck['global_step'], kl_beta=ck['config']['training']['kl_beta'],
        data_identity=ck['data_identity'],
        protocol=dict(split=split, windows=len(indices), available_windows=len(sequences),
                      trajectories=len(source.trajectories), predicted_steps=steps,
                      overlapping_windows=True, feedback='predicted', posterior='mean',
                      encoder_uses_recorded_next_state=True, seed=seed, device=device,
                      derivative='central difference at interior frames only; relative rotation logarithm in base axes',
                      consistency_predicted_steps=list(range(1, steps)),
                      axes='X forward, Y left, Z up',
                      endpoint_derivative='derivative of rotating torso-local coordinates',
                      quaternion_handling='normalized for rotation derivatives; invalid pairs counted, not replaced with zero'),
        state_mse=float(channels.mean()), step_state_mse=np.mean(e ** 2, axis=(0, 2)).tolist(),
        velocity_fraction_of_total_squared_error=float(channels[VELOCITY_CHANNELS].sum() / channels.sum()) if channels.sum() else 0.,
        joint_angle_mae_degrees=float(np.degrees(np.abs(p[:, 1:, :9] - r[:, 1:, :9])).mean()),
        quaternion_norm_mae=float(np.abs(qnorm - 1).mean()),
        invalid_predicted_quaternions=int((qnorm < 1e-8).sum()),
        latent=dict(mean_absolute=float(np.abs(mu).mean()), mean_squared=float(np.mean(mu ** 2)),
                    posterior_variance_mean=float(np.exp(lv).mean()),
                    kl_mean_latent=float((-.5 * (1 + lv - mu ** 2 - np.exp(lv))).mean())),
        comparisons=compare_velocities(p, r, t, normalizer),
    )
    protocol_windows = [dict(trajectory=source.trajectories[tr]['name'], start=start)
                        for tr, start in (sequences.location(int(i)) for i in indices)]
    output = Path(output or checkpoint.parent.parent / ('velocity_diagnostics_' + split) / checkpoint.stem)
    output.mkdir(parents=True, exist_ok=True)
    report = _finite_json(report)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (output / 'windows.json').write_text(json.dumps(protocol_windows, indent=2))
    logger = RunLogger(output)
    try:
        logger.text('velocity_diagnostic_protocol', report['protocol'])
        logger.scalars('velocity_diagnostic', _scalars(report), ck['global_step'])
    finally:
        logger.close()
    print(json.dumps(dict(output=str(output), epoch=ck['epoch'], windows=len(indices),
                          state_mse=report['state_mse'], velocity_fraction=report['velocity_fraction_of_total_squared_error'])), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--split', choices=['train', 'validation', 'test'], default='validation')
    parser.add_argument('--windows', type=int, default=0, help='0 means all valid windows')
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seed', type=int, default=2026)
    diagnose(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
