"""Deterministic long-horizon posterior reconstruction with explicit failure accounting.

Only t=0 comes from recorded feedback. The encoder still receives the recorded
next state at every step. This is not a GAN or autonomous-generation test.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .sequence_training import validation_windows
from .state import JOINTS


def make_loader(source, settings, seed):
    steps = settings['steps']
    dt = float(settings.get('dt', 1 / 30))
    for trajectory in source.trajectories:
        np.testing.assert_allclose(np.diff(trajectory['timestamps']), dt, atol=1e-6)
    windows, protocol = validation_windows(source, dict(
        rollout_steps=steps, validation_sequence_windows=settings['windows']), seed)
    # Iterating diagnostics must not consume the training/shuffle RNG stream.
    generator = torch.Generator().manual_seed(seed + 1709)
    loader = DataLoader(windows, batch_size=settings['batch_size'], shuffle=False,
                        num_workers=0, generator=generator)
    protocol.update(dt=dt, seconds=steps * dt,
                    recorded_next_state_used_by_encoder=True,
                    raw_feedback=True, output_corrections=False,
                    failure_handling='Stop a clip after its first nonfinite full-state output; '
                                     'retain large finite errors and report survivor counts.')
    return loader, protocol


@torch.no_grad()
def evaluate(model, loader, normalizer, limits, device='cpu', dt=1 / 30):
    was_training = model.training
    model.eval()
    predictions, targets, failure_rows = [], [], []
    seen = 0
    try:
        for sequence in loader:
            sequence = sequence.to(device)
            current = sequence[:, 0]
            active = torch.ones(len(sequence), device=device, dtype=torch.bool)
            batch = []
            for offset in range(sequence.shape[1] - 1):
                target = sequence[:, offset + 1]
                output = torch.full_like(current, float('nan'))
                if active.any():
                    output[active] = model(current[active], target[active], sample=False)['prediction']
                finite = torch.isfinite(output).all(-1)
                for index in (active & ~finite).nonzero().flatten().cpu().tolist():
                    failure_rows.append(dict(window=seen + index, first_nonfinite_step=offset + 1,
                                             seconds=(offset + 1) * dt))
                output[~finite] = float('nan')
                batch.append(output[:, :9].cpu().numpy())
                # Keep the whole raw predicted state, including redundant channels.
                current, active = output, finite
            predictions.append(np.stack(batch, axis=1))
            targets.append(sequence[:, 1:, :9].cpu().numpy())
            seen += len(sequence)
    finally:
        model.train(was_training)
    prediction = np.degrees(np.concatenate(predictions).astype(np.float64)
                            * normalizer.std[:9] + normalizer.mean[:9])
    target = np.degrees(np.concatenate(targets).astype(np.float64)
                       * normalizer.std[:9] + normalizer.mean[:9])
    error = prediction - target
    valid = np.isfinite(error).all(-1)
    counts = valid.sum(0)
    steps = error.shape[1]
    lim = np.asarray(limits, dtype=float)
    violations = ((prediction < lim[:, 0]) | (prediction > lim[:, 1])).any(-1) & valid
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice')
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        mae = np.nanmean(np.abs(error), axis=0)
        rmse = np.sqrt(np.nanmean(error ** 2, axis=0))
        median = np.nanmedian(np.abs(error), axis=0)
        p95 = np.nanquantile(np.abs(error), .95, axis=0)
        overall_mae = np.nanmean(np.abs(error), axis=(0, 1))
        overall_rmse = np.sqrt(np.nanmean(error ** 2, axis=(0, 1)))
    scalars = dict(
        windows=seen, predictions=seen * steps,
        complete_rollout_fraction=float(valid[:, -1].mean()),
        nonfinite_rollout_count=len(failure_rows), nonfinite_rollout_fraction=len(failure_rows) / seen,
        finite_prediction_fraction=float(valid.mean()),
        mean_joint_mae_deg=float(np.mean(overall_mae)),
        mean_joint_rmse_deg=float(np.sqrt(np.nanmean(error ** 2))),
        joint_limit_violation_fraction=float(violations.sum() / max(1, valid.sum())),
    )
    joints = {}
    for i, name in enumerate(JOINTS):
        joints[name] = dict(mae_deg=float(overall_mae[i]), rmse_deg=float(overall_rmse[i]))
        scalars['mae_deg/' + name] = float(overall_mae[i])
        scalars['rmse_deg/' + name] = float(overall_rmse[i])
    for second in range(1, int(round(steps * dt)) + 1):
        index = round(second / dt) - 1
        if index >= steps:
            continue
        prefix = f'at_{second}s/'
        scalars[prefix + 'finite_clip_count'] = int(counts[index])
        scalars[prefix + 'mean_joint_mae_deg'] = float(mae[index].mean())
        scalars[prefix + 'mean_joint_median_absolute_error_deg'] = float(median[index].mean())
        scalars[prefix + 'mean_joint_rmse_deg'] = float(np.sqrt(np.nanmean(error[:, index] ** 2)))
        for i, name in enumerate(JOINTS):
            for metric, values in [('mae_deg', mae), ('rmse_deg', rmse),
                                   ('median_absolute_error_deg', median),
                                   ('p95_absolute_error_deg', p95)]:
                scalars[prefix + metric + '/' + name] = float(values[index, i])
                joints[name].setdefault(f'at_{second}s', {})[metric] = float(values[index, i])
    if steps >= 8:
        scalars['at_step8/mean_joint_mae_deg'] = float(mae[7].mean())
    report = dict(windows=seen, steps=steps, dt=dt, seconds=steps * dt,
                  interpretation='Posterior mean reconstruction; encoder receives recorded next state; '
                                 'all 40 predicted channels fed back without correction.',
                  error_definition='Direct actuator-angle difference in degrees; no angle wrapping.',
                  aggregation='Errors conditional on finite full-state predictions at that time. '
                              'Nonfinite clips stop; huge finite errors remain included.',
                  failures=failure_rows, scalars=scalars, joints=joints,
                  horizon=dict(seconds=(np.arange(1, steps + 1) * dt).tolist(),
                               finite_clip_counts=counts.tolist(), mae_deg=mae.tolist(),
                               rmse_deg=rmse.tolist(), median_absolute_error_deg=median.tolist(),
                               p95_absolute_error_deg=p95.tolist()))
    return clean(report)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def log_report(logger, report, step, epoch, figures=False):
    values = dict(report['scalars'], epoch=epoch)
    # TensorBoard scalars are float32. Preserve exact large values in JSON and
    # expose log10 companions rather than silently clipping or writing infinity.
    safe = {}
    overflow = 0
    for name, value in values.items():
        if value is None:
            continue
        if abs(value) > np.finfo(np.float32).max:
            overflow += 1
        else:
            safe[name] = value
        if name.endswith('_deg') or '/mae_deg/' in name or '/rmse_deg/' in name:
            safe['log10_1plus/' + name] = float(np.log10(1 + abs(value)))
    safe['scalar_float32_overflow_count'] = overflow
    logger.scalars('validation/rollout_5s', safe, step)
    folder = logger.directory / 'rollout_5s'
    folder.mkdir(exist_ok=True)
    report = dict(report, epoch=epoch, global_step=step)
    text = json.dumps(report, indent=2, allow_nan=False)
    temporary = folder / 'latest.json.tmp'
    temporary.write_text(text)
    temporary.replace(folder / 'latest.json')
    (folder / f'epoch_{epoch:04d}.json').write_text(text)
    if report['failures']:
        logger.writer.add_text('validation/rollout_5s/failures',
                               json.dumps(report['failures'][:20], indent=2), step)
    if not figures:
        return
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    times = report['horizon']['seconds']
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    for i, (name, ax) in enumerate(zip(JOINTS, axes.flat)):
        ax.plot(times, np.array(report['horizon']['mae_deg'], dtype=float)[:, i], label='mean')
        ax.plot(times, np.array(report['horizon']['median_absolute_error_deg'], dtype=float)[:, i], label='median')
        ax.axvline(report.get('training_steps', 32) / 30, color='gray', linestyle='--', linewidth=1)
        ax.set_title(name)
        ax.set_yscale('symlog', linthresh=1)
        ax.set_ylabel('degrees')
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel('seconds of predicted feedback')
    axes.flat[0].legend()
    fig.suptitle(f'Five-second posterior reconstruction — epoch {epoch}; '
                 f'{len(report["failures"])}/{report["windows"]} nonfinite clips')
    fig.tight_layout()
    fig.savefig(folder / f'error_growth_epoch_{epoch:04d}.png')
    logger.writer.add_figure('validation/rollout_5s/error_growth', fig, step, close=True)
