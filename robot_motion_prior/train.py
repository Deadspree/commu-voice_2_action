"""Train the CommU Motion VAE with ACE-sized networks and scheduled sampling."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .checkpoint import data_identity, model_config
from .dataset import MotionDataset, MotionSequenceDataset
from .evaluation import predict, reconstruction_report, rollout
from .logging import RunLogger
from .long_rollout import (evaluate as evaluate_long_rollouts, make_loader as long_rollout_loader,
                           log_report as log_long_rollout)
from .models import MotionPrior
from .sequence_training import (curriculum_phase, evaluate_sequences, learning_rate,
                                teacher_probability, train_sequence, validation_windows)

DEFAULT_CONFIG = Path(__file__).parent / 'configs/pretrain.yaml'


def validate_config(cfg):
    tc = cfg['training']
    if cfg['model'].get('decoder_version') != 2:
        raise ValueError('Use the new V2 pretrain.yaml configuration for Motion VAE training')
    for key in ('max_epochs', 'batch_size', 'rollout_steps', 'student_epochs',
                'lr_decay_epochs', 'log_steps', 'diagnostics_epochs'):
        if not isinstance(tc[key], int) or tc[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('teacher_epochs', 'ramping_epochs'):
        if not isinstance(tc[key], int) or tc[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    for key in ('patience', 'validation_sequence_windows', 'max_batches_per_epoch'):
        if tc.get(key) is not None and (not isinstance(tc[key], int) or tc[key] < 1):
            raise ValueError(f'{key} must be null or a positive integer')
    if tc['reconstruction'] != 'mse' or tc['kl_reduction'] != 'mean':
        raise ValueError('V2 uses mean squared reconstruction and mean-per-latent KL')
    if not 0 <= tc['final_learning_rate'] <= tc['learning_rate'] or tc['learning_rate'] <= 0:
        raise ValueError('Invalid learning-rate range')
    if tc['clip_norm'] <= 0 or tc['kl_beta'] < 0 or tc['min_delta'] < 0:
        raise ValueError('Invalid loss, clipping or early-stopping configuration')
    lc = cfg.get('long_rollout_evaluation')
    if lc and lc.get('enabled', True):
        for key in ('steps', 'windows', 'batch_size', 'every_epochs', 'figures_epochs'):
            if not isinstance(lc.get(key), int) or lc[key] < 1:
                raise ValueError(f'long_rollout_evaluation.{key} must be positive')
        if not np.isclose(lc['steps'] * lc.get('dt', 1 / 30), 5):
            raise ValueError('The rollout_5s evaluation must cover exactly five seconds')



def average_reports(reports):
    result = {}
    keys = set().union(*(report for _, report in reports))
    count = sum(n for n, _ in reports)
    for key in keys:
        if key == 'moving_frame_count':
            result[key] = sum(report.get(key, 0) for _, report in reports)
        elif key.startswith('moving_'):
            moving = sum(report.get('moving_frame_count', 0) for _, report in reports)
            if moving:
                result[key] = sum(report.get(key, 0) * report.get('moving_frame_count', 0)
                                  for _, report in reports) / moving
        else:
            result[key] = sum(n * report.get(key, 0) for n, report in reports) / count
    return result


def train(config, data=None, run_dir=None, resume=None, epochs=None):
    saved = torch.load(resume, map_location='cpu', weights_only=False) if resume else None
    if saved and (saved.get('version', 1) != 2 or model_config(saved)['decoder_version'] != 2):
        raise ValueError('V1 checkpoints remain supported for evaluation/export, but cannot '
                         'resume V2 training: expert-layer shapes changed. Start a new run '
                         'with the existing prepared dataset and the new pretrain.yaml.')
    cfg = copy.deepcopy(saved['config'] if saved else config)
    if data is not None:
        cfg['data'] = str(data)
    if epochs is not None:
        cfg['training']['max_epochs'] = epochs
    validate_config(cfg)
    tc = cfg['training']
    seed = int(cfg['seed'])
    torch.set_num_threads(int(cfg.get('cpu_threads', 8)))
    device = cfg.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cpu', 'cuda'):
        raise ValueError('Supported devices: auto, cpu, cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_data = MotionDataset(cfg['data'], 'train')
    validation = MotionDataset(cfg['data'], 'validation')
    sequences = MotionSequenceDataset(train_data, tc['rollout_steps'])
    train_loader = DataLoader(sequences, batch_size=tc['batch_size'], shuffle=True,
                              drop_last=True, num_workers=0)
    if not len(train_loader):
        raise ValueError('Not enough sequence windows for a full training batch; lower batch_size')
    batches = min(len(train_loader), tc.get('max_batches_per_epoch') or len(train_loader))
    steps_per_epoch = batches * tc['rollout_steps']
    val_loader = DataLoader(validation, batch_size=tc['batch_size'], num_workers=0)
    val_windows, val_protocol = validation_windows(validation, tc, seed)
    sequence_loader = DataLoader(val_windows, batch_size=tc['batch_size'], num_workers=0)
    long_settings = cfg.get('long_rollout_evaluation') or {}
    long_loader = long_protocol = None
    if long_settings.get('enabled', bool(long_settings)):
        long_loader, long_protocol = long_rollout_loader(validation, long_settings, seed)
    identity = data_identity(cfg['data'])
    if saved and saved['data_identity'] != identity:
        raise ValueError('Resume dataset/schema/normalization mismatch')

    root = Path(run_dir) if run_dir else (
        Path(resume).resolve().parent.parent if saved else
        Path('outputs/robot_motion_prior') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    if root.exists() and any(root.iterdir()) and not saved:
        raise ValueError('Run directory is not empty; use --resume')
    if saved and root.resolve() != Path(resume).resolve().parent.parent:
        raise ValueError('Resume must reuse original run directory')
    root.mkdir(parents=True, exist_ok=True)
    (root / 'checkpoints').mkdir(exist_ok=True)
    for name in ('state_schema.json', 'normalization.json', 'dataset_manifest.json'):
        (root / name).write_bytes((Path(cfg['data']) / name).read_bytes())
    model = MotionPrior(**cfg['model']).to(device)
    cfg['model'] = model.architecture
    (root / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (root / 'validation_protocol.json').write_text(json.dumps(val_protocol, indent=2))
    if long_protocol is not None:
        (root / 'rollout_5s_protocol.json').write_text(json.dumps(long_protocol, indent=2))
    optimizer = torch.optim.Adam(model.parameters(), lr=tc['learning_rate'],
                                 betas=tuple(tc['betas']), eps=tc['epsilon'],
                                 weight_decay=tc['weight_decay'])
    epoch, step, best, stale = 0, 0, float('inf'), 0
    best_long_rollout, long_report = float('inf'), None
    if saved:
        best_long_rollout = saved.get('best_long_rollout', float('inf'))
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        epoch, step, best, stale = (saved[key] for key in ('epoch', 'global_step', 'best', 'stale'))
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        if device == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    logger = RunLogger(root, step + 1 if saved else None)
    curriculum_epochs = tc['teacher_epochs'] + tc['ramping_epochs'] + tc['student_epochs']

    def save(name):
        payload = dict(
            version=2, config=cfg, model=model.state_dict(), optimizer=optimizer.state_dict(),
            epoch=epoch, global_step=step, best=best, stale=stale,
            best_long_rollout=best_long_rollout,
            selection_metric='validation/sequence/reconstruction_mse',
            curriculum_complete=epoch >= curriculum_epochs,
            phase=curriculum_phase(epoch, tc['teacher_epochs'], tc['ramping_epochs']),
            normalization=train_data.normalizer.to_dict(), schema=train_data.schema,
            data_identity=identity, torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        )
        path = root / 'checkpoints' / name
        temporary = path.with_suffix('.tmp')
        torch.save(payload, temporary)
        temporary.replace(path)

    def run_long_evaluation(make_figures=False):
        nonlocal best_long_rollout, long_report
        limits = [[joint['min'], joint['max']]
                  for joint in validation.schema['rig']['joint_limits_degrees']]
        long_report = evaluate_long_rollouts(model, long_loader, validation.normalizer,
                                             limits, device, long_protocol['dt'])
        long_report['training_steps'] = tc['rollout_steps']
        log_long_rollout(logger, long_report, step, epoch, figures=make_figures)
        long_score = long_report['scalars']['mean_joint_mae_deg']
        if (epoch > 0 and long_report['scalars']['nonfinite_rollout_count'] == 0
                and long_score is not None and long_score < best_long_rollout):
            best_long_rollout = long_score
            save('best_rollout_5s.pt')
        logger.writer.flush()
        print(f'5s rollout epoch {epoch}: joint MAE={long_score}; '
              f'nonfinite clips={long_report["scalars"]["nonfinite_rollout_count"]}/'
              f'{long_report["windows"]}', flush=True)

    try:
        try:
            revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                              stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        provenance = dict(python=platform.python_version(), torch=torch.__version__,
                          numpy=np.__version__, git_revision=revision, device=device,
                          data_identity=identity, training_protocol_version=2,
                          train_windows=len(sequences), batches_per_epoch=batches,
                          optimizer_steps_per_epoch=steps_per_epoch)
        for name, value in [('configuration', cfg), ('state_schema', train_data.schema),
                            ('provenance', provenance), ('dataset', train_data.manifest),
                            ('validation_protocol', val_protocol)]:
            logger.text(name, value)
        (root / 'provenance.json').write_text(json.dumps(provenance, indent=2))
        if long_loader is not None and not saved:
            logger.text('rollout_5s_protocol', long_protocol)
            run_long_evaluation(make_figures=True)
        for current_epoch in range(epoch + 1, tc['max_epochs'] + 1):
            phase = curriculum_phase(current_epoch, tc['teacher_epochs'], tc['ramping_epochs'])
            if phase != curriculum_phase(current_epoch - 1, tc['teacher_epochs'], tc['ramping_epochs']):
                stale = 0
            model.train()
            totals = np.zeros(3)
            count = 0
            reports = []
            feedback_draws = 0
            feedback_opportunities = 0
            for batch_index, sequence in enumerate(train_loader):
                if batch_index >= batches:
                    break
                sequence = sequence.to(device)
                batch_results = []

                def probability(offset):
                    return teacher_probability(current_epoch, batch_index, offset, batches,
                                               tc['rollout_steps'], tc['teacher_epochs'],
                                               tc['ramping_epochs'])

                def set_lr(offset):
                    value = learning_rate(step, tc['lr_decay_epochs'] * steps_per_epoch,
                                          tc['learning_rate'], tc['final_learning_rate'])
                    for group in optimizer.param_groups:
                        group['lr'] = value

                updates = train_sequence(model, optimizer, sequence, probability,
                                         tc['kl_beta'], tc['clip_norm'], tc['reconstruction'],
                                         tc['kl_reduction'], before_step=set_lr)
                for offset, update in enumerate(updates):
                    step += 1
                    n = len(sequence)
                    count += n
                    totals += np.array([update['total_loss'], update['reconstruction'], update['kl']]) * n
                    if offset < tc['rollout_steps'] - 1:
                        feedback_draws += int(update['used_prediction'])
                        feedback_opportunities += 1
                    output = update['output']
                    batch_results.append({key: value.cpu().numpy() for key, value in dict(
                        prediction=output['prediction'], target=update['target'],
                        previous=update['previous'], latent_mean=output['mean'],
                        posterior_variance=output['logvar'].exp(), gates=output['gates']).items()})
                    if step == 1 or step % tc['log_steps'] == 0:
                        values = {key: update[key] for key in
                                  ('total_loss', 'kl', 'gradient_norm', 'teacher_probability')}
                        values.update(reconstruction_mse=update['reconstruction'], beta=tc['kl_beta'],
                                      learning_rate=optimizer.param_groups[0]['lr'], epoch=current_epoch)
                        logger.scalars('train/step', values, step)
                result = {key: np.concatenate([item[key] for item in batch_results])
                          for key in batch_results[0]}
                reports.append((len(sequence) * tc['rollout_steps'],
                                reconstruction_report(result, train_data, tc['kl_reduction'])))

            epoch = current_epoch
            logger.scalars('train/epoch', dict(zip(('total_loss', 'reconstruction_mse', 'kl'), totals / count)), step)
            logger.scalars('train/metrics', average_reports(reports), step)
            logger.scalars('schedule', dict(
                epoch=epoch, teacher_probability=teacher_probability(epoch, batches - 1, tc['rollout_steps'] - 1, batches, tc['rollout_steps'], tc['teacher_epochs'], tc['ramping_epochs']),
                prediction_feedback_fraction=feedback_draws / max(1, feedback_opportunities),
                learning_rate=optimizer.param_groups[0]['lr'], beta=tc['kl_beta']), step)
            logger.writer.add_text('schedule/phase', phase, step)
            result = predict(model, val_loader, device)
            report = reconstruction_report(result, validation, tc['kl_reduction'])
            report['total_loss'] = report['reconstruction_mse'] + tc['kl_beta'] * report['kl']
            report['beta'] = tc['kl_beta']
            sequence_report = evaluate_sequences(model, sequence_loader, device, tc['kl_beta'],
                                                 tc['reconstruction'], tc['kl_reduction'])
            logger.scalars('validation', report, step)
            logger.scalars('validation/sequence', sequence_report, step)
            score = sequence_report['reconstruction_mse']
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite validation reconstruction')
            if score < best - tc['min_delta']:
                best, stale = score, 0
                save('best.pt')
            else:
                stale += 1
            stop = tc.get('patience') is not None and phase == 'autoregressive' and stale >= tc['patience']
            final = epoch == tc['max_epochs'] or stop
            if long_loader is not None and (epoch % long_settings['every_epochs'] == 0 or final):
                run_long_evaluation(make_figures=epoch % long_settings['figures_epochs'] == 0 or final)
            if epoch % tc['diagnostics_epochs'] == 0 or final:
                fixed = rollout(model, validation.trajectories[0], validation.normalizer, device)
                logger.diagnostics(result, fixed, step)
                feedback = rollout(model, validation.trajectories[0], validation.normalizer, device,
                                   latent_conditioning='feedback')
                logger.scalars('rollout_feedback', feedback[-1], step)
            metrics = dict(epoch=epoch, global_step=step, phase=phase, metrics=report,
                           sequence_metrics=sequence_report, curriculum_complete=epoch >= curriculum_epochs)
            if long_report is not None:
                metrics['long_rollout_metrics'] = long_report['scalars']
            (root / 'validation_metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
            save('last.pt')
            logger.writer.flush()
            print(f'Epoch {epoch} [{phase}]: train MSE={totals[1] / count:.6f}; '
                  f'feedback validation MSE={score:.6f}; best={best:.6f}', flush=True)
            if stop:
                break
    except BaseException:
        save('interrupted.pt')
        raise
    finally:
        logger.close()
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--epochs', type=int)
    args = parser.parse_args()
    root = train(yaml.safe_load(args.config.read_text()), args.data, args.run_dir,
                 args.resume, args.epochs)
    print(root)


if __name__ == '__main__':
    main()
