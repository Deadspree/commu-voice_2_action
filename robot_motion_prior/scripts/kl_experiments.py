"""Prepare and run matched, sequential KL-weight experiments in separate runs."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
import yaml

from robot_motion_prior.checkpoint import data_identity
from robot_motion_prior.models import MotionPrior
from robot_motion_prior.train import validate_config
from robot_motion_prior.velocity_diagnostics import diagnose

BETAS = (0.2, 0.05, 0.01)
REPO = Path(__file__).resolve().parents[2]
CORE_FILES = ('train.py', 'sequence_training.py', 'losses.py', 'dataset.py',
              'models/encoder.py', 'models/mann.py', 'models/motion_prior.py',
              'normalization.py', 'state.py', 'velocity_diagnostics.py',
              'scripts/kl_experiments.py')


def fingerprint(config):
    """Reproduce train.py's pre-model seed setup without changing caller RNGs."""
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(config['seed']); np.random.seed(config['seed'])
        torch.random.default_generator.manual_seed(config['seed'])
        model = MotionPrior(**config['model'])
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            digest.update(name.encode()); digest.update(value.numpy().tobytes())
        return digest.hexdigest()
    finally:
        random.setstate(python_rng); np.random.set_state(numpy_rng); torch.set_rng_state(torch_rng)


def matched_configs(base):
    configs = []
    for beta in BETAS:
        cfg = copy.deepcopy(base)
        cfg['training']['kl_beta'] = beta
        validate_config(cfg)
        configs.append(cfg)
    stripped = []
    for config in configs:
        value = copy.deepcopy(config)
        value['training'].pop('kl_beta')
        stripped.append(value)
    if not all(value == stripped[0] for value in stripped):
        raise ValueError('Only kl_beta may differ across experiments')
    return configs


def _write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def prepare(config_path, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Suite directory must be empty; use --resume-suite to continue')
    base = yaml.safe_load(Path(config_path).read_text())
    base['data'] = str(Path(base['data']).resolve())
    configs = matched_configs(base)
    hashes = [fingerprint(cfg) for cfg in configs]
    if len(set(hashes)) != 1:
        raise ValueError('Initial model weights differ')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'configs').mkdir()
    source_hashes = {name: hashlib.sha256((REPO / 'robot_motion_prior' / name).read_bytes()).hexdigest()
                     for name in CORE_FILES}
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    purpose='Controlled KL ablation; experimental beta values, not new ACE defaults',
                    changed_training_parameter='kl_beta', initial_model_sha256=hashes[0],
                    data_identity=data_identity(base['data']), source_sha256=source_hashes,
                    checkpoint_selection='validation/sequence/reconstruction_mse',
                    execution='sequential; fresh independent initialization from identical seed', runs=[])
    for cfg, value in zip(configs, BETAS):
        name = 'beta_' + str(value).replace('.', 'p')
        path = output / 'configs' / (name + '.yaml')
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        manifest['runs'].append(dict(name=name, beta=value, config=str(path),
                                     run_dir=str(output / name), status='pending'))
    _write(output / 'suite.json', manifest)
    return manifest


def execute(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'suite.json').read_text())
    if manifest.get('status') == 'superseded_by_parallel':
        raise ValueError('This sequential suite was stopped and replaced by parallel tmux sessions; see parallel_manifest.json')
    for name, digest in manifest['source_sha256'].items():
        if hashlib.sha256((REPO / 'robot_motion_prior' / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source changed since suite preparation: {name}')
    configs = [yaml.safe_load(Path(run['config']).read_text()) for run in manifest['runs']]
    if configs != matched_configs(configs[0]):
        raise ValueError('Suite configurations no longer match the beta-only contract')
    if data_identity(configs[0]['data']) != manifest['data_identity']:
        raise ValueError('Suite dataset changed')
    # A process lock prevents duplicate execution even outside tmux.
    import fcntl
    with (output / '.execution.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for run in manifest['runs']:
            if run['status'] == 'completed':
                continue
            root = Path(run['run_dir'])
            last = root / 'checkpoints/last.pt'
            cfg = yaml.safe_load(Path(run['config']).read_text())
            training_finished = False
            if last.exists():
                saved = torch.load(last, map_location='cpu', weights_only=False)
                if saved['config']['training'] != cfg['training'] or saved['config']['seed'] != cfg['seed']:
                    raise ValueError('Resume checkpoint configuration changed')
                training_finished = saved['epoch'] >= cfg['training']['max_epochs']
                del saved
            command = [sys.executable, '-m', 'robot_motion_prior.train', '--resume', str(last)] if last.exists() else [
                sys.executable, '-m', 'robot_motion_prior.train', '--config', run['config'], '--run-dir', str(root)]
            run.update(status='training' if not training_finished else 'diagnostics',
                       started_utc=datetime.now(timezone.utc).isoformat())
            _write(output / 'suite.json', manifest)
            print(f"START {run['name']}: beta={run['beta']}", flush=True)
            try:
                if not training_finished:
                    environment = dict(os.environ, PYTHONUNBUFFERED='1')
                    with (output / (run['name'] + '.console.log')).open('a') as log:
                        process = subprocess.Popen(command, cwd=REPO, env=environment,
                                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                        try:
                            for line in process.stdout:
                                log.write(line); log.flush(); print(line, end='', flush=True)
                            code = process.wait()
                            if code:
                                raise subprocess.CalledProcessError(code, command)
                        except BaseException:
                            if process.poll() is None:
                                process.terminate(); process.wait()
                            raise
                run['status'] = 'diagnostics'
                _write(output / 'suite.json', manifest)
                summaries = {}
                for name in ('best', 'last'):
                    report = diagnose(root / 'checkpoints' / (name + '.pt'), data=cfg['data'],
                                      output=root / 'velocity_diagnostics' / name, windows=0,
                                      device='cpu')
                    summaries[name] = dict(epoch=report['checkpoint_epoch'], state_mse=report['state_mse'],
                                           joint_angle_mae_degrees=report['joint_angle_mae_degrees'],
                                           latent=report['latent'], comparisons=report['comparisons'])
                run.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
                           diagnostic_summary=summaries)
                _write(output / 'suite.json', manifest)
                print(f"COMPLETE {run['name']}", flush=True)
            except BaseException as error:
                run.update(status='failed', error=f'{type(error).__name__}: {error}')
                _write(output / 'suite.json', manifest)
                raise
        manifest['status'] = 'completed'
        _write(output / 'suite.json', manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=REPO / 'robot_motion_prior/configs/lab_server.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume-suite', action='store_true')
    args = parser.parse_args()
    if not args.resume_suite:
        prepare(args.config, args.output)
    if not args.prepare_only:
        execute(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
