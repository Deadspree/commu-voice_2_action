"""Verify the lab snapshot, CUDA, dataset, and a capped three-phase training run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

from robot_motion_prior.checkpoint import data_identity
from robot_motion_prior.dataset import MotionDataset, MotionSequenceDataset
from robot_motion_prior.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-tests', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    manifest_path = repo / 'lab_transfer_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['files'].items():
        if hashlib.sha256((repo / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Transferred file checksum mismatch: ' + name)
    print(f'Verified {len(manifest["files"])} transferred files.', flush=True)
    config = yaml.safe_load((repo / 'robot_motion_prior/configs/lab_server.yaml').read_text())
    if config['device'] != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Lab training requires CUDA; CPU fallback is disabled')
    torch.set_num_threads(config['cpu_threads'])
    gpu = torch.cuda.get_device_properties(0)
    # Execute a real CUDA operation before any training runs.
    x = torch.randn(64, 64, device='cuda')
    if not torch.isfinite(x @ x.T).all().item():
        raise RuntimeError('CUDA matrix multiplication failed')
    torch.cuda.synchronize()
    dataset_path = Path(config['data'])
    dataset_manifest = json.loads((dataset_path / 'dataset_manifest.json').read_text())
    frames = sum(record['frames'] for record in dataset_manifest['source_files'])
    dataset = MotionDataset(dataset_path, 'train')
    windows = MotionSequenceDataset(dataset, config['training']['rollout_steps'])
    report = dict(
        smoke_only=True, python=platform.python_version(), torch=torch.__version__,
        cuda_runtime=torch.version.cuda, gpu=gpu.name, compute_capability=list(torch.cuda.get_device_capability(0)),
        gpu_memory_gib=round(gpu.total_memory / 2**30, 2), source_frames=frames,
        training_windows=len(windows),
        full_optimizer_steps_per_epoch=(len(windows) // config['training']['batch_size']) * config['training']['rollout_steps'],
        data_identity=data_identity(dataset_path), transfer_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )
    print(json.dumps(report, indent=2), flush=True)
    del dataset, windows, x
    if not args.skip_tests:
        subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'robot_motion_prior/tests', '-t', '.', '-v'],
                       cwd=repo, check=True)
    config['training'].update(max_epochs=3, teacher_epochs=1, ramping_epochs=1, student_epochs=1,
                              lr_decay_epochs=3, max_batches_per_epoch=2, validation_sequence_windows=64)
    destination = repo / 'outputs/robot_motion_prior' / ('lab_preflight_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    started = time.monotonic()
    train(config, dataset_path, destination)
    report['smoke_elapsed_seconds'] = round(time.monotonic() - started, 2)
    report['smoke_run'] = str(destination)
    report['unit_tests_passed'] = not args.skip_tests
    report['status'] = 'ready'
    (repo / 'outputs/robot_motion_prior/lab_preflight_report.json').write_text(json.dumps(report, indent=2))
    print('LAB_PREFLIGHT_READY\n' + json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
