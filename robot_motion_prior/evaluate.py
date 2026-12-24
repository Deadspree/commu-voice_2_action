"""Evaluate one-step reconstruction and two explicitly labelled feedback tests."""
import argparse
import json
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
from .checkpoint import load, data_identity
from .dataset import MotionDataset
from .evaluation import predict, reconstruction_report, rollout
from .logging import RunLogger
from .sequence_training import evaluate_sequences, validation_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model, normalizer, checkpoint = load(args.checkpoint)
    root = args.data or Path(checkpoint['config']['data'])
    dataset = MotionDataset(root, args.split)
    if data_identity(root) != checkpoint['data_identity']:
        raise ValueError('Dataset/schema/normalization mismatch')
    output = args.output or args.checkpoint.resolve().parent.parent / ('evaluation_' + args.split)
    output.mkdir(parents=True, exist_ok=True)
    tc = checkpoint['config']['training']
    batch_size = tc['batch_size']
    result = predict(model, DataLoader(dataset, batch_size=batch_size), 'cpu')
    report = reconstruction_report(result, dataset, tc.get('kl_reduction', 'sum'))
    sequence_settings = dict(tc, rollout_steps=tc.get('rollout_steps', 8),
                             validation_sequence_windows=tc.get('validation_sequence_windows', 1024))
    sequences, protocol = validation_windows(dataset, sequence_settings, checkpoint['config']['seed'])
    sequence_report = evaluate_sequences(
        model, DataLoader(sequences, batch_size=batch_size), 'cpu', tc['kl_beta'],
        tc.get('reconstruction', 'norm'), tc.get('kl_reduction', 'sum'))
    (output / 'sequence_protocol.json').write_text(json.dumps(protocol, indent=2))
    fixed_rollouts, feedback_rollouts = [], []
    logger = RunLogger(output)
    try:
        for trajectory in dataset.trajectories[:5]:
            for condition, reports in [('recorded', fixed_rollouts), ('feedback', feedback_rollouts)]:
                values = rollout(model, trajectory, normalizer, 'cpu', latent_conditioning=condition)
                reports.append(dict(trajectory=trajectory['name'], **values[-1]))
        logger.scalars(args.split, report, checkpoint['global_step'])
        logger.scalars(args.split + '/sequence', sequence_report, checkpoint['global_step'])
        logger.diagnostics(result, rollout(model, dataset.trajectories[0], normalizer, 'cpu'),
                           checkpoint['global_step'])
        logger.scalars('rollout_feedback', feedback_rollouts[0], checkpoint['global_step'])
    finally:
        logger.close()
    summary = dict(
        split=args.split, checkpoint_version=checkpoint.get('version', 1), metrics=report,
        sequence_metrics=sequence_report, rollouts=fixed_rollouts,
        feedback_conditioned_rollouts=feedback_rollouts,
        rollout_interpretation='Both tests use the recorded next state in the encoder; '
                               'these are posterior reconstruction tests, not unconditional generation.',
        collision_validation='unavailable',
        geometric_consistency='requires Unity comparison scene; predicted positions are not corrected',
        acceptance=dict(
            beats_persistence_reconstruction=report['reconstruction_norm'] < report['persistence_reconstruction_norm'],
            beats_persistence_moving_angles=(report['moving_angle_mae_deg'] < report['moving_persistence_angle_mae_deg'])
            if report['moving_frame_count'] else None,
            requires_visual_review=True,
        ),
    )
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    np.savez_compressed(output / 'reconstructions.npz', prediction=normalizer.decode(result['prediction']),
                        target=normalizer.decode(result['target']), previous=normalizer.decode(result['previous']))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
