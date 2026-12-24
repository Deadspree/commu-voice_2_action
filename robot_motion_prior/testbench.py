"""Decoder-only prior probes. No encoder, future targets, or state projection.

Outputs an offline Unity suite; the frozen checkpoint and training code are untouched.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .checkpoint import load, data_identity
from .dataset import MotionDataset

PROFILES = ('zero', 'constant', 'smooth', 'random', 'random2')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False, separators=(',', ':')))


def latent_sequence(profile, steps, dim, seed, dt):
    rng = np.random.default_rng(seed + (100000 if profile == 'random2' else 0))
    z = rng.standard_normal((steps, dim)).astype(np.float32)
    if profile == 'zero':
        z[:] = 0
    elif profile == 'constant':
        z[:] = z[0]
    elif profile == 'smooth':
        rho = np.exp(-dt / .5)
        for i in range(1, steps):
            z[i] = rho*z[i-1] + np.sqrt(1-rho*rho)*z[i]
    elif profile not in ('random', 'random2'):
        raise ValueError(profile)
    return z


@torch.inference_mode()
def generate(model, normalizer, initial, latents):
    """Feedback is the entire unmodified model prediction, including velocities."""
    current = torch.from_numpy(normalizer.encode(np.asarray(initial, np.float32))[None])
    states = [np.asarray(initial, np.float32).copy()]
    for z in latents:
        current, _ = model.prior(current, torch.from_numpy(z[None]))
        physical = normalizer.decode(current.cpu().numpy())[0]
        if not np.isfinite(physical).all() or not torch.isfinite(current).all():
            return np.asarray(states), 'nonfinite prediction'
        states.append(physical.copy())
    return np.asarray(states), 'completed'


@torch.inference_mode()
def choose_latent(model, normalizer, current, target, indices, limits, rng,
                  previous, candidates=64, horizon=4):
    """Short random-shooting MPC, not a learned controller or a GAN.

    Searches N(0,I) latent sequences; includes zero and previous-code candidates.
    Scores only specified joint goals and regularity, never recorded next states.
    """
    dim = len(previous)
    plans = rng.standard_normal((candidates, horizon, dim)).astype(np.float32)
    plans[0] = 0
    plans[1] = previous
    x = current.expand(candidates, -1)
    mean = torch.as_tensor(normalizer.mean)
    std = torch.as_tensor(normalizer.std)
    lo = torch.as_tensor(np.radians(limits[:, 0]), dtype=torch.float32)
    hi = torch.as_tensor(np.radians(limits[:, 1]), dtype=torch.float32)
    span = hi-lo
    goal = torch.as_tensor(target[:9], dtype=torch.float32)
    start = (current*std+mean)[0, :9]
    weights = torch.full((9,), .05)
    weights[indices] = 1
    costs = torch.zeros(candidates)
    for t in range(horizon):
        x, _ = model.prior(x, torch.from_numpy(plans[:, t]))
        q = (x*std+mean)[:, :9]
        desired = start.clone()
        desired[indices] = goal[indices]
        costs += (((q-desired)/span).square()*weights).sum(1)
        costs += 10*((torch.relu(lo-q)+torch.relu(q-hi))/span).square().sum(1)
    costs += .00001*torch.from_numpy(plans).square().mean((1, 2))
    costs = torch.nan_to_num(costs, nan=float('inf'), posinf=float('inf'))
    return plans[int(costs.argmin()), 0].copy()


@torch.inference_mode()
def control(model, normalizer, initial, target, indices, limits, dim, steps, seed, candidates, horizon):
    rng = np.random.default_rng(seed)
    current = torch.from_numpy(normalizer.encode(initial)[None])
    states = [initial.copy()]
    zs = []
    previous = np.zeros(dim, np.float32)
    for _ in range(steps):
        z = choose_latent(model, normalizer, current, target, indices, limits, rng,
                          previous, candidates, horizon)
        current, _ = model.prior(current, torch.from_numpy(z[None]))
        physical = normalizer.decode(current.numpy())[0]
        if not np.isfinite(physical).all() or not torch.isfinite(current).all():
            return np.asarray(states), np.asarray(zs), 'nonfinite prediction'
        states.append(physical.copy()); zs.append(z); previous = z
    return np.asarray(states), np.asarray(zs), 'completed'


def bins(values, low, high, count):
    x = np.asarray(values, np.float64)
    return np.clip(np.floor((x-low)/np.maximum(high-low, 1e-8)*count), 0, count-1).astype(int)


def metrics(states, dt, limits, reference, goal=None, indices=None):
    q = np.degrees(states[:, :9].astype(np.float64))
    applied = np.clip(q, limits[:, 0], limits[:, 1])
    excess = np.maximum(limits[:, 0]-q, np.maximum(q-limits[:, 1], 0))
    valid = (excess <= 1e-4).all(1)
    speed = np.abs(np.diff(applied, axis=0)/dt)
    raw_speed = np.abs(np.diff(q, axis=0)/dt)
    caps = np.array(reference['speedCaps'])
    covers = []
    for j, r in enumerate(reference['joints']):
        seen = np.bincount(bins(q[valid, j], limits[j, 0], limits[j, 1], 20), minlength=20)
        occupied = np.asarray(r['counts']) > 0
        covers.append(float(((seen > 0) & occupied).sum()/max(1, occupied.sum())))
    result = dict(frames=len(q), seconds=(len(q)-1)*dt,
                  rawLimitFrames=int((~valid).sum()), maxOvershootDegrees=float(excess.max()),
                  rawSpeedViolationTransitions=int((raw_speed > caps+.05).any(1).sum()),
                  appliedSpeedViolationTransitions=int((speed > caps+.05).any(1).sum()),
                  jointMinDegrees=q.min(0).tolist(), jointMaxDegrees=q.max(0).tolist(),
                  appliedMaxSpeedDegrees=(speed.max(0) if len(speed) else np.zeros(9)).tolist(),
                  referenceJointBinCoverage=covers,
                  invalidQuaternionFrames=int((np.linalg.norm(states[:, 12:16].astype(np.float64), axis=1)<1e-6).sum()),
                  quaternionNormMeanError=float(np.abs(np.linalg.norm(states[:, 12:16].astype(np.float64), axis=1)-1).mean()))
    if goal is not None:
        error = np.abs(q[:, indices]-np.degrees(goal[indices])).mean(1)
        held = (error <= 2) & valid
        hold = int(np.ceil(.5/dt)); hits = np.convolve(held.astype(int), np.ones(hold, int), 'valid') if len(q) >= hold else []
        first = np.flatnonzero(np.asarray(hits) == hold)
        result.update(goalStartErrorDegrees=float(error[0]), goalFinalErrorDegrees=float(error[-1]),
                      goalBestErrorDegrees=float(error.min()), goalHitSeconds=float((first[0]+hold-1)*dt) if len(first) else -1.)
    if len(q) > 2:
        # Full-state self-consistency is distinct from applied-geometry consistency in Unity.
        from .velocity_diagnostics import central_velocities, VELOCITY_CHANNELS
        derivative = central_velocities(states[None], np.arange(len(states))*dt)[0]
        error = states[1:-1, VELOCITY_CHANNELS].astype(np.float64)-derivative
        result['selfVelocityConsistencyRms'] = [float(np.sqrt(np.nanmean(error[:, s]**2)))
                                              if np.isfinite(error[:, s]).any() else -1.
                                              for s in (slice(0, 3), slice(3, 6), slice(6, 15))]
    return result


def summarize(output):
    """Rebuild summaries without changing the generated clips or checkpoint."""
    output = Path(output)
    suite = json.loads((output/'testbench.json').read_text())
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(output/'tensorboard'))
    rows = []; stability = []
    for c in suite['cases']:
        clip = json.loads((output/c['file']).read_text())
        states = np.asarray([f['state'] for f in clip['frames']], np.float32)
        limits = np.array([[j['min'], j['max']] for j in suite['rigMetadata']['joint_limits_degrees']])
        goal = None; indices = None
        if c['goalIndex'] >= 0:
            g = suite['goals'][c['goalIndex']];indices = g['indices']
            goal = np.r_[np.radians(g['angles'][:9]), np.zeros(31)]
        c['stats'] = metrics(states, suite['dt'], limits, suite['reference'], goal, indices)
        # Paired effect: identical initial state, raw feedback, zero-code baseline.
        baseline = next(b for b in suite['cases'] if b['initialIndex'] == c['initialIndex']
                        and b['goalIndex'] == c['goalIndex'] and b['profile'] == 'zero')
        zero = json.loads((output/baseline['file']).read_text())
        n = min(len(states), len(zero['frames']))
        baseline_q = np.array([f['state'][:9] for f in zero['frames'][:n]])
        c['stats']['effectVsZeroMeanDegrees'] = float(np.abs(np.degrees(states[1:n, :9]-baseline_q[1:])).mean()) if n>1 else 0.
        for key, value in c['stats'].items():
            if isinstance(value, (float, int)):
                writer.add_scalar(f'probes/{c["id"]}/{key}', value, 0)
        for j, name in enumerate(suite['rigMetadata']['joint_names']):
            rows.append(dict(case=c['id'], joint=name, minimum_degrees=c['stats']['jointMinDegrees'][j],
                             maximum_degrees=c['stats']['jointMaxDegrees'][j],
                             reference_bin_coverage=c['stats']['referenceJointBinCoverage'][j],
                             applied_max_speed_degrees_per_second=c['stats']['appliedMaxSpeedDegrees'][j]))
        q=np.degrees(states[:, :9].astype(np.float64));applied=np.clip(q,limits[:,0],limits[:,1])
        for second in range(int(np.ceil((len(states)-1)*suite['dt']))):
            start=round(second/suite['dt']);end=min(len(states),round((second+1)/suite['dt'])+1)
            if end-start<2:continue
            v=np.diff(applied[start:end],axis=0)/suite['dt']
            bad=((q[start:end]<limits[:,0]-.0001)|(q[start:end]>limits[:,1]+.0001)).any(1)
            stability.append(dict(case=c['id'],start_second=second,raw_limit_fraction=float(bad.mean()),
                                  applied_speed_rms_degrees_per_second=float(np.sqrt(np.mean(v*v))),
                                  applied_max_speed_degrees_per_second=float(np.abs(v).max()),
                                  still_fraction=float((np.abs(v)<1).all(1).mean()),
                                  displacement_from_initial_mae_degrees=float(np.abs(applied[end-1]-applied[0]).mean())))
    writer.add_text('protocol', json.dumps(suite['protocol'], indent=2), 0)
    writer.flush();writer.close()
    with (output/'joint_metrics.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (output/'stability_metrics.csv').open('w', newline='') as f:
        fields=['case','start_second','raw_limit_fraction','applied_speed_rms_degrees_per_second',
                'applied_max_speed_degrees_per_second','still_fraction','displacement_from_initial_mae_degrees']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(stability)
    write_json(output/'testbench.json', suite)
    write_json(output/'probe_metrics.json', dict(checkpointSha256=suite['checkpointSha256'], cases=suite['cases']))
    return suite


def make_reference(train, limits, names):
    states = np.concatenate([t['states'] for t in train.trajectories])
    q = np.degrees(states[:, :9].astype(np.float64))
    joints = [dict(name=names[j], min=float(limits[j, 0]), max=float(limits[j, 1]),
                   counts=np.bincount(bins(q[:, j], *limits[j], 20), minlength=20).tolist()) for j in range(9)]
    workspaces = []
    for i, name in enumerate(('left_hand', 'right_hand', 'head')):
        p = states[:, 22+3*i:25+3*i].astype(np.float64)
        low, high = p.min(0)-1e-6, p.max(0)+1e-6
        b = bins(p, low, high, 6)
        count = np.bincount(b[:, 0]*36+b[:, 1]*6+b[:, 2], minlength=216)
        workspaces.append(dict(name=name, low=low.tolist(), high=high.tolist(), counts=count.tolist()))
    cfg = train.trajectories[0]['metadata']['collection_config']
    return dict(joints=joints, workspaces=workspaces, frames=len(states), split='train',
                speedCaps=[cfg['torsoSpeedDegrees']]*2+[cfg['armSpeedDegrees']]*4+[cfg['headSpeedDegrees']]*3)


def select_initials(dataset, limits, count):
    entries = [(t, i) for t in dataset.trajectories for i in range(1, len(t['states'])-1)]
    states = np.asarray([t['states'][i] for t, i in entries])
    if count < 1 or count > len(states):
        raise ValueError('Initial count must fit the available validation frames')
    x = np.degrees(states[:, :9])/(limits[:, 1]-limits[:, 0])
    chosen = [int(np.square(x).sum(1).argmin())]
    distances = np.full(len(x), np.inf)
    for _ in range(count-1):
        distances = np.minimum(distances, np.square(x-x[chosen[-1]]).sum(1))
        distances[chosen] = -1
        chosen.append(int(distances.argmax()))
    return [dict(id=j, trajectory=entries[k][0]['name'], startFrame=entries[k][1],
                 state=states[k].tolist(), angles=np.r_[np.degrees(states[k, :9]), np.zeros(5)].tolist()) for j, k in enumerate(chosen)]


def export(checkpoint_path, data, output, initials=10, seconds=20., control_seconds=5., seed=20261123,
           candidates=64, horizon=4):
    output = Path(output)
    if (output/'testbench.json').exists():
        raise FileExistsError('Choose a new output directory to preserve an existing suite')
    model, normalizer, ck = load(checkpoint_path)
    torch.set_num_threads(2)
    if data_identity(data) != ck['data_identity']:
        raise ValueError('Checkpoint/dataset identity mismatch')
    train, val = MotionDataset(data, 'train'), MotionDataset(data, 'validation')
    meta = val.trajectories[0]['metadata']
    limits = np.array([[x['min'], x['max']] for x in meta['joint_limits_degrees']], dtype=np.float64)
    reference = make_reference(train, limits, meta['joint_names'])
    starts = select_initials(val, limits, initials)
    dt = 1/30; steps = round(seconds/dt); control_steps = round(control_seconds/dt)
    dim = int(ck['config']['model']['latent_dim'])
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    def save_case(name, profile, initial_index, states, zs, reason, requested, goal_index=-1, target=None, indices=None):
        frames = [dict(timestamp=i*dt, angles=np.r_[np.degrees(s[:9]), np.zeros(5)].tolist(),
                       state=s.tolist(), latent=(np.zeros(dim) if i == 0 else zs[i-1]).tolist()) for i, s in enumerate(states)]
        stats = metrics(states, dt, limits, reference, target, indices)
        item = dict(id=name, profile=profile, initialIndex=initial_index, goalIndex=goal_index,
                    file=name+'.json', requestedSteps=requested, completedSteps=len(states)-1,
                    terminationReason=reason, stats=stats)
        write_json(output/item['file'], dict(version=1, frames=frames))
        cases.append(item)
        print(f'{name}: {len(states)-1}/{requested} steps, raw limits {stats["rawLimitFrames"]}', flush=True)
    for initial in starts:
        for profile in PROFILES:
            zs = latent_sequence(profile, steps, dim, seed+initial['id'], dt)
            states, reason = generate(model, normalizer, initial['state'], zs)
            save_case(f'initial_{initial["id"]:02d}_{profile}', profile, initial['id'], states, zs, reason, steps)
    # Start control from the same recorded pose at rest (zero velocity channels).
    rest = np.array(starts[0]['state'], np.float32)
    rest[16:22] = 0; rest[31:40] = 0
    control_initial = len(starts)
    starts.append(dict(id=control_initial, trajectory=starts[0]['trajectory']+' (rested pose)',
                       startFrame=starts[0]['startFrame'], state=rest.tolist(), angles=starts[0]['angles']))
    goals = []
    for j, (label, index, degrees) in enumerate([('Head yaw +8 deg', 7, 8), ('Head yaw -8 deg', 7, -8),
                                                ('Left arm pitch +45 deg', 4, 45), ('Right arm pitch +45 deg', 2, 45),
                                                ('Body joint 0 +12 deg', 0, 12)]):
        target = rest.copy(); target[index] = np.radians(degrees)
        goal_angles = np.r_[np.degrees(target[:9]), np.zeros(5)]
        goals.append(dict(id=j, label=label, initialIndex=control_initial, indices=[index], angles=goal_angles.tolist()))
        for profile in ('search', 'zero', 'random'):
            if profile == 'search':
                states, zs, reason = control(model, normalizer, rest, target, [index], limits, dim, control_steps, seed+j, candidates, horizon)
            else:
                zs = latent_sequence(profile, control_steps, dim, seed+j, dt)
                states, reason = generate(model, normalizer, rest, zs)
            save_case(f'goal_{j}_{profile}', profile, control_initial, states, zs, reason, control_steps, j, target, [index])
    suite = dict(version=1, checkpointEpoch=int(ck['epoch']), beta=float(ck['config']['training']['kl_beta']),
                 checkpointSha256=hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                 checkpointPath=str(Path(checkpoint_path).resolve()), dataIdentity=ck['data_identity'],
                 dt=dt, referenceLength=meta['reference_length'], rigMetadata=meta, initials=starts,
                 goals=goals, cases=cases, reference=reference,
                 protocol=dict(seed=seed, generationSeconds=seconds, controlSeconds=control_seconds,
                               torchVersion=torch.__version__, numpyVersion=np.__version__,
                               candidates=candidates, horizon=horizon, latentDim=dim,
                               feedback='raw predicted full state, no projection or clamping',
                               encoderUsed=False, futureStatesUsed=False, collisionValidation='unavailable',
                               goalToleranceDegrees=2, goalHoldSeconds=.5, limitToleranceDegrees=.0001,
                               speedToleranceDegreesPerSecond=.05))
    write_json(output/'testbench.json', suite)
    return summarize(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--initials', type=int, default=10)
    p.add_argument('--seconds', type=float, default=20)
    p.add_argument('--control-seconds', type=float, default=5)
    p.add_argument('--seed', type=int, default=20261123)
    a = p.parse_args()
    if a.initials < 1 or a.seconds < 1 or a.control_seconds < 1:
        p.error('Positive initial count and durations >=1 second required')
    export(a.checkpoint, a.data, a.output, a.initials, a.seconds, a.control_seconds, a.seed)


if __name__ == '__main__':
    main()
