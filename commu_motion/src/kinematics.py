"""CommU geometry and part-wise bounded IK; independent of training pipelines."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

C = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
LIMITS = np.array(
    [
        [-20, 20],
        [-90, 90],
        [-180, 180],
        [-30, 15],
        [-180, 180],
        [-15, 30],
        [-12, 12],
        [-10, 10],
        [-20, 20],
    ],
    float,
)
SPEEDS = np.array([45, 45, 90, 90, 90, 90, 30, 30, 30.0], float)
LEFT_TIP = np.array([1.53253, -4.38327, 0.04293])
RIGHT_TIP = LEFT_TIP * [-1, 1, 1]
HEAD = np.array([0, 2.15, -0.14])
GROUPS = {"left": [4, 5], "right": [2, 3], "head": [6, 7, 8], "torso": [0, 1]}
CLIPS = [
    ("Quiet", "1_wayne_0_65_65", 40),
    ("Typical", "25_goto_0_87_87", 0),
    ("Active", "1_wayne_0_111_111", 25),
]


def euler(a):
    """Unity's actual Z-X-Y Euler convention; input degrees, matrix Ry Rx Rz."""
    x, y, z = np.moveaxis(np.deg2rad(a), -1, 0)
    cx, sx = np.cos(x), np.sin(x)
    cy, sy = np.cos(y), np.sin(y)
    cz, sz = np.cos(z), np.sin(z)
    return np.stack(
        [
            cy * cz + sy * sx * sz,
            -cy * sz + sy * sx * cz,
            sy * cx,
            cx * sz,
            cx * cz,
            -sx,
            -sy * cz + cy * sx * sz,
            sy * sz + cy * sx * cz,
            cy * cx,
        ],
        -1,
    ).reshape(a.shape[:-1] + (3, 3))


def features(q, group):
    a = np.zeros(q.shape[:-1] + (3,))
    if group in ("left", "right"):
        a[..., 0] = q[..., 0]
        a[..., 2] = q[..., 1]
    elif group == "torso":
        a[..., :2] = q
    else:
        a = q
    r = euler(a)
    if group == "torso":
        return (C @ r @ C.T).reshape(q.shape[:-1] + (9,))
    offset = {"left": LEFT_TIP, "right": RIGHT_TIP, "head": HEAD}[group]
    return np.einsum("ij,...jk,k->...i", C, r, offset / np.linalg.norm(offset))


def align(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = a @ b
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        v = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        v /= np.linalg.norm(v)
        return Rotation.from_rotvec(v * np.pi).as_matrix()
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def reference(rest):
    """Same closed-form fit as the approved pose, adapted to subject bone lengths."""
    j = rest @ C.T
    local = np.tile(np.eye(3), (22, 1, 1))
    for s, e, w, g in [(16, 18, 20, "left"), (17, 19, 21, "right")]:
        target = features(np.zeros((1, 2)), g)[0]
        upper = align(j[e] - j[s], target)
        fore = align(j[w] - j[e], target)
        local[s] = upper
        local[e] = upper.T @ fore
    local[12] = align(j[15] - j[12], features(np.zeros((1, 3)), "head")[0])
    local[15] = local[12].T
    return C.T @ local @ C


def fk(local, rest, parents):
    n = len(local)
    p = np.empty((n, 22, 3))
    r = np.empty((n, 22, 3, 3))
    p[:, 0] = rest[0]
    r[:, 0] = local[:, 0]
    for j in range(1, 22):
        k = parents[j]
        p[:, j] = p[:, k] + np.einsum("nij,j->ni", r[:, k], rest[j] - rest[k])
        r[:, j] = r[:, k] @ local[:, j]
    return p, r


def human_targets(poses, rest, parents, speed):
    # Rebase source rotations onto the fitted bind pose.
    # R_delta = R_reference.T @ R_recorded; bind @ delta reproduces the
    # recorded movement. Adding bind directly to recorded angles double-counts it.
    n = round((len(poses) - 1) / speed) + 1
    t = np.linspace(0, len(poses) - 1, n)
    raw = np.empty((n, 22, 3, 3))
    for j in range(22):
        raw[:, j] = Slerp(np.arange(len(poses)), Rotation.from_rotvec(poses[:, j * 3 : j * 3 + 3]))(
            t
        ).as_matrix()
    ref = reference(rest)
    delta = np.swapaxes(ref, -1, -2)[None] @ raw
    p, r = fk(ref[None] @ delta, rest, parents)
    targets = {}
    for name, s, e in [("left", 16, 20), ("right", 17, 21), ("head", 12, 15)]:
        length = (
            (np.linalg.norm(rest[s + 2] - rest[s]) + np.linalg.norm(rest[e] - rest[s + 2]))
            if name != "head"
            else np.linalg.norm(rest[e] - rest[s])
        )
        targets[name] = np.einsum("ij,nkj,nk->ni", C, r[:, 3], p[:, e] - p[:, s]) / length
    targets["torso"] = (C @ np.swapaxes(r[:, 0], -1, -2) @ r[:, 3] @ C.T).reshape(n, 9)
    # Display removes full pelvis world rotation and uses one fixed body scale.
    posed = np.einsum("ij,nkj,nlk->nli", C, r[:, 0], p - p[:, 0, None])
    neutral, _ = fk(ref[None], rest, parents)
    scale = np.linalg.norm(np.array([0, 10.55, -0.14])) / np.linalg.norm(
        neutral[0, 15] - neutral[0, 0]
    )
    return targets, posed * scale, ref


class GridIK:
    def __init__(self, hz=30, step=0.25):
        self.hz = hz
        self.step = step
        self.tables = {}
        for name, indices in GROUPS.items():
            axes = [np.arange(LIMITS[i, 0], LIMITS[i, 1] + 0.1, 1.0) for i in indices]
            q = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(indices))
            f = features(q, name)
            self.tables[name] = (q, f, cKDTree(f))

    def candidates(self, previous, indices):
        axes = []
        for old, i in zip(previous, indices):
            lo = max(LIMITS[i, 0], old - SPEEDS[i] / self.hz)
            hi = min(LIMITS[i, 1], old + SPEEDS[i] / self.hz)
            axes.append(np.unique(np.r_[np.arange(lo, hi, self.step), hi, old]))
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(indices))

    def solve(self, targets, arms_only=False):
        n = len(targets["left"])
        result = np.zeros((n, 9))
        reports = {}
        for name, indices in GROUPS.items():
            if arms_only and name not in ("left", "right"):
                continue
            table, values, tree = self.tables[name]
            target = targets[name]
            lower, nearest = tree.query(target)
            q = table[nearest[0]]
            # Independent first-frame pose fit, then apply speed bounds to every transition.
            for frame in range(n):
                candidates = self.candidates(q, indices)
                distance = np.sum((features(candidates, name) - target[frame]) ** 2, -1)
                # Very small tie-breaker avoids arbitrary twist for a head point alone.
                movement = np.sum(((candidates - q) / (SPEEDS[indices] / self.hz)) ** 2, -1)
                q = candidates[np.argmin(distance + 1e-7 * movement)]
                result[frame, indices] = q
            error = np.linalg.norm(features(result[:, indices], name) - target, axis=-1)
            reports[name] = {
                "actual_xyz_error_mean": float(error.mean()),
                "actual_xyz_error_p95": float(np.percentile(error, 95)),
                "coarse_unrestricted_error_mean": float(lower.mean()),
                "coarse_unrestricted_error_p95": float(np.percentile(lower, 95)),
            }
            if name == "torso":
                rt = target.reshape(n, 3, 3)
                rp = features(result[:, indices], name).reshape(n, 3, 3)
                reports[name]["orientation_error_degrees_mean"] = float(
                    np.degrees(
                        np.arccos(np.clip((np.einsum("nij,nij->n", rt, rp) - 1) / 2, -1, 1))
                    ).mean()
                )
            else:
                pred = features(result[:, indices], name)
                dot = np.einsum("ni,ni->n", pred, target)
                angle = np.degrees(
                    np.arccos(
                        np.clip(dot / np.maximum(np.linalg.norm(target, axis=-1), 1e-12), -1, 1)
                    )
                )
                reports[name]["direction_error_degrees_mean"] = float(angle.mean())
                reports[name]["human_radius_mean"] = float(np.linalg.norm(target, axis=-1).mean())
        if not np.isfinite(result).all():
            raise ValueError("Non-finite pose")
        if np.any(result < LIMITS[:, 0] - 1e-8) or np.any(result > LIMITS[:, 1] + 1e-8):
            raise ValueError("Joint limits")
        peak = np.max(np.abs(np.diff(result, axis=0)) * self.hz, axis=0)
        if np.any(peak > SPEEDS + 1e-7):
            raise ValueError("Speed limits")
        return result, dict(groups=reports, peak_joint_speed_degrees_per_second=peak.tolist())
