"""Read NVIDIA's matching Maya ASCII mesh as data, without executing Maya commands."""

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def attr_vector(block, name, default):
    m = re.search(r'setAttr\s+"\.' + name + r'"\s+-type\s+"double3"\s+([^;]+);', block)
    return np.fromstring(m[1], sep=" ") if m else np.array(default, float)


def maya_arrays(block, attribute, width):
    matches = list(
        re.finditer(
            r'setAttr[^;]*?"\.' + attribute + r'\[(\d+)(?::(\d+))?\]"\s*(.*?);', block, re.S
        )
    )
    if not matches:
        raise ValueError("Missing mesh " + attribute)
    count = max(int(m[2] or m[1]) for m in matches) + 1
    result = np.full((count, width), np.nan)
    for m in matches:
        start, end = int(m[1]), int(m[2] or m[1])
        body = re.sub(r'-type\s+"[^"]+"', "", m[3])
        values = np.fromstring(body, sep=" ")
        if len(values) != (end - start + 1) * width:
            raise ValueError("Malformed Maya mesh array")
        result[start : end + 1] = values.reshape(-1, width)
    if not np.isfinite(result).all():
        raise ValueError("Incomplete Maya array")
    return result


def mesh_arrays(block):
    vertices = maya_arrays(block, "vt", 3).astype(np.float32)
    edges = maya_arrays(block, "ed", 3).astype(np.int32)
    triangles = []
    for m in re.finditer(r'setAttr[^;]*?"\.fc\[[^\]]+\]"\s*(.*?);', block, re.S):
        for face in re.finditer(r"\bf\s+(\d+)((?:\s+-?\d+)+)", m[1]):
            n = int(face[1])
            indices = np.fromstring(face[2], sep=" ", dtype=np.int32)
            if len(indices) != n or n < 3:
                raise ValueError("Invalid Maya polygon")
            ordered = [int(edges[e, 0] if e >= 0 else edges[-e - 1, 1]) for e in indices]
            ends = [int(edges[e, 1] if e >= 0 else edges[-e - 1, 0]) for e in indices]
            if ends != ordered[1:] + ordered[:1]:
                raise ValueError("Polygon edge loop does not close")
            triangles.extend((ordered[0], ordered[i], ordered[i + 1]) for i in range(1, n - 1))
    if not triangles:
        raise ValueError("No Maya polygon faces")
    return vertices, np.asarray(triangles, np.int32)


def load_geometry(asset_folder):
    folder = Path(asset_folder)
    cache = folder / "geometry_cache.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    path = folder / "mark_geom_v2_topo1.ma"
    text = path.read_text(encoding="cp1252")
    result = {}
    transforms = {}
    names = {
        "c_headWatertight_hiShape": "skin",
        "r_choroid_hiShape": "right_eye",
        "l_choroid_hiShape": "left_eye",
        "c_topDenture_hiShape": "upper_teeth",
        "c_bottomDenture_hiShape": "lower_teeth",
        "c_tongue_hiShape": "tongue",
    }
    for block in re.split(r"(?m)^createNode ", text)[1:]:
        header = re.match(r'(\w+) -n "([^"]+)"(?: -p "([^"]+)")?', block)
        if not header:
            continue
        kind, name, parent = header.groups()
        if kind == "transform":
            pivot = attr_vector(block, "rp", [0, 0, 0])
            translation = attr_vector(block, "t", [0, 0, 0])
            rotation = attr_vector(block, "r", [0, 0, 0])
            scale = attr_vector(block, "s", [1, 1, 1])
            order_match = re.search(r'setAttr "\.ro" (\d+);', block)
            order = ["xyz", "yzx", "zxy", "xzy", "yxz", "zyx"][
                int(order_match[1]) if order_match else 0
            ]
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler(
                order, [rotation["xyz".index(a)] for a in order], degrees=True
            ).as_matrix() @ np.diag(scale)
            matrix[:3, 3] = translation + pivot - matrix[:3, :3] @ pivot
            transforms[name] = (parent, matrix, pivot)
        if kind != "mesh" or name not in names:
            continue
        key = names[name]
        v, f = mesh_arrays(block)
        chain = parent
        # Eye-group rotations are animated directly by the network, replacing
        # Maya's saved group rotation. Their rotation pivots are world positions.
        while chain in transforms:
            up, m, pivot = transforms[chain]
            if chain in ("r_eye_grp_hi", "l_eye_grp_hi"):
                result[key + "_pivot"] = pivot.astype(np.float32)
            else:
                v = v @ m[:3, :3].T + m[:3, 3]
            chain = up
        result[key + "_vertices"] = v.astype(np.float32)
        result[key + "_faces"] = f
    if result["skin_vertices"].shape != (61520, 3) or result["tongue_vertices"].shape != (5602, 3):
        raise ValueError("Wrong Mark mesh topology")
    np.savez_compressed(cache, **result)
    return result
