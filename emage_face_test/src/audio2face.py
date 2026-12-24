"""Official NVIDIA Mark v2.3 ONNX inference and a CPU-rendered face for MediaPipe.

Skin PCA reconstruction/composition follows NVIDIA Audio2Face-3D SDK's MIT
licensed animator algorithms. See emage_face_test/licenses/AUDIO2FACE_NOTICES.txt for attribution.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(REPO))
ASSETS = ROOT / "assets/audio2face_mark_v2_3"


def audio_windows(audio, frame_indices, sample_rate=16000, fps=30, window=8320, offset=4160):
    result = np.zeros((len(frame_indices), 1, window), np.float32)
    for row, frame in enumerate(frame_indices):
        start = int(frame) * sample_rate // fps - offset
        end = start + window
        lo, hi = max(0, start), min(len(audio), end)
        if hi > lo:
            result[row, 0, lo - start : hi - start] = audio[lo:hi]
    return result


def model_emotion(folder, config):
    with np.load(folder / "implicit_emo_db.npz", allow_pickle=False) as d:
        names = d["emo_spec_names"].astype(str).tolist()
        idx = names.index(config["source_shot"])
        frame = int(config["source_frame"])
        if frame >= int(d["emo_spec_size"][idx]):
            raise ValueError("Invalid implicit-emotion reference frame")
        implicit = d["emo_db"][int(d["emo_spec_start"][idx]) + frame]
    return np.r_[implicit, np.zeros(10, np.float32)].astype(np.float32)


def infer(audio, count, fps=30, folder=ASSETS):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    folder = Path(folder)
    config = json.loads((folder / "model_config.json").read_text())["config"]
    info = json.loads((folder / "network_info.json").read_text())
    if info["audio_params"] != {"buffer_len": 8320, "buffer_ofs": 4160, "samplerate": 16000}:
        raise ValueError("Unsupported model audio configuration")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(folder / "network.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    emotion = model_emotion(folder, config)
    coefficients = []
    for start in range(0, count, 8):
        indices = np.arange(start, min(start + 8, count))
        windows = audio_windows(audio, indices, fps=fps)
        windows *= float(config["input_strength"])
        output = session.run(
            ["result"],
            dict(input=windows, emotion=np.broadcast_to(emotion, (len(indices), 1, 26)).copy()),
        )[0][:, 0]
        if output.shape != (len(indices), 301) or not np.isfinite(output).all():
            raise ValueError("Invalid Audio2Face output")
        coefficients.append(output)
    return np.concatenate(coefficients), dict(
        runtime="onnxruntime",
        runtimeVersion=ort.__version__,
        provider="CPUExecutionProvider",
        actor="Mark",
        modelVersion="2.3",
        implicitEmotionShot=config["source_shot"],
        implicitEmotionFrame=config["source_frame"],
        explicitEmotion=[0.0] * 10,
        audioWindowSamples=8320,
        audioCenterOffsetSamples=4160,
        inputStrength=config["input_strength"],
        randomSaccades=False,
    )


class SkinAnimator:
    def __init__(self, data, config, fps):
        self.basis = data["shapes_matrix_skin"].reshape(272, -1)
        self.neutral = data["shapes_mean_skin"]
        self.config = config
        self.fps = fps
        self.eye_delta = data["eye_close_pose_delta"]
        self.lip_delta = data["lip_open_pose_delta"]
        self.states = {}
        y = self.neutral[:, 1]
        relative = (y - y.min()) / (y.max() - y.min())
        self.lower_mask = 1 / (
            1
            + np.exp(
                np.clip(
                    (relative - config["face_mask_level"]) / config["face_mask_softness"], -80, 80
                )
            )
        )

    def smooth(self, value, key, seconds):
        if key not in self.states:
            self.states[key] = [value.copy(), value.copy()]
        alpha = 1 - 0.5 ** ((1 / self.fps) / seconds) if seconds > 0 else 1.0
        first, second = self.states[key]
        first += (value - first) * alpha
        second += (first - second) * alpha
        return second

    def frame(self, coeff):
        c = self.config
        delta = (coeff[:272] @ self.basis).reshape(-1, 3)
        delta = (
            delta * c["skin_strength"]
            - self.eye_delta * c["eyelid_open_offset"]
            + self.lip_delta * c["lip_open_offset"]
        )
        lower = self.smooth(delta, "lower", c["lower_face_smoothing"])
        upper = self.smooth(delta, "upper", c["upper_face_smoothing"])
        mask = self.lower_mask[:, None]
        return (
            self.neutral
            + lower * c["lower_face_strength"] * mask
            + upper * c["upper_face_strength"] * (1 - mask)
        )


def rigid_transform(source, target, points):
    x = source - source.mean(0)
    y = target - target.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return (points - source.mean(0)) @ (u @ vt) + target.mean(0)


def render(coefficients, folder, output, fps=30, size=384):
    import imageio.v2 as imageio
    import pyrender
    import trimesh
    from scipy.spatial.transform import Rotation

    from emage_face_test.audio2face_geometry import load_geometry

    folder = Path(folder)
    output = Path(output)
    geometry = load_geometry(folder)
    config = json.loads((folder / "model_config.json").read_text())["config"]
    with np.load(folder / "model_data.npz", allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    animator = SkinAnimator(data, config, fps)
    scene = pyrender.Scene(bg_color=[0.85, 0.88, 0.90, 1], ambient_light=[0.5, 0.5, 0.5])
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = [0, 157.5, 70]
    scene.add(pyrender.OrthographicCamera(xmag=14, ymag=14), pose=camera_pose)
    light = camera_pose.copy()
    light[:3, 3] += [-20, 30, 15]
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.7), pose=light)
    light2 = camera_pose.copy()
    light2[:3, 3] += [25, 0, 15]
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=0.7), pose=light2)
    materials = {
        key: pyrender.MetallicRoughnessMaterial(
            baseColorFactor=color, metallicFactor=0, roughnessFactor=0.9, doubleSided=True
        )
        for key, color in [
            ("skin", [0.65, 0.49, 0.39, 1]),
            ("teeth", [0.9, 0.88, 0.8, 1]),
            ("tongue", [0.35, 0.09, 0.09, 1]),
            ("eyes", [1, 1, 1, 1]),
        ]
    }
    nodes = []

    def add(key, vertices, mat, colors=None):
        mesh = trimesh.Trimesh(
            vertices, geometry[key + "_faces"], process=False, vertex_colors=colors
        )
        nodes.append(
            scene.add(pyrender.Mesh.from_trimesh(mesh, material=materials[mat], smooth=True))
        )

    renderer = pyrender.OffscreenRenderer(size, size)
    silent = output / "face_silent.mp4"
    try:
        with imageio.get_writer(str(silent), fps=fps, codec="libx264", quality=8) as writer:
            for i, coeff in enumerate(coefficients):
                for node in nodes:
                    scene.remove_node(node)
                nodes.clear()
                add("skin", animator.frame(coeff), "skin")
                tongue = (
                    data["shapes_mean_tongue"]
                    + np.tensordot(coeff[272:282], data["shapes_matrix_tongue"], axes=(0, 0))
                    * config["tongue_strength"]
                )
                tongue += np.array(
                    [0, config["tongue_height_offset"], config["tongue_depth_offset"]]
                )
                add("tongue", tongue, "tongue")
                jaw_target = (
                    data["neutral_jaw"]
                    + coeff[282:297].reshape(5, 3) * config["lower_teeth_strength"]
                    + np.array(
                        [0, config["lower_teeth_height_offset"], config["lower_teeth_depth_offset"]]
                    )
                )
                add("upper_teeth", geometry["upper_teeth_vertices"], "teeth")
                add(
                    "lower_teeth",
                    rigid_transform(
                        data["neutral_jaw"], jaw_target, geometry["lower_teeth_vertices"]
                    ),
                    "teeth",
                )
                for eye, j in [("right_eye", 0), ("left_eye", 2)]:
                    vertices = geometry[eye + "_vertices"]
                    pivot = geometry[eye + "_pivot"]
                    delta = vertices - pivot
                    # Simple iris/sclera coloration on the official eye geometry;
                    # pose comes from the network, not handcrafted gaze signals.
                    radius = np.linalg.norm(delta[:, :2], axis=-1)
                    front = delta[:, 2] > 0.4
                    colors = np.tile([235, 235, 225, 255], (len(vertices), 1)).astype(np.uint8)
                    colors[(radius < 0.55) & front] = [70, 48, 29, 255]
                    colors[(radius < 0.24) & front] = [8, 8, 8, 255]
                    side = "right" if j == 0 else "left"
                    angles = coeff[297 + j : 299 + j] * config["eyeballs_strength"] + np.array(
                        [config[side + "_eye_rot_x_offset"], config[side + "_eye_rot_y_offset"]]
                    )
                    rotation = Rotation.from_euler(
                        "yx", [angles[1], angles[0]], degrees=True
                    ).as_matrix()
                    add(eye, delta @ rotation.T + pivot, "eyes", colors)
                rgb, _ = renderer.render(scene)
                writer.append_data(rgb)
                if i == len(coefficients) // 2:
                    imageio.imwrite(output / "face_preview.png", rgb)
                if i % 60 == 0:
                    print(f"Rendered Audio2Face {i}/{len(coefficients)}", flush=True)
    finally:
        renderer.delete()
    return silent


def run(audio_path, output, frame_count=None, size=384):
    import imageio_ffmpeg
    import soundfile as sf
    from scipy.signal import resample_poly

    audio_path = Path(audio_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(-1)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Invalid input audio")
    if sr != 16000:
        gcd = math.gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // gcd, sr // gcd).astype(np.float32)
        sr = 16000
    count = frame_count if frame_count is not None else math.ceil((len(audio) - 1) * 30 / sr) + 1
    if count < 2 or abs((count - 1) / 30 - len(audio) / sr) > 1 / 30:
        raise ValueError("Requested animation frames do not match audio duration")
    coeff, report = infer(audio, count)
    np.savez_compressed(
        output / "coefficients.npz", coefficients=coeff, timestamps=np.arange(count) / 30, fps=30
    )
    print(f"Audio2Face inferred {count} frames on CPU", flush=True)
    silent = render(coeff, ASSETS, output, size=size)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            str(silent),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output / "face.mp4"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    manifest = json.loads((ASSETS / "download_manifest.json").read_text())
    report.update(
        frames=count,
        fps=30,
        sourceAudio=str(audio_path.resolve()),
        generationSeconds=time.monotonic() - began,
        modelRepository=manifest["repository"],
        modelRevision=manifest["revision"],
        modelSha256=manifest["files"]["network.onnx"]["sha256"],
        meshSource="NVIDIA/Maya-ACE sample_project/maya_geom/mark_geom_v2_topo1.ma",
        meshSha256="6c3f5725978781e3bb079cc50c4fef0e5d4f5373fb271b991ce6eb9298af02df",
        processing="Official ONNX inference + matching PCA geometry and SDK skin composition/smoothing; matching mesh, jaw and predicted eye rotations; optional SDK random saccades omitted; neutral emotion conditioning",
    )
    (output / "audio2face_report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int)
    p.add_argument("--size", type=int, default=384)
    a = p.parse_args()
    run(a.audio, a.output, a.frames, a.size)


if __name__ == "__main__":
    main()
