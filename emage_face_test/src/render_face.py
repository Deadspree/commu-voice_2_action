"""Render a fixed-head SMPL-X mesh, preserving EMAGE jaw, expressions, and eyes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion", type=Path, default=ROOT / "outputs/emage/motion.npz")
    p.add_argument("--audio", type=Path, default=ROOT / "outputs/emage/speech.wav")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/emage/face.mp4")
    p.add_argument("--size", type=int, default=640)
    args = p.parse_args()
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import numpy as np
    import pyrender
    import smplx
    import torch
    import trimesh

    if args.size < 128:
        p.error("Render size must be at least 128.")
    data = np.load(args.motion, allow_pickle=False)
    poses, expressions = data["poses"], data["expressions"]
    fps = float(data["mocap_frame_rate"])
    if poses.ndim != 2 or poses.shape[1] != 165 or len(expressions) != len(poses):
        p.error("Expected EMAGE poses [T,165] and matching expressions.")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model = smplx.create(
        str(ROOT / "assets/emage_evaltools/smplx_models"),
        model_type="smplx",
        gender="NEUTRAL_2020",
        ext="npz",
        num_betas=300,
        num_expression_coeffs=100,
        use_pca=False,
        flat_hand_mean=True,
    ).eval()
    shape = torch.as_tensor(data["betas"].reshape(-1, 300)[:1], dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    silent = args.output.with_name(args.output.stem + "_silent.mp4")
    renderer = pyrender.OffscreenRenderer(args.size, args.size)
    writer = imageio.get_writer(str(silent), fps=fps, codec="libx264", quality=8)
    scene = pyrender.Scene(bg_color=[0.85, 0.88, 0.90, 1], ambient_light=[0.45] * 3)
    with torch.inference_mode():
        neutral = model(betas=shape)
    center = neutral.joints[0, 15].numpy().copy()
    center[1] += 0.035
    # Fixed camera avoids interpreting body/head motion as facial movement.
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = center + [0, 0, 0.65]
    scene.add(pyrender.OrthographicCamera(xmag=0.145, ymag=0.145), pose=camera_pose)
    light_pose = camera_pose.copy()
    light_pose[:3, 3] += [-0.3, 0.4, 0.1]
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5), pose=light_pose)
    node = None
    try:
        for i in range(len(poses)):
            with torch.inference_mode():
                face = model(
                    betas=shape,
                    expression=torch.tensor(expressions[i : i + 1], dtype=torch.float32),
                    jaw_pose=torch.tensor(poses[i : i + 1, 66:69], dtype=torch.float32),
                    leye_pose=torch.tensor(poses[i : i + 1, 69:72], dtype=torch.float32),
                    reye_pose=torch.tensor(poses[i : i + 1, 72:75], dtype=torch.float32),
                )
            mesh = trimesh.Trimesh(face.vertices[0].numpy(), model.faces, process=False)
            if node is not None:
                scene.remove_node(node)
            node = scene.add(
                pyrender.Mesh.from_trimesh(
                    mesh,
                    smooth=True,
                    material=pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=[0.65, 0.49, 0.39, 1], metallicFactor=0, roughnessFactor=0.9
                    ),
                )
            )
            rgb, _ = renderer.render(scene)
            writer.append_data(rgb)
            if i % 60 == 0:
                print(f"Rendered {i}/{len(poses)}", flush=True)
    finally:
        writer.close()
        renderer.delete()
    if args.audio.is_file():
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(silent),
                "-i",
                str(args.audio),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(args.output),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    else:
        silent.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
