"""Run the existing CommU facial mapping offline; save overlay and Unity packets."""

import argparse
import json
import os
import subprocess
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=ROOT / "outputs/emage/face.mp4")
    p.add_argument("--project", type=Path, default=ROOT.parent)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation")
    p.add_argument("--audio", type=Path, default=ROOT / "outputs/emage/speech.wav")
    args = p.parse_args()
    import cv2
    import imageio.v2 as imageio
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision

    sys.path.insert(0, str(args.project))
    from motion_tracking.retarget import JOINTS, Retargeter

    mapper = Retargeter()
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(args.video))
        stack.callback(cap.release)
        if not cap.isOpened():
            p.error(f"Cannot open {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            p.error("Video must have a valid frame rate.")
        face = stack.enter_context(
            vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(
                            args.project / "motion_tracking/models/face_landmarker.task"
                        )
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                )
            )
        )
        writer = stack.enter_context(
            imageio.get_writer(
                str(args.output / "tracking_silent.mp4"), fps=fps, codec="libx264", quality=8
            )
        )
        log = stack.enter_context((args.output / "packets.jsonl").open("w"))
        scores_log = stack.enter_context((args.output / "detections.jsonl").open("w"))
        count = detected = 0
        session = str(uuid.uuid4())
        series = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            timestamp = round(count * 1000 / fps)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = face.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp
            )
            blends = (
                {x.category_name: float(x.score) for x in result.face_blendshapes[0]}
                if result.face_blendshapes
                else None
            )
            matrix = (
                result.facial_transformation_matrixes[0]
                if len(result.facial_transformation_matrixes)
                else None
            )
            angles, valid = mapper.update(timestamp / 1000, face_matrix=matrix, blends=blends)
            # This test owns only five face joints; neck and body stay neutral.
            angles[:9], valid[:9] = 0, False
            packet = dict(
                version=1,
                session=session,
                sequence=count,
                timestamp_ms=timestamp,
                angles=angles.tolist(),
                valid=valid.tolist(),
            )
            log.write(json.dumps(packet, allow_nan=False) + "\n")
            scores_log.write(
                json.dumps(dict(timestamp_ms=timestamp, blendshapes=blends), allow_nan=False) + "\n"
            )
            detected += int(bool(result.face_landmarks))
            series.append(angles[9:].copy())
            if result.face_landmarks:
                for lm in result.face_landmarks[0]:
                    cv2.circle(
                        rgb,
                        (round(lm.x * rgb.shape[1]), round(lm.y * rgb.shape[0])),
                        1,
                        (0, 255, 0),
                        -1,
                    )
            label = "FACE DETECTED" if blends else "NO FACE DETECTED"
            cv2.putText(rgb, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
            for i, name in enumerate(JOINTS[9:]):
                cv2.putText(
                    rgb,
                    f"{name}: {angles[9 + i]:+.2f} deg",
                    (12, 48 + 22 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 0),
                    1,
                )
            writer.append_data(rgb)
            count += 1
    values = np.array(series)
    report = dict(
        frames=count,
        detected_frames=detected,
        detection_ratio=detected / count if count else 0,
        source=str(args.video.resolve()),
        joint_order=list(JOINTS[9:]),
        min_degrees=values.min(0).tolist() if count else [],
        max_degrees=values.max(0).tolist() if count else [],
        note="Same Retargeter as existing project. No robot commands sent. Untextured eyes cannot validate gaze.",
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))
    if args.audio.is_file():
        import imageio_ffmpeg

        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(args.output / "tracking_silent.mp4"),
                "-i",
                str(args.audio),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(args.output / "tracking.mp4"),
            ],
            check=True,
            capture_output=True,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
