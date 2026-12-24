"""Body/facial worker services and interchangeable facial-source adapters."""

import sys
import time
from typing import Mapping, Protocol

import numpy as np

from .configuration import RuntimePaths
from .contracts import AudioTiming, FacialAnimation, JsonObject, MotionRequest
from .models import EmageMotionGenerator, MotionGenerator
from .posture import PostureCorrector
from .retargeting import BodyRetargeter, DirectIkRetargeter
from .storage import JobProgress, JobStore, ToolRunner


class BodyMotionWorker:
    """Generate raw motion, apply optional calibration, then retarget one body clip."""

    def __init__(
        self,
        paths: RuntimePaths,
        generator: MotionGenerator | None = None,
        retargeter: BodyRetargeter | None = None,
        posture: PostureCorrector | None = None,
    ):
        self.generator = generator if generator is not None else EmageMotionGenerator(paths)
        self.retargeter = retargeter if retargeter is not None else DirectIkRetargeter(paths)
        self.posture = posture if posture is not None else PostureCorrector(paths.posture_profile)

    def run(self, store: JobStore, request: MotionRequest, timing: AudioTiming) -> JsonObject:
        started = time.time()
        progress = JobProgress(store)
        progress.worker("body", "running", "Generating EMAGE body motion…")
        inference = np.load(store.path("inference_audio.npy"), allow_pickle=False)
        motion = self.generator.generate(inference, timing.output_frames, request.seed)
        betas = np.zeros(300, np.float32)
        metadata = dict(betas=betas, model="smplx2020", gender="neutral", mocap_frame_rate=30)
        np.savez_compressed(store.path("motion.npz"), **motion.arrays(), **metadata)
        store.write_json("body_motion_ready.json", dict(frames=len(motion.poses)))
        processed, posture = self.posture.correct(motion.poses, request.upright_posture)
        if posture["enabled"]:
            source = posture["calibrationSource"]
            if source["bodyModelSha256"] != self.retargeter.expected_model_sha256:
                raise ValueError("Posture profile uses a different SMPL-X body model.")
        posture["rawMocapFile"] = "motion.npz"
        posture["processedMocapFile"] = "motion_upright.npz" if posture["enabled"] else "motion.npz"
        if posture["enabled"]:
            np.savez_compressed(
                store.path("motion_upright.npz"),
                **dict(motion.arrays(), poses=processed),
                **metadata,
            )
        message = (
            "Remapping upright EMAGE motion to CommU…"
            if posture["enabled"]
            else "Remapping original EMAGE motion to CommU…"
        )
        progress.worker("body", "running", message)
        result = self.retargeter.retarget(processed, betas, request.arms_only)
        np.savez_compressed(
            store.path("body_worker.npz"),
            angles=result.angles,
            human=result.human,
            parents=result.parents,
        )
        report = dict(
            frames=len(result.angles),
            fps=30,
            metrics=result.metrics,
            posture=posture,
            startedUnixSeconds=started,
            finishedUnixSeconds=time.time(),
        )
        store.write_json("body_worker_result.json", report)
        progress.worker("body", "done", "Body motion ready.")
        return report


class FacialSource(Protocol):
    def animate(
        self, store: JobStore, frame_count: int, progress: JobProgress
    ) -> FacialAnimation: ...


class Audio2FaceSource:
    """Independent NVIDIA branch: no dependency on EMAGE body generation."""

    def __init__(self, paths: RuntimePaths, tools: ToolRunner):
        self.paths = paths
        self.tools = tools

    def animate(self, store: JobStore, frame_count: int, progress: JobProgress) -> FacialAnimation:
        progress.worker("face", "running", "Generating NVIDIA facial animation…")
        self.tools.run(
            [
                sys.executable,
                "-m",
                "emage_face_test.audio2face",
                "--audio",
                store.path("speech.wav"),
                "--output",
                store.path("audio2face"),
                "--frames",
                str(frame_count),
            ],
            store,
        )
        report = store.read_json("audio2face/audio2face_report.json")
        return FacialAnimation(
            "audio2face/face_silent.mp4", "audio2face/face.mp4", report, "speech.wav"
        )


class EmageFacialSource:
    """Legacy facial source: wait for raw mocap, then overlap body retargeting."""

    def __init__(self, paths: RuntimePaths, tools: ToolRunner):
        self.paths = paths
        self.tools = tools

    def animate(self, store: JobStore, frame_count: int, progress: JobProgress) -> FacialAnimation:
        progress.worker("face", "waiting", "Waiting for EMAGE facial mocap…")
        deadline = time.monotonic() + 900
        while not store.path("body_motion_ready.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("EMAGE facial mocap was not produced.")
            time.sleep(0.1)
        progress.worker("face", "running", "Rendering EMAGE facial animation…")
        self.tools.run(
            [
                sys.executable,
                "-m",
                "emage_face_test.render_face",
                "--motion",
                store.path("motion.npz"),
                "--audio",
                store.path("speech.wav"),
                "--output",
                store.path("face.mp4"),
                "--size",
                "384",
            ],
            store,
        )
        return FacialAnimation("face_silent.mp4", "face.mp4", None, "body_motion_ready.json")


class FacialMotionWorker:
    """Render one selected facial source and pass it through the existing mapper."""

    def __init__(
        self,
        paths: RuntimePaths,
        tools: ToolRunner | None = None,
        sources: Mapping[str, FacialSource] | None = None,
    ):
        self.paths = paths
        self.tools = tools if tools is not None else ToolRunner(paths.project_root)
        self.sources = (
            sources
            if sources is not None
            else {
                "audio2face": Audio2FaceSource(paths, self.tools),
                "emage": EmageFacialSource(paths, self.tools),
            }
        )

    def run(self, store: JobStore, request: MotionRequest, timing: AudioTiming) -> JsonObject:
        started = time.time()
        progress = JobProgress(store)
        animation = self.sources[request.facial_backend].animate(
            store, timing.output_frames, progress
        )
        progress.worker("face", "running", "Mapping facial motion through MediaPipe…")
        self.tools.run(
            [
                sys.executable,
                "-m",
                "emage_face_test.evaluate_video",
                "--video",
                store.path(animation.preview_file),
                "--audio",
                store.path("speech.wav"),
                "--output",
                store.path("facial_tracking"),
            ],
            store,
        )
        summary = store.read_json("facial_tracking/summary.json")
        if summary["frames"] != timing.output_frames:
            raise ValueError("Facial worker frame count differs from the prepared audio.")
        if summary["detection_ratio"] < 0.5:
            raise ValueError("MediaPipe could not reliably track the generated face.")
        report = dict(
            frames=timing.output_frames,
            fps=30,
            facialBackend=request.facial_backend,
            audio2face=animation.model_report,
            facialTracking=summary,
            facePreviewFile=animation.preview_file,
            faceVideoFile=animation.video_file,
            startedUnixSeconds=started,
            finishedUnixSeconds=time.time(),
            dependency=animation.dependency,
        )
        store.write_json("face_worker_result.json", report)
        progress.worker("face", "done", "Facial motion ready.")
        return report
