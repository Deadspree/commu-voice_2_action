"""Timeline validation and publication of the Unity clip/result contract."""

import json
import time
from pathlib import Path

import numpy as np

from .configuration import RuntimePaths
from .contracts import AudioTiming, FloatArray, JsonObject, MotionRequest
from .fingerprints import sha256_file
from .storage import JobStore


class RobotClipAssembler:
    """Own channel merging and refuse to publish partial or misaligned output."""

    def __init__(self, paths: RuntimePaths):
        self.paths = paths

    @staticmethod
    def combine_face(body: FloatArray, packet_path: Path) -> FloatArray:
        packets = [
            json.loads(line) for line in Path(packet_path).read_text().splitlines() if line.strip()
        ]
        if len(packets) != len(body):
            raise ValueError("Facial and body frame counts disagree.")
        result = np.pad(body, ((0, 0), (0, 5)))
        for index, packet in enumerate(packets):
            if abs(packet["timestamp_ms"] - round(index * 1000 / 30)) > 1:
                raise ValueError("Facial timestamps disagree with body motion.")
            face = np.asarray(packet["angles"], float)
            if face.shape != (14,) or not np.isfinite(face).all():
                raise ValueError("Invalid facial angle packet.")
            result[index, 9:] = face[9:]
        return result

    def publish(
        self,
        store: JobStore,
        request: MotionRequest,
        timing: AudioTiming,
        pids: dict[str, int],
        began: float,
    ) -> JsonObject:
        from motion_tracking.retarget import LIMITS

        body = store.read_json("body_worker_result.json")
        with np.load(store.path("body_worker.npz"), allow_pickle=False) as data:
            angles, human, parents = data["angles"], data["human"], data["parents"]
        if (
            body["frames"] != timing.output_frames
            or body["fps"] != 30
            or angles.shape != (timing.output_frames, 9)
        ):
            raise ValueError("Body worker timeline differs from the shared audio.")
        if human.shape != (timing.output_frames, 22, 3) or not np.isfinite(human).all():
            raise ValueError("Invalid human skeleton frames.")
        if (
            parents.shape != (22,)
            or parents[0] != -1
            or any(not 0 <= parents[j] < j for j in range(1, 22))
        ):
            raise ValueError("Invalid human skeleton hierarchy.")
        face = store.read_json("face_worker_result.json") if request.include_face else None
        if face:
            if face["frames"] != body["frames"] or face["fps"] != body["fps"]:
                raise ValueError("Worker timelines disagree.")
            angles = self.combine_face(angles, store.path("facial_tracking/packets.jsonl"))
        else:
            angles = np.pad(angles, ((0, 0), (0, 5)))
        if (
            not np.isfinite(angles).all()
            or np.any(angles < LIMITS[:, 0] - 1e-6)
            or np.any(angles > LIMITS[:, 1] + 1e-6)
        ):
            raise ValueError("Robot playback violates joint limits.")
        label = "EMAGE body"
        if request.include_face:
            label += (
                " + "
                + ("Audio2Face" if request.facial_backend == "audio2face" else "EMAGE")
                + " face"
            )
        store.write_json(
            "robot_clip.json",
            dict(
                label=label,
                hz=30,
                humanSpeed=1,
                armsOnly=request.arms_only,
                parents=parents.tolist(),
                frames=[
                    dict(angles=q.tolist(), human=p.reshape(-1).tolist())
                    for q, p in zip(angles, human)
                ],
            ),
        )
        overlap = (
            max(
                0,
                min(body["finishedUnixSeconds"], face["finishedUnixSeconds"])
                - max(body["startedUnixSeconds"], face["startedUnixSeconds"]),
            )
            if face
            else 0
        )
        workers = dict(
            mode="parallel" if request.include_face else "body_only",
            pids=pids,
            overlapSeconds=overlap,
            body=body,
            face=face,
        )
        posture = body["posture"]
        report = dict(
            version=2,
            sentence=request.sentence,
            inputType="audio_file" if request.audio_path else "sentence",
            sourceAudio=request.audio_path or None,
            voice=None if request.audio_path else request.voice,
            wordsPerMinute=request.words_per_minute
            if not request.audio_path and request.speech_backend == "macos"
            else None,
            speechBackend="audio_file" if request.audio_path else request.speech_backend,
            speechSpeed=request.speech_speed
            if not request.audio_path and request.speech_backend == "kokoro"
            else None,
            speechSynthesis=store.read_json("speech_synthesis.json")
            if store.path("speech_synthesis.json").exists()
            else None,
            facialBackend=request.facial_backend if request.include_face else "none",
            audio2face=face["audio2face"] if face else None,
            seed=request.seed,
            clipFile="robot_clip.json",
            audioFile="speech.wav",
            mocapFile="motion.npz",
            processedMocapFile=posture["processedMocapFile"],
            uprightPosture=posture["enabled"],
            posture=posture,
            armsOnly=request.arms_only,
            includeFace=request.include_face,
            excludeHeadMotion=request.exclude_head_motion,
            facePreviewFile=face["facePreviewFile"] if face else "",
            faceVideoFile=face["faceVideoFile"] if face else "",
            workerExecution=workers,
            timing=timing.to_mapping(),
            generationSeconds=time.monotonic() - began,
            metrics=body["metrics"],
            facialTracking=face["facialTracking"] if face else None,
            modelSha256=sha256_file(self.paths.emage_weights / "pytorch_model.bin"),
            method="Shared audio -> parallel body / facial workers -> validated join -> synchronized Unity playback",
            channels="Body worker: first nine torso/arms/head channels, with armsOnly masking only torso/head. Facial worker: last five channels through existing MediaPipe mapper. Exclude head motion remains a Unity playback filter.",
            alignment="Both workers use the same audio and 30 Hz frame count; no playback is published until both succeed and timestamps/limits are validated.",
        )
        # Unity consumes only completed jobs. This must remain the last publication.
        store.write_json("result.json", report)
        return report
