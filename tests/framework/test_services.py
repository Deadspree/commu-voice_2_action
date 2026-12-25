"""Behavioral tests for service boundaries, without model weights or a Unity install."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from commu_motion.audio import SpeechAudioService
from commu_motion.configuration import RuntimePaths
from commu_motion.contracts import (
    AudioTiming,
    HumanMotion,
    MotionRequest,
    PreparedAudio,
    RetargetedBody,
)
from commu_motion.export import RobotClipAssembler
from commu_motion.pipeline import MotionPipeline
from commu_motion.processes import ParallelWorkerPool
from commu_motion.storage import JobProgress, JobStore
from commu_motion.workers import BodyMotionWorker


def body_artifacts(store, frames=3, upright=False):
    angles = np.arange(frames * 9, dtype=float).reshape(frames, 9) / 100
    human = np.zeros((frames, 22, 3))
    parents = np.array([-1] + [0] * 21)
    np.savez(store.path("body_worker.npz"), angles=angles, human=human, parents=parents)
    store.write_json(
        "body_worker_result.json",
        dict(
            frames=frames,
            fps=30,
            metrics={},
            posture=dict(
                enabled=upright,
                processedMocapFile="motion_upright.npz" if upright else "motion.npz",
            ),
            startedUnixSeconds=1.0,
            finishedUnixSeconds=4.0,
        ),
    )
    return angles


def facial_artifacts(store, frames=3):
    store.path("facial_tracking").mkdir()
    packets = [
        dict(timestamp_ms=round(index * 1000 / 30), angles=[0.0] * 9 + [1.0, 2.0, 3.0, 4.0, 5.0])
        for index in range(frames)
    ]
    store.path("facial_tracking/packets.jsonl").write_text(
        "\n".join(json.dumps(packet) for packet in packets)
    )
    store.write_json(
        "face_worker_result.json",
        dict(
            frames=frames,
            fps=30,
            audio2face={},
            facePreviewFile="audio2face/face_silent.mp4",
            faceVideoFile="audio2face/face.mp4",
            facialTracking={"frames": frames},
            startedUnixSeconds=2.0,
            finishedUnixSeconds=5.0,
        ),
    )


def runtime_paths(tmp_path):
    paths = RuntimePaths(tmp_path)
    paths.emage_weights.mkdir(parents=True)
    (paths.emage_weights / "pytorch_model.bin").write_bytes(b"test-model-identity")
    return paths


@pytest.mark.parametrize("include_face", [True, False])
def test_parent_orchestration_preserves_independent_modes_and_publishes_only_after_join(
    tmp_path, include_face
):
    paths = runtime_paths(tmp_path)
    store = JobStore(tmp_path)
    store.write_json(
        "request.json",
        dict(
            sentence="Hello",
            includeFace=include_face,
            facialBackend="audio2face",
            armsOnly=True,
            uprightPosture=True,
        ),
    )
    calls = []

    class AudioService:
        def prepare(self, request, job, progress):
            calls.append("audio")
            return PreparedAudio(np.zeros(1), np.zeros(1), AudioTiming(2 / 30, 2 / 30, 3, 64, 0))

    class Workers:
        def run(self, commands, folder, progress=None, on_started=None):
            calls.append("workers")
            assert set(commands) == ({"body", "face"} if include_face else {"body"})
            assert all("commu_motion" in command for command in commands.values())
            assert not store.path("result.json").exists()
            body_artifacts(store, upright=True)
            if include_face:
                facial_artifacts(store)
                assert not store.path("robot_clip.json").exists()
            pids = {name: index + 101 for index, name in enumerate(commands)}
            on_started(pids)
            progress()
            return pids

    result = MotionPipeline(paths, audio=AudioService(), workers=Workers()).run(
        store.path("request.json")
    )
    assert calls == ["audio", "workers"]
    assert result["includeFace"] is include_face
    assert result["armsOnly"] and result["uprightPosture"]
    assert result["workerExecution"]["overlapSeconds"] == (2 if include_face else 0)
    frames = store.read_json("robot_clip.json")["frames"]
    expected = [1.0, 2.0, 3.0, 4.0, 5.0] if include_face else [0.0] * 5
    assert all(frame["angles"][9:] == expected for frame in frames)
    assert store.read_json("worker_processes.json") == result["workerExecution"]["pids"]
    assert store.read_json("result.json") == result


def test_failed_worker_cannot_publish_a_partial_clip(tmp_path):
    store = JobStore(tmp_path)
    store.write_json("request.json", dict(sentence="Hello", includeFace=True))

    class AudioService:
        def prepare(self, request, job, progress):
            return PreparedAudio(np.zeros(1), np.zeros(1), AudioTiming(2 / 30, 2 / 30, 3, 64, 0))

    class Workers:
        def run(self, *args, **kwargs):
            body_artifacts(store)
            raise RuntimeError("Facial worker failed")

    with pytest.raises(RuntimeError, match="Facial worker failed"):
        MotionPipeline(RuntimePaths(tmp_path), audio=AudioService(), workers=Workers()).run(
            store.path("request.json")
        )
    assert not store.path("result.json").exists()
    assert not store.path("robot_clip.json").exists()


@pytest.mark.parametrize("marker", ["result.json", "worker_input.json"])
def test_completed_or_incomplete_job_is_not_reused(tmp_path, marker):
    store = JobStore(tmp_path)
    store.write_json("request.json", {"sentence": "Hello"})
    store.write_json(marker, {"untouched": True})
    with pytest.raises(FileExistsError, match="fresh job"):
        MotionPipeline(RuntimePaths(tmp_path)).run(store.path("request.json"))
    assert store.read_json(marker) == {"untouched": True}


def test_wav_adapter_downmixes_and_resamples_without_modifying_the_source(tmp_path):
    source = tmp_path / "source.wav"
    samples = np.linspace(-0.3, 0.3, 22050 * 4, dtype=np.float32)
    sf.write(source, np.column_stack((samples, samples * 0.5)), 22050, subtype="PCM_16")
    original = source.read_bytes()
    folder = tmp_path / "job"
    folder.mkdir()
    store = JobStore(folder)

    class NoSynthesis:
        def synthesize(self, *args):
            raise AssertionError("A WAV request must not invoke TTS")

    result = SpeechAudioService(NoSynthesis()).prepare(
        MotionRequest.from_mapping(dict(audioPath=str(source))), store, JobProgress(store)
    )
    playback, rate = sf.read(store.path("speech.wav"))
    assert rate == 16000 and playback.ndim == 1
    assert source.read_bytes() == original
    assert store.path("source_audio.wav").read_bytes() == original
    assert abs(len(playback) / rate - (result.timing.output_frames - 1) / 30) < 1 / rate
    assert store.read_json("worker_input.json")["timing"] == result.timing.to_mapping()


def test_body_worker_keeps_raw_mocap_and_retargets_the_selected_processed_motion(tmp_path):
    store = JobStore(tmp_path)
    np.save(store.path("inference_audio.npy"), np.zeros(32, np.float32))
    raw = np.zeros((3, 165), np.float32)
    corrected = raw.copy()
    corrected[:, 9] = -0.2
    received = []

    class Generator:
        def generate(self, audio, frame_count, seed):
            assert frame_count == 3 and seed == 42
            return HumanMotion(raw.copy(), np.zeros((3, 100)), np.zeros((3, 3)))

    class Posture:
        def correct(self, poses, enabled):
            assert enabled
            return corrected.copy(), dict(
                enabled=True, calibrationSource={"bodyModelSha256": "same-model"}
            )

    class Retargeter:
        expected_model_sha256 = "same-model"

        def retarget(self, poses, betas, arms_only):
            received.append(poses.copy())
            assert arms_only
            return RetargetedBody(
                np.zeros((3, 9)), np.zeros((3, 22, 3)), np.array([-1] + [0] * 21), {}
            )

    worker = BodyMotionWorker(RuntimePaths(tmp_path), Generator(), Retargeter(), Posture())
    result = worker.run(
        store,
        MotionRequest(sentence="Hello", arms_only=True),
        AudioTiming(2 / 30, 2 / 30, 3, 64, 0),
    )
    with np.load(store.path("motion.npz")) as data:
        np.testing.assert_array_equal(data["poses"], raw)
    with np.load(store.path("motion_upright.npz")) as data:
        np.testing.assert_array_equal(data["poses"], corrected)
    np.testing.assert_array_equal(received[0], corrected)
    assert result["posture"]["processedMocapFile"] == "motion_upright.npz"


def test_assembler_rejects_misaligned_face_before_publishing(tmp_path):
    paths = runtime_paths(tmp_path)
    store = JobStore(tmp_path)
    body_artifacts(store)
    facial_artifacts(store)
    face = store.read_json("face_worker_result.json")
    face["frames"] = 4
    store.write_json("face_worker_result.json", face)
    with pytest.raises(ValueError, match="timelines"):
        RobotClipAssembler(paths).publish(
            store,
            MotionRequest(sentence="Hello"),
            AudioTiming(2 / 30, 2 / 30, 3, 64, 0),
            {"body": 1, "face": 2},
            time.monotonic(),
        )
    assert not store.path("result.json").exists()
    assert not store.path("robot_clip.json").exists()


def test_request_rejects_ambiguous_boolean_flags():
    with pytest.raises(ValueError, match="JSON boolean"):
        MotionRequest.from_mapping(dict(sentence="Hello", includeFace="false"))
    request = MotionRequest.from_mapping(dict(sentence="Hello", armsOnly=True, includeFace=True))
    assert request.arms_only and request.include_face


def test_worker_can_use_prepared_audio_after_original_recording_is_removed(tmp_path):
    request = MotionRequest.from_mapping(
        dict(audioPath=str(tmp_path / "removed.wav")), check_input_file=False
    )
    assert request.audio_path.endswith("removed.wav")


def test_atomic_json_failure_keeps_previous_result(tmp_path):
    store = JobStore(tmp_path)
    store.write_json("status.json", {"stage": "old"})
    with pytest.raises(ValueError):
        store.write_json("status.json", {"invalid": float("nan")})
    assert store.read_json("status.json") == {"stage": "old"}


def test_import_has_no_environment_model_or_path_side_effects():
    root = Path(__file__).resolve().parents[2]
    code = """
import os, sys
before = dict(os.environ)
paths = list(sys.path)
import commu_motion.cli
assert dict(os.environ) == before
assert sys.path == paths
assert 'torch' not in sys.modules
assert 'onnxruntime' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


@pytest.mark.skipif(os.name != "posix", reason="Private worker sessions use POSIX process groups")
def test_exited_worker_cannot_leave_its_renderer_running(tmp_path):
    pid_file = tmp_path / "renderer.pid"
    stopped = tmp_path / "renderer.stopped"
    child_code = f"""
import os,signal,time
from pathlib import Path
def stop(signum, frame):
 Path({str(stopped)!r}).write_text('stopped')
 raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
Path({str(pid_file)!r}).write_text(str(os.getpid()))
time.sleep(30)
"""
    parent_code = f"""
import subprocess,sys,time
from pathlib import Path
subprocess.Popen([sys.executable,'-c',{child_code!r}])
while not Path({str(pid_file)!r}).exists():time.sleep(.01)
raise SystemExit(7)
"""
    with pytest.raises(RuntimeError, match="Body worker failed"):
        ParallelWorkerPool(0.01).run({"body": [sys.executable, "-c", parent_code]}, tmp_path)
    deadline = time.monotonic() + 1
    while not stopped.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stopped.read_text() == "stopped"
