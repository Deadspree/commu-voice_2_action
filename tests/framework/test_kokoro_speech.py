"""Model-free checks for speech selection, private sessions and cancellation."""

import os
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from commu_motion.audio import LocalSpeechSynthesizer, SpeechAudioService
from commu_motion.configuration import RuntimePaths
from commu_motion.contracts import MotionRequest
from commu_motion.kokoro import KokoroSpeechSynthesizer
from commu_motion.kokoro_runtime import SpeechCancelled, serve_session
from commu_motion.storage import JobProgress, JobStore


def test_puck_defaults_and_legacy_macos_requests():
    request = MotionRequest.from_mapping({"sentence": "Hello"})
    assert request.speech_backend == "kokoro" and request.voice == "am_puck"
    assert request.speech_speed == 1
    old = MotionRequest.from_mapping({"sentence": "Hello", "voice": "Samantha"})
    assert old.speech_backend == "macos" and old.words_per_minute == 150


@pytest.mark.parametrize(
    "fields",
    [
        {"speechBackend": "unknown"},
        {"speechBackend": "kokoro", "voice": "Samantha"},
        {"speechSpeed": 0},
        {"speechSpeed": float("nan")},
        {"speechSpeed": True},
        {"speechSessionFolder": 12},
    ],
)
def test_invalid_speech_configuration_is_rejected(fields):
    with pytest.raises(ValueError):
        MotionRequest.from_mapping({"sentence": "Hello", **fields})


def test_cli_kokoro_uses_its_own_interpreter_and_normalized_speech(tmp_path):
    paths = RuntimePaths(tmp_path)
    paths.kokoro_interpreter.parent.mkdir(parents=True)
    paths.kokoro_interpreter.touch()
    calls = []

    class Tools:
        def run(self, args, store):
            calls.append(args)
            sf.write(store.path("speech_raw.wav"), np.ones(1600) * 0.1, 16000)
            store.write_json("speech_synthesis.json", {"voice": "am_puck", "backend": "kokoro"})

    store = JobStore(tmp_path)
    result = SpeechAudioService(LocalSpeechSynthesizer(paths, Tools())).prepare(
        MotionRequest(sentence="Hello"), store, JobProgress(store)
    )
    assert len(calls) == 1 and calls[0][0] == paths.kokoro_interpreter
    assert "commu_motion.kokoro_runtime" in calls[0] and "--once" in calls[0]
    assert result.timing.speech_seconds == 0.1 and result.timing.playback_seconds == 4
    assert sf.info(store.path("speech.wav")).samplerate == 16000


def test_missing_kokoro_does_not_fall_back_to_another_voice(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kokoro"):
        LocalSpeechSynthesizer(RuntimePaths(tmp_path), None).synthesize(
            MotionRequest(sentence="Hello"), JobStore(tmp_path)
        )


@pytest.fixture
def resident(tmp_path):
    paths = RuntimePaths(tmp_path)
    folder = paths.speech_sessions / ("a" * 32)
    calls = []

    class Engine:
        def __init__(self, paths):
            calls.append("load")

        def warmup(self):
            calls.append("warmup")

        def synthesize(self, request, output, cancelled):
            calls.append(request.sentence)
            if request.sentence == "slow":
                time.sleep(0.15)
            if cancelled():
                raise SpeechCancelled()
            if request.sentence == "bad":
                raise ValueError("model failure")
            sf.write(output, np.ones(1600) * 0.1, 16000)
            sf.write(output.with_suffix(".native.wav"), np.ones(2400) * 0.1, 24000)
            return dict(
                backend="kokoro",
                voice=request.voice,
                speed=request.speech_speed,
                workerPid=os.getpid(),
            )

    thread = threading.Thread(
        target=serve_session, args=(paths, folder), kwargs={"engine_factory": Engine}, daemon=True
    )
    thread.start()
    yield paths, folder, calls
    (folder / "shutdown").touch()
    thread.join(2)
    assert not thread.is_alive()


def make_job(paths, name):
    folder = paths.project_root / name
    folder.mkdir()
    return JobStore(folder)


def test_session_reuses_the_model_and_preserves_voice_provenance(resident):
    paths, folder, calls = resident
    client = KokoroSpeechSynthesizer(paths, None)
    for index in range(2):
        store = make_job(paths, f"job{index}")
        client.synthesize(
            MotionRequest(sentence="Hello", speech_session_folder=str(folder), speech_speed=1.2),
            store,
        )
        report = store.read_json("speech_synthesis.json")
        assert report["voice"] == "am_puck" and report["speed"] == 1.2
        assert report["workerPid"] == os.getpid() and report["execution"] == "resident"
        assert sf.info(store.path("speech_raw.wav")).samplerate == 16000
        assert sf.info(store.path("speech_native.wav")).samplerate == 24000
    assert calls == ["load", "warmup", "Hello", "Hello"]
    assert not list((folder / "replies").glob("*"))


def test_failed_speech_is_not_published_and_next_request_works(resident):
    paths, folder, calls = resident
    client = KokoroSpeechSynthesizer(paths, None)
    store = make_job(paths, "failed")
    with pytest.raises(RuntimeError, match="model failure"):
        client.synthesize(MotionRequest(sentence="bad", speech_session_folder=str(folder)), store)
    assert not store.path("speech_raw.wav").exists()
    assert not store.path("speech_synthesis.json").exists()
    client.synthesize(
        MotionRequest(sentence="Hello", speech_session_folder=str(folder)), make_job(paths, "next")
    )
    assert calls.count("load") == 1


def test_cancelled_wait_discards_late_speech_and_preserves_resident_worker(resident):
    paths, folder, calls = resident
    deadline = time.monotonic() + 2
    while not (folder / "status.json").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    client = KokoroSpeechSynthesizer(paths, None, timeout_seconds=0.05)
    store = make_job(paths, "cancelled")
    with pytest.raises(TimeoutError):
        client.synthesize(MotionRequest(sentence="slow", speech_session_folder=str(folder)), store)
    assert not store.path("speech_raw.wav").exists()
    deadline = time.monotonic() + 2
    while list((folder / "requests").glob("*.json")):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert not list((folder / "replies").glob("*.wav"))
    KokoroSpeechSynthesizer(paths, None).synthesize(
        MotionRequest(sentence="Hello", speech_session_folder=str(folder)), make_job(paths, "next")
    )
    assert calls.count("load") == 1


def test_session_paths_cannot_point_outside_the_project(tmp_path):
    client = KokoroSpeechSynthesizer(RuntimePaths(tmp_path), None)
    with pytest.raises(ValueError, match="this project"):
        client.synthesize(
            MotionRequest(sentence="Hello", speech_session_folder="/tmp"), JobStore(tmp_path)
        )
