"""Backward-compatible entry point for the CommU motion application.

Production services live in commu_motion. Keep historical imports and Unity
launch commands working while delegating ownership to the application classes.
"""

from pathlib import Path

from commu_motion.audio import AudioPreprocessor
from commu_motion.cli import configure_runtime_environment, main
from commu_motion.configuration import RuntimePaths
from commu_motion.contracts import AudioTiming, MotionRequest
from commu_motion.export import RobotClipAssembler
from commu_motion.models import EmageMotionGenerator
from commu_motion.pipeline import MotionPipeline
from commu_motion.retargeting import DirectIkRetargeter
from commu_motion.storage import JobProgress, JobStore, ToolRunner
from commu_motion.workers import BodyMotionWorker, FacialMotionWorker

PATHS = RuntimePaths.discover()
ROOT = PATHS.legacy_tools
REPO = PATHS.project_root


def atomic_json(path, data):
    JobStore(Path(path).parent).write_json(Path(path).name, data)


def status(folder, stage, message):
    JobProgress(JobStore(folder)).overall(stage, message)


def validate_request(request):
    parsed = MotionRequest.from_mapping(request)
    return parsed.sentence, parsed.voice, parsed.words_per_minute


def run_tool(args, folder):
    ToolRunner(REPO).run(args, JobStore(folder))


def prepare_audio(audio, sample_rate=16000):
    prepared = AudioPreprocessor().prepare(audio, sample_rate)
    return prepared.playback, prepared.inference, prepared.timing.to_mapping()


def infer_motion(audio, count, seed=42):
    configure_runtime_environment(PATHS)
    return EmageMotionGenerator(PATHS).generate(audio, count, seed).arrays()


def remap_motion(poses, betas, arms_only=False):
    result = DirectIkRetargeter(PATHS).retarget(poses, betas, arms_only)
    return result.angles, result.human, result.parents, result.metrics


def combine_face(body, packet_path):
    return RobotClipAssembler.combine_face(body, packet_path)


def worker_status(folder, name, stage, message):
    JobProgress(JobStore(folder)).worker(name, stage, message)


def body_worker(folder, request, shared):
    return BodyMotionWorker(PATHS).run(
        JobStore(folder),
        MotionRequest.from_mapping(request, check_input_file=False),
        AudioTiming.from_mapping(shared["timing"]),
    )


def face_worker(folder, request, shared):
    return FacialMotionWorker(PATHS).run(
        JobStore(folder),
        MotionRequest.from_mapping(request, check_input_file=False),
        AudioTiming.from_mapping(shared["timing"]),
    )


def run(request_path):
    configure_runtime_environment(PATHS)
    return MotionPipeline(PATHS).run(request_path)


if __name__ == "__main__":
    main()
