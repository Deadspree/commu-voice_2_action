"""Compatibility entry points for the worker lifecycle service."""

from commu_motion.processes import GenerationCancelled, ParallelWorkerPool


def terminate_groups(processes):
    ParallelWorkerPool.terminate_groups(list(processes))


def run_workers(commands, folder, progress=None, on_started=None, poll_seconds=0.1):
    return ParallelWorkerPool(poll_seconds).run(commands, folder, progress, on_started)


__all__ = ["GenerationCancelled", "ParallelWorkerPool", "run_workers", "terminate_groups"]
