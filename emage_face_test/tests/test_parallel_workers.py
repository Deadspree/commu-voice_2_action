import os
import sys
import time

import pytest

from emage_face_test.parallel_workers import GenerationCancelled, run_workers


def gone(pid):
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True


def test_workers_start_concurrently_before_joining(tmp_path):
    commands = {}
    for name, other in [("body", "face"), ("face", "body")]:
        code = f"""from pathlib import Path
import time
root=Path({str(tmp_path)!r});(root/{name!r}).write_text('started')
deadline=time.monotonic()+3
while not (root/{other!r}).exists():
 if time.monotonic()>deadline:raise RuntimeError('Other worker never started')
 time.sleep(.01)
(root/{(name + "_done")!r}).write_text('done')
"""
        commands[name] = [sys.executable, "-c", code]
    pids = run_workers(commands, tmp_path, poll_seconds=0.01)
    assert pids["body"] != pids["face"]
    assert (tmp_path / "body_done").exists() and (tmp_path / "face_done").exists()
    assert all(gone(pid) for pid in pids.values())


def test_worker_failure_stops_sibling_and_its_child(tmp_path):
    child_file = tmp_path / "child_pid"
    pids = {}
    long_code = f"""import signal,subprocess,sys,time
from pathlib import Path
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
def stop(signum,frame):
 child.wait(timeout=1)
 raise SystemExit(0)
signal.signal(signal.SIGTERM,stop)
Path({str(child_file)!r}).write_text(str(child.pid))
time.sleep(30)
"""
    fail_code = f"""from pathlib import Path
import time
p=Path({str(child_file)!r});deadline=time.monotonic()+3
while not p.exists():
 if time.monotonic()>deadline:raise RuntimeError('Child did not start')
 time.sleep(.01)
raise SystemExit(7)
"""
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="Body worker failed"):
        run_workers(
            dict(body=[sys.executable, "-c", fail_code], face=[sys.executable, "-c", long_code]),
            tmp_path,
            on_started=pids.update,
            poll_seconds=0.01,
        )
    assert time.monotonic() - began < 4
    assert all(gone(pid) for pid in pids.values())
    assert gone(int(child_file.read_text()))


def test_cancelled_join_terminates_all_workers(tmp_path):
    pids = {}

    def cancel():
        raise GenerationCancelled()

    with pytest.raises(GenerationCancelled):
        run_workers(
            {
                name: [sys.executable, "-c", "import time;time.sleep(30)"]
                for name in ["body", "face"]
            },
            tmp_path,
            progress=cancel,
            on_started=pids.update,
        )
    assert all(gone(pid) for pid in pids.values())
