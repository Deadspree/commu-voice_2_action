"""Use the existing tracker unchanged, with video input and its Unity receiver."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = ROOT.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--record", type=Path)
    args, extra = parser.parse_known_args()
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if not (args.project / "motion_tracking/track.py").is_file():
        parser.error(f"Tracker not found under {args.project}")
    sys.path.insert(0, str(args.project))
    from motion_tracking.track import main as track

    sys.argv = [
        "motion_tracking.track",
        "--video",
        str(args.video.resolve()),
        "--head-only",
        "--model-dir",
        str(args.project / "motion_tracking/models"),
    ]
    if args.record:
        sys.argv += ["--record", str(args.record.resolve())]
    sys.argv += extra
    track()


if __name__ == "__main__":
    main()
