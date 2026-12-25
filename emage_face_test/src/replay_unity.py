"""Replay evaluated face packets to the existing localhost Unity receiver."""

import argparse
import json
import socket
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packets", type=Path, default=ROOT / "outputs/evaluation/packets.jsonl")
    p.add_argument("--audio", type=Path, default=ROOT / "outputs/emage/speech.wav")
    p.add_argument("--port", type=int, default=5055)
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("Invalid UDP port.")
    packets = [json.loads(line) for line in args.packets.read_text().splitlines() if line.strip()]
    if not packets:
        p.error("No frames to replay.")
    session = str(uuid.uuid4())
    audio = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            start = time.monotonic()
            if args.audio.is_file():
                audio = subprocess.Popen(["/usr/bin/afplay", str(args.audio)])
            for packet in packets:
                time.sleep(max(0, start + packet["timestamp_ms"] / 1000 - time.monotonic()))
                packet["session"] = session
                sock.sendto(json.dumps(packet, allow_nan=False).encode(), ("127.0.0.1", args.port))
    finally:
        if audio:
            if audio.poll() is None:
                audio.terminate()
            audio.wait()
    print(f"Replayed {len(packets)} frames to Unity on localhost:{args.port}.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
