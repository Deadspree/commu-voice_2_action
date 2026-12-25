"""Send one absolute joint target to the real CommU robot from this Mac.

Example from the project root:
    python3 tests/commu_check/move_joint.py 6 2 --speed 5
    python3 tests/commu_check/move_joint.py --rest --speed 5
    python3 tests/commu_check/move_joint.py --zero --speed 5

Uses hardware joint IDs, not Unity joint indices. Existing idle motion and other
command senders must be disabled separately. This script does not measure actual
servo position or wait for the movement to finish.
"""

import argparse
import json
import math
import uuid
from urllib.request import Request, urlopen

# Controller-selected joint.commu-Edison-Seion.config, read on 2026-12-24.
# Hardware ID order: (minimum angle in degrees, maximum angle, speed cap in deg/s).
LIMITS = [
    (-15, 15, 30),  # 0
    (-67, 67, 30),  # 1
    (-100, 100, 100),  # 2
    (-45, 30, 100),  # 3
    (-100, 100, 100),  # 4
    (-30, 45, 100),  # 5
    (-20, 25, 50),  # 6
    (-15, 15, 50),  # 7
    (-85, 85, 50),  # 8
    (-22, 22, 50),  # 9
    (-35, 20, 100),  # 10
    (-20, 35, 100),  # 11
    (-3, 25, 50),  # 12
    (0, 50, 50),  # 13
]

# initValue column in the same controller-selected hardware profile.
# This is a commanded startup pose, not a torque-off or emergency-stop operation.
REST_ANGLES = (0, 0, -90, 0, -90, 0, 0, 0, 0, 0, 0, 0, 1, 0)


def _validate_joint(joint, angle, speed):
    if type(joint) is not int or not 0 <= joint < len(LIMITS):
        raise ValueError("Joint ID must be an integer from 0 to 13.")

    minimum, maximum, maximum_speed = LIMITS[joint]
    if not math.isfinite(angle) or not minimum <= angle <= maximum:
        raise ValueError(f"Joint {joint}: angle must be {minimum} to {maximum} degrees.")
    if not math.isfinite(speed) or not 0 < speed <= maximum_speed:
        raise ValueError(f"Joint {joint}: speed must be >0 and <={maximum_speed} deg/s.")


def _send_command(message_class, label, **fields):
    command = {
        "id": str(uuid.uuid4()),
        "topic": "command",
        "client": 0,
        "room": "joint_test",
        "commu": 0,
        "@class": message_class,
        "label": label,
        **fields,
    }
    request = Request(
        "http://10.0.1.243:11920/post",
        data=json.dumps(command).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # Send once: a timeout does not mean the robot missed the command.
    with urlopen(request, timeout=5) as response:
        print(response.read().decode("utf-8"))


def move_joint(joint, angle, speed=5.0):
    """Send one movement command; targets are absolute angles, not increments."""
    _validate_joint(joint, angle, speed)
    _send_command(
        "commu.message.MoveInfo", "move", joint=joint, angle=angle, speed=speed
    )


def _move_pose(angles, speed):
    for joint, angle in enumerate(angles):
        _validate_joint(joint, angle, speed)
    _send_command(
        "commu.message.MoveMultiInfo",
        "move_multi",
        joints=list(range(len(angles))),
        angles=list(angles),
        speeds=[speed] * len(angles),
    )


def rest_pose(speed=5.0):
    """Command all 14 joints to the hardware profile's configured startup pose."""
    _move_pose(REST_ANGLES, speed)


def zero_pose(speed=5.0):
    """Command all 14 hardware joints to an absolute angle of zero degrees."""
    _move_pose((0,) * len(LIMITS), speed)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Move one real CommU joint, or command its startup/rest or all-zero pose."
    )
    parser.add_argument("joint", type=int, choices=range(14), nargs="?", help="Hardware joint ID")
    parser.add_argument("angle", type=float, nargs="?", help="Absolute target angle in degrees")
    poses = parser.add_mutually_exclusive_group()
    poses.add_argument(
        "--rest", action="store_true", help="Move all 14 joints to configured startup angles"
    )
    poses.add_argument(
        "--zero", action="store_true", help="Move all 14 joints to absolute zero degrees"
    )
    parser.add_argument("--speed", type=float, default=5.0, help="Degrees/second (default: 5)")
    args = parser.parse_args(argv)
    if args.rest or args.zero:
        if args.joint is not None or args.angle is not None:
            parser.error("Use --rest or --zero without a joint ID or angle.")
        if args.zero:
            zero_pose(args.speed)
        else:
            rest_pose(args.speed)
    else:
        if args.joint is None or args.angle is None:
            parser.error("Provide a joint ID and angle, or use --rest or --zero.")
        move_joint(args.joint, args.angle, args.speed)


if __name__ == "__main__":
    main()
