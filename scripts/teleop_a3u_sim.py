"""Teleoperate the simulated A3 Ultra (arms + dexterous hands) with the Apple Vision Pro.

    uv run scripts/teleop_a3u_sim.py --ip 10.194.4.42            # AVP hand tracking, scene shown in the AVP
    uv run scripts/teleop_a3u_sim.py --ip 10.194.4.42 --viewer   # + local MuJoCo viewer on this machine
    uv run scripts/teleop_a3u_sim.py                             # synthetic hands (no headset), local viewer

Start: hold both hands in front of you (forearms forward, palms facing each other, like the
robot's home pose) and keep them still.
* With --ip (and the scene in the AVP): after 1 s the scene is placed so the robot faces
  where you face, stands on the floor, and its palms are in front of / under yours (same
  horizontal position; --place-height hands also matches the height), then it is sent to the
  headset. The robot hands then follow your hands at their absolute position.
* With --place X Y Z YAW: fixed placement, relative (clutched) hand motion.
After a 3 s countdown with both hands tracked, the robot follows.
Keys (terminal or MuJoCo viewer): Space pause / resume (clutch, re-anchors on resume),
Backspace reset, q quit.
"""

import argparse

from agibot_teleop.app import RunOptions, add_teleop_args, run_teleop
from agibot_teleop.sim.a3u_sim import A3USim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_teleop_args(parser, max_joint_vel=2.0)
    args = parser.parse_args()
    run_teleop(A3USim(), RunOptions.from_args(args))


if __name__ == "__main__":
    main()
