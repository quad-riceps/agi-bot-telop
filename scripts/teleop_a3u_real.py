"""Teleoperate the REAL A3 Ultra (arms + O10 hands) with the Apple Vision Pro over ROS 2.

Run inside the ROS 2 Jazzy container (docker/run.sh). The operator first puts the robot into
MOTION (standing, gantry as backup) and stops motion_player with AgiBot's tools; this script
only checks the mode and sends nothing otherwise.

    docker/run.sh scripts/teleop_a3u_real.py --ip 10.194.4.42 --dry-run   # nothing is sent
    docker/run.sh scripts/teleop_a3u_real.py --ip 10.194.4.42             # arms, 0.5 rad/s
    docker/run.sh scripts/teleop_a3u_real.py --ip 10.194.4.42 --hands     # + hands (verified map)
    docker/run.sh scripts/teleop_a3u_real.py --fake                       # against fake_robot

The AVP shows the robot's measured pose (--dry-run: the command). Start like in the sim: hold
both hands in front of you, still; after the countdown the robot follows.
Keys (terminal): Space pause/resume (robot holds), q quit (robot holds, then publishing stops),
e software e-stop. Keep the hardware e-stop in reach.
"""

import argparse

from agibot_teleop.app import RunOptions, add_teleop_args, run_teleop
from agibot_teleop.real.agibot_rpc import AgiBotRpc
from agibot_teleop.real.o10hand import DEFAULT_CONFIG, O10HandMap
from agibot_teleop.real.ros2_backend import A3URos2Backend
from agibot_teleop.safety import SafetyConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_teleop_args(parser, max_joint_vel=0.5)
    parser.add_argument("--dry-run", action="store_true", help="run everything but publish no commands")
    parser.add_argument("--hands", action="store_true", help="also command the hands (needs a verified hand map)")
    parser.add_argument("--hand-map", default=str(DEFAULT_CONFIG), help="O10 hand map (TOML)")
    parser.add_argument("--force-hands", action="store_true", help="command the hands even if the map is not verified")
    parser.add_argument("--fake", action="store_true", help="talk to scripts' fake robot (RPC on 127.0.0.1)")
    args = parser.parse_args()

    hand_map = O10HandMap.load(args.hand_map)
    if args.hands and not (hand_map.verified or args.force_hands):
        parser.error(f"{args.hand_map} is not verified yet (see scripts/real/a3u_joint_test.py --hand); "
                     "use --force-hands only if you know the mapping is right")
    rpc = AgiBotRpc("127.0.0.1", "127.0.0.1") if args.fake else AgiBotRpc()
    backend = A3URos2Backend(
        safety=SafetyConfig(arm_max_vel=args.max_joint_vel),
        hand_map=hand_map,
        command_hands=args.hands,
        publish=not args.dry_run,
        require_motion=not args.dry_run,
        rpc=rpc,
        display="command" if args.dry_run else "measured",
    )
    print(f"Connected. dry-run={args.dry_run} hands={args.hands} arm speed limit={args.max_joint_vel} rad/s")
    run_teleop(backend, RunOptions.from_args(args, extra_keys={ord("e"): backend.estop}))


if __name__ == "__main__":
    main()
