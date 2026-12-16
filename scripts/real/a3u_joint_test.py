"""Bring-up step 4: move ONE joint by a small sine around its current position and log it.

The robot must be in MOTION (standing, gantry as backup, motion_player stopped). All other
joints hold their measured position. The amplitude ramps in and out over 2 s.

    docker/run.sh scripts/real/a3u_joint_test.py --joint left_wrist_yaw_joint            # +-0.1 rad, 0.2 Hz
    docker/run.sh scripts/real/a3u_joint_test.py --joint left_elbow_joint --amplitude 0.2
    docker/run.sh scripts/real/a3u_joint_test.py --hand-joint L_index_pip_joint --force-hands
    docker/run.sh scripts/real/a3u_joint_test.py --joint left_wrist_yaw_joint --fake

Writes logs/joint_test_<joint>_<time>.csv (t, target, command, measured) and prints the
tracking lag / error. For hand joints: check that the robot finger that moves is the one named,
that "positive" closes it, and set open/closed in config/o10hand.toml accordingly.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from agibot_teleop import a3u
from agibot_teleop.real.agibot_rpc import AgiBotRpc
from agibot_teleop.real.o10hand import DEFAULT_CONFIG, O10HandMap
from agibot_teleop.real.ros2_backend import A3URos2Backend
from agibot_teleop.safety import SafetyConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--joint", choices=[j for s in a3u.SIDES for j in a3u.ARM_JOINTS[s]])
    target.add_argument("--hand-joint", choices=[j for s in a3u.SIDES for j in a3u.HAND_JOINTS[s]])
    parser.add_argument("--amplitude", type=float, default=0.1, help="[rad], max 0.5")
    parser.add_argument("--frequency", type=float, default=0.2, help="[Hz], max 1")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--max-joint-vel", type=float, default=0.5)
    parser.add_argument("--force-hands", action="store_true", help="allow hand commands with an unverified map")
    parser.add_argument("--fake", action="store_true", help="fake_robot (RPC on 127.0.0.1)")
    args = parser.parse_args()
    if not 0 < args.amplitude <= 0.5 or not 0 < args.frequency <= 1.0:
        parser.error("amplitude must be in (0, 0.5] rad and frequency in (0, 1] Hz")

    hand_map = O10HandMap.load(DEFAULT_CONFIG)
    is_hand = args.hand_joint is not None
    if is_hand and not (hand_map.verified or args.force_hands):
        parser.error("the hand map is not verified: pass --force-hands to test single hand joints")
    joint = args.hand_joint or args.joint
    side = next(s for s in a3u.SIDES if joint in (*a3u.ARM_JOINTS[s], *a3u.HAND_JOINTS[s]))
    group = a3u.HAND_JOINTS[side] if is_hand else a3u.ARM_JOINTS[side]
    k = group.index(joint)

    backend = A3URos2Backend(
        safety=SafetyConfig(arm_max_vel=args.max_joint_vel),
        hand_map=hand_map, command_hands=is_hand,
        rpc=AgiBotRpc("127.0.0.1", "127.0.0.1") if args.fake else AgiBotRpc(),
    )
    try:
        t_wait = time.monotonic()
        while not backend.ready()[0]:
            if time.monotonic() - t_wait > 10.0:
                raise SystemExit(f"robot not ready: {backend.ready()[1]}")
            time.sleep(0.1)
        base = {s: backend.arm_positions(s) for s in a3u.SIDES}
        hand_base = {s: backend.hand_positions(s) for s in a3u.SIDES}
        q0 = (hand_base if is_hand else base)[side][k]
        duration = args.cycles / args.frequency
        ramp = 2.0
        print(f"Moving {joint} around {q0:.3f} rad by +-{args.amplitude} rad at {args.frequency} Hz "
              f"for {duration:.0f} s. Ctrl+C stops (robot holds).")
        log_dir = Path(__file__).resolve().parents[2] / "logs"
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"joint_test_{joint}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        rows = []
        t0 = time.monotonic()
        while (t := time.monotonic() - t0) < duration + 2 * ramp:
            ok, why = backend.ready()
            if not ok:
                print(f"stopped: robot not ready ({why})")
                break
            envelope = np.clip(min(t, duration + 2 * ramp - t) / ramp, 0.0, 1.0)
            q_t = q0 + envelope * args.amplitude * np.sin(2 * np.pi * args.frequency * max(t - ramp, 0.0))
            for s in a3u.SIDES:  # everything else holds
                backend.set_arm_targets(s, base[s])
                if is_hand:
                    backend.set_hand_targets(s, hand_base[s])
            q_group = (hand_base if is_hand else base)[side].copy()
            q_group[k] = q_t
            (backend.set_hand_targets if is_hand else backend.set_arm_targets)(side, q_group)
            cmd = backend.commanded()
            meas = (backend.hand_positions if is_hand else backend.arm_positions)(side)[k]
            if cmd is not None:
                c = (cmd[1] if is_hand else cmd[0])[side][k]
                rows.append((t, q_t, c, meas))
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
    if rows:
        with log_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "target", "command", "measured"])
            w.writerows(rows)
        R = np.array(rows)
        err = np.abs(R[:, 2] - R[:, 3])
        # lag: shift of the measured signal that best matches the command
        lags = np.arange(0, 50)
        sse = [np.sum((R[: len(R) - L, 2] - R[L:, 3]) ** 2) for L in lags]
        print(f"wrote {log_path}\n  |command - measured|: median {np.median(err):.4f} rad, max {err.max():.4f} rad; "
              f"lag ~{lags[int(np.argmin(sse))] * 10} ms; measured range {R[:, 3].min():.3f} .. {R[:, 3].max():.3f}")


if __name__ == "__main__":
    main()
