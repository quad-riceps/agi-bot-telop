"""Bring-up step 1 (read only): what does the robot publish? Sends nothing.

    docker/run.sh scripts/real/a3u_probe.py            # real robot
    docker/run.sh scripts/real/a3u_probe.py --fake     # fake_robot (RPC on 127.0.0.1)

Prints the AgiBot topics seen, the rates / joint names / ranges of the arm and hand state, the
motion-control action, and writes the hand joint names it found into a *draft* hand map
(config/o10hand.draft.toml) to review and copy over config/o10hand.toml.
"""

import argparse
import json
import time

import numpy as np

from agibot_teleop import a3u
from agibot_teleop.real.agibot_rpc import AgiBotRpc
from agibot_teleop.real.o10hand import DEFAULT_CONFIG, HandJoint, O10HandMap
from agibot_teleop.real.ros2_backend import ARM_STATE_TOPIC, HAND_STATE_TOPIC, best_effort_qos


class Recorder:
    def __init__(self):
        self.stamps, self.names, self.frame_id, self.positions = [], None, None, []

    def __call__(self, msg):
        self.stamps.append(time.monotonic())
        self.names, self.frame_id = list(msg.name), msg.header.frame_id
        self.positions.append(np.array(msg.position))

    def report(self, topic: str) -> None:
        if not self.stamps:
            print(f"\n{topic}: NO MESSAGES")
            return
        rate = (len(self.stamps) - 1) / max(self.stamps[-1] - self.stamps[0], 1e-9)
        P = np.array(self.positions)
        print(f"\n{topic}: {len(self.stamps)} msgs, {rate:.1f} Hz, frame_id={self.frame_id!r}, "
              f"{P.shape[1]} positions, {len(self.names)} names")
        for i in range(P.shape[1]):
            name = self.names[i] if i < len(self.names) else "?"
            print(f"  [{i:2d}] {name:32s} min {P[:, i].min():9.3f}  max {P[:, i].max():9.3f}  last {P[-1, i]:9.3f}")


def main() -> None:
    import rclpy
    from sensor_msgs.msg import JointState

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("a3u_probe")
    arm, hand = Recorder(), Recorder()
    node.create_subscription(JointState, ARM_STATE_TOPIC, arm, best_effort_qos())
    node.create_subscription(JointState, HAND_STATE_TOPIC, hand, best_effort_qos())
    print(f"Listening for {args.seconds:.0f} s ...")
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        rclpy.spin_once(node, timeout_sec=0.05)

    topics = sorted(node.get_topic_names_and_types())
    interesting = [(n, t) for n, t in topics if n.startswith(("/motion", "/hal_state", "/hal/"))]
    print(f"\n{len(topics)} topics visible, AgiBot ones:")
    for n, t in interesting:
        print(f"  {n:70s} {', '.join(t)}")

    arm.report(ARM_STATE_TOPIC)
    if arm.names:
        missing = [j for s in a3u.SIDES for j in a3u.ARM_JOINTS[s] if j not in arm.names]
        print("  arm joint names match the model" if not missing else f"  MODEL JOINTS MISSING: {missing}")
    hand.report(HAND_STATE_TOPIC)

    rpc = AgiBotRpc("127.0.0.1", "127.0.0.1") if args.fake else AgiBotRpc()
    try:
        raw = rpc.get_action_raw()
        print(f"\nGetAction: {json.dumps(raw)[:400]}")
        print(f"  current action: {rpc.get_action()}")
    except Exception as e:  # noqa: BLE001
        print(f"\nGetAction FAILED: {e}")

    if hand.positions:
        current = O10HandMap.load(DEFAULT_CONFIG)
        n = len(hand.positions[-1])
        if n == len(current.joints):
            joints = [HandJoint(name, j.model, j.open, j.closed)
                      for name, j in zip(hand.names or [""] * n, current.joints)]
            draft = O10HandMap(joints, hand.frame_id or current.frame_id, current.command_max, current.state_max)
        else:
            print(f"\nhand state has {n} positions but the map has {len(current.joints)} joints: "
                  "extend config/o10hand.toml by hand (unmapped robot joints get model = \"\")")
            draft = None
        if draft is not None:
            out = DEFAULT_CONFIG.with_name("o10hand.draft.toml")
            out.write_text(draft.to_toml())
            print(f"\nWrote {out} (robot names filled in, model order still GUESSED - verify each joint "
                  "with scripts/real/a3u_joint_test.py --hand-joint before copying it over o10hand.toml)")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
