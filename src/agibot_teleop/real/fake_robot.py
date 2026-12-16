"""A stand-in for the A3 Ultra's ROS 2 / RPC interface, to test the real-robot path without it.

    python -m agibot_teleop.real.fake_robot [--action MOTION] [--tau 0.05]

* publishes ``/motion/control/arm_joint_state`` (and hand state) at 100 Hz; the joints follow the
  last ``arm_joint_command`` / ``hand_joint_command`` with a first-order lag ``tau``
* counts command gaps > 30 ms (the real robot's documented maximum) while commands flow
* serves ``GetAction`` (and ``SetEmergencyCommand``) on 127.0.0.1 like the robot's JSON-RPC;
  switch the action at runtime by typing it (e.g. ``PASSIVE`` / ``MOTION``) + Enter
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from agibot_teleop.real.o10hand import O10HandMap
from agibot_teleop.real.ros2_backend import (ARM_COMMAND_JOINTS, ARM_COMMAND_TOPIC, ARM_STATE_TOPIC,
                                             HAND_COMMAND_TOPIC, HAND_STATE_TOPIC, best_effort_qos)

HOME_ARM = {s: np.zeros(7) for s in ("left", "right")}  # like the sim's home key: forearms forward


class FakeA3U:
    def __init__(self, action: str = "MOTION", tau: float = 0.05, rate: float = 100.0, hands: bool = True):
        import rclpy
        from sensor_msgs.msg import JointState

        self.JointState = JointState
        self.action = action
        self.tau, self.dt = tau, 1.0 / rate
        self.arm = np.concatenate([HOME_ARM["left"], HOME_ARM["right"]])
        self.arm_target = self.arm.copy()
        self.hand_map = O10HandMap.load() if hands else None
        n_hand = len(self.hand_map.joints) if hands else 0
        self.hand = np.zeros(n_hand)          # command units 0..command_max
        self.hand_target = self.hand.copy()
        self.last_cmd = None
        self.gaps = 0
        self.commands = 0
        self.estop = False
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("fake_a3u")
        qos = best_effort_qos()
        self.arm_pub = self.node.create_publisher(JointState, ARM_STATE_TOPIC, qos)
        self.node.create_subscription(JointState, ARM_COMMAND_TOPIC, self._on_arm_cmd, qos)
        if hands:
            self.hand_pub = self.node.create_publisher(JointState, HAND_STATE_TOPIC, qos)
            self.node.create_subscription(JointState, HAND_COMMAND_TOPIC, self._on_hand_cmd, qos)
        self.node.create_timer(self.dt, self._tick)

    def _on_arm_cmd(self, msg) -> None:
        now = time.monotonic()
        if self.last_cmd is not None and now - self.last_cmd > 0.03:
            self.gaps += 1
        self.last_cmd = now
        if self.action != "MOTION" or self.estop:
            return  # ignored, like the robot outside MOTION
        lookup = dict(zip(msg.name, msg.position))
        self.arm_target = np.array([lookup[n] for n in ARM_COMMAND_JOINTS])
        self.commands += 1

    def _on_hand_cmd(self, msg) -> None:
        if self.action == "MOTION" and not self.estop and len(msg.position) == len(self.hand):
            self.hand_target = np.array(msg.position)

    def _tick(self) -> None:
        a = min(1.0, self.dt / self.tau)
        self.arm += a * (self.arm_target - self.arm)
        self.hand += a * (self.hand_target - self.hand)
        msg = self.JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(ARM_COMMAND_JOINTS)
        msg.position = [float(x) for x in self.arm]
        msg.velocity = [0.0] * len(self.arm)
        msg.effort = [0.0] * len(self.arm)
        self.arm_pub.publish(msg)
        if self.hand_map is not None:
            hmsg = self.JointState()
            hmsg.header.stamp = msg.header.stamp
            hmsg.header.frame_id = self.hand_map.frame_id
            hmsg.name = self.hand_map.names
            hmsg.position = [float(x) for x in self.hand / self.hand_map.command_max * self.hand_map.state_max]
            self.hand_pub.publish(hmsg)

    # -- JSON-RPC -------------------------------------------------------------------

    def serve_rpc(self, host: str = "127.0.0.1") -> list[ThreadingHTTPServer]:
        robot = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                if self.path.endswith("/GetAction"):
                    body = {"header": {}, "current_action": robot.action, "status": "OK"}
                elif self.path.endswith("/SetEmergencyCommand"):
                    robot.estop = True
                    body = {"state": "CommonState_SUCCESS"}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        servers = [ThreadingHTTPServer((host, port), Handler) for port in (56322, 56422)]
        for s in servers:
            threading.Thread(target=s.serve_forever, daemon=True).start()
        return servers


def main() -> None:
    import rclpy

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--action", default="MOTION", help="initial motion-control action")
    parser.add_argument("--tau", type=float, default=0.05, help="joint response time constant [s]")
    parser.add_argument("--no-hands", action="store_true")
    args = parser.parse_args()
    robot = FakeA3U(args.action, args.tau, hands=not args.no_hands)
    robot.serve_rpc()
    def spin():
        try:
            rclpy.spin(robot.node)
        except Exception:  # noqa: BLE001 - ExternalShutdownException etc. on Ctrl+C / SIGTERM
            pass

    threading.Thread(target=spin, daemon=True).start()
    print(f"fake A3U up: action={robot.action}. Type an action name + Enter to switch, Ctrl+C to quit.")

    def report():
        while True:
            time.sleep(5.0)
            print(f"[fake] action={robot.action} commands={robot.commands} gaps>30ms={robot.gaps} "
                  f"estop={robot.estop} arm[0:4]={np.round(robot.arm[:4], 3)}")

    threading.Thread(target=report, daemon=True).start()
    try:
        for line in sys.stdin:
            if line.strip():
                robot.action = line.strip().upper()
                print(f"[fake] action -> {robot.action}")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
