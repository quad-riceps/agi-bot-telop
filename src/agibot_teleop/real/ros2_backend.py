"""Real AgiBot A3 Ultra over ROS 2 (AimDK v3.3 topics), as a ``RobotBackend``.

Topics (sensor_msgs/JointState, QoS best effort / keep last 10, as on the robot):
* ``/motion/control/arm_joint_state``  -> measured arm joints (14, by name)
* ``/motion/control/arm_joint_command`` <- arm targets [rad], 14 joints in a fixed order, 100 Hz,
  gaps <= 30 ms, <= 4 rad/s; only accepted in the MOTION action with motion_player stopped
* ``/motion/control/hand_joint_state`` / ``hand_joint_command``: O10 hands, see ``o10hand.py``

A 100 Hz ROS timer publishes the *filtered* command (``safety.JointCommandFilter``: joint limits
with margin, speed limit), independent of the teleop loop's timing. The teleop only sets targets.

Publishing rules:
* Only while the robot is in MOTION (``GetAction``, polled every 5 s per AgiBot's rate rules) -
  unless ``require_motion=False`` (fake robot / tests). Outside MOTION nothing is published and
  the command restarts from the measured pose once MOTION is back.
* Robot state older than ``state_timeout`` -> ``ready()`` is false (no new targets); the last
  command is still held for ``state_grace`` s, then publishing stops.
* No fresh target from the teleop (paused, tracking lost, ...) -> the command holds still.
* ``publish=False`` (dry run): everything runs, nothing is sent.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from agibot_teleop import a3u
from agibot_teleop.backend import KinematicTwin
from agibot_teleop.real.agibot_rpc import AgiBotRpc, is_motion_action
from agibot_teleop.real.o10hand import O10HandMap
from agibot_teleop.safety import JointCommandFilter, SafetyConfig

ARM_STATE_TOPIC = "/motion/control/arm_joint_state"
ARM_COMMAND_TOPIC = "/motion/control/arm_joint_command"
HAND_STATE_TOPIC = "/motion/control/hand_joint_state"
HAND_COMMAND_TOPIC = "/motion/control/hand_joint_command"
# Order required by /motion/control/arm_joint_command: left arm, then right arm.
ARM_COMMAND_JOINTS = [*a3u.ARM_JOINTS["left"], *a3u.ARM_JOINTS["right"]]


def best_effort_qos():
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)


class ModePoller:
    """Polls the motion-control action in the background (AgiBot: status polling <= 0.2 Hz)."""

    def __init__(self, rpc: AgiBotRpc, period: float = 5.0):
        self.rpc, self.period = rpc, period
        self.action: str | None = None
        self.error: str | None = "not polled yet"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.action, self.error = self.rpc.get_action(), None
            except Exception as e:  # noqa: BLE001 - any failure means "unknown mode"
                self.action, self.error = None, f"GetAction failed: {e}"
            self._stop.wait(self.period)

    def is_motion(self) -> tuple[bool, str]:
        if self.error:
            return False, self.error
        if not is_motion_action(self.action):
            return False, f"robot action is {self.action} (switch it to MOTION and stop motion_player)"
        return True, ""

    def close(self) -> None:
        self._stop.set()


class A3URos2Backend:
    def __init__(
        self,
        xml_path: Path = a3u.REAL_SCENE,
        safety: SafetyConfig | None = None,
        hand_map: O10HandMap | None = None,
        command_hands: bool = False,
        publish: bool = True,
        require_motion: bool = True,
        rpc: AgiBotRpc | None = None,
        display: str = "measured",  # twin shows the "measured" robot or the "command"
        state_timeout: float = 0.1,
        state_grace: float = 0.5,
        rate_hz: float = 100.0,
        wait_for_state: float = 5.0,
        mode_poll_period: float = 5.0,  # AgiBot: status polling <= 0.2 Hz
    ):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState

        self._JointState = JointState
        self.safety = safety or SafetyConfig()
        self.publish, self.display = publish, display
        self.state_timeout, self.state_grace = state_timeout, state_grace
        self.dt = 1.0 / rate_hz
        self.hand_map = hand_map
        if command_hands and (hand_map is None):
            raise ValueError("command_hands needs a hand map")
        self.command_hands = command_hands

        self.twin = KinematicTwin(xml_path)
        self.xml_path = self.twin.xml_path
        m = self.twin.model
        cfg = self.safety

        def limits(names):
            return m.jnt_range[[m.joint(n).id for n in names]].T

        self._arm_filter = {s: JointCommandFilter(*limits(a3u.ARM_JOINTS[s]), cfg.arm_max_vel, cfg.limit_margin,
                                                  cfg.target_timeout) for s in a3u.SIDES}
        self._hand_filter = {s: JointCommandFilter(*limits(a3u.HAND_JOINTS[s]), cfg.hand_max_vel, cfg.limit_margin,
                                                   cfg.target_timeout) for s in a3u.SIDES}
        self._lock = threading.Lock()
        self._arm_meas: dict[str, np.ndarray] = {}
        self._hand_meas: dict[str, np.ndarray] = {}
        self._arm_time = self._hand_time = -np.inf
        self._hand_raw: np.ndarray | None = None
        self._active = False         # publishing (command synced to the measured state)
        self._estopped = False
        self._closed = False
        self.published = 0           # number of arm commands sent (diagnostics)

        self._rpc = rpc or AgiBotRpc()
        self._mode = ModePoller(self._rpc, mode_poll_period) if require_motion else None

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("avp_a3u_teleop")
        qos = best_effort_qos()
        self.node.create_subscription(JointState, ARM_STATE_TOPIC, self._on_arm_state, qos)
        self._arm_pub = self.node.create_publisher(JointState, ARM_COMMAND_TOPIC, qos)
        if hand_map is not None:
            self.node.create_subscription(JointState, HAND_STATE_TOPIC, self._on_hand_state, qos)
            self._hand_pub = self.node.create_publisher(JointState, HAND_COMMAND_TOPIC, qos)
        self.node.create_timer(self.dt, self._tick)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._spin = threading.Thread(target=self._spin_executor, daemon=True)
        self._spin.start()

        t0 = time.monotonic()
        while not self._arm_meas and time.monotonic() - t0 < wait_for_state:
            time.sleep(0.02)
        if not self._arm_meas:
            self.close()
            raise TimeoutError(f"no {ARM_STATE_TOPIC} within {wait_for_state:.0f} s - check the network / ROS 2 env "
                               "(ROS_DOMAIN_ID, ROS_DISCOVERY_SERVER, ROS_SUPER_CLIENT)")
        if hand_map is not None and not self._hand_meas:
            t0 = time.monotonic()
            while not self._hand_meas and time.monotonic() - t0 < 1.0:
                time.sleep(0.02)
        self._update_twin()

    def _spin_executor(self) -> None:
        try:
            self._executor.spin()
        except Exception:  # noqa: BLE001 - shutdown (Ctrl+C / SIGTERM / close())
            pass

    # -- ROS callbacks (executor thread) -------------------------------------------

    def _on_arm_state(self, msg) -> None:
        lookup = dict(zip(msg.name, msg.position))
        try:
            arm = {s: np.array([lookup[n] for n in a3u.ARM_JOINTS[s]]) for s in a3u.SIDES}
        except KeyError as e:
            self.node.get_logger().error(f"arm_joint_state lacks joint {e}", throttle_duration_sec=5.0)
            return
        with self._lock:
            self._arm_meas, self._arm_time = arm, time.monotonic()

    def _on_hand_state(self, msg) -> None:
        try:
            hand = self.hand_map.state_to_model(list(msg.name), np.array(msg.position))
        except (KeyError, ValueError) as e:
            self.node.get_logger().error(f"hand_joint_state: {e}", throttle_duration_sec=5.0)
            return
        with self._lock:
            self._hand_meas, self._hand_time = hand, time.monotonic()
            self._hand_raw = np.array(msg.position)

    def _tick(self) -> None:
        """100 Hz: publish the filtered command (or nothing, see module docstring)."""
        now = time.monotonic()
        with self._lock:
            mode_ok = self._mode is None or self._mode.is_motion()[0]
            state_age = now - self._arm_time
            if self._closed or self._estopped or not mode_ok or state_age > self.state_grace:
                self._active = False
                return
            if not self._active:  # (re)start from where the robot is
                for s in a3u.SIDES:
                    self._arm_filter[s].sync(self._arm_meas[s])
                    if self._hand_meas:
                        self._hand_filter[s].sync(self._hand_meas[s])
                self._active = True
            arm = {s: self._arm_filter[s].step(self.dt, now) for s in a3u.SIDES}
            hand = ({s: self._hand_filter[s].step(self.dt, now) for s in a3u.SIDES}
                    if self._hand_meas else None)
        if not self.publish:
            return
        stamp = self.node.get_clock().now().to_msg()
        msg = self._JointState()
        msg.header.stamp = stamp
        msg.name = list(ARM_COMMAND_JOINTS)
        msg.position = [float(x) for x in np.concatenate([arm["left"], arm["right"]])]
        msg.velocity = [0.0] * len(ARM_COMMAND_JOINTS)
        msg.effort = [0.0] * len(ARM_COMMAND_JOINTS)
        self._arm_pub.publish(msg)
        self.published += 1
        if self.command_hands and hand is not None:
            hmsg = self._JointState()
            hmsg.header.stamp = stamp
            hmsg.header.frame_id = self.hand_map.frame_id
            hmsg.name = self.hand_map.names
            hmsg.position = [float(x) for x in self.hand_map.to_command(hand)]
            self._hand_pub.publish(hmsg)

    # -- RobotBackend ----------------------------------------------------------------

    @property
    def display_model(self):
        return self.twin.model

    @property
    def display_data(self):
        return self.twin.data

    def arm_positions(self, side: str) -> np.ndarray:
        with self._lock:
            return self._arm_meas[side].copy()

    def hand_positions(self, side: str) -> np.ndarray:
        with self._lock:
            if self._hand_meas:
                return self._hand_meas[side].copy()
        return self.twin.data.qpos[self.twin._hand[side]].copy()  # unknown: keep the twin's pose

    def ready(self) -> tuple[bool, str]:
        if self._estopped:
            return False, "software e-stop triggered (restart after clearing it on the robot)"
        age = time.monotonic() - self._arm_time
        if age > self.state_timeout:
            return False, f"no fresh {ARM_STATE_TOPIC} ({age * 1000:.0f} ms old)"
        if self.command_hands and time.monotonic() - self._hand_time > self.state_timeout:
            return False, f"no fresh {HAND_STATE_TOPIC}"
        if self._mode is not None:
            ok, why = self._mode.is_motion()
            if not ok:
                return False, why
        return True, ""

    def set_arm_targets(self, side: str, q: np.ndarray) -> None:
        with self._lock:
            self._arm_filter[side].set_target(q, time.monotonic())

    def set_hand_targets(self, side: str, q: np.ndarray) -> None:
        with self._lock:
            self._hand_filter[side].set_target(q, time.monotonic())

    def commanded(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
        """The command currently being held / sent (None while inactive)."""
        with self._lock:
            if not self._active:
                return None
            return ({s: self._arm_filter[s].command.copy() for s in a3u.SIDES},
                    {s: self._hand_filter[s].command.copy() for s in a3u.SIDES if self._hand_filter[s].command is not None})

    def advance(self, dt: float) -> None:
        self._update_twin()

    def _update_twin(self) -> None:
        cmd = self.commanded() if self.display == "command" else None
        if cmd is not None:
            self.twin.set(*cmd)
            return
        with self._lock:
            arm, hand = dict(self._arm_meas), dict(self._hand_meas)
        self.twin.set(arm, hand)

    def reset(self) -> bool:
        return False  # the real robot is not teleported

    def estop(self) -> None:
        """software e-stop"""
        with self._lock:
            self._estopped, self._active = True, False
        try:
            print("[E-STOP] software emergency stop:", self._rpc.software_estop())
        except Exception as e:  # noqa: BLE001
            print(f"[E-STOP] RPC failed: {e} - USE THE HARDWARE E-STOP")

    def close(self) -> None:
        with self._lock:
            self._closed, self._active = True, False
        if self._mode is not None:
            self._mode.close()
        try:
            self._executor.shutdown(timeout_sec=1.0)
            self.node.destroy_node()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass
