"""Vision Pro hands -> A3 Ultra arm + hand joint targets (backend independent).

Mapping
-------
* Frame alignment: at engagement the user's forward direction is taken from the head to the
  midpoint of the wrists (projected to the floor) and rotated onto the robot's +x axis.
* Palm position: relative ("clutched"). Each side is anchored when it is (re-)acquired;
  afterwards the robot palm moves by ``position_scale`` times the human palm displacement.
* Palm orientation: absolute in the aligned frame (the robot palm faces where the human palm
  faces), possible because both palm frames are built from the same hand keypoints.
* Fingers: keypoint retargeting (``HandRetargeter``).
* Soft start: after (re-)anchoring, palm orientation and finger targets are blended from the
  robot's current state to the mapped targets over ``ramp_time``.
* Tracking loss of a side: that arm and hand hold their last targets; the side is re-anchored
  when tracking returns.

State machine: WAITING (both hands needed) -> COUNTDOWN (``engage_countdown`` s, hands in
the start pose) -> ENGAGED. ``pause()`` / ``resume()`` (clutch) at any time.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agibot_teleop import a3u
from agibot_teleop.human import HumanFrame
from agibot_teleop.retarget.arm import ArmIK, ArmIKConfig
from agibot_teleop.retarget.hand import HandRetargetConfig, HandRetargeter


class State(enum.Enum):
    WAITING = "waiting for both hands"
    COUNTDOWN = "hold still: engaging"
    ENGAGED = "engaged"
    PAUSED = "paused"


@dataclass
class TeleopConfig:
    position_scale: float = 1.0
    engage_countdown: float = 3.0   # [s] both hands tracked before engaging
    ramp_time: float = 1.5          # [s] soft start after (re-)anchoring
    smoothing: float = 0.5          # low-pass on palm targets per update (0 = off, ->1 = slow)
    arm: ArmIKConfig = field(default_factory=ArmIKConfig)
    hand: HandRetargetConfig = field(default_factory=HandRetargetConfig)


@dataclass
class Command:
    arm: dict[str, np.ndarray]           # 7 joint targets per side (a3u.ARM_JOINTS order)
    hand: dict[str, np.ndarray]          # 10 joint targets per side (a3u.HAND_JOINTS order)
    state: State
    palm_targets: dict[str, np.ndarray]  # (4, 4) palm targets in the robot frame (for display)
    countdown: float | None = None       # seconds left while in COUNTDOWN


@dataclass
class _Anchor:
    human_pos: np.ndarray    # human palm position (aligned frame) at anchoring
    robot_palm: np.ndarray   # robot palm pose at anchoring
    hand_q: np.ndarray       # robot hand joints at anchoring
    time: float


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def slerp(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    delta = Rotation.from_matrix(R0.T @ R1).as_rotvec()
    return R0 @ Rotation.from_rotvec(alpha * delta).as_matrix()


def user_yaw(frame: HumanFrame) -> float:
    """Heading of the user in the AVP world: head -> midpoint of both wrists, on the floor plane."""
    wrists = [frame.hands[s].palm_pose_world()[:3, 3] for s in a3u.SIDES if s in frame.hands]
    forward = np.mean(wrists, axis=0) - frame.head[:3, 3]
    return float(np.arctan2(forward[1], forward[0]))


class A3UTeleop:
    def __init__(self, scene_xml: Path = a3u.TELEOP_SCENE, cfg: TeleopConfig | None = None):
        self.cfg = cfg or TeleopConfig()
        self.arm_ik = ArmIK(scene_xml, self.cfg.arm)
        hand_model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.hands = {s: HandRetargeter(hand_model, s, self.cfg.hand) for s in a3u.SIDES}
        self.state = State.WAITING
        self._yaw = 0.0
        self._t_countdown = 0.0
        self._anchors: dict[str, _Anchor] = {}
        self._targets: dict[str, np.ndarray] = {}
        self._hand_cmd = {s: np.zeros(10) for s in a3u.SIDES}
        self.reset()

    # -- control ---------------------------------------------------------------

    def reset(self, q_arm: dict[str, np.ndarray] | None = None, q_hand: dict[str, np.ndarray] | None = None) -> None:
        """Synchronise with the robot's measured joints and wait for the user."""
        self.arm_ik.reset(q_arm)
        for s in a3u.SIDES:
            q = np.zeros(10) if q_hand is None else np.asarray(q_hand[s], float)
            self.hands[s].reset(q)
            self._hand_cmd[s] = self.hands[s].q.copy()
        self._targets = {s: self.arm_ik.palm_pose(s) for s in a3u.SIDES}
        self._anchors.clear()
        self.state = State.WAITING

    def pause(self) -> None:
        self.state = State.PAUSED
        self._anchors.clear()

    def resume(self) -> None:
        if self.state == State.PAUSED:
            self.state = State.WAITING

    def toggle_pause(self) -> None:
        self.resume() if self.state == State.PAUSED else self.pause()

    # -- update ----------------------------------------------------------------

    def update(self, frame: HumanFrame | None, now: float, dt: float) -> Command:
        both = frame is not None and all(s in frame.hands for s in a3u.SIDES)

        if self.state == State.WAITING and both:
            self.state = State.COUNTDOWN
            self._t_countdown = now
        if self.state == State.COUNTDOWN:
            if not both:
                self.state = State.WAITING
            elif now - self._t_countdown >= self.cfg.engage_countdown:
                self._yaw = user_yaw(frame)
                self._anchors.clear()
                self.state = State.ENGAGED
            else:
                return self._hold(countdown=self.cfg.engage_countdown - (now - self._t_countdown))
        if self.state != State.ENGAGED:
            return self._hold()

        R_align = rot_z(-self._yaw)  # AVP world -> robot frame (rotation only, motion is relative)
        targets = {}
        for s in a3u.SIDES:
            hand = frame.hands.get(s) if frame is not None else None
            if hand is None:
                self._anchors.pop(s, None)  # re-anchor when tracking returns
                continue
            palm = hand.palm_pose_world()
            h_pos = R_align @ palm[:3, 3]
            h_rot = R_align @ palm[:3, :3]
            if s not in self._anchors:
                self._anchors[s] = _Anchor(h_pos, self.arm_ik.palm_pose(s), self._hand_cmd[s].copy(), now)
                self._targets[s] = self._anchors[s].robot_palm.copy()
            a = self._anchors[s]
            alpha = float(np.clip((now - a.time) / self.cfg.ramp_time, 0.0, 1.0)) if self.cfg.ramp_time > 0 else 1.0

            goal = np.eye(4)
            goal[:3, 3] = a.robot_palm[:3, 3] + self.cfg.position_scale * (h_pos - a.human_pos)
            goal[:3, :3] = slerp(a.robot_palm[:3, :3], h_rot, alpha)
            # low-pass
            k = 1.0 - self.cfg.smoothing
            prev = self._targets[s]
            filt = np.eye(4)
            filt[:3, 3] = prev[:3, 3] + k * (goal[:3, 3] - prev[:3, 3])
            filt[:3, :3] = slerp(prev[:3, :3], goal[:3, :3], k)
            self._targets[s] = targets[s] = filt

            q_hand = self.hands[s].solve(hand)
            self._hand_cmd[s] = (1 - alpha) * a.hand_q + alpha * q_hand

        arm = self.arm_ik.solve(targets, dt)
        return Command(arm=arm, hand={s: q.copy() for s, q in self._hand_cmd.items()}, state=self.state,
                       palm_targets={s: T.copy() for s, T in self._targets.items()})

    def _hold(self, countdown: float | None = None) -> Command:
        return Command(
            arm={s: self.arm_ik.arm_q(s) for s in a3u.SIDES},
            hand={s: q.copy() for s, q in self._hand_cmd.items()},
            state=self.state,
            palm_targets={s: T.copy() for s, T in self._targets.items()},
            countdown=countdown,
        )
