"""Vision Pro hands -> A3 Ultra arm + hand joint targets (backend independent).

Mapping
-------
* Frame alignment, either
  - fixed (``set_world_from_robot``): a known robot-frame -> AVP-world transform, e.g. the
    placement of the sim scene in the headset (see ``SceneAligner``), or
  - from the user: at engagement the user's forward direction (head -> midpoint of the wrists,
    on the floor plane) is rotated onto the robot's +x axis.
* Palm position, ``mapping``:
  - "absolute" (needs a fixed alignment): the robot palm goes to the human palm expressed in
    the robot frame, so with the scene placed by ``SceneAligner`` the robot hands lie on the
    user's hands in the headset.
  - "relative" ("clutched"): each side is anchored when it is (re-)acquired; afterwards the
    robot palm moves by ``position_scale`` times the human palm displacement.
* Palm orientation: absolute in the aligned frame (the robot palm faces where the human palm
  faces), possible because both palm frames are built from the same hand keypoints.
* Fingers: keypoint retargeting (``HandRetargeter``).
* Soft start: after (re-)anchoring, palm orientation, finger targets and (absolute mapping)
  palm position are blended from the robot's current state to the mapped targets over
  ``ramp_time``.
* Tracking loss of a side: that arm and hand hold their last targets; the side is re-anchored
  when tracking returns.

State machine: WAITING (both hands needed) -> COUNTDOWN (``engage_countdown`` s, hands in
the start pose) -> ENGAGED. ``pause()`` / ``resume()`` (clutch) at any time.
"""

from __future__ import annotations

import collections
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
    smoothing: float = 0.2          # low-pass on palm targets per update (0 = off, ->1 = slow)
    mapping: str = "relative"       # "relative" (clutched) or "absolute" (needs a fixed alignment)
    # Palm targets are clamped to this box in the robot frame [m] (min xyz, max xyz): in front of
    # the torso, around the arms' reach. A guard against tracking glitches / a misplaced scene.
    workspace: tuple[tuple[float, float, float], tuple[float, float, float]] | None = (
        (-0.05, -0.8, 0.6), (0.85, 0.8, 1.9))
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


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (log map). Plain numpy: scipy's Rotation costs
    ~0.1 ms per conversion, which adds up at 100 Hz."""
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    cos = np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-6:
        return w / 2.0
    if angle > np.pi - 1e-4:  # near 180 deg the antisymmetric part vanishes
        return Rotation.from_matrix(R).as_rotvec()
    return w * (angle / (2.0 * np.sin(angle)))


def _rotmat(v: np.ndarray) -> np.ndarray:
    """Rotation vector -> matrix (Rodrigues)."""
    angle = np.sqrt(v @ v)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = v / angle
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def slerp(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    return R0 @ _rotmat(alpha * _rotvec(R0.T @ R1))


def user_yaw(frame: HumanFrame) -> float:
    """Heading of the user in the AVP world: head -> midpoint of both wrists, on the floor plane."""
    wrists = [frame.hands[s].palm_pose_world()[:3, 3] for s in a3u.SIDES if s in frame.hands]
    forward = np.mean(wrists, axis=0) - frame.head[:3, 3]
    return float(np.arctan2(forward[1], forward[0]))


def pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def yaw_placement(T: np.ndarray) -> list[float]:
    """[x, y, z, yaw_deg] (avp_stream ``relative_to``) of a z-rotation + translation."""
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))]


class SceneAligner:
    """Places the robot frame in the AVP world so the robot overlays the user.

    Waits until both hands are tracked and held still for ``hold_time`` s, then returns the
    transform AVP world <- robot frame: a rotation about the vertical axis so the robot faces
    where the user faces, and a translation that puts the midpoint of the robot's palms (given,
    robot frame) on the midpoint of the user's palms.

    With ``floor_z`` set (default 0: the AVP world origin is on the floor) only the horizontal
    position comes from the hands and the robot's floor is put at that height, so the robot
    keeps its real size next to the user instead of being lifted or sunk to match where the
    hands happen to be held.
    """

    def __init__(self, robot_palms: dict[str, np.ndarray], hold_time: float = 1.0, tolerance: float = 0.03,
                 floor_z: float | None = 0.0):
        self.robot_mid = np.mean([robot_palms[s][:3, 3] for s in a3u.SIDES], axis=0)
        self.hold_time = hold_time
        self.tolerance = tolerance
        self.floor_z = floor_z
        self._window: collections.deque = collections.deque()

    def update(self, frame: HumanFrame | None, now: float) -> np.ndarray | None:
        if frame is None or not all(s in frame.hands for s in a3u.SIDES):
            self._window.clear()
            return None
        mid = np.mean([frame.hands[s].palm_pose_world()[:3, 3] for s in a3u.SIDES], axis=0)
        self._window.append((now, mid, user_yaw(frame)))
        while self._window and now - self._window[0][0] > self.hold_time:
            self._window.popleft()
        if now - self._window[0][0] < 0.9 * self.hold_time:
            return None
        mids = np.array([m for _, m, _ in self._window])
        yaws = np.unwrap([y for _, _, y in self._window])
        if np.ptp(mids, axis=0).max() > self.tolerance or np.ptp(yaws) > np.radians(10):
            return None  # not still yet
        R = rot_z(float(np.mean(yaws)))
        p = mids.mean(axis=0) - R @ self.robot_mid
        if self.floor_z is not None:
            p[2] = self.floor_z
        return pose(R, p)


class A3UTeleop:
    def __init__(self, scene_xml: Path = a3u.TELEOP_SCENE, cfg: TeleopConfig | None = None):
        self.cfg = cfg or TeleopConfig()
        self.arm_ik = ArmIK(scene_xml, self.cfg.arm)
        hand_model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.hands = {s: HandRetargeter(hand_model, s, self.cfg.hand) for s in a3u.SIDES}
        self.state = State.WAITING
        self._yaw = 0.0
        self._world_from_robot: np.ndarray | None = None
        self._t_countdown = 0.0
        self._anchors: dict[str, _Anchor] = {}
        self._targets: dict[str, np.ndarray] = {}
        self._hand_cmd = {s: np.zeros(10) for s in a3u.SIDES}
        self._q_hand = {s: np.zeros(10) for s in a3u.SIDES}
        self._last_keypoints: dict[str, np.ndarray] = {}
        self.reset()

    # -- control ---------------------------------------------------------------

    def reset(self, q_arm: dict[str, np.ndarray] | None = None, q_hand: dict[str, np.ndarray] | None = None) -> None:
        """Synchronise with the robot's measured joints and wait for the user."""
        self.arm_ik.reset(q_arm)
        for s in a3u.SIDES:
            q = np.zeros(10) if q_hand is None else np.asarray(q_hand[s], float)
            self.hands[s].reset(q)
            self._hand_cmd[s] = self.hands[s].q.copy()
            self._q_hand[s] = self.hands[s].q.copy()
        self._last_keypoints.clear()
        self._targets = {s: self.arm_ik.palm_pose(s) for s in a3u.SIDES}
        self._anchors.clear()
        self.state = State.WAITING

    def set_world_from_robot(self, T: np.ndarray | None) -> None:
        """Fix the robot-frame -> AVP-world transform (None: estimate the heading at engagement)."""
        self._world_from_robot = None if T is None else np.asarray(T, float).copy()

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
                if self.cfg.mapping == "absolute" and self._world_from_robot is None:
                    raise RuntimeError('mapping="absolute" needs set_world_from_robot() before engaging')
                self._anchors.clear()
                self.state = State.ENGAGED
            else:
                return self._hold(countdown=self.cfg.engage_countdown - (now - self._t_countdown))
        if self.state != State.ENGAGED:
            return self._hold()

        if self._world_from_robot is not None:
            robot_from_world = np.linalg.inv(self._world_from_robot)
        else:  # rotation only: with relative mapping only motion matters
            robot_from_world = pose(rot_z(-self._yaw), np.zeros(3))
        absolute = self.cfg.mapping == "absolute"
        targets = {}
        for s in a3u.SIDES:
            hand = frame.hands.get(s) if frame is not None else None
            if hand is None:
                self._anchors.pop(s, None)  # re-anchor when tracking returns
                continue
            palm = robot_from_world @ hand.palm_pose_world()
            h_pos, h_rot = palm[:3, 3], palm[:3, :3]
            if s not in self._anchors:
                self._anchors[s] = _Anchor(h_pos, self.arm_ik.palm_pose(s), self._hand_cmd[s].copy(), now)
                self._targets[s] = self._anchors[s].robot_palm.copy()
            a = self._anchors[s]
            alpha = float(np.clip((now - a.time) / self.cfg.ramp_time, 0.0, 1.0)) if self.cfg.ramp_time > 0 else 1.0

            goal = np.eye(4)
            if absolute:
                goal[:3, 3] = a.robot_palm[:3, 3] + alpha * (h_pos - a.robot_palm[:3, 3])
            else:
                goal[:3, 3] = a.robot_palm[:3, 3] + self.cfg.position_scale * (h_pos - a.human_pos)
            goal[:3, :3] = slerp(a.robot_palm[:3, :3], h_rot, alpha)
            if self.cfg.workspace is not None:
                goal[:3, 3] = np.clip(goal[:3, 3], *self.cfg.workspace)
            # low-pass
            k = 1.0 - self.cfg.smoothing
            prev = self._targets[s]
            filt = np.eye(4)
            filt[:3, 3] = prev[:3, 3] + k * (goal[:3, 3] - prev[:3, 3])
            filt[:3, :3] = slerp(prev[:3, :3], goal[:3, :3], k)
            self._targets[s] = targets[s] = filt

            # Only re-solve the hand for new tracking data (the AVP streams at ~90 Hz, the
            # control loop runs at 100 Hz and repeats frames when catching up).
            last = self._last_keypoints.get(s)
            if last is None or not np.array_equal(last, hand.keypoints):
                self._q_hand[s] = self.hands[s].solve(hand)
                self._last_keypoints[s] = hand.keypoints.copy()
            self._hand_cmd[s] = (1 - alpha) * a.hand_q + alpha * self._q_hand[s]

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
