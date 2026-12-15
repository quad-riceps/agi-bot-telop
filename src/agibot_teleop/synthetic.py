"""Synthetic Vision Pro input for testing the teleop pipeline without a headset.

A virtual user stands at ``origin`` (AVP world), facing ``yaw_deg``, holds both
hands in the robot's home pose (palms facing each other) and
* moves the palms on circles (radius ``radius``) in the vertical plane in front of them,
* tilts the wrists a little,
* opens and closes the hands (``grasp_period``) with a pinch-like thumb motion.

Finger keypoints are generated from the robot hand itself, so in steady state the robot
should reproduce the synthetic motion closely.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agibot_teleop import a3u
from agibot_teleop.human import HumanFrame, HumanHand
from agibot_teleop.retarget.robot_hand import robot_hand_keypoints
from agibot_teleop.teleop import rot_z


class SyntheticHuman:
    def __init__(self, model: mujoco.MjModel, yaw_deg: float = 90.0, radius: float = 0.08,
                 motion_period: float = 6.0, grasp_period: float = 4.0, start_delay: float = 0.0,
                 origin=(0.0, 0.0, 0.0)):
        self.model = model
        self.data = mujoco.MjData(model)
        self.yaw = np.radians(yaw_deg)
        self.radius = radius
        self.motion_period = motion_period
        self.grasp_period = grasp_period
        self.start_delay = start_delay
        self.origin = np.asarray(origin, float)

        mujoco.mj_resetData(model, self.data)
        mujoco.mj_forward(model, self.data)
        self.home_wrist = {}
        for s in a3u.SIDES:
            b = self.data.body(a3u.WRIST_BODY[s])
            T = np.eye(4)
            T[:3, :3] = b.xmat.reshape(3, 3)
            T[:3, 3] = b.xpos
            self.home_wrist[s] = T
        head_z = self.data.body(a3u.TORSO_BODY).xpos[2] + 0.45
        self.head = np.eye(4)
        self.head[:3, 3] = [0.0, 0.0, head_z]

        self._hand_q = {}
        for s in a3u.SIDES:
            ids = [model.joint(j).id for j in a3u.HAND_JOINTS[s]]
            lo, hi = model.jnt_range[ids, 0], model.jnt_range[ids, 1]
            far = np.where(np.abs(hi) > np.abs(lo), hi, lo)
            closed = 0.8 * far
            for i, name in enumerate(a3u.HAND_JOINTS[s]):
                if "abad" in name and "thumb" not in name:
                    closed[i] = 0.0
            self._hand_q[s] = (np.array([model.jnt_qposadr[j] for j in ids]), closed)
        self._coupled = [(model.jnt_qposadr[model.eq_obj1id[e]], model.jnt_qposadr[model.eq_obj2id[e]], model.eq_data[e, :2])
                         for e in range(model.neq) if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]

    def finger_q(self, side: str, t: float) -> np.ndarray:
        _, closed = self._hand_q[side]
        alpha = 0.5 * (1 - np.cos(2 * np.pi * max(t - self.start_delay, 0.0) / self.grasp_period))
        return alpha * closed

    def wrist_offset(self, side: str, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Palm displacement (robot frame) and wrist rotation relative to home at time t."""
        tau = max(t - self.start_delay, 0.0)
        direction = 1.0 if side == "left" else -1.0  # mirrored circles
        phase = direction * 2 * np.pi * tau / self.motion_period
        # circle in the vertical x-z plane through the home position (offset 0 at tau = 0)
        offset = self.radius * np.array([np.sin(phase), 0.0, np.cos(phase) - 1.0])
        tilt = Rotation.from_euler("xy", [0.25 * np.sin(phase), 0.2 * (1 - np.cos(phase))]).as_matrix()
        return offset, tilt

    def frame(self, t: float) -> HumanFrame:
        R_world = rot_z(self.yaw)  # robot frame -> AVP world
        hands = {}
        for s in a3u.SIDES:
            qadr, _ = self._hand_q[s]
            self.data.qpos[:] = 0
            self.data.qpos[qadr] = self.finger_q(s, t)
            for q1, q2, c in self._coupled:
                self.data.qpos[q1] = c[0] + c[1] * self.data.qpos[q2]
            mujoco.mj_kinematics(self.model, self.data)
            keypoints = robot_hand_keypoints(self.model, self.data, s)

            offset, tilt = self.wrist_offset(s, t)
            wrist_robot = self.home_wrist[s].copy()
            wrist_robot[:3, :3] = wrist_robot[:3, :3] @ tilt
            wrist_robot[:3, 3] += offset
            wrist = np.eye(4)
            wrist[:3, :3] = R_world @ wrist_robot[:3, :3]
            wrist[:3, 3] = R_world @ wrist_robot[:3, 3] + self.origin
            hands[s] = HumanHand(wrist=wrist, keypoints=keypoints)
        head = np.eye(4)
        head[:3, :3] = R_world
        head[:3, 3] = R_world @ self.head[:3, 3] + self.origin
        return HumanFrame(head=head, hands=hands)
