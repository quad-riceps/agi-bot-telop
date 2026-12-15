"""Thin wrapper around the A3 Ultra teleop scene: joint-position targets in, state out.

The interface (per-side arm / hand joint targets, in the joint order of ``agibot_teleop.a3u``)
is the one the real-robot ROS 2 backend will implement as well.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.sim.scene import load_teleop_model


class A3USim:
    def __init__(self, xml_path: Path = a3u.TELEOP_SCENE):
        self.xml_path = Path(xml_path)
        self.model = load_teleop_model(self.xml_path)
        self.data = mujoco.MjData(self.model)
        m = self.model

        def act_ids(names):
            return np.array([m.actuator(n).id for n in names])

        def qpos_ids(names):
            return np.array([m.jnt_qposadr[m.joint(n).id] for n in names])

        self._arm_act = {s: act_ids(a3u.ARM_JOINTS[s]) for s in a3u.SIDES}
        self._hand_act = {s: act_ids(a3u.HAND_JOINTS[s]) for s in a3u.SIDES}
        self._arm_qpos = {s: qpos_ids(a3u.ARM_JOINTS[s]) for s in a3u.SIDES}
        self._hand_qpos = {s: qpos_ids(a3u.HAND_JOINTS[s]) for s in a3u.SIDES}
        self._ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        self.reset()

    # -- state -----------------------------------------------------------------

    def reset(self, keyframe: str = "home") -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key(keyframe).id)
        mujoco.mj_forward(self.model, self.data)

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def arm_positions(self, side: str) -> np.ndarray:
        return self.data.qpos[self._arm_qpos[side]].copy()

    def hand_positions(self, side: str) -> np.ndarray:
        return self.data.qpos[self._hand_qpos[side]].copy()

    def arm_limits(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        ids = self._arm_act[side]
        return self._ctrl_lo[ids].copy(), self._ctrl_hi[ids].copy()

    def hand_limits(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        ids = self._hand_act[side]
        return self._ctrl_lo[ids].copy(), self._ctrl_hi[ids].copy()

    # -- commands (clipped to joint limits) --------------------------------------

    def set_arm_targets(self, side: str, q: np.ndarray) -> None:
        self._set(self._arm_act[side], q, 7)

    def set_hand_targets(self, side: str, q: np.ndarray) -> None:
        self._set(self._hand_act[side], q, 10)

    def _set(self, ids: np.ndarray, q, n: int) -> None:
        q = np.asarray(q, dtype=float)
        if q.shape != (n,):
            raise ValueError(f"expected {n} joint targets, got shape {q.shape}")
        self.data.ctrl[ids] = np.clip(q, self._ctrl_lo[ids], self._ctrl_hi[ids])

    # -- stepping --------------------------------------------------------------

    def step(self, n: int = 1) -> None:
        mujoco.mj_step(self.model, self.data, nstep=n)
