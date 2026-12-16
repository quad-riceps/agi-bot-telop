"""What the teleop loop (``agibot_teleop.app``) needs from a robot: the sim or the real A3 Ultra.

Joint order per side is that of ``a3u.ARM_JOINTS`` (7) and ``a3u.HAND_JOINTS`` (10, actuated
finger joints in model angles [rad]).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

from agibot_teleop import a3u


class RobotBackend(Protocol):
    xml_path: Path                 # MJCF used for the IK and shown in the AVP / viewer
    display_model: mujoco.MjModel  # what the viewer / AVP shows ...
    display_data: mujoco.MjData    # ... (the sim itself, or a twin of the real robot)

    def arm_positions(self, side: str) -> np.ndarray: ...
    def hand_positions(self, side: str) -> np.ndarray: ...

    def ready(self) -> tuple[bool, str]:
        """Whether targets may be sent now, and if not, why (shown to the operator)."""

    def set_arm_targets(self, side: str, q: np.ndarray) -> None: ...
    def set_hand_targets(self, side: str, q: np.ndarray) -> None: ...

    def advance(self, dt: float) -> None:
        """Called once per control tick after the targets: the sim steps its physics, the
        real robot refreshes its twin (its own command stream runs independently)."""

    def reset(self) -> bool:
        """Back to the start pose if supported (sim); returns whether anything was reset."""

    def close(self) -> None: ...


class KinematicTwin:
    """MuJoCo data posed from joint positions (no physics), e.g. to show the real robot."""

    def __init__(self, xml_path: Path):
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, self.data, 0)
        qadr = lambda names: np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
        self._arm = {s: qadr(a3u.ARM_JOINTS[s]) for s in a3u.SIDES}
        self._hand = {s: qadr(a3u.HAND_JOINTS[s]) for s in a3u.SIDES}
        # coupled finger joints: qpos[j1] = poly(qpos[j2]) from the joint equalities
        self._coupled = [(m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]], m.eq_data[e, :5].copy())
                         for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]
        mujoco.mj_kinematics(m, self.data)

    def set(self, arm: dict[str, np.ndarray], hand: dict[str, np.ndarray]) -> None:
        d = self.data
        for s in a3u.SIDES:
            if s in arm:
                d.qpos[self._arm[s]] = arm[s]
            if s in hand:
                d.qpos[self._hand[s]] = hand[s]
        for a1, a2, c in self._coupled:
            x = d.qpos[a2]
            d.qpos[a1] = c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4
        mujoco.mj_kinematics(self.model, d)
