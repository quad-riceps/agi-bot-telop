"""OmniHand O10 <-> model hand joints.

The robot takes ``/motion/control/hand_joint_command`` (sensor_msgs/JointState, frame_id
"O10Hand") with positions from 0 (open) to ``command_max`` (closed, 2000) and reports
``/motion/control/hand_joint_state`` scaled 0 .. ``state_max`` (4096). The AimDK docs do not
list the joint names or their order, so the mapping lives in a config file
(``config/o10hand.toml``) that is drafted from the model and then checked on the robot with
``scripts/real/a3u_probe.py`` / ``a3u_joint_test.py``. Until ``verified = true`` the ROS 2
backend refuses to command the hands.

Each config joint maps linearly: model angle ``open`` at command 0, ``closed`` at command_max.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from agibot_teleop import a3u

DEFAULT_CONFIG = a3u.REPO_ROOT / "config" / "o10hand.toml"


@dataclass
class HandJoint:
    robot: str      # joint name in hand_joint_state ("" if unknown)
    model: str      # actuated model joint (a3u.HAND_JOINTS) or "" for an unmapped robot joint
    open: float     # model angle [rad] at command 0
    closed: float   # model angle [rad] at command_max


@dataclass
class O10HandMap:
    joints: list[HandJoint]                    # message order: left hand, then right hand
    frame_id: str = "O10Hand"
    command_max: float = 2000.0
    state_max: float = 4096.0
    verified: bool = False
    _index: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        for s in a3u.SIDES:
            idx = []
            for name in a3u.HAND_JOINTS[s]:
                hits = [i for i, j in enumerate(self.joints) if j.model == name]
                if len(hits) != 1:
                    raise ValueError(f"model joint {name} must appear exactly once in the hand map, found {len(hits)}")
                idx.append(hits[0])
            self._index[s] = np.array(idx)
        for j in self.joints:
            if j.model and j.open == j.closed:
                raise ValueError(f"hand joint {j.model}: open and closed angle are equal")

    # -- io --------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "O10HandMap":
        cfg = tomllib.loads(Path(path).read_text())
        joints = [HandJoint(j.get("robot", ""), j.get("model", ""), float(j["open"]), float(j["closed"]))
                  for j in cfg["joint"]]
        return cls(joints, cfg.get("frame_id", "O10Hand"), float(cfg.get("command_max", 2000)),
                   float(cfg.get("state_max", 4096)), bool(cfg.get("verified", False)))

    def to_toml(self) -> str:
        lines = [
            "# OmniHand O10 <-> model hand joints (see src/agibot_teleop/real/o10hand.py).",
            "# Order = order of positions in /motion/control/hand_joint_command (left hand, then right).",
            "# open / closed: model joint angle [rad] at command 0 / command_max.",
            "# Set verified = true only after checking every joint on the robot (a3u_joint_test.py --hand).",
            f"verified = {'true' if self.verified else 'false'}",
            f'frame_id = "{self.frame_id}"',
            f"command_max = {self.command_max:g}",
            f"state_max = {self.state_max:g}",
        ]
        for j in self.joints:
            lines += ["", "[[joint]]", f'robot = "{j.robot}"', f'model = "{j.model}"',
                      f"open = {j.open:.4f}", f"closed = {j.closed:.4f}"]
        return "\n".join(lines) + "\n"

    @classmethod
    def draft(cls, model: mujoco.MjModel) -> "O10HandMap":
        """Guess from the model: same joint order as a3u.HAND_JOINTS, open = the range end
        nearest to 0, closed = the other end. Robot names are unknown (filled in by the probe)."""
        joints = []
        for s in a3u.SIDES:
            for name in a3u.HAND_JOINTS[s]:
                lo, hi = model.joint(name).range
                open_, closed = (lo, hi) if abs(lo) <= abs(hi) else (hi, lo)
                joints.append(HandJoint("", name, float(open_), float(closed)))
        return cls(joints)

    # -- conversion ------------------------------------------------------------

    @property
    def names(self) -> list[str]:
        """Joint names for the command message ([] if any robot name is unknown)."""
        return [j.robot for j in self.joints] if all(j.robot for j in self.joints) else []

    def to_command(self, q: dict[str, np.ndarray], hold: np.ndarray | None = None) -> np.ndarray:
        """Model angles per side -> command positions (message order), 0 .. command_max.
        Robot joints without a model joint keep their value from ``hold`` (default 0 = open)."""
        cmd = np.zeros(len(self.joints)) if hold is None else np.asarray(hold, float).copy()
        for s in a3u.SIDES:
            for k, i in enumerate(self._index[s]):
                j = self.joints[i]
                cmd[i] = (q[s][k] - j.open) / (j.closed - j.open) * self.command_max
        return np.clip(cmd, 0.0, self.command_max)

    def command_to_model(self, cmd: np.ndarray) -> dict[str, np.ndarray]:
        cmd = np.asarray(cmd, float)
        out = {}
        for s in a3u.SIDES:
            q = []
            for i in self._index[s]:
                j = self.joints[i]
                q.append(j.open + cmd[i] / self.command_max * (j.closed - j.open))
            out[s] = np.array(q)
        return out

    def state_to_model(self, names: list[str], positions: np.ndarray) -> dict[str, np.ndarray]:
        """hand_joint_state -> model angles per side. By name if the message and the config both
        carry names, otherwise by order."""
        positions = np.asarray(positions, float)
        if names and self.names:
            lookup = dict(zip(names, positions))
            missing = [n for n in self.names if n not in lookup]
            if missing:
                raise KeyError(f"hand_joint_state lacks joints {missing}")
            ordered = np.array([lookup[n] for n in self.names])
        else:
            if len(positions) < len(self.joints):
                raise ValueError(f"hand_joint_state has {len(positions)} positions, map expects {len(self.joints)}")
            ordered = positions[: len(self.joints)]
        return self.command_to_model(ordered / self.state_max * self.command_max)
