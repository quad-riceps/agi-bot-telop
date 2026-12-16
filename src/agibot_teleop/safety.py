"""Command filter between the teleop and a robot: joint limits, speed limits, staleness.

The filter owns the *command* that is actually sent. Every control tick it moves that command
towards the latest target by at most ``max_vel * dt`` per joint, clipped to the joint limits
minus a margin. It never jumps: it starts from (and can be re-synced to) the measured state,
and while the target is stale it holds the last command.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Hard cap from the AgiBot docs for /motion/control/arm_joint_command (rad/s).
ARM_SPEED_HARD_LIMIT = 4.0


@dataclass
class SafetyConfig:
    arm_max_vel: float = 0.5        # [rad/s] start low on the real robot, raise with --max-joint-vel
    hand_max_vel: float = 3.0       # [rad/s] finger joints (model angles)
    limit_margin: float = 0.05      # [rad] stay this far inside the joint limits
    target_timeout: float = 0.2     # [s] hold if no new target arrived for this long

    def __post_init__(self):
        if not 0 < self.arm_max_vel <= ARM_SPEED_HARD_LIMIT:
            raise ValueError(f"arm_max_vel must be in (0, {ARM_SPEED_HARD_LIMIT}] rad/s, got {self.arm_max_vel}")
        if self.hand_max_vel <= 0:
            raise ValueError("hand_max_vel must be positive")


class JointCommandFilter:
    """Rate- and range-limited joint command for one group (e.g. one arm)."""

    def __init__(self, lower: np.ndarray, upper: np.ndarray, max_vel: float, margin: float, timeout: float):
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        # never let the margin invert a (small) range
        m = np.minimum(margin, 0.25 * (upper - lower))
        self.lower, self.upper = lower + m, upper - m
        self.max_vel = float(max_vel)
        self.timeout = float(timeout)
        self.command: np.ndarray | None = None
        self._target: np.ndarray | None = None
        self._target_time = -np.inf

    def sync(self, measured: np.ndarray) -> None:
        """Restart from the measured position (no motion until a new target arrives)."""
        self.command = np.clip(np.asarray(measured, float), self.lower, self.upper)
        self._target = None
        self._target_time = -np.inf

    def set_target(self, q: np.ndarray, now: float) -> None:
        q = np.asarray(q, float)
        if q.shape != self.lower.shape:
            raise ValueError(f"expected {self.lower.shape[0]} joint targets, got shape {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("non-finite joint target")
        self._target = np.clip(q, self.lower, self.upper)
        self._target_time = now

    def target_fresh(self, now: float) -> bool:
        return self._target is not None and now - self._target_time <= self.timeout

    def step(self, dt: float, now: float) -> np.ndarray:
        """Advance the command by one tick and return it. Requires a prior ``sync``."""
        if self.command is None:
            raise RuntimeError("JointCommandFilter.step() before sync()")
        if self.target_fresh(now):
            delta = np.clip(self._target - self.command, -self.max_vel * dt, self.max_vel * dt)
            self.command = np.clip(self.command + delta, self.lower, self.upper)
        return self.command.copy()
