"""Palm pose targets -> 2 x 7 arm joints of the A3 Ultra, with differential IK (mink).

The IK runs on a kinematic copy of the teleop scene that keeps only the 14 arm joints
(objects removed, fingers welded open). Each wrist carries a ``<side>_palm`` site whose
orientation is the keypoint-defined palm frame (see ``agibot_teleop.human.palm_frame``),
so human palm orientations can be used directly as targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mink
import mujoco
import numpy as np

from agibot_teleop import a3u
from agibot_teleop.retarget.robot_hand import robot_palm_rotation
from agibot_teleop.sim.scene import remove_joints


@dataclass
class ArmIKConfig:
    position_cost: float = 1.0
    orientation_cost: float = 0.5
    posture_cost: float = 1e-2       # pull towards the home pose (resolves the 7th DoF / elbow)
    task_lm_damping: float = 1e-2    # robustness near singularities / unreachable targets
    damping: float = 1e-3
    max_joint_velocity: float = 2.0  # [rad/s] for every arm joint
    collision_avoidance: bool = True
    min_collision_distance: float = 0.02  # [m] forearm/hand vs. torso and vs. the other arm
    iterations: int = 2              # IK steps per update
    solver: str = "daqp"


def palm_site(side: str) -> str:
    return f"{side}_palm"


def build_ik_model(scene_xml: Path = a3u.TELEOP_SCENE) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    for key in list(spec.keys):
        spec.delete(key)
    for body in list(spec.bodies):  # free objects (cube, bottle, ...)
        if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in body.joints):
            spec.delete(body)
    for eq in list(spec.equalities):
        spec.delete(eq)
    fingers = {j for s in a3u.SIDES for j in (*a3u.HAND_JOINTS[s], *a3u.HAND_COUPLED_JOINTS[s])}
    remove_joints(spec, fingers)

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for side in a3u.SIDES:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, robot_palm_rotation(model, data, side).flatten())
        spec.body(a3u.WRIST_BODY[side]).add_site(name=palm_site(side), pos=[0, 0, 0], quat=quat, size=[0.01] * 3)
    return spec.compile()


def _subtree_bodies(model: mujoco.MjModel, root: int) -> set[int]:
    return {b for b in range(model.nbody) if b == root or _is_descendant(model, b, root)}


def _is_descendant(model: mujoco.MjModel, body: int, root: int) -> bool:
    while body > 0:
        body = model.body_parentid[body]
        if body == root:
            return True
    return False


class ArmIK:
    def __init__(self, scene_xml: Path = a3u.TELEOP_SCENE, cfg: ArmIKConfig | None = None):
        self.cfg = cfg = cfg or ArmIKConfig()
        self.model = m = build_ik_model(scene_xml)
        self.configuration = mink.Configuration(m)
        self._qadr = {s: np.array([m.jnt_qposadr[m.joint(j).id] for j in a3u.ARM_JOINTS[s]]) for s in a3u.SIDES}
        self._dofadr = {s: np.array([m.jnt_dofadr[m.joint(j).id] for j in a3u.ARM_JOINTS[s]]) for s in a3u.SIDES}

        self.frame_tasks = {
            s: mink.FrameTask(
                frame_name=palm_site(s),
                frame_type="site",
                position_cost=cfg.position_cost,
                orientation_cost=cfg.orientation_cost,
                lm_damping=cfg.task_lm_damping,
            )
            for s in a3u.SIDES
        }
        self.posture_task = mink.PostureTask(m, cost=cfg.posture_cost)
        self.posture_task.set_target(np.zeros(m.nq))  # home: all arm joints at zero

        arm_joints = [j for s in a3u.SIDES for j in a3u.ARM_JOINTS[s]]
        self.limits: list = [
            mink.ConfigurationLimit(m),
            mink.VelocityLimit(m, {j: cfg.max_joint_velocity for j in arm_joints}),
        ]
        if cfg.collision_avoidance:
            self.limits.append(self._collision_limit())
        self.reset()

    def _collision_limit(self) -> mink.CollisionAvoidanceLimit:
        m = self.model
        collidable = lambda g: m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
        forearm = {}
        arm_bodies = set()
        for s in a3u.SIDES:
            arm_bodies |= _subtree_bodies(m, m.body(a3u.SHOULDER_BODY[s]).id)
            lower = _subtree_bodies(m, m.body(f"{s}_elbow_Link").id)
            forearm[s] = [g for g in range(m.ngeom) if m.geom_bodyid[g] in lower and collidable(g)]
        # Robot body without the arms (pelvis, torso, head, legs); world geoms (floor, table) excluded.
        body = [
            g for g in range(m.ngeom)
            if m.geom_bodyid[g] != 0 and m.geom_bodyid[g] not in arm_bodies and collidable(g)
            and m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[m.body(a3u.BASE_BODY).id]
        ]
        pairs = [
            (forearm["left"], forearm["right"]),
            (forearm["left"] + forearm["right"], body),
        ]
        return mink.CollisionAvoidanceLimit(
            model=m,
            geom_pairs=pairs,
            minimum_distance_from_collisions=self.cfg.min_collision_distance,
            collision_detection_distance=self.cfg.min_collision_distance + 0.05,
        )

    # -- state -----------------------------------------------------------------

    def reset(self, q_arm: dict[str, np.ndarray] | None = None) -> None:
        q = np.zeros(self.model.nq)
        if q_arm:
            for s, qs in q_arm.items():
                q[self._qadr[s]] = qs
        self.configuration.update(q)

    def arm_q(self, side: str) -> np.ndarray:
        return self.configuration.q[self._qadr[side]].copy()

    def palm_pose(self, side: str) -> np.ndarray:
        """Current (commanded) palm pose in the robot/world frame, (4, 4)."""
        return self.configuration.get_transform_frame_to_world(palm_site(side), "site").as_matrix()

    # -- solve -----------------------------------------------------------------

    def solve(self, targets: dict[str, np.ndarray], dt: float) -> dict[str, np.ndarray]:
        """One control update towards palm pose targets ((4, 4) per side).

        A side without a target is frozen (its joints don't move at all); it still acts as an
        obstacle for the other arm.
        """
        active = [s for s in a3u.SIDES if targets.get(s) is not None]
        if not active:
            return {s: self.arm_q(s) for s in a3u.SIDES}
        for s in active:
            self.frame_tasks[s].set_target(mink.SE3.from_matrix(targets[s]))
        tasks = [self.frame_tasks[s] for s in active] + [self.posture_task]
        held = [s for s in a3u.SIDES if s not in active]
        constraints = [mink.DofFreezingTask(self.model, [int(d) for s in held for d in self._dofadr[s]])] if held else None
        step = dt / self.cfg.iterations  # velocity limits stay per real time
        for _ in range(self.cfg.iterations):
            vel = mink.solve_ik(
                self.configuration, tasks, step, self.cfg.solver, damping=self.cfg.damping,
                limits=self.limits, constraints=constraints,
            )
            self.configuration.integrate_inplace(vel, step)
        return {s: self.arm_q(s) for s in a3u.SIDES}
