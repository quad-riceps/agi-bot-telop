import mujoco
import numpy as np
import pytest

from agibot_teleop import a3u
from agibot_teleop.sim.a3u_sim import A3USim
from agibot_teleop.sim.scene import REAL_SCENE_CONFIG, write_teleop_scene


@pytest.fixture(scope="module")
def sim() -> A3USim:
    return A3USim()


@pytest.mark.parametrize("committed_path, cfg", [(a3u.TELEOP_SCENE, None), (a3u.REAL_SCENE, REAL_SCENE_CONFIG)])
def test_committed_scene_matches_builder(tmp_path, committed_path, cfg):
    """assets/agibot_a3u/scene_*.xml must be regenerated when scene.py changes."""
    fresh = write_teleop_scene(tmp_path / committed_path.name, cfg).read_text()
    committed = committed_path.read_text()
    # meshdir differs because the files live in different folders
    strip = lambda s: "\n".join(l for l in s.splitlines() if "meshdir=" not in l)
    assert strip(fresh) == strip(committed), "run: uv run scripts/build_a3u_scene.py"


def test_only_arms_and_hands_are_actuated(sim):
    m = sim.model
    joint_names = {m.joint(i).name for i in range(m.njnt)}
    for j in (a3u.FREE_JOINT, *a3u.LEG_JOINTS, *a3u.WAIST_JOINTS, *a3u.HEAD_JOINTS):
        assert j not in joint_names
    expected = [j for s in a3u.SIDES for j in (*a3u.ARM_JOINTS[s], *a3u.HAND_JOINTS[s])]
    assert [m.actuator(i).name for i in range(m.nu)] == expected
    # all are position servos (affine bias = -kp*q - kv*qdot)
    assert np.all(m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
    assert np.allclose(m.actuator_biasprm[:, 1], -m.actuator_gainprm[:, 0])


def test_wrist_cameras_removed(sim):
    """Our robot has no wrist cameras (the official model does)."""
    m = sim.model
    mesh_names = {m.mesh(i).name for i in range(m.nmesh)}
    assert not mesh_names & set(a3u.WRIST_CAMERA_MESHES.values())


def test_home_pose_is_collision_free_and_held(sim):
    sim.reset()
    assert sim.data.ncon == 0 or all(
        {sim.model.body(sim.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)} <= {"table", "cube", "bottle"}
        for c in sim.data.contact[: sim.data.ncon]
    )
    sim.step(1000)  # 1 s
    for side in a3u.SIDES:
        assert np.abs(sim.arm_positions(side)).max() < 1e-3
        assert np.abs(sim.hand_positions(side)).max() < 1e-3


def test_robot_hangs_above_floor(sim):
    sim.reset()
    floor = sim.model.geom("floor").id
    for c in sim.data.contact[: sim.data.ncon]:
        assert floor not in (c.geom1, c.geom2)


def test_arm_tracks_step(sim):
    sim.reset()
    q = np.zeros(7)
    q[0], q[3] = -0.4, -0.5  # lift forward, flex elbow (moves away from the table)
    sim.set_arm_targets("left", q)
    sim.step(1000)
    assert np.abs(sim.arm_positions("left") - q).max() < 0.02


def test_hand_closes_stably(sim):
    sim.reset()
    for side in a3u.SIDES:
        lo, hi = sim.hand_limits(side)
        sim.set_hand_targets(side, 0.9 * np.where(np.abs(hi) > np.abs(lo), hi, lo))
    sim.step(1500)
    assert np.all(np.isfinite(sim.data.qpos))
    assert np.abs(sim.data.qvel).max() < 0.5
    # objects untouched
    assert np.linalg.norm(sim.data.body("cube").cvel) < 1e-3


def test_targets_are_clipped_and_validated(sim):
    sim.reset()
    sim.set_arm_targets("right", np.full(7, 100.0))
    lo, hi = sim.arm_limits("right")
    assert np.allclose(sim.data.ctrl[sim._arm_act["right"]], hi)
    with pytest.raises(ValueError):
        sim.set_hand_targets("right", np.zeros(7))
