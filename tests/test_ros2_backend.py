"""ROS 2 path against the in-process fake robot. Needs rclpy: run in the container,
    A3U_ENV=fake docker/run.sh pytest tests/test_ros2_backend.py
(skipped on the host)."""

import os
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
os.environ["ROS_DOMAIN_ID"] = "77"  # keep away from a fake robot / the real one on 232
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
os.environ.pop("ROS_DISCOVERY_SERVER", None)

from agibot_teleop.real.agibot_rpc import AgiBotRpc  # noqa: E402
from agibot_teleop.real.fake_robot import FakeA3U  # noqa: E402
from agibot_teleop.real.o10hand import O10HandMap  # noqa: E402
from agibot_teleop.real.ros2_backend import A3URos2Backend  # noqa: E402
from agibot_teleop.safety import SafetyConfig  # noqa: E402


@pytest.fixture(scope="module")
def fake():
    from rclpy.executors import SingleThreadedExecutor

    if not rclpy.ok():
        rclpy.init()
    robot = FakeA3U("MOTION", tau=0.03)
    servers = robot.serve_rpc()
    ex = SingleThreadedExecutor()
    ex.add_node(robot.node)
    import threading

    def spin():
        try:
            ex.spin()
        except Exception:
            pass

    threading.Thread(target=spin, daemon=True).start()
    yield robot
    for s in servers:
        s.shutdown()
    ex.shutdown(timeout_sec=1.0)


def make_backend(**kw):
    kw.setdefault("safety", SafetyConfig(arm_max_vel=1.0))
    kw.setdefault("rpc", AgiBotRpc("127.0.0.1", "127.0.0.1"))
    kw.setdefault("mode_poll_period", 0.2)
    return A3URos2Backend(hand_map=O10HandMap.load(), **kw)


def wait(cond, timeout=3.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        time.sleep(0.02)
    return cond()


def drive(backend, side, q, seconds):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        backend.set_arm_targets(side, q)
        time.sleep(0.01)


def test_follows_with_speed_limit(fake):
    fake.action = "MOTION"
    b = make_backend()
    try:
        assert wait(lambda: b.ready()[0]), b.ready()[1]
        start = b.arm_positions("left")
        target = start + np.array([0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0])
        drive(b, "left", target, 0.2)
        # 1 rad/s -> after 0.2 s at most ~0.2 rad (+ a tick of slack)
        assert abs(b.commanded()[0]["left"][3] - start[3]) <= 0.2 + 0.03
        drive(b, "left", target, 0.8)
        assert wait(lambda: abs(b.arm_positions("left")[3] - target[3]) < 0.01)
        assert fake.gaps == 0
    finally:
        b.close()


def test_no_commands_outside_motion(fake):
    fake.action = "PASSIVE"
    b = make_backend()
    try:
        assert wait(lambda: "PASSIVE" in b.ready()[1]), b.ready()
        n = b.published
        drive(b, "left", np.full(7, 0.3), 0.5)
        assert b.published == n
        fake.action = "MOTION"  # back in MOTION: restarts from the measured pose
        assert wait(lambda: b.ready()[0])
        assert wait(lambda: b.published > n)
        assert np.allclose(b.commanded()[0]["right"], b.arm_positions("right"), atol=0.02)
    finally:
        fake.action = "MOTION"
        b.close()


def test_dry_run_sends_nothing(fake):
    fake.action = "MOTION"
    b = make_backend(publish=False, require_motion=False, display="command")
    try:
        before = fake.commands
        drive(b, "left", b.arm_positions("left") + 0.2, 0.5)
        assert b.commanded() is not None and fake.commands == before
        b.advance(0.01)  # twin shows the command
        q_twin = b.display_data.qpos[b.twin._arm["left"]]
        assert np.allclose(q_twin, b.commanded()[0]["left"])
    finally:
        b.close()


def test_estop(fake):
    fake.action = "MOTION"
    fake.estop = False
    b = make_backend()
    try:
        assert wait(lambda: b.ready()[0])
        b.estop()
        assert fake.estop and not b.ready()[0]
        n = b.published
        time.sleep(0.2)
        assert b.published == n
    finally:
        fake.estop = False
        b.close()
