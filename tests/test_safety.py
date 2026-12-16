import numpy as np
import pytest

from agibot_teleop.safety import JointCommandFilter, SafetyConfig


def make(max_vel=0.5, margin=0.05, timeout=0.2):
    return JointCommandFilter(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), max_vel, margin, timeout)


def test_starts_from_measured_and_holds_without_target():
    f = make()
    with pytest.raises(RuntimeError):
        f.step(0.01, 0.0)
    f.sync(np.array([0.3, -0.2]))
    for k in range(50):
        assert np.allclose(f.step(0.01, k * 0.01), [0.3, -0.2])


def test_speed_limit_and_convergence():
    f = make(max_vel=0.5)
    f.sync(np.zeros(2))
    prev, now = np.zeros(2), 0.0
    for _ in range(300):
        f.set_target(np.array([0.8, -0.4]), now)
        cmd = f.step(0.01, now)
        assert np.all(np.abs(cmd - prev) <= 0.5 * 0.01 + 1e-12)
        prev, now = cmd, now + 0.01
    assert np.allclose(prev, [0.8, -0.4])


def test_limits_with_margin_and_bad_targets():
    f = make(margin=0.05)
    f.sync(np.array([2.0, -2.0]))  # measured outside the limits -> clipped
    assert np.allclose(f.command, [0.95, -0.95])
    f.set_target(np.array([5.0, -5.0]), 0.0)
    for k in range(100):
        cmd = f.step(0.01, 0.0)  # same time as the target: stays fresh
    assert np.allclose(cmd, [0.95, -0.95])
    with pytest.raises(ValueError):
        f.set_target(np.array([np.nan, 0.0]), 0.0)
    with pytest.raises(ValueError):
        f.set_target(np.zeros(3), 0.0)


def test_stale_target_holds():
    f = make(max_vel=1.0, timeout=0.2)
    f.sync(np.zeros(2))
    f.set_target(np.array([1.0, 1.0]), 0.0)
    f.step(0.01, 0.1)
    held = f.step(0.01, 0.15).copy()
    for k in range(20):  # target is now older than the timeout
        assert np.allclose(f.step(0.01, 0.25 + k * 0.01), held)


def test_config_rejects_unsafe_speed():
    with pytest.raises(ValueError):
        SafetyConfig(arm_max_vel=5.0)
