import mujoco
import numpy as np
import pytest

from agibot_teleop import a3u
from agibot_teleop.real.o10hand import DEFAULT_CONFIG, O10HandMap


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(a3u.REAL_SCENE))


def test_committed_map_loads_and_is_unverified_draft(model):
    hm = O10HandMap.load(DEFAULT_CONFIG)
    assert len(hm.joints) == 20 and hm.frame_id == "O10Hand"
    for j in hm.joints:  # angles inside the model's joint ranges
        lo, hi = model.joint(j.model).range
        assert lo - 1e-3 <= min(j.open, j.closed) and max(j.open, j.closed) <= hi + 1e-3


def test_round_trip_and_clipping(model):
    hm = O10HandMap.draft(model)
    rng = np.random.default_rng(0)
    q = {s: np.array([rng.uniform(*model.joint(n).range) for n in a3u.HAND_JOINTS[s]]) for s in a3u.SIDES}
    cmd = hm.to_command(q)
    assert cmd.shape == (20,) and np.all((0 <= cmd) & (cmd <= 2000))
    back = hm.command_to_model(cmd)
    for s in a3u.SIDES:
        assert np.allclose(back[s], q[s], atol=1e-9)
    # open hand (draft: open = range end nearest 0) -> command ~0
    zero = {s: np.array([hm.joints[i].open for i in hm._index[s]]) for s in a3u.SIDES}
    assert np.allclose(hm.to_command(zero), 0.0)
    # beyond the range -> clipped to 0..command_max
    far = {s: q[s] + 10.0 for s in a3u.SIDES}
    assert np.all((0 <= hm.to_command(far)) & (hm.to_command(far) <= 2000))


def test_state_by_name_and_by_order(model):
    hm = O10HandMap.draft(model)
    for i, j in enumerate(hm.joints):
        j.robot = f"j{i}"
    cmd = np.linspace(0, 2000, 20)
    state = cmd / 2000 * 4096
    by_order = hm.state_to_model([], state)
    shuffled = np.random.default_rng(1).permutation(20)
    by_name = hm.state_to_model([f"j{i}" for i in shuffled], state[shuffled])
    expected = hm.command_to_model(cmd)
    for s in a3u.SIDES:
        assert np.allclose(by_order[s], expected[s]) and np.allclose(by_name[s], expected[s])
    with pytest.raises(KeyError):
        hm.state_to_model(["j0"], state[:1])


def test_toml_round_trip(model, tmp_path):
    hm = O10HandMap.draft(model)
    p = tmp_path / "h.toml"
    p.write_text(hm.to_toml())
    again = O10HandMap.load(p)
    assert [(j.model, round(j.open, 4), round(j.closed, 4)) for j in again.joints] == \
           [(j.model, round(j.open, 4), round(j.closed, 4)) for j in hm.joints]
