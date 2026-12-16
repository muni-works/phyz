import numpy as np
import pytest

import phyz


def test_version():
    assert phyz.__version__ == "0.4.1"


def test_load_shapes(box_arm):
    m = box_arm
    assert (m.nq, m.nv, m.nu, m.nctrl) == (7, 7, 1, 1)
    assert m.body_names == ["base", "arm"]
    np.testing.assert_allclose(m.body_mass.sum(), 1.2, rtol=1e-9)
    np.testing.assert_allclose(m.ctrl_range, [[-5.0, 5.0]])


def test_load_repo_models(repo):
    for name in ["humanoid.xml", "ant.xml", "unitree_g1/g1_23dof.xml"]:
        m = phyz.load_mjcf(str(repo / "models" / name))
        assert m.nv > 0 and m.nbodies > 1


def test_load_errors():
    with pytest.raises(OSError):
        phyz.load_mjcf("/nonexistent.xml")


def test_state_roundtrip(box_arm):
    s = box_arm.default_state()
    s.q = np.arange(7.0)
    np.testing.assert_array_equal(s.q, np.arange(7.0))
    with pytest.raises(ValueError):
        s.q = np.zeros(3)
    c = s.copy()
    c.q = np.zeros(7)
    assert s.q[3] == 3.0


def test_box_settles_on_ground(box_arm):
    sim = phyz.Simulator()
    s = box_arm.default_state()
    s.q = np.array([0, 0, 0, 0, 0, 0.2, 0.0])  # base at 0.12 + 0.2
    sim.step(box_arm, s, n=1500)
    assert abs(s.body_pos[0, 2] - 0.1) < 0.02, s.body_pos  # box half-height
    assert np.abs(s.v).max() < 0.05
    assert s.body_pos.shape == (2, 3)


def test_free_fall_without_ground(box_arm):
    sim = phyz.Simulator(ground=None)
    s = box_arm.default_state()
    sim.step(box_arm, s, n=500)  # 1 s
    assert abs(s.q[5] - (-0.5 * 9.81)) < 0.05, s.q[5]  # z is q[5]


def test_rollout_matches_simulator(box_arm):
    q0 = np.array([0, 0, 0, 0, 0, 0, 0.3])
    v0 = np.zeros(7)
    ctrl = np.full((50, 1), 0.7)
    qs, vs = phyz.rollout(box_arm, q0, v0, ctrl)
    assert qs.shape == (51, 7) and vs.shape == (51, 7)
    sim = phyz.Simulator()
    s = box_arm.default_state()
    s.q, s.v, s.ctrl = q0, v0, np.array([0.7])
    sim.step(box_arm, s, n=50)
    np.testing.assert_allclose(qs[-1], s.q, atol=1e-12)
