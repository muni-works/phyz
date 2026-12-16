"""The contact adjoint against central finite differences of the same rollout."""

import numpy as np
import pytest

import phyz

T = 20


def setup(model):
    q0 = np.array([0, 0, 0, 0, 0, -0.02, 0.4])  # box bottom on the ground
    v0 = np.array([0, 0, 0, 0.3, 0, 0, 0.0])  # sliding in x: friction is active
    ctrl = np.linspace(0.5, -0.5, T)[:, None]
    return q0, v0, ctrl


def final(model, q0, v0, ctrl):
    qs, vs = phyz.rollout(model, q0, v0, ctrl)
    return qs[-1], vs[-1]


def test_vjp_ctrl_matches_fd(box_arm):
    q0, v0, ctrl = setup(box_arm)
    w = np.zeros(7)
    w[3], w[6] = 1.0, 0.5  # J = x_T + 0.5 * hinge_T
    g = phyz.rollout_gradient(box_arm, q0, v0, ctrl, dq_T=w)
    assert g.d_ctrl.shape == (T, 1)
    assert g.d_inertia.shape == (2, 10)
    qT, _ = final(box_arm, q0, v0, ctrl)
    assert g.objective == pytest.approx(w @ qT, abs=1e-12)
    h = 1e-5
    for t in [0, T // 2, T - 1]:
        cp, cm = ctrl.copy(), ctrl.copy()
        cp[t, 0] += h
        cm[t, 0] -= h
        fd = (w @ final(box_arm, q0, v0, cp)[0] - w @ final(box_arm, q0, v0, cm)[0]) / (2 * h)
        assert g.d_ctrl[t, 0] == pytest.approx(fd, rel=1e-3, abs=1e-8), t


def test_vjp_v0_matches_fd(box_arm):
    q0, v0, ctrl = setup(box_arm)
    w = np.zeros(7)
    w[3] = 1.0
    g = phyz.rollout_gradient(box_arm, q0, v0, ctrl, dq_T=w)
    h = 1e-6
    for i in [3, 6]:
        vp, vm = v0.copy(), v0.copy()
        vp[i] += h
        vm[i] -= h
        fd = (final(box_arm, q0, vp, ctrl)[0][3] - final(box_arm, q0, vm, ctrl)[0][3]) / (2 * h)
        assert g.d_v0[i] == pytest.approx(fd, rel=1e-3, abs=1e-8), i


def test_callable_objective(box_arm):
    q0, v0, ctrl = setup(box_arm)
    target = np.array([0, 0, 0, 0.05, 0, 0, 0.0])

    def obj(q, v):
        d = q - target
        return 0.5 * d @ d, d, np.zeros_like(v)

    g = phyz.rollout_gradient(box_arm, q0, v0, ctrl, objective=obj)
    qT, _ = final(box_arm, q0, v0, ctrl)
    assert g.objective == pytest.approx(0.5 * np.sum((qT - target) ** 2), rel=1e-12)
    # Linearity: the callable's gradient equals the VJP with dq_T = q_T - target.
    g2 = phyz.rollout_gradient(box_arm, q0, v0, ctrl, dq_T=qT - target)
    np.testing.assert_allclose(g.d_ctrl, g2.d_ctrl, rtol=1e-12, atol=1e-15)


def test_objective_errors_propagate(box_arm):
    q0, v0, ctrl = setup(box_arm)

    def bad(q, v):
        raise KeyError("boom")

    with pytest.raises(KeyError):
        phyz.rollout_gradient(box_arm, q0, v0, ctrl, objective=bad)
    with pytest.raises(ValueError):
        phyz.rollout_gradient(box_arm, q0, v0, ctrl)  # no objective
    with pytest.raises(ValueError):
        phyz.rollout_gradient(box_arm, q0, v0, np.zeros((T, 3)), dq_T=np.ones(7))
