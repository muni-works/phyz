import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

import phyz  # noqa: E402
from phyz.gym import PhyzVectorEnv  # noqa: E402


def test_batch_matches_single(box_arm):
    n = 6
    b = phyz.BatchSim(box_arm, n, threads=3)
    q0 = np.zeros(7)
    b.set_initial(q0, np.zeros(7))
    b.reset()
    ctrl = np.linspace(-1, 1, n)[:, None]
    for _ in range(100):
        b.step(ctrl)
    for i in [0, n - 1]:
        s = box_arm.default_state()
        s.q, s.ctrl = q0, ctrl[i]
        phyz.Simulator().step(box_arm, s, n=100)
        np.testing.assert_allclose(b.q[i], s.q, atol=1e-8)


def test_batch_thread_count_is_irrelevant(box_arm):
    out = []
    for threads in [1, 4]:
        b = phyz.BatchSim(box_arm, 8, threads=threads)
        b.reset(q=np.tile([0, 0, 0, 0, 0, 0.1, 0.0], (8, 1)))
        b.step(np.ones((8, 1)), substeps=50)
        out.append(b.q)
    np.testing.assert_array_equal(out[0], out[1])


def test_vector_env_api(box_arm):
    env = PhyzVectorEnv(
        box_arm,
        4,
        q0=np.zeros(7),
        max_episode_steps=5,
        reward_fn=lambda qp, q, a: q[:, 3] - qp[:, 3],
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 14)
    assert env.single_action_space.shape == (1,)
    for t in range(5):
        obs, rew, term, trunc, _ = env.step(env.action_space.sample())
    assert trunc.all() and not term.any()
    obs, rew, term, trunc, _ = env.step(np.zeros((4, 1)))  # autoreset step
    assert not trunc.any()
    np.testing.assert_allclose(obs[:, :7], 0.0)
