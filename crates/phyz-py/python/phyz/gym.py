"""Gymnasium environments backed by :class:`phyz.BatchSim`.

:class:`PhyzVectorEnv` implements ``gymnasium.vector.VectorEnv`` directly: all
environments step in Rust, in parallel, off the GIL. Observation is
``concat(q, v)``; action is ``ctrl`` (length ``model.nctrl``), clipped to the
model's control ranges. Reward and termination are yours: pass ``reward_fn``
and ``terminated_fn`` (vectorised over the batch), or subclass.

Autoreset follows Gymnasium 1.x "next-step" semantics: an environment that
terminated on step ``t`` is reset on step ``t+1`` and that step's action is
ignored for it.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

try:
    import gymnasium as gym
except ImportError as e:  # pragma: no cover
    raise ImportError("phyz.gym needs gymnasium: pip install 'phyz[gym]'") from e

from . import BatchSim, Model

ArrayFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class PhyzVectorEnv(gym.vector.VectorEnv):
    metadata = {"autoreset_mode": "NextStep"}

    def __init__(
        self,
        model: Model,
        num_envs: int,
        *,
        q0: Optional[np.ndarray] = None,
        v0: Optional[np.ndarray] = None,
        reset_noise: float = 0.0,
        frame_skip: int = 1,
        max_episode_steps: Optional[int] = None,
        reward_fn: Optional[ArrayFn] = None,
        terminated_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        ground: Optional[float] = 0.0,
        friction: float = 0.5,
        threads: Optional[int] = None,
    ):
        self.model = model
        self.num_envs = num_envs
        self.sim = BatchSim(model, num_envs, ground=ground, friction=friction, threads=threads)
        st = model.default_state()
        self.q0 = np.asarray(q0 if q0 is not None else st.q, dtype=np.float64)
        self.v0 = np.asarray(v0 if v0 is not None else st.v, dtype=np.float64)
        self.sim.set_initial(self.q0, self.v0)
        self.reset_noise = reset_noise
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.reward_fn = reward_fn
        self.terminated_fn = terminated_fn

        obs_dim = model.nq + model.nv
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float64)
        rng = model.ctrl_range
        lo = np.where(np.isfinite(rng[:, 0]), rng[:, 0], -np.inf)
        hi = np.where(np.isfinite(rng[:, 1]), rng[:, 1], np.inf)
        self.single_action_space = gym.spaces.Box(lo, hi, (model.nctrl,), np.float64)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)
        self._lo, self._hi = lo, hi
        self._t = np.zeros(num_envs, dtype=np.int64)
        self._needs_reset = np.zeros(num_envs, dtype=bool)
        self._np_random = np.random.default_rng()

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.sim.q, self.sim.v], axis=1)

    def _reset_ids(self, ids: np.ndarray) -> None:
        if len(ids) == 0:
            return
        n = len(ids)
        q = np.tile(self.q0, (n, 1))
        v = np.tile(self.v0, (n, 1))
        if self.reset_noise > 0:
            q += self._np_random.uniform(-self.reset_noise, self.reset_noise, q.shape)
            v += self._np_random.uniform(-self.reset_noise, self.reset_noise, v.shape)
        self.sim.reset([int(i) for i in ids], q, v)
        self._t[ids] = 0
        self._needs_reset[ids] = False

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        self._reset_ids(np.arange(self.num_envs))
        return self._obs(), {}

    def step(self, actions):
        a = np.clip(np.asarray(actions, dtype=np.float64), self._lo, self._hi)
        a = a.reshape(self.num_envs, self.model.nctrl)
        done_before = np.flatnonzero(self._needs_reset)
        q_prev = self.sim.q
        self.sim.step(a, self.frame_skip)
        self._reset_ids(done_before)
        self._t += 1
        q, v = self.sim.q, self.sim.v
        reward = (
            np.asarray(self.reward_fn(q_prev, q, a), dtype=np.float64)
            if self.reward_fn is not None
            else np.zeros(self.num_envs)
        )
        terminated = (
            np.asarray(self.terminated_fn(q, v), dtype=bool)
            if self.terminated_fn is not None
            else np.zeros(self.num_envs, dtype=bool)
        )
        truncated = (
            self._t >= self.max_episode_steps
            if self.max_episode_steps is not None
            else np.zeros(self.num_envs, dtype=bool)
        )
        # Envs reset this step report the reset observation and no reward.
        reward[done_before] = 0.0
        terminated[done_before] = False
        truncated[done_before] = False
        self._needs_reset = terminated | truncated
        return self._obs(), reward, terminated, truncated, {}


def make_vec(path: str, num_envs: int, **kwargs) -> PhyzVectorEnv:
    """Load an MJCF (or ``.urdf``) file and wrap it in a :class:`PhyzVectorEnv`."""
    from . import load_mjcf, load_urdf

    model = load_urdf(path, floating=True) if path.endswith(".urdf") else load_mjcf(path)
    return PhyzVectorEnv(model, num_envs, **kwargs)
