# phyz in Python: ten-minute quickstart

You'll load a MuJoCo Menagerie humanoid, step it, run 64 copies as a
Gymnasium vector env, and take an exact gradient through contact. Every
number below comes from the run recorded at the bottom of this page.

## 1. Install (2 min)

phyz is not on PyPI yet. Get a wheel from the `wheels` workflow artifacts, or
build one (Rust ≥ 1.94):

```bash
pip install maturin && (cd crates/phyz-py && maturin build --release)
```

Then, in a fresh environment:

```bash
python -m venv .venv && . .venv/bin/activate
pip install crates/phyz-py/target/wheels/phyz-0.4.1-*.whl gymnasium
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
```

One abi3 wheel per platform covers CPython 3.9 and later. The wheel below was
built once and tested on 3.11 and 3.14.

## 2. Load and step

```python
import phyz
model = phyz.load_mjcf("mujoco_menagerie/unitree_h1/scene.xml")
print(model)           # Model(nq=25, nv=25, nu=19, nbodies=20, dt=0.002)
print(model.warnings)  # what the loader could not represent; [] for H1

sim = phyz.Simulator()            # ground plane at z = 0, friction 0.5
state = model.default_state()
sim.step(model, state, n=500)     # 1 s, zero torque: H1 falls over
print(state.body_pos[0])          # pelvis world position
```

A free joint's `q` has 6 entries: `[wx, wy, wz, x, y, z]`, rotation vector
first. MuJoCo uses 7 (position, then quaternion), so keyframe `qpos` from
Menagerie does not paste in directly.

## 3. Batch

```python
from phyz.gym import PhyzVectorEnv
env = PhyzVectorEnv(model, num_envs=64, max_episode_steps=200,
                    reward_fn=lambda q_prev, q, a: q[:, 3] - q_prev[:, 3])
obs, _ = env.reset(seed=0)
obs, rew, term, trunc, info = env.step(env.action_space.sample())
```

This is a real `gymnasium.vector.VectorEnv`, with next-step autoreset. All
environments step in Rust threads with the GIL released. Reward and
termination are yours to supply.

## 4. Gradient through contact

```python
import numpy as np
T = 20
q0, v0 = model.default_state().q, np.zeros(model.nv)
ctrl = np.zeros((T, model.nctrl))
w = np.zeros(model.nq); w[3] = 1.0          # J = base x at step T
g = phyz.rollout_gradient(model, q0, v0, ctrl, dq_T=w)
g.d_ctrl      # (20, 19)  dJ/d(each actuator command at each step)
g.d_q0, g.d_v0, g.d_inertia, g.d_friction
```

This is one adjoint pass through the same convex contact solve `sim.step`
runs. It is not a smoothed surrogate. The quickstart checks one entry against
a finite difference and they agree to 7 digits.

**Limits.** When a step's contact solve did not converge, the gradient is
refused with `phyz.GradientError`; you never get a silently wrong number.
This happens more often than we would like around contact onset and on
horizons of 40+ steps. `smooth=True` sometimes rescues it. Pass
`objective=f` with `f(q, v) -> (J, dJ/dq, dJ/dv)` for a nonlinear terminal
cost.

## 5. Rendering

Rendering is not in the Python package yet. The path tracer, irys, is a
separate Rust crate. Binding it needs a phyz-geometry → irys adapter that
exists only inside kosm today.

## Recorded run

`examples/quickstart.py`, macOS arm64 (M-series), 2026-12-15, in a clean
`uv` venv:

```
$ python quickstart.py mujoco_menagerie/unitree_h1/scene.xml
Python 3.11.13
Model(nq=25, nv=25, nu=19, nbodies=20, dt=0.002)
loader warnings: 0
500 steps in 270.4 ms; pelvis height 0.339 m
64 envs x 100 steps in 0.70 s (9,114 env-steps/s); obs (64, 50)
adjoint in 6.9 ms: J = 0.000000, d_ctrl (20, 19), d_inertia (20, 10)
d_ctrl[0,5]: adjoint -4.159952e-06  finite diff -4.159952e-06
```
