"""phyz in ten minutes: load a Menagerie humanoid, step it, batch it, and get
an exact gradient through contact.

    pip install phyz-0.4.1-*.whl gymnasium
    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    python quickstart.py mujoco_menagerie/unitree_h1/scene.xml
"""

import sys
import time

import numpy as np

import phyz

path = sys.argv[1] if len(sys.argv) > 1 else "mujoco_menagerie/unitree_h1/scene.xml"

# 1. Load. Anything phyz could not represent is listed, not silently dropped.
model = phyz.load_mjcf(path)
print(model)
print("loader warnings:", len(model.warnings))
for w in model.warnings[:5]:
    print("  ", w)

# 2. Step. The default Simulator has a ground plane at z = 0 and solves
#    contacts with the same convex solver the gradients go through.
#    A free joint's q is [rotation vector (3), position (3)]: z is q[5].
sim = phyz.Simulator()
state = model.default_state()
t0 = time.perf_counter()
sim.step(model, state, n=500)  # 1 s at dt = 2 ms, zero torque: it falls over
dt = time.perf_counter() - t0
print(f"500 steps in {dt * 1e3:.1f} ms; pelvis height {state.body_pos[0, 2]:.3f} m")

# 3. Batch. N environments step in parallel in Rust, off the GIL.
from phyz.gym import PhyzVectorEnv  # noqa: E402

env = PhyzVectorEnv(model, num_envs=64, max_episode_steps=200,
                    reward_fn=lambda q_prev, q, a: q[:, 3] - q_prev[:, 3])
obs, _ = env.reset(seed=0)
t0 = time.perf_counter()
for _ in range(100):
    obs, rew, term, trunc, _ = env.step(env.action_space.sample() * 0.1)
dt = time.perf_counter() - t0
print(f"64 envs x 100 steps in {dt:.2f} s ({64 * 100 / dt:,.0f} env-steps/s); obs {obs.shape}")

# 4. Gradient. d(pelvis x after 20 steps) / d(every actuator command at every
#    step), exact, through the contact solve: one adjoint pass.
T = 20
q0, v0 = model.default_state().q, np.zeros(model.nv)
ctrl = np.zeros((T, model.nctrl))
w = np.zeros(model.nq)
w[3] = 1.0  # J = x of the floating base at step T
t0 = time.perf_counter()
g = phyz.rollout_gradient(model, q0, v0, ctrl, dq_T=w)
dt = time.perf_counter() - t0
print(f"adjoint in {dt * 1e3:.1f} ms: J = {g.objective:.6f}, d_ctrl {g.d_ctrl.shape}, "
      f"d_inertia {g.d_inertia.shape}")

# Check one entry against a central finite difference of the same rollout.
t, j, h = 0, int(np.argmax(np.abs(g.d_ctrl[0]))), 1e-4
cp, cm = ctrl.copy(), ctrl.copy()
cp[t, j] += h
cm[t, j] -= h
fd = (phyz.rollout(model, q0, v0, cp)[0][-1, 3] - phyz.rollout(model, q0, v0, cm)[0][-1, 3]) / (2 * h)
print(f"d_ctrl[{t},{j}]: adjoint {g.d_ctrl[t, j]:.6e}  finite diff {fd:.6e}")
