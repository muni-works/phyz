# Coming from MuJoCo

phyz reads MJCF, so you can bring your models with you. It solves contacts as
a convex problem, the way MuJoCo does. What phyz adds is **exact gradients
through that contact solve**, from Rust or Python. What it lacks is most of
MuJoCo's maturity. This page lists both sides.

How close phyz gets to MuJoCo on Menagerie models (load, first-step error,
stability, divergence) is measured in the parity study,
[`docs/mujoco-parity.md`](mujoco-parity.md), which the phyz-parity work is
writing. If that link 404s, the study has not landed on `main` yet.

## The same task, side by side

| MuJoCo (Python) | phyz (Python) |
|---|---|
| `m = mujoco.MjModel.from_xml_path(p)` | `m = phyz.load_mjcf(p)` (check `m.warnings`) |
| `d = mujoco.MjData(m)` | `s = m.default_state()` |
| `d.ctrl[:] = u` | `s.ctrl = u` |
| `mujoco.mj_step(m, d)` | `phyz.Simulator().step(m, s)` |
| `d.qpos`, `d.qvel` | `s.q`, `s.v` |
| `d.xpos` | `s.body_pos` |
| `m.nq, m.nv, m.nu` | `m.nq, m.nv, m.nu` |
| MJX `vmap` / gym `SyncVectorEnv` | `phyz.BatchSim`, `phyz.gym.PhyzVectorEnv` |
| `mujoco.mjd_transitionFD` (finite-difference A, B) | `phyz.rollout_gradient(...)` (exact adjoint over a whole rollout) |

## Things that will bite you

- **The free joint has 6 positions, not 7.** phyz stores
  `[wx, wy, wz, x, y, z]`: a rotation vector, then position. MuJoCo stores
  position, then a quaternion. Height is `q[5]`. Keyframe `qpos` must be
  converted before use.
- **The loader does not read `<keyframe>`.** Set `state.q` yourself.
- **The contact material is global.** `Simulator(friction=…)` applies to every
  body. Per-geom `solref`/`solimp`/`friction` are read into per-body
  materials, but stepping from Python uses the single simulator material.
- **There is no `mj_forward` split.** Each `step` integrates. Sensors, the
  `MjData` caches and the inverse dynamics API are not exposed to Python.
- **No viewer.** Python cannot render a frame yet.
- **The integrator is semi-implicit Euler**, with RK4 when there is no
  contact. The `implicitfast` and `implicit` integrators do not exist.

## Not supported, or partly supported

As of `main` on 2026-12-15:

- `<equality>` and `<tendon>` are **dropped**, and the drop is reported in
  `Model.warnings`. Closed chains (Cassie), coupled grippers (Robotiq 2F-85,
  Panda fingers) and tendon-coupled hands therefore do not behave as they do
  in MuJoCo. The phyz-parity work is on exactly this.
- `<keyframe>`, `<composite>`, `<flex>` and plugins are not read.
- The parity doc has the measured details per Menagerie model.

Always read `Model.warnings` before trusting a model.

## What you get that MuJoCo does not give you

- `rollout_gradient` returns `dJ/d(ctrl_t)` for every step, `dJ/dq0`,
  `dJ/dv0`, `dJ/d(inertia)` for every body, and `dJ/d(friction)`. All come
  from one backward pass through the same contact solve the forward step
  used, and they agree with finite differences.
- When that pass cannot produce a gradient, it raises `GradientError`
  instead of returning a wrong one. This currently happens around contact
  onset and on long horizons; see the
  [quickstart](python-quickstart.md#4-gradient-through-contact).
- Pure Rust: `cargo add phyz`, no C toolchain.
