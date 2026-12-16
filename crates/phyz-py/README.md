# phyz (Python)

Python bindings for [phyz](../../README.md): load MJCF or URDF, step rigid
bodies with contact, run batched Gymnasium environments, and get **exact
gradients through contact** as NumPy arrays. All computation is Rust; this
package converts arrays.

Start with the [ten-minute quickstart](../../docs/python-quickstart.md).

## Install

Wheels are not on PyPI yet. Build one locally (needs Rust ≥ 1.94 and
`pip install maturin`):

```bash
cd crates/phyz-py && maturin build --release && pip install target/wheels/phyz-*.whl
```

Or download a wheel from the `wheels` workflow's artifacts. One abi3 wheel per
platform covers CPython ≥ 3.9: macOS arm64, Linux x86-64, Linux aarch64.

## API

| Python | What | Rust underneath |
|---|---|---|
| `phyz.load_mjcf(path)` / `load_mjcf_string(xml)` | MJCF → `Model`; dropped features in `Model.warnings` | `phyz_mjcf::MjcfLoader` |
| `phyz.load_urdf(path, floating=False, dt=None)` | URDF → `Model` (no meshes) | `phyz_urdf::load_file` |
| `Model` | `nq nv nu nctrl nbodies dt gravity body_names body_mass ctrl_range warnings default_state()` | `phyz::Model` |
| `State` | `q v ctrl time body_pos copy()` | `phyz::State` |
| `Simulator(ground=0.0, friction=0.5, integrator="euler")` | `.step(model, state, n=1)` | `Simulator::step_with_contacts` |
| `BatchSim(model, num_envs, ground, friction, threads)` | `.step(ctrl[N, nctrl], substeps)`, `.reset(ids, q, v)`, `.q`, `.v` | N × `step_with_contacts`, threaded, GIL released |
| `phyz.rollout(model, q0, v0, ctrl[T, nctrl])` | `(qs[T+1, nq], vs[T+1, nv])` | same stepping |
| `phyz.rollout_gradient(model, q0, v0, ctrl, dq_T=, dv_T= \| objective=)` | `Gradients`: `objective d_q0 d_v0 d_ctrl[T, nctrl] d_inertia[nb, 10] d_friction d_restitution` | `phyz::diff::convex_adjoint_gradient` |
| `phyz.gym.PhyzVectorEnv(model, num_envs, ...)` | `gymnasium.vector.VectorEnv`, obs `[q, v]`, action `ctrl` | `BatchSim` |

### Conventions that differ from MuJoCo

- **Free joint q is 6, not 7**: `[wx, wy, wz, x, y, z]`, a rotation vector
  then position. Height is `q[5]`. MuJoCo keyframes (`qpos` with a
  quaternion) do not paste in directly.
- **`nctrl`** is `nu` when the model has actuators, else `nv` (raw
  generalized forces).
- **One contact material** per `Simulator`/rollout: `friction` applies to
  every body.

### Gradients: what is exact and what is refused

`rollout_gradient` differentiates the same contact solve `Simulator.step`
runs, including friction and body-body contact, in one adjoint pass. The test
suite checks it against central finite differences. When a step's solve did
not converge, it raises `phyz.GradientError` rather than return a wrong
number. This happens more often than we would like: around contact onset and
over longer horizons (40+ steps). `smooth=True` helps sometimes.

For JAX, pass cotangents: `dq_T`/`dv_T` make `rollout_gradient` a
vector-Jacobian product, which is what `jax.custom_vjp` needs. The full
wiring is in [`examples/jax_vjp.py`](examples/jax_vjp.py).

## Tests

```bash
pip install pytest gymnasium && pytest -q crates/phyz-py/tests
```
