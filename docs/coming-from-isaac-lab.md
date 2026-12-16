# Coming from Isaac Lab

Isaac Lab and Newton users have their robots in USD and train thousands of
environments on a GPU. phyz can read the robot today. It cannot yet replace
the training loop. Here is exactly where it stands.

## Bringing your robot

`phyz-usd` (Rust) imports UsdPhysics:

- rigid bodies, mass properties, revolute, prismatic, spherical and fixed
  joints
- primitive and mesh colliders
- drives (converted to servos)
- units and up axis

It reads `.usda`, `.usdc` and `.usdz` through the pure-Rust
[`openusd`](https://crates.io/crates/openusd) crate, which handles
references, payloads, sublayers, variants and instancing.

```rust
let usd = phyz_usd::load_file("h1.usda", &phyz_usd::UsdOptions::default())?;
```

Tested on Unitree H1 from
[newton-assets](https://github.com/newton-physics/newton-assets), in both
layouts:

- **Newton `usd_structured`**: body COMs match the MJCF to 1e-4 m at random
  poses.
- **Isaac Lab `h1_minimal.usda`**: flat bodies and instanced meshes.

What is not imported (each one emits a warning):

- PhysX-specific schemas: armature, joint friction, solver iterations,
  articulation settings
- `PhysicsMaterialAPI`
- mass computed from density
- loop-closing joints and D6 joints
- spherical cone limits

The [crate README](../crates/phyz-usd/README.md) has the full list.

**There is no Python `load_usd` yet.** The importer is Rust-only. Exposing
it in `phyz-py` is a small follow-up.

## Mapping concepts

| Isaac Lab | phyz |
|---|---|
| `ArticulationCfg(spawn=UsdFileCfg(...))` | `phyz_usd::load_file` (Rust) or `phyz.load_mjcf` / `phyz.load_urdf` (Python) |
| `DirectRLEnv` / `ManagerBasedRLEnv` | `phyz.gym.PhyzVectorEnv` (Gymnasium vector API; you write reward and termination) |
| `ImplicitActuatorCfg(stiffness, damping)` | USD drives become position servos; in Python, `ctrl` is the target |
| `env.num_envs = 4096` on GPU | `BatchSim(model, n)`: CPU threads. ~9k env-steps/s for 64 H1s on an M-series laptop |
| `scene.sensors`, `TiledCamera` | not in Python |
| domain randomization events | change `q0`/`v0` per reset; mass and friction randomization are not exposed |

## The honest gap

- **Throughput.** Isaac and Newton run tens of thousands of environments on
  one GPU. The Python `BatchSim` is CPU-only. `phyz-gpu` exists in Rust; it
  is not wired into the Python package or the vector env.
- **No rendering in Python**, and so no camera observations.
- **No PhysX parity.** Contact, joint friction and drive models differ. A
  policy trained in Isaac will need tuning or retraining.

## Why you might come anyway

- **Exact gradients through contact.**
  `phyz.rollout_gradient(model, q0, v0, ctrl, dq_T=w)` returns
  `dJ/d(ctrl_t)` for every step, plus gradients with respect to initial
  state, inertia and friction. It is one adjoint pass, usable from JAX via
  `custom_vjp` (see `crates/phyz-py/examples/jax_vjp.py`). That makes
  trajectory optimization, system identification and analytic policy
  gradients possible on the same physics you simulate.
- **Refusal over silence.** When the derivative does not exist (an
  unconverged solve, a singular KKT system), you get `GradientError`, not a
  wrong number.
- `pip install` of one ~1 MB wheel, with no driver or Omniverse install.
