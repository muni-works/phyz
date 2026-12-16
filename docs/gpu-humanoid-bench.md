# GPU humanoid benchmark — pre-registration

*Registered 2026-12-15, before any timing of the paths it scores. Lane:
phyz-gpu. Nothing below may be edited after the first scored run except the
Results section, which is appended; a changed protocol gets a new dated
section, not an edit.*

## Why

The number phyz-gpu has quoted is 5.06e7 env-steps/s: an ant, no contact, the
physics step only, on an RTX PRO 6000 (`docs/design/cuda-backend.md`). Nobody
trains a humanoid on that. In real use (ipse's collectors) the GPU path was
host-bound — 37,398 *sim*-steps/s at 4096 worlds on a shared 3090, readback
61.8 % and host MLP 36.6 % of the time, device step 0.2 % — and a CPU trainer
was faster per iteration. This document fixes one honest, like-for-like
measurement that the incumbents' published numbers can be set against.

## The unit

**env-step** = one 50 Hz control step of one environment: observe, policy
forward + sample, write PD targets, then `decimation` physics substeps. Never a
physics substep. Reported as **env-steps/s end to end**: wall time of the whole
collection (or collection + update) divided by `envs × control steps`.

## Scene

| | |
|---|---|
| Robot | Booster K1, 22 actuated DOF + floating base (nv 28, 24 bodies), built as ipse's `StandingRig` does (`crates/phyz/tests/support/k1.rs::urdf_k1`): vendor URDF, vendor armature, vendor foot-pad boxes, an STL-AABB box for every mesh-only link |
| Collision set | 11 boxes + 9 cylinders. **Full self-collision**: every shape pair `Model::may_collide` allows — 174 pairs (51 box-box, 91 box-cylinder, 32 cylinder-cylinder; `examples/collision_census`) — plus ground contact for every shape |
| Ground | flat plane, z = 0 |
| Physics | dt 2 ms, velocity-level impulse contact, default sweeps (`default_contact_sweeps()`), friction 1.0, PD on all 22 joints with vendor gains |
| Control | 50 Hz, **decimation 10** (10 × 2 ms) |
| Envs | 4096 |
| Rollout | 24 control steps per env per iteration (Isaac's rsl_rl setting) |
| Policy | MLP, 2 hidden layers × 256, tanh, diagonal Gaussian (the device kernel's shape; `POLICY_MAX_H` = 256) |
| Observation | proprioception only: base orientation, base ang. vel., joint q − q_ref, joint v, previous action (no height scan) |
| Reward / termination | forward-velocity tracking + upright + alive − action rate; terminate when trunk z < 0.45 m or tilt > 60°; reset on device |

## Arms

1. **host-loop** (the *before*): physics on device, but every control step
   reads states back, observes + runs the MLP + reward on the host, and
   uploads targets. This is the shape of ipse's collector that produced
   37,398 sim-steps/s.
2. **device-resident** (the *after*): obs, policy, reward, done, reset on
   device; readback once per rollout for logging and the learner.
3. Each of 1–2 reported **collection-only** and **collection + PPO update**.
   The update is `cuda::TrainPipeline` on CUDA. On Metal there is no device
   update (TrainPipeline is CUDA-only, f64 Adam); the Metal row is
   collection-only and says so.

## Hardware

- **mew**: RTX 3090 24 GB, shared. Before and after every scored run, record
  `nvidia-smi` utilisation, the other compute processes and their memory, and
  the host load average. A run with another job >10 % GPU utilisation is
  reported as contended, not dropped. Never stop another job to get a clean
  number.
- **Metal**: the Apple M-series laptop this lane runs on (wgpu/Metal).

## Contact parity (pre-registered tolerances)

The device narrow phase is SAT over support functions, ≤ 4 points per pair;
the CPU reference is `phyz_contact::find_contacts` (GJK/EPA, ≤ 4 points). Point
lists are not expected to match. Over random poses, per penetrating pair:

- sphere / capsule / box pairs: normal within **5°**, deepest depth within
  **1 mm or 10 %** (whichever is larger) of the CPU's;
- cylinder pairs: reported, **not gated** — the device treats the cylinder's
  rim through its support function only, and is expected to be looser;
- dynamics: a resting stack held to the CPU impulse solver's rest force within
  10 %, and a short drop trajectory reported with its divergence.

## Predictions (written before any number)

- host-loop arm on mew's 3090: **20k–60k env-steps/s**, host-bound.
- device-resident, collection-only, mew's 3090: **150k–400k env-steps/s**.
  Self-collision costs **1.3×–2×** on the physics step against ground-only.
- collection + update, mew's 3090: **100k–250k env-steps/s**.
- Metal, device-resident collection: **40k–120k env-steps/s**.

If the device-resident arm lands under 94k on the 3090 we are behind Isaac's
env-stepping number on a weaker GPU, and the Results section says by how much.

## How this differs from the published numbers

| | this bench | Isaac Lab G1 rough | MuJoCo Playground G1 joystick |
|---|---|---|---|
| Number | env-steps/s, end to end | 94k env-step FPS (stepping only); 88k with inference; **82k with training** | **106k PPO steps/s**, training wall clock (compile likely included) |
| GPU | RTX 3090 (shared) / Metal | RTX 4090 + Ryzen 9 7950X | A100 |
| Envs | 4096 | 4096 | 8192 (config default) |
| Physics dt × decimation | 2 ms × 10 | 5 ms × 4 | 2 ms × 10 |
| Solver | velocity impulse, fixed sweeps | PhysX, 8 pos / 4 vel iterations | MJX Newton, 3 iterations |
| Self-collision | **all 174 pairs** | **off** (`enabled_self_collisions=False`, minimal collision bodies) | **5 explicit pairs** (feet–floor, hand–thigh, foot–foot) |
| Terrain | flat | rough, procedural | flat or Perlin heightfield (which one is behind 106k is not stated) |
| Height scan | no | yes, ~187 rays | no |
| Policy | 2×256 tanh | [512, 256, 128] actor + critic | [512, 256, 128] |

Sources: IsaacLab v2.3.0 `docs/source/overview/reinforcement-learning/performance_benchmarks.rst`,
`velocity_env_cfg.py`, `config/g1/rough_env_cfg.py`, `agents/rsl_rl_ppo_cfg.py`,
`isaaclab_assets/robots/unitree.py`; MuJoCo Playground arXiv 2502.08844
Appendix B.4 Table VII, `_src/locomotion/g1/joystick.py`,
`xmls/g1_mjx_feetonly.xml`, `config/locomotion_params.py`.

The fair comparators are Isaac's 82k (with training) and Playground's 106k.
Neither is like-for-like: we pay for 174 self-collision pairs they don't, and
Isaac pays for rough terrain and ray casts we don't. Our policy is smaller.

## Results

*(appended after the runs)*
