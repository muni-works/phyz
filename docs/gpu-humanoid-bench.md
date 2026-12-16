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

Run 2026-12-16, `examples/humanoid_collect_bench` at `0c144fe` on mew and `c692043` on Metal (same code bar the return printout) (scene as
above; 1 warm-up rollout, then 3 timed rollouts on CUDA, 2 on Metal). Unit:
env-steps/s = control steps × envs / wall time.

**Load.** mew: GPU 0 % utilisation from other jobs before every run; 6.4 GB
held by other resident processes (tang-llm, broca, sunshine, a python job, a
cargo test binary); host load average 23–30 on 24 cores — the CPU is
contended, which hurts the host-loop arm most. The "100 %" samples logged
after each run are our own process's tail. Metal: an Apple M-series laptop, no
other GPU work.

### Collection only

| arm | contact | RTX 3090 (CUDA) | Metal (wgpu) |
|---|---|---:|---:|
| host-loop (*before*) | ground + 174 self pairs | 9,175 | 3,088 |
| host-loop (*before*) | ground only | 12,061 | 3,336 |
| device-resident (*after*) | ground + 174 self pairs | **23,394** | **5,886** |
| device-resident (*after*) | ground only | 57,262 | 6,991 |

Device-resident over host-loop: 2.5× (self-collision on) and 4.7× (off) on
the 3090; 1.9× and 2.1× on Metal. Self-collision costs 2.45× on the 3090
(175 vs 72 ms per control period) and 1.19× on Metal.

The host-loop arm's episode counts read 0 because its task state lives on the
host; the device arm finished 3,533 episodes (self-collision on) in the timed
window, mean return 73.

### Collection + update (3090)

`examples/cuda_train`, `TrainPipeline`, a batch of 98,304 samples (4096 × 24),
hidden 256, minibatch 4096: **0.451 s per epoch** (24 minibatches, 18.8 ms
each) + 0.020 s upload. Its obs width is 55 against this task's 75, so the
time is slightly low for this task. Added to the device collection
(98,304 / 23,394 = 4.20 s):

| update | env-steps/s |
|---|---:|
| 1 epoch | **21.0k** |
| 5 epochs (rsl_rl's setting; arithmetic, not run end to end) | 15.2k |

These are sums of separately timed stages, not one loop. GAE and the critic
pass are not on device yet; the learner reads the rollout back once per
rollout.

### Predictions vs measured

| prediction | measured | |
|---|---|---|
| host-loop, 3090: 20–60k | 9.2k | miss (low) |
| device, 3090: 150–400k | 23.4k | **miss by 6×** |
| self-collision cost: 1.3–2× | 2.45× (3090) | miss (high) |
| collection + update, 3090: 100–250k | 21.0k | miss by 5× |
| Metal device: 40–120k | 5.9k | miss by 7× |

All five missed, low. The device-resident arm is below Isaac's 94k, as the
pre-registration said it would be reported.

### The gap to Isaac, and why

Against Isaac Lab's 82k (with training, RTX 4090): **21.0k, 3.9× behind**, on
a GPU that is roughly 1.6–2× slower, paying for 174 self-collision pairs Isaac
turns off. Ground contact only, collection only: 57.3k against Isaac's 94k
stepping number, 1.6× behind.

Where the time goes, from the diagnostic runs below (3090, not scored):

1. **Physics is ~97 % of a period.** The task pass (observe, 2×256 MLP,
   sample, reward, reset) is 4.2 ms of 175 ms (2×64 policy: 1.6 ms).
2. **More physics steps per control step.** dt 2 ms × 10 against Isaac's
   5 ms × 4: 2.5× the steps per simulated second. In physics steps/s the
   device arm is 234k (self-collision on) and 573k (off), against Isaac's
   ~376k (94k × 4).
3. **The sweep loop.** Each step is 16 sweeps of [contact, ABA] — 33 serial
   passes over the 24-body tree, one thread per world — and the 174-pair SAT
   narrow phase is re-run in every sweep, not cached per step. With
   `PHYZ_CONTACT_SWEEPS=4` the same scene runs at 81.1k env-steps/s
   (3.5×). That is a physics change, not validated here, so it is not a
   result.
4. **One thread per world.** 4096 worlds is 4096 threads, too few to hide
   latency on an 82-SM 3090. Per-world serial depth, not arithmetic, bounds
   the step. That is also why Metal is flat from 256 to 4096 worlds
   (~50 ms per physics step either way).

The cheap wins, in order: cache the pair narrow phase once per step instead
of per sweep; fewer sweeps where a task's ruler allows it; split a world
across a warp (bodies or pairs per lane).

### Diagnostics (not scored)

| run (3090, 4096 envs, self-collision on) | env-steps/s | ms/period |
|---|---:|---:|
| task pass only (DEC 0), 2×256 | 965,921 | 4.24 |
| task pass only (DEC 0), 2×64 | 2,633,927 | 1.56 |
| `PHYZ_CONTACT_SWEEPS=4` | 81,118 | 50.5 |

### Contact parity

`tests/body_contact_parity.rs`, against `phyz_contact::find_contacts`,
identical on host CUDA C and wgpu/Metal:

- capsule humanoid (sphere/capsule pairs): 1019/1019 within tolerance (worst
  depth 1.3 µm, worst normal 0.56°).
- K1 box-box: 43/45.
- K1 cylinder pairs (not gated): 659/809 on CUDA C, 634/793 on wgpu.
- Resting stacks (box on box, sphere on box): mean normal force 9.810 N
  against 9.81 N weight.
