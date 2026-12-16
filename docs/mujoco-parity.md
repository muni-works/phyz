# mujoco-parity — can phyz load and run what MuJoCo users run?

**Lane:** `phyz-parity` (2026-12-15). Goal: phyz as a drop-in for MuJoCo
models on the CPU path. This file is written in two parts. **Part 1 (the
pre-registration) was committed before any phyz-vs-MuJoCo number existed** and
is not edited after scoring; corrections go in Part 2 with a note.

## Part 1 — pre-registration

### Reference

- MuJoCo **3.13.0** (Python package, test-only script
  `docs/mujoco-parity/mj_ref.py`; no Python in any library crate).
- MuJoCo Menagerie at commit **`c78175e250ba36b0c131b8886bdce64eb77bb22a`**,
  cloned over https.
- Booster K1 vendor MJCF: `~/Developer/booster_assets/robots/K1/K1_22dof.xml`
  (not in Menagerie).
- **MuJoCo runs every model as shipped** (its own timestep, integrator, cone,
  solver, solref/solimp). phyz runs with its defaults (`Simulator::new()`,
  semi-implicit Euler, its convex contact solve, `ContactMaterial::default()`)
  at the model's `<option timestep>`. Options are not matched: the question is
  what a user gets when they hand phyz the file.

### Model set (fixed)

| id | file | why |
|---|---|---|
| g1 | `unitree_g1/scene.xml` | humanoid |
| h1 | `unitree_h1/scene.xml` | humanoid, `<contact><exclude>` |
| t1 | `booster_t1/scene.xml` | humanoid |
| k1 | vendor `K1_22dof.xml` | humanoid, the model that NaN'd |
| apollo | `apptronik_apollo/scene.xml` | humanoid, `<contact><pair>` |
| go2 | `unitree_go2/scene.xml` | quadruped |
| a1 | `unitree_a1/scene.xml` | quadruped |
| anymal_c | `anybotics_anymal_c/scene.xml` | quadruped, exclude |
| barkour_vb | `google_barkour_vb/scene.xml` | quadruped |
| spot | `boston_dynamics_spot/scene.xml` | quadruped, exclude |
| cassie | `agility_cassie/scene.xml` | `<equality connect>` closed chains |
| 2f85 | `robotiq_2f85/scene.xml` | equality + fixed tendons |
| panda | `franka_emika_panda/scene.xml` | equality (finger joint coupling) + tendon |
| shadow | `shadow_hand/scene_right.xml` | fixed tendons (coupled finger joints) |

Initial state for both engines: the model's first `<keyframe>` (qpos, qvel,
ctrl) when it has one, else `qpos0` with zero ctrl. Controls are held constant
at that value for the whole rollout.

### Metrics and pass bars (fixed)

1. **loads** — `MjcfLoader::from_file` + `build_model` succeed, and phyz's
   `nv` equals MuJoCo's `nv`. Pass/fail.
2. **first-step error** — generalized acceleration at the initial state with
   **contact disabled** in both engines (MuJoCo `disableflags contact`; phyz
   `Simulator::step`), compared on every **non-free DOF** (hinge/slide), since
   phyz's free-joint coordinates differ from MuJoCo's (6 q's, angular first)
   and are compared in world space by metric 4 instead. Constraints the model
   declares (limits, equality, tendons) are active in both. Score:
   `‖a_phyz − a_mj‖∞ / max(‖a_mj‖∞, 1)`. **Pass ≤ 1e-3.**
3. **5 s finite** — 5 s of simulated time with contact, all of `q`, `v` finite
   at the end. Pass/fail.
4. **divergence at 1 s** — max over bodies of the world-position distance
   `‖x_phyz − x_mj‖` after 1 s of simulated time with contact. **Pass ≤ 5 cm;
   strong pass ≤ 1 cm.** A robot that falls in one engine and stands in the
   other fails this, by design.

A model's row is reported in full whatever it scores; a metric that cannot
be computed (e.g. the model does not load) is a fail, not a blank.

### Not claimed

- Bitwise agreement with MuJoCo: the contact models differ by design (phyz
  regularizes the normal row only; `docs/contact-audit.md`).
- Anything about the GPU path.

## Part 2 — results

Scored 2026-12-16 on branch `claude/distracted-northcutt-a083f1`, MuJoCo
3.13.0, Menagerie `c78175e2`. Harness: `crates/phyz/examples/mujoco_parity.rs`
+ `docs/mujoco-parity/mj_ref.py`. Bars as pre-registered.

| model | loads | first-step err (≤1e-3) | 5 s finite | div @1 s (≤5 cm) | diag: rigid-only err |
|---|---|---|---|---|---|
| g1 | pass | 4.2e-13 pass | pass | 0.28 cm **strong** | 4.2e-13 |
| h1 | pass | 6.6e-15 pass | pass | 12.8 cm FAIL | 6.2e-15 |
| t1 | pass | 2.4e-14 pass | pass | 0.06 cm **strong** | 2.4e-14 |
| k1 (vendor) | pass | 1.4e-14 pass | pass | 20.7 cm FAIL | 1.4e-14 |
| apollo | pass | 1.7e-14 pass | pass | 2.79 cm pass | 1.8e-14 |
| go2 | pass | 1.1e-1 FAIL | pass | 0.41 cm **strong** | 2.2e-16 |
| a1 | pass | 1.0e-14 pass | pass | 0.57 cm **strong** | 1.3e-14 |
| anymal_c | pass | 6.0e-14 pass | pass | 0.29 cm **strong** | 5.7e-14 |
| barkour_vb | pass | 6.5e-14 pass | pass | 0.80 cm **strong** | 6.3e-14 |
| spot | pass | 2.4e-14 pass | pass | 1.18 cm pass | 2.4e-14 |
| cassie | pass | 2.1e-2 FAIL | **FAIL** | 258 m FAIL | 2.1e-2 |
| 2f85 | pass | 3.5 FAIL | pass | 17 m FAIL | 3.5 |
| panda | pass | 5.1e-1 FAIL | pass | 2.6e-6 cm **strong** | 5.1e-1 |
| shadow | pass | 2.7e-1 FAIL | pass | 485 cm FAIL | 2.9e-15 |

**Totals:** loads 14/14; first-step 9/14; 5 s finite 13/14; 1 s divergence
9/14 (7 strong). Before this lane the vendor K1 diverged to NaN in every scene
and the Menagerie set was not runnable as a set (angle default, `ref`,
keyframes, pairs, equality, tendons all missing).

### What the failures are

- **go2 first step** — rigid-body dynamics agree to 2e-16 (diagnostic
  column). The gap is go2's `frictionloss="0.2"`: MuJoCo makes it a
  constraint that resists acceleration at rest; phyz's `tanh` friction is
  zero at zero velocity. phyz also puts `dt·damping` on the ABA diagonal,
  which MuJoCo's reported `qacc` does not include. Both are integrator /
  friction-model semantics, not loader bugs.
- **panda first step** — fingers start exactly at their 0.04 upper limit and
  the tendon actuator pushes into it. MuJoCo's limit constraint is active at
  the boundary; phyz's limit engages only past it. The 1 s trajectory still
  agrees to 2.6e-8 m.
- **h1, k1 at 1 s** — both stand on zero-ctrl motors (h1) or no actuators
  (vendor K1 file) and collapse; a collapse is chaotic, and the two contact
  models (phyz hard normal vs MuJoCo soft) send them down differently. Not a
  parity claim either way.
- **cassie** — loads, and after the `angle`/`ref` fixes its loop-closure
  residual at the keyframe matches MuJoCo's to every printed digit. The
  rollout diverges within 50 ms **even with the equalities removed**, so the
  cause is upstream of them: candidates are explicit joint springs
  (`stiffness` 1250–1500) on light links and the achilles rods' nearly
  massless spin axis (3.7e-6 kg·m²) on a ball joint. Not fixed.
- **2f85** — four-bar gripper closed by two `connect`s plus a `joint`
  equality, with a fixed-tendon actuator. It flies apart. The sequential
  (contact, then equality) projection is the first suspect; MuJoCo solves
  them together. Not fixed.

### What changed to get here

1. **K1 NaN** — explicit penalty joint limits (`k = 1000`, `d = 60`) on
   joints with `M ≈ 1e-3` (`dt·d/M ≈ 30`) blow up on first limit contact;
   head pitch gained ~4× per crossing. `LimitIntegration::Implicit` (opt-in,
   selected by phyz-mjcf) puts `dt·d + dt²·k` on the ABA diagonal.
2. **Implicit actuator velocity feedback** when the file says
   `integrator="implicit|implicitfast"` — on the ABA diagonal *and* the
   contact mass (ABA-only made t1 worse: 0.06 → 28 cm). Spot and apollo were
   explicitly unstable without it.
3. **Loader correctness**: `compiler angle` defaults to degree (MuJoCo's
   default; phyz assumed radian), `ctrlrange` never converted, joint `ref`,
   `biasprm[0]`, keyframes, `<contact><exclude>`, `<pair>` geoms collidable,
   every actuator kept so `ctrl` indices line up.
4. **Equality / tendons simulated**: connect, weld, joint, tendon equalities
   → `Model::equalities`, enforced by a soft (`τ = solref[0]`) velocity
   projection through `phyz-loop` after the contact solve; fixed tendons →
   passive spring/damper and actuator transmissions.

`<hfield>` is still dropped (no model in the set uses one).

## Speed (CPU contact step, K1)

Thread CPU µs/step, min of 3 interleaved rounds, same load window
(machine load average 130–145), `contact_speed` harness vs
`docs/contact-speed/mj_scenes.py`:

| scene | phyz (this branch) | phyz main | MuJoCo 3.13 | phyz / MuJoCo |
|---|---|---|---|---|
| k1u stance | 50.5 | 50.3 | 14.3 | 3.5× |
| k1u single | 46.9 | 47.2 | 14.5 | 3.2× |
| k1u step | 39.0 | 37.2 | 14.4 | 2.7× |
| k1m stance (vendor MJCF) | 1835 (finite) | 161 (NaN) | — | — |

**The 1.5× bar is not met.** The branch does not change k1u speed (identical
`state_hash`es). The named lever was tried and is a negative:
**tree-sparse `LᵀDL` forming the dense `M⁻¹`** (Featherstone RBDA §6.3, with
an op-for-op mirror in phyz-diff that kept `diff_convex_contact`'s
bit-identity gate green) was **0.89–0.93× (slower)**, assembly +4 µs
(`docs/mujoco-parity/ab_ltdl_negative.txt`); reverted. On a 28-DOF tree the
chain-walking sweeps cost what vectorized Gauss-Jordan does. The lever that
should pay is not forming `M⁻¹` at all — Delassus as `Yᵀ D⁻¹ Y` with
`Y = L⁻ᵀ Jᵀ` sparse on each contact's chain, `velocity_delta` by one
factored solve — which changes `ContactAssembly::inv_mass` (read by
phyz-diff) and is left as the next step. The vendor-MJCF K1 is now finite
but slow: mesh-hull contacts dominate (~1.8 ms/step).
