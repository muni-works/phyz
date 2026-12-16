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

(filled in after scoring)
