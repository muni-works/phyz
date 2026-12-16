# phyz-usd

Imports OpenUSD physics (UsdPhysics) into a `phyz_model::Model`: rigid
bodies, joints, colliders, mass, drives. It is pure Rust, with no C++ USD
install.

```rust,no_run
let usd = phyz_usd::load_file("h1.usda", &phyz_usd::UsdOptions::default())?;
let model = usd.model;              // ready for phyz::Simulator
for w in &usd.warnings { eprintln!("{w}"); }
# Ok::<(), phyz_usd::UsdError>(())
```

## Which USD reader, and why

Surveyed 2026-12-15:

| crate | what it is | verdict |
|---|---|---|
| [`openusd`](https://crates.io/crates/openusd) 0.9 (MIT) | Pure Rust. Reads and writes `.usda`, `.usdc` and `.usdz`. Full composition (LIVRPS, references, payloads, sublayers, variants, instancing). Passes the AOUSD core-spec parsing and composition suites. | **Used** |
| `openusd-rs` 0.1 | Pure Rust, "work in progress", last release 2025-07 | too early |
| `usd` 0.0.9, `pxr` 0.2 | Bindings to Pixar's C++ USD | need a C++ USD build; defeats `cargo add` |

So USDA, USDC and USDZ are all read, and composed the way Pixar's USD would
compose them.

## What is read

| USD | phyz |
|---|---|
| `PhysicsRigidBodyAPI` prim | body (the prim name is the body name) |
| `PhysicsMassAPI` `mass`, `centerOfMass`, `diagonalInertia`, `principalAxes` | `SpatialInertia` |
| `PhysicsRevoluteJoint`, `PrismaticJoint`, `SphericalJoint`, `FixedJoint` | the child body's joint |
| `body0`/`body1`, `localPos0/1`, `localRot0/1`, `axis` | joint frame and axis; the tree is built from joints, not the prim hierarchy |
| `lowerLimit`/`upperLimit` | limits (revolute: degrees → radians) |
| a body no joint reaches | floating base (free joint) |
| `PhysicsCollisionAPI` on `Cube`, `Sphere`, `Capsule`, `Cylinder`, `Mesh` | collision shapes (each prim's xform and scale applied) |
| `PhysicsDriveAPI:*` `stiffness`/`damping` | position servo (`kp` converted to per radian), or a velocity servo if stiffness is 0 |
| `MjcActuator` (`mjc:target`, `mjc:gear`, `mjc:ctrlRange`), from the MuJoCo USD converter | motor |
| `PhysicsScene` gravity; stage `metersPerUnit`, `kilogramsPerUnit`, `upAxis` | gravity, unit scaling, Y-up rotated to Z-up |
| xform ops: `transform`, `translate`, `orient`, `scale`, `rotateX/Y/Z`, `rotateXYZ`…, `!invert!`, `!resetXformStack!` | world poses |

Instance proxies are traversed, so Isaac's `instanceable` collision
references are seen.

## Limits (honest list)

Each of these produces a `warnings` entry instead of failing silently.

- **Tree only.** A joint that closes a loop, or one marked
  `excludeFromArticulation`, is skipped. `PhysicsJoint` (generic D6) and
  `PhysicsDistanceJoint` are skipped.
- **Mass must be authored.** Mass computed from collider density
  (`PhysicsMassAPI:density`) is not implemented; such a body gets 1 kg.
- **Spherical joints lose their cone limits.**
- **PhysX-specific schemas are ignored**: `PhysxJointAPI` armature,
  `PhysxLimitAPI`, `PhysxRigidBodyAPI`, articulation solver settings.
  Materials (`PhysicsMaterialAPI`) are not mapped either: phyz uses one
  contact material per simulator.
- **Drive targets are not applied.** A drive becomes a position servo whose
  target is `ctrl`. `targetPosition` is read but not set as a default `ctrl`.
- **Non-uniform scale on a rigid-body prim** is reported, and mass properties
  are not rescaled. Scale on a collider prim is applied to the shape.
- **Mesh colliders** are imported as triangle meshes. Isaac assets often use
  meshes, which make contact slower than the primitives in Newton or MJCF
  conversions.
- No time samples: the default (`timeCode` default) value is read.

## Tested on

- `tests/data/two_link.usda`, vendored. It uses an Isaac-style flat layout,
  rotated joint frames, a drive and limits in degrees. It is checked against
  the equivalent MJCF: DOFs, mass, world COM of every body at 20 random poses
  (to 1e-6 m), and world inertia tensors.
- **Unitree H1 from
  [newton-physics/newton-assets](https://github.com/newton-physics/newton-assets)**,
  in both layouts, against **Menagerie's `unitree_h1/h1.xml`**. That MJCF is
  what the USD was converted from; newton-assets' own `mjcf/h1.xml` is a
  different revision, with 0.55 kg ankles instead of 0.446 kg.
  - `usd_structured/h1.usda` (Newton: payload, sublayers, a USDC geometry
    library, nested bodies, primitive colliders).
  - `usd/h1_minimal.usda` (Isaac Lab: flat sibling bodies with world
    transforms, rotated joint frames, drives, collision meshes behind
    `instanceable` references). Its 3 colliders, on the ankles and torso, are
    all the asset has.

  For both, nq, nv, nbodies, nu and total mass match (51.437 kg). Every
  body's COM, relative to the root, matches at 10 random poses to 1e-4 m.
  These tests need local checkouts:
  `PHYZ_NEWTON_ASSETS=… PHYZ_MENAGERIE=… cargo test -p phyz-usd`.
