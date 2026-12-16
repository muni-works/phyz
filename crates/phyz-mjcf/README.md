# phyz-mjcf

MuJoCo MJCF model loading for phyz.

Parses MuJoCo's XML model format into a
[`phyz-model`](https://docs.rs/phyz-model) `Model`, so existing MuJoCo assets
run against phyz's dynamics.

## Example

```rust
use phyz_mjcf::MjcfLoader;

let xml = r#"
<mujoco>
  <worldbody>
    <body name="pole">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"#;

let loader = MjcfLoader::from_xml_str(xml).unwrap();
let model = loader.build_model();
println!("{} bodies, nq={} nv={}", model.nbodies(), model.nq, model.nv);
```

Or straight from disk with `MjcfLoader::from_file("models/ant.xml")`.

Anything the parser understood but the `Model` cannot represent is reported
rather than dropped silently:

```rust
use phyz_mjcf::MjcfLoader;

let loader = MjcfLoader::from_xml_str("<mujoco><worldbody/></mujoco>").unwrap();
for note in loader.unsupported() {
    eprintln!("{}: {}", note.tag, note.detail);
}
```

Malformed input is always an error, never a panic and never a silently
substituted default. Errors name the element and attribute they came from:

```text
<body> attribute 'euler' has invalid value "1 2": expected 3 numbers, found 2
<include file="scene.xml"> could not be read: No such file or directory (os error 2)
```

## Coverage

MJCF is large; this parser targets the subset needed for articulated
rigid-body models.

| Area | Support |
| --- | --- |
| `<compiler>` | `angle` (default `degree`, as MuJoCo), `coordinate` (local only), `eulerseq`, `meshdir`, `assetdir` |
| `<option>` | `gravity`, `timestep`, `integrator` (`implicit`/`implicitfast` → implicit actuator velocity feedback) |
| `<default>` | named classes, arbitrary nesting with inheritance, `class` and `childclass` |
| Bodies | `<body>`, `<inertial>` (`diaginertia` and `fullinertia`); inertia is derived from geoms + `density` when `<inertial>` is absent |
| Joints | `hinge`, `slide`, `ball`, `free`, `<freejoint>`, `range`/`limited` (implicit limits), `ref`, `damping`, `armature`, `stiffness`, `springref`, `frictionloss` |
| Orientation | `quat`, `euler` (with `eulerseq` case rules), `axisangle`, `xyaxes`, `zaxis`, `fromto` |
| Geoms | `sphere`, `capsule`, `box`, `cylinder`, `plane`, `mesh` |
| Actuators | `motor`, `position`, `velocity`, `general` (joint and fixed-tendon transmissions; `biasprm[0]`) |
| Equality | `connect`, `weld`, `joint` (linear `polycoef`), `tendon` (fixed tendons), with `solref[0]` as the relaxation time |
| Tendons | `<fixed>`: passive `stiffness`/`damping`/`springlength`, actuator transmissions |
| Contact | `<exclude>`; `<pair>` geoms are made collidable |
| Keyframes | `<key>` `qpos`/`qvel`/`ctrl` → `MjcfLoader::keyframe_state` |
| Sensors | `<sensor>` elements recorded as `SensorElement` |
| Assets | `<mesh>` (STL binary/ASCII, OBJ) |
| Files | `<include>`, with cycle detection |

`DefaultsManager` implements MJCF's `<default>` class inheritance, so attributes
resolve the way MuJoCo resolves them rather than being read literally off each
element.

Every geom is carried into `Body::collisions` (or `Body::visuals`, for
`contype="0" conaffinity="0"`) as a `GeomInstance` with its own body-relative
pose, since a `fromto` capsule sits at its midpoint rather than the body origin.
`Body::geometry` mirrors the first centred collision shape so single-shape
consumers keep working.

Actuators use MuJoCo's affine model, so `position` and `velocity` servos are
special cases of `general` rather than separate code paths:

```text
force = gear * (gain * ctrl + bias_q * q + bias_v * v)
```

## Known gaps

Each of these is reported through `MjcfLoader::unsupported()` when a model uses
it.

**Blocked on `phyz-collision`:**

- Meshes are loaded and become `Geometry::Mesh`, which phyz-collision treats as
  a convex hull. Non-convex meshes will collide as their hull.
- `ellipsoid` geoms have no phyz equivalent.

**Simulated, with these limits** (see `docs/mujoco-parity.md`):

- Equality constraints are enforced by `Simulator::step_with_contacts` as a
  soft velocity projection after the contact solve (through `phyz-loop`),
  not inside it; `site1`/`site2` endpoints, `distance` and `flex` equalities
  are skipped and reported. Nonlinear `polycoef` terms are ignored.
- Fixed-tendon `range` limits are not enforced; spatial tendons and their
  actuators are not supported (the actuator is kept with zero gear so
  control indices still line up).
- `<pair>` per-pair `condim`/`friction`/`solref` overrides are ignored, and
  pair geoms also collide outside their pair.
- `<hfield>` is still dropped: phyz has heightfield ground contact
  (`Simulator::step_with_contacts_heightfield`), but the loader does not yet
  build one from the asset.

**Not modelled:**

- Actuators with tendon/site/body transmissions (only joint transmissions are
  carried into the `Model`).
- `<texture>` and `<material>`, since phyz has no renderer to hand them to.

## Measuring coverage

`cargo run -p phyz-mjcf --example mjcf_coverage -- <file-or-dir>...` reports
bodies, DOFs, actuators, collision shapes, and gap notes for a set of models.

## Part of phyz

[`phyz`](https://github.com/ecto/phyz) is an open-source differentiable
multi-physics simulation workspace in pure Rust. Each crate is independent —
adding this one does not pull in the rest.

Licensed under [MIT](https://github.com/ecto/phyz/blob/main/LICENSE).
