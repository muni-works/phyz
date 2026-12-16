//! phyz-usd against MJCF ground truth: the same robot described both ways
//! must agree on DOFs, mass, and world-frame COM positions at random poses.

use phyz_math::Vec3;
use phyz_model::{Model, State};
use phyz_usd::{UsdOptions, load_file};

/// The vendored `two_link.usda`, written as MJCF.
const TWO_LINK_MJCF: &str = r#"
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <inertial pos="0 0 0" mass="2" diaginertia="0.02 0.03 0.04"/>
      <body name="link1" pos="0.2 0 0">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-90 45"/>
        <inertial pos="0.1 0 0" mass="1" diaginertia="0.01 0.02 0.03"/>
        <body name="link2" pos="0.2 0 0">
          <joint name="elbow" type="hinge" axis="0 0 1"/>
          <inertial pos="0.05 0.02 0" mass="0.5" diaginertia="0.004 0.005 0.006" quat="0.9238795 0 0 0.3826834"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"#;

fn data(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// World COM of every body, by name.
fn coms(model: &Model, q: &[f64]) -> Vec<(String, Vec3)> {
    let mut s: State = model.default_state();
    s.q.as_mut_slice().copy_from_slice(q);
    let (x, _) = phyz_rigid::forward_kinematics(model, &s);
    model
        .bodies
        .iter()
        .zip(&x)
        .map(|(b, x)| (b.name.clone(), x.rot.transpose() * b.inertia.com + x.pos))
        .collect()
}

fn total_mass(m: &Model) -> f64 {
    m.bodies.iter().map(|b| b.inertia.mass).sum()
}

/// Rotational inertia about the COM, in world axes, at q = 0.
fn world_inertia(model: &Model, name: &str) -> phyz_math::Mat3 {
    let s = model.default_state();
    let (x, _) = phyz_rigid::forward_kinematics(model, &s);
    let i = model.bodies.iter().position(|b| b.name == name).unwrap();
    let r = x[i].rot.transpose();
    r * model.bodies[i].inertia.inertia * r.transpose()
}

/// Deterministic pseudo-random poses.
fn poses(nq: usize, n: usize) -> Vec<Vec<f64>> {
    let mut seed = 0x9e3779b97f4a7c15u64;
    (0..n)
        .map(|_| {
            (0..nq)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed as f64 / u64::MAX as f64 - 0.5) * 2.0
                })
                .collect()
        })
        .collect()
}

#[test]
fn two_link_matches_mjcf() {
    let usd = load_file(data("two_link.usda"), &UsdOptions::default()).unwrap();
    assert!(usd.warnings.is_empty(), "{:#?}", usd.warnings);
    let mj = phyz_mjcf::MjcfLoader::from_xml_str(TWO_LINK_MJCF)
        .unwrap()
        .build_model();
    let m = &usd.model;
    assert_eq!((m.nq, m.nv, m.nbodies()), (mj.nq, mj.nv, mj.nbodies()));
    assert!((total_mass(m) - total_mass(&mj)).abs() < 1e-9);
    assert!((m.gravity.z + 9.81).abs() < 1e-5);

    // Limits in radians, drive -> position servo with kp per radian.
    let sh = &m.joints[m.joint_index("shoulder").unwrap()];
    let [lo, hi] = sh.limits.unwrap();
    assert!((lo + 90f64.to_radians()).abs() < 1e-6 && (hi - 45f64.to_radians()).abs() < 1e-6);
    assert_eq!(m.actuators.len(), 1);
    assert!((m.actuators[0].gain - 10.0 * 180.0 / std::f64::consts::PI).abs() < 1e-6);

    // Colliders: a box on the base, an X-axis capsule offset along link1.
    assert_eq!(m.bodies[0].collisions.len(), 1);
    assert_eq!(m.bodies[1].collisions.len(), 1);

    for q in poses(m.nq, 20) {
        for ((n1, a), (n2, b)) in coms(m, &q).into_iter().zip(coms(&mj, &q)) {
            assert_eq!(n1, n2);
            assert!(
                (a - b).norm() < 1e-6,
                "{n1} at {q:?}: usd {a:?} vs mjcf {b:?}"
            );
        }
    }
    for name in ["base", "link1", "link2"] {
        let d = world_inertia(m, name) - world_inertia(&mj, name);
        assert!(d.norm_sq().sqrt() < 1e-7, "{name} inertia differs: {d:?}");
    }
}

/// Unitree H1 from newton-physics/newton-assets (`usd_structured`, made by
/// the MuJoCo USD converter from Menagerie's H1) against Menagerie's MJCF.
/// newton-assets' own `mjcf/h1.xml` is a different revision (heavier ankles,
/// `_joint` names) and is not the source. Not vendored (~100 MB with meshes):
/// set `PHYZ_NEWTON_ASSETS` and `PHYZ_MENAGERIE` to checkouts to run it.
#[test]
fn newton_h1_matches_menagerie() {
    let (Ok(root), Ok(men)) = (
        std::env::var("PHYZ_NEWTON_ASSETS"),
        std::env::var("PHYZ_MENAGERIE"),
    ) else {
        eprintln!("PHYZ_NEWTON_ASSETS / PHYZ_MENAGERIE not set; skipping");
        return;
    };
    let usd = load_file(
        format!("{root}/unitree_h1/usd_structured/h1.usda"),
        &UsdOptions::default(),
    )
    .unwrap();
    for w in &usd.warnings {
        eprintln!("warning: {w}");
    }
    let mj = phyz_mjcf::MjcfLoader::from_file(format!("{men}/unitree_h1/h1.xml"))
        .unwrap()
        .build_model();
    let m = &usd.model;
    compare_to_mjcf(m, &mj);
}

/// The Isaac Lab layout of the same robot (flat sibling bodies, rotated joint
/// frames, instanced mesh colliders), against the same Menagerie MJCF.
#[test]
fn isaac_h1_matches_menagerie() {
    let (Ok(root), Ok(men)) = (
        std::env::var("PHYZ_NEWTON_ASSETS"),
        std::env::var("PHYZ_MENAGERIE"),
    ) else {
        return;
    };
    let usd = load_file(
        format!("{root}/unitree_h1/usd/h1_minimal.usda"),
        &UsdOptions::default(),
    )
    .unwrap();
    for w in &usd.warnings {
        eprintln!("warning: {w}");
    }
    let mj = phyz_mjcf::MjcfLoader::from_file(format!("{men}/unitree_h1/h1.xml"))
        .unwrap()
        .build_model();
    compare_to_mjcf(&usd.model, &mj);
}

/// DOFs, mass, and world body COMs at random poses (joints matched by name).
fn compare_to_mjcf(m: &Model, mj: &Model) {
    assert_eq!(
        (m.nq, m.nv, m.nbodies(), m.nu()),
        (mj.nq, mj.nv, mj.nbodies(), mj.nu())
    );
    assert!(
        (total_mass(m) - total_mass(mj)).abs() < 1e-4,
        "{} vs {}",
        total_mass(m),
        total_mass(mj)
    );
    let ncol = |m: &Model| m.bodies.iter().map(|b| b.collisions.len()).sum::<usize>();
    eprintln!("colliders: usd {} mjcf {}", ncol(m), ncol(mj));
    // Joint order and joint-prim names may differ (the converter renames
    // clashes), so DOFs are matched through the child body's name, and COMs
    // are compared relative to the root body's origin (assets differ in where
    // they spawn the robot).
    for q in poses(m.nq, 10) {
        let mut q_mj = vec![0.0; mj.nq];
        for b in &m.bodies {
            let (ji, n) = (b.joint_idx, m.joints[b.joint_idx].ndof());
            let k = mj
                .bodies
                .iter()
                .find(|c| c.name == b.name)
                .unwrap_or_else(|| panic!("body {} not in MJCF", b.name))
                .joint_idx;
            assert_eq!(mj.joints[k].ndof(), n, "{}", b.name);
            q_mj[mj.q_offsets[k]..mj.q_offsets[k] + n]
                .copy_from_slice(&q[m.q_offsets[ji]..m.q_offsets[ji] + n]);
        }
        let rel = |m: &Model, q: &[f64]| -> std::collections::HashMap<String, Vec3> {
            let c = coms(m, q);
            let mut s = m.default_state();
            s.q.as_mut_slice().copy_from_slice(q);
            let o = phyz_rigid::forward_kinematics(m, &s).0[0].pos;
            c.into_iter().map(|(n, x)| (n, x - o)).collect()
        };
        let a = rel(m, &q);
        for (name, b) in rel(mj, &q_mj) {
            let a = a[&name];
            assert!((a - b).norm() < 1e-4, "{name}: usd {a:?} vs mjcf {b:?}");
        }
    }
}
