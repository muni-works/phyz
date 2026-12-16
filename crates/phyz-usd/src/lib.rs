//! OpenUSD importer for phyz: reads **UsdPhysics** (rigid bodies, joints,
//! colliders, mass) into a [`phyz_model::Model`].
//!
//! ```no_run
//! let usd = phyz_usd::load_file("h1.usda", &phyz_usd::UsdOptions::default())?;
//! println!("{} bodies, nv = {}", usd.model.nbodies(), usd.model.nv);
//! for w in &usd.warnings { eprintln!("phyz-usd: {w}"); }
//! # Ok::<(), phyz_usd::UsdError>(())
//! ```
//!
//! Reading and composition are done by the pure-Rust [`openusd`] crate, so
//! `.usda`, `.usdc` and `.usdz` all work, as do references, payloads,
//! sublayers, variants and instancing. This crate interprets the composed
//! stage:
//!
//! | USD | phyz |
//! |---|---|
//! | `PhysicsRigidBodyAPI` prim | a body |
//! | `PhysicsMassAPI` `mass`, `centerOfMass`, `diagonalInertia`, `principalAxes` | `SpatialInertia` |
//! | `PhysicsRevoluteJoint` / `PrismaticJoint` / `SphericalJoint` / `FixedJoint` | the joint into the child body |
//! | `localPos0/1`, `localRot0/1`, `axis`, `lowerLimit`/`upperLimit` (degrees for revolute) | joint frame, axis, limits |
//! | a body no joint reaches | floating base (free joint) |
//! | `PhysicsCollisionAPI` on `Cube`/`Sphere`/`Capsule`/`Cylinder`/`Mesh` | collision `GeomInstance` |
//! | `PhysicsDriveAPI` (stiffness/damping) | position or velocity servo actuator |
//! | `MjcActuator` (`mjc:target`, `mjc:gear`, `mjc:ctrlRange`) | motor actuator |
//! | `PhysicsScene` gravity, stage `metersPerUnit`, `kilogramsPerUnit`, `upAxis` | gravity and unit scaling |
//!
//! Anything read but not representable is reported in
//! [`UsdModel::warnings`], never silently dropped. The full list of limits is
//! in the crate README.

#![warn(missing_docs)]

mod xform;

use std::collections::{HashMap, HashSet, VecDeque};

use openusd::usd::{Prim, PrimPredicate, Stage};
use openusd::vt::Value;
use phyz_math::{Mat3, Quat, SpatialInertia, Vec3};
use phyz_model::{Actuator, GeomInstance, Geometry, Joint, Model, ModelBuilder};

pub use xform::Pose;

/// Errors that stop an import. Recoverable problems are warnings instead.
#[derive(Debug, thiserror::Error)]
pub enum UsdError {
    /// The stage could not be opened or composed.
    #[error("USD: {0}")]
    Usd(String),
    /// The stage has no `PhysicsRigidBodyAPI` prims.
    #[error("no rigid bodies (PhysicsRigidBodyAPI) found in the stage")]
    NoBodies,
}

fn usd<E: std::fmt::Display>(e: E) -> UsdError {
    UsdError::Usd(e.to_string())
}

/// Import options.
#[derive(Debug, Clone)]
pub struct UsdOptions {
    /// Simulation timestep. USD has no standard timestep attribute.
    pub dt: f64,
    /// Only import bodies under this prim path (e.g. `/World/Robot`).
    /// `None` imports every rigid body in the stage.
    pub root: Option<String>,
}

impl Default for UsdOptions {
    fn default() -> Self {
        Self {
            dt: 0.002,
            root: None,
        }
    }
}

/// An imported model plus what the importer had to approximate or drop.
#[derive(Debug)]
pub struct UsdModel {
    /// The phyz model. Body names are the USD prim names; joint names the
    /// joint prim names.
    pub model: Model,
    /// The USD prim path of each body, parallel to `model.bodies`.
    pub body_paths: Vec<String>,
    /// Things that were read but could not be represented faithfully.
    pub warnings: Vec<String>,
}

/// Open and import a USD file (`.usda`, `.usdc`, `.usdz`, or `.usd`).
pub fn load_file(
    path: impl AsRef<std::path::Path>,
    options: &UsdOptions,
) -> Result<UsdModel, UsdError> {
    let path = path.as_ref();
    let stage = Stage::open(&path.to_string_lossy()).map_err(usd)?;
    let mut warnings: Vec<String> = stage
        .composition_errors()
        .iter()
        .map(|e| format!("composition: {e}"))
        .collect();
    let model = import(&stage, options, &mut warnings)?;
    Ok(UsdModel {
        model: model.0,
        body_paths: model.1,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Value helpers

/// Any scalar or small fixed vector/quaternion USD value as f64s.
pub(crate) fn floats(v: &Value) -> Option<Vec<f64>> {
    Some(match v {
        Value::Float(x) => vec![*x as f64],
        Value::Double(x) => vec![*x],
        Value::Half(x) => vec![f64::from(*x)],
        Value::Int(x) => vec![*x as f64],
        Value::Vec3f(a) => vec![a.x as f64, a.y as f64, a.z as f64],
        Value::Vec3d(a) => vec![a.x, a.y, a.z],
        Value::Vec3h(a) => vec![f64::from(a.x), f64::from(a.y), f64::from(a.z)],
        Value::Quatf(q) => vec![q.w as f64, q.x as f64, q.y as f64, q.z as f64],
        Value::Quatd(q) => vec![q.w, q.x, q.y, q.z],
        Value::Quath(q) => vec![
            f64::from(q.w),
            f64::from(q.x),
            f64::from(q.y),
            f64::from(q.z),
        ],
        Value::Matrix4d(m) => m.0.to_vec(),
        _ => return None,
    })
}

pub(crate) fn attr(prim: &Prim, name: &str) -> Option<Vec<f64>> {
    let v = prim.attribute(name).get::<Value>().ok().flatten()?;
    floats(&v)
}

fn attr1(prim: &Prim, name: &str) -> Option<f64> {
    attr(prim, name).and_then(|v| v.first().copied())
}

fn attr3(prim: &Prim, name: &str) -> Option<Vec3> {
    attr(prim, name)
        .filter(|v| v.len() == 3)
        .map(|v| Vec3::new(v[0], v[1], v[2]))
}

/// A USD quaternion `(w, x, y, z)` as a rotation matrix.
pub(crate) fn quat_mat(v: &[f64]) -> Mat3 {
    Quat::new(v[0], v[1], v[2], v[3]).normalize().to_matrix()
}

fn attr_rot(prim: &Prim, name: &str) -> Mat3 {
    attr(prim, name)
        .filter(|v| v.len() == 4)
        .map_or_else(Mat3::identity, |v| quat_mat(&v))
}

fn token(prim: &Prim, name: &str) -> Option<String> {
    match prim.attribute(name).get::<Value>().ok().flatten()? {
        Value::Token(t) => Some(t.as_str().to_string()),
        Value::String(s) => Some(s),
        _ => None,
    }
}

fn target(prim: &Prim, rel: &str) -> Option<String> {
    prim.relationship(rel)
        .targets()
        .ok()
        .and_then(|t| t.first().map(|p| p.to_string()))
}

fn has_api(prim: &Prim, api: &str) -> bool {
    prim.has_api_schema(api).unwrap_or(false)
}

fn type_name(prim: &Prim) -> String {
    prim.type_name()
        .ok()
        .flatten()
        .map(|t| t.as_str().to_string())
        .unwrap_or_default()
}

fn axis_vec(axis: &str) -> Vec3 {
    match axis {
        "X" => Vec3::new(1.0, 0.0, 0.0),
        "Y" => Vec3::new(0.0, 1.0, 0.0),
        _ => Vec3::new(0.0, 0.0, 1.0),
    }
}

/// Rotation taking +Z onto the given axis token (for capsules/cylinders).
fn z_to_axis(axis: &str) -> Mat3 {
    match axis {
        // Rotate +Z onto +X: +90° about Y. Onto +Y: -90° about X.
        "X" => Mat3::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0),
        "Y" => Mat3::new(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0),
        _ => Mat3::identity(),
    }
}

// ---------------------------------------------------------------------------
// Import

struct UsdJoint {
    path: String,
    name: String,
    kind: String,
    body0: Option<String>,
    body1: Option<String>,
    local0: Pose,
    local1: Pose,
    axis: String,
    limits: Option<[f64; 2]>,
    drive: Option<(f64, f64, f64)>,
}

fn import(
    stage: &Stage,
    opts: &UsdOptions,
    warnings: &mut Vec<String>,
) -> Result<(Model, Vec<String>), UsdError> {
    // Units and up axis.
    let meta = |k: &str| stage.stage_metadata(k).ok().flatten();
    let mpu = meta("metersPerUnit")
        .and_then(|v| floats(&v))
        .map_or(1.0, |v| v[0]);
    let kpu = meta("kilogramsPerUnit")
        .and_then(|v| floats(&v))
        .map_or(1.0, |v| v[0]);
    let up = match meta("upAxis") {
        Some(Value::Token(t)) => t.as_str().to_string(),
        Some(Value::String(s)) => s,
        _ => "Z".into(),
    };
    // phyz is Z-up. A Y-up stage is rotated +90° about X (Y -> Z).
    let up_rot = if up == "Y" {
        Mat3::new(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
    } else {
        Mat3::identity()
    };
    let world_fix = Pose {
        rot: up_rot,
        pos: Vec3::zeros(),
    };

    // One pass over the composed stage, through instance proxies so that
    // instanced collision meshes (Isaac's `instanceable` references) are seen.
    let mut paths = Vec::new();
    stage
        .traverse(PrimPredicate::DEFAULT_PROXIES, |p| paths.push(p.clone()))
        .map_err(usd)?;
    let in_root = |p: &str| {
        opts.root
            .as_deref()
            .is_none_or(|r| p == r || p.starts_with(&format!("{r}/")))
    };

    let mut bodies: Vec<String> = Vec::new();
    let mut body_set: HashSet<String> = HashSet::new();
    let mut joints: Vec<UsdJoint> = Vec::new();
    let mut colliders: Vec<String> = Vec::new();
    let mut mjc_actuators: Vec<String> = Vec::new();
    let mut gravity = Vec3::new(0.0, 0.0, -9.81);
    let mut skipped_kinds: HashMap<String, usize> = HashMap::new();

    for path in &paths {
        let ps = path.to_string();
        let Ok(prim) = stage.prim(path.clone()) else {
            continue;
        };
        let ty = type_name(&prim);
        if ty == "PhysicsScene" {
            let mag = attr1(&prim, "physics:gravityMagnitude").unwrap_or(9.81 / mpu);
            let dir = attr3(&prim, "physics:gravityDirection").unwrap_or(Vec3::new(0.0, 0.0, -1.0));
            let dir = if dir.norm() > 0.0 {
                dir / dir.norm()
            } else {
                Vec3::new(0.0, 0.0, -1.0)
            };
            gravity = up_rot * dir * (mag * mpu);
            continue;
        }
        if !in_root(&ps) {
            continue;
        }
        if has_api(&prim, "PhysicsRigidBodyAPI") {
            if prim
                .attribute("physics:rigidBodyEnabled")
                .get::<bool>()
                .ok()
                .flatten()
                == Some(false)
            {
                warnings.push(format!(
                    "{ps}: rigidBodyEnabled = false, treated as static and skipped"
                ));
            } else {
                body_set.insert(ps.clone());
                bodies.push(ps.clone());
            }
        }
        if has_api(&prim, "PhysicsCollisionAPI") {
            colliders.push(ps.clone());
        }
        if ty == "MjcActuator" {
            mjc_actuators.push(ps.clone());
        }
        if ty.starts_with("Physics") && ty.ends_with("Joint") {
            if prim
                .attribute("physics:jointEnabled")
                .get::<bool>()
                .ok()
                .flatten()
                == Some(false)
            {
                continue;
            }
            if prim
                .attribute("physics:excludeFromArticulation")
                .get::<bool>()
                .ok()
                .flatten()
                == Some(true)
            {
                warnings.push(format!(
                    "{ps}: excludeFromArticulation (a loop closure) is not supported; skipped"
                ));
                continue;
            }
            let kind = ty
                .trim_start_matches("Physics")
                .trim_end_matches("Joint")
                .to_string();
            let s = |v: Vec3| v * mpu;
            let local = |pos: &str, rot: &str| Pose {
                rot: attr_rot(&prim, rot),
                pos: s(attr3(&prim, pos).unwrap_or_else(Vec3::zeros)),
            };
            let lo = attr1(&prim, "physics:lowerLimit");
            let hi = attr1(&prim, "physics:upperLimit");
            let limits = match (lo, hi) {
                (Some(l), Some(h))
                    if l.is_finite() && h.is_finite() && l <= h && l > -1e30 && h < 1e30 =>
                {
                    let k = if kind == "Revolute" {
                        std::f64::consts::PI / 180.0
                    } else {
                        mpu
                    };
                    Some([l * k, h * k])
                }
                _ => None,
            };
            // PhysicsDriveAPI:<angular|linear|X|...>: first instance with a gain wins.
            let mut drive = None;
            for inst in prim
                .api_schema_instance_names("PhysicsDriveAPI")
                .unwrap_or_default()
            {
                let n = inst.as_str();
                let kp = attr1(&prim, &format!("drive:{n}:physics:stiffness")).unwrap_or(0.0);
                let kd = attr1(&prim, &format!("drive:{n}:physics:damping")).unwrap_or(0.0);
                let tgt = attr1(&prim, &format!("drive:{n}:physics:targetPosition")).unwrap_or(0.0);
                if kp != 0.0 || kd != 0.0 {
                    drive = Some((kp, kd, tgt));
                    break;
                }
            }
            joints.push(UsdJoint {
                path: ps.clone(),
                name: path.name().unwrap_or_default().to_string(),
                kind,
                body0: target(&prim, "physics:body0"),
                body1: target(&prim, "physics:body1"),
                local0: local("physics:localPos0", "physics:localRot0"),
                local1: local("physics:localPos1", "physics:localRot1"),
                axis: token(&prim, "physics:axis").unwrap_or_else(|| "X".into()),
                limits,
                drive,
            });
        } else if ty == "PhysicsJoint" || ty == "PhysicsDistanceJoint" {
            *skipped_kinds.entry(ty).or_default() += 1;
        }
    }
    for (k, n) in skipped_kinds {
        warnings.push(format!(
            "{n} {k} prim(s): generic/distance joints are not supported; skipped"
        ));
    }
    if bodies.is_empty() {
        return Err(UsdError::NoBodies);
    }

    // World pose of every prim we need, scaled to metres and made Z-up.
    let mut xf = xform::Cache::new(stage, mpu);
    let world = |xf: &mut xform::Cache, p: &str| world_fix.then(&xf.world(p));

    // Joint endpoints refer to rigid-body prims; anything else (empty or a
    // non-body prim) is the world.
    let as_body = |p: &Option<String>| p.as_ref().filter(|p| body_set.contains(*p)).cloned();

    // Spanning tree, breadth first from the roots. A root is a body no joint
    // reaches from another body; it is attached to the world by its joint to
    // the world if it has one, else by a free joint.
    let mut adj: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, j) in joints.iter().enumerate() {
        for b in [as_body(&j.body0), as_body(&j.body1)].into_iter().flatten() {
            adj.entry(b).or_default().push(i);
        }
    }
    let world_joint_of = |b: &str| {
        joints.iter().position(|j| {
            let (b0, b1) = (as_body(&j.body0), as_body(&j.body1));
            (b0.is_none() && b1.as_deref() == Some(b)) || (b1.is_none() && b0.as_deref() == Some(b))
        })
    };
    let has_parent_joint: HashSet<String> = joints
        .iter()
        .filter(|j| as_body(&j.body0).is_some())
        .filter_map(|j| as_body(&j.body1))
        .collect();

    // (body path, parent body path or None, joint index or None, reversed)
    let mut order: Vec<(String, Option<String>, Option<usize>, bool)> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut used: HashSet<usize> = HashSet::new();
    // Natural roots first; then any body still unvisited (a pure cycle has
    // no natural root, so its first body becomes one).
    let roots: Vec<String> = bodies
        .iter()
        .filter(|b| !has_parent_joint.contains(*b))
        .cloned()
        .collect();
    for root in roots.into_iter().chain(bodies.iter().cloned()) {
        if visited.contains(&root) {
            continue;
        }
        visited.insert(root.clone());
        let wj = world_joint_of(&root);
        if let Some(i) = wj {
            used.insert(i);
        }
        order.push((root.clone(), None, wj, false));
        let mut queue = VecDeque::from([root]);
        while let Some(b) = queue.pop_front() {
            for &i in adj.get(&b).map(Vec::as_slice).unwrap_or(&[]) {
                if used.contains(&i) {
                    continue;
                }
                let j = &joints[i];
                let (b0, b1) = (as_body(&j.body0), as_body(&j.body1));
                let (child, reversed) = match (b0.as_deref() == Some(b.as_str()), b1.clone()) {
                    (true, Some(c)) => (c, false),
                    _ => match b0 {
                        Some(c) if b1.as_deref() == Some(b.as_str()) => (c, true),
                        _ => continue,
                    },
                };
                used.insert(i);
                if visited.contains(&child) {
                    warnings.push(format!(
                        "{}: closes a kinematic loop; phyz is tree-only, joint skipped",
                        j.path
                    ));
                    continue;
                }
                if reversed {
                    warnings.push(format!(
                        "{}: body0 is the child in the tree; joint inverted",
                        j.path
                    ));
                }
                visited.insert(child.clone());
                order.push((child.clone(), Some(b.clone()), Some(i), reversed));
                queue.push_back(child);
            }
        }
    }

    // Each phyz body frame is the joint frame on that body (so the joint
    // rotates about the body origin); a root's frame is its prim frame.
    let mut frame: HashMap<String, Pose> = HashMap::new();
    let mut index: HashMap<String, i32> = HashMap::new();
    let mut builder = ModelBuilder::new().gravity(gravity).dt(opts.dt);
    let mut body_paths = Vec::new();
    let mut joint_of_body: Vec<Option<usize>> = Vec::new();

    for (bpath, parent, ji, reversed) in &order {
        let wb = world(&mut xf, bpath);
        let j = ji.map(|i| &joints[i]);
        // Frame of the joint on the child (`local_c`) and on the parent (`local_p`).
        let (local_c, local_p) = match j {
            Some(j) if !*reversed => (j.local1.clone(), j.local0.clone()),
            Some(j) => (j.local0.clone(), j.local1.clone()),
            None => (Pose::identity(), Pose::identity()),
        };
        let f_child = if j.is_some() {
            wb.then(&local_c)
        } else {
            wb.clone()
        };
        let f_parent = match parent {
            Some(p) => frame[p].clone(),
            None => Pose::identity(),
        };
        // The joint frame as seen from the parent: through the parent prim if
        // there is one, else the world anchor the joint names.
        let joint_world = match (parent, j) {
            (Some(p), Some(_)) => world(&mut xf, p).then(&local_p),
            (None, Some(_)) => {
                // Joint to the world: localPos on the world side is in world coords.
                world_fix.then(&local_p)
            }
            _ => f_child.clone(),
        };
        let parent_to_joint = f_parent.inverse().then(&joint_world).to_spatial();
        let pidx = parent.as_ref().map_or(-1, |p| index[p]);
        let name = bpath.rsplit('/').next().unwrap_or(bpath).to_string();

        // At q = 0 the joint frame seen from body0 must coincide with the
        // one seen from body1; if the asset disagrees, body0's side wins.
        if let Some(j) = j {
            let err = (joint_world.pos - f_child.pos).norm();
            if err > 1e-4 {
                warnings.push(format!(
                    "{}: joint frames disagree by {err:.2e} m at rest; using body0's",
                    j.path
                ));
            }
        }

        let mut joint = match j.map(|j| j.kind.as_str()) {
            None => Joint::free(parent_to_joint),
            Some("Revolute") => {
                let mut jt = Joint::revolute(parent_to_joint);
                jt.axis = axis_vec(&j.unwrap().axis);
                jt
            }
            Some("Prismatic") => Joint::prismatic(parent_to_joint, axis_vec(&j.unwrap().axis)),
            Some("Spherical") => Joint::spherical(parent_to_joint),
            Some("Fixed") => Joint::fixed(parent_to_joint),
            Some(other) => {
                warnings.push(format!(
                    "{}: joint type {other} not supported; welded",
                    j.unwrap().path
                ));
                Joint::fixed(parent_to_joint)
            }
        };
        if let Some(j) = j {
            joint.name = j.name.clone();
            if j.kind == "Revolute" || j.kind == "Prismatic" {
                joint.limits = j.limits;
                if *reversed {
                    joint.axis = -joint.axis;
                }
            }
        } else {
            joint.name = format!("{name}_root");
        }
        if j.is_some_and(|j| j.kind == "Spherical") {
            warnings.push(format!(
                "{}: spherical cone limits are not imported",
                j.unwrap().path
            ));
        }

        let prim = stage.prim(bpath.as_str()).map_err(usd)?;
        let inertia = body_inertia(&prim, &wb, &f_child, kpu, mpu, bpath, warnings);
        let s = xf.world_scale(bpath);
        if (s - Vec3::new(1.0, 1.0, 1.0)).norm() > 1e-6 {
            warnings.push(format!(
                "{bpath}: body prim is scaled {s:?}; mass properties are not rescaled"
            ));
        }
        builder = builder.add_body(&name, pidx, joint, inertia);
        index.insert(bpath.clone(), body_paths.len() as i32);
        frame.insert(bpath.clone(), f_child);
        body_paths.push(bpath.clone());
        joint_of_body.push(*ji);
    }
    let mut model = builder.build();

    // Colliders: attach to the nearest rigid-body ancestor (or self).
    let mut unsupported_shapes: HashMap<String, usize> = HashMap::new();
    let mut orphan = 0usize;
    for c in &colliders {
        let owner = std::iter::successors(Some(c.as_str()), |p| {
            p.rfind('/').filter(|&i| i > 0).map(|i| &p[..i])
        })
        .find(|p| index.contains_key(*p));
        let Some(owner) = owner else {
            orphan += 1;
            continue;
        };
        let prim = stage.prim(c.as_str()).map_err(usd)?;
        let ty = type_name(&prim);
        let wc = world(&mut xf, c);
        let sc = xf.world_scale(c);
        let rel = frame[owner].inverse().then(&wc);
        let (geometry, extra_rot) = match ty.as_str() {
            "Cube" => {
                let size = attr1(&prim, "size").unwrap_or(2.0) * mpu;
                (
                    Some(Geometry::Box {
                        half_extents: Vec3::new(sc.x, sc.y, sc.z) * (size / 2.0),
                    }),
                    Mat3::identity(),
                )
            }
            "Sphere" => {
                let r = attr1(&prim, "radius").unwrap_or(1.0) * mpu * sc.max_element();
                (Some(Geometry::Sphere { radius: r }), Mat3::identity())
            }
            "Capsule" | "Cylinder" => {
                let axis = token(&prim, "axis").unwrap_or_else(|| "Z".into());
                let (ax, rad) = match axis.as_str() {
                    "X" => (sc.x, sc.y.max(sc.z)),
                    "Y" => (sc.y, sc.x.max(sc.z)),
                    _ => (sc.z, sc.x.max(sc.y)),
                };
                let r = attr1(&prim, "radius").unwrap_or(if ty == "Capsule" { 0.5 } else { 1.0 })
                    * mpu
                    * rad;
                let h = attr1(&prim, "height").unwrap_or(if ty == "Capsule" { 1.0 } else { 2.0 })
                    * mpu
                    * ax;
                let g = if ty == "Capsule" {
                    Geometry::Capsule {
                        radius: r,
                        length: h,
                    }
                } else {
                    Geometry::Cylinder {
                        radius: r,
                        height: h,
                    }
                };
                (Some(g), z_to_axis(&axis))
            }
            "Mesh" => (read_mesh(&prim, sc * mpu), Mat3::identity()),
            other => {
                *unsupported_shapes
                    .entry(if other.is_empty() {
                        "untyped".into()
                    } else {
                        other.into()
                    })
                    .or_default() += 1;
                (None, Mat3::identity())
            }
        };
        let Some(geometry) = geometry else {
            if ty == "Mesh" {
                warnings.push(format!(
                    "{c}: mesh collider without readable points/faces; skipped"
                ));
            }
            continue;
        };
        let shape = Pose {
            rot: rel.rot * extra_rot,
            pos: rel.pos,
        };
        let b = &mut model.bodies[index[owner] as usize];
        if b.geometry.is_none() && shape.is_identity(1e-9) {
            b.geometry = Some(geometry.clone());
        }
        b.collisions.push(GeomInstance {
            name: Some(c.rsplit('/').next().unwrap_or(c).to_string()),
            origin: shape.to_spatial(),
            geometry,
        });
    }
    for (k, n) in unsupported_shapes {
        warnings.push(format!(
            "{n} collider(s) of type {k} not supported; skipped"
        ));
    }
    if orphan > 0 {
        warnings.push(format!(
            "{orphan} collider(s) belong to no imported rigid body (static scenery); skipped"
        ));
    }

    // Actuators. UsdPhysics drives first: angular stiffness is per degree.
    for (bi, ji) in joint_of_body.iter().enumerate() {
        let Some(j) = ji.map(|i| &joints[i]) else {
            continue;
        };
        let Some((kp, kd, _target)) = j.drive else {
            continue;
        };
        let k = if j.kind == "Revolute" {
            180.0 / std::f64::consts::PI
        } else {
            1.0
        };
        let jidx = model.bodies[bi].joint_idx;
        let a = if kp != 0.0 {
            Actuator::position(&j.name, &j.name, jidx, 1.0, kp * k, kd * k)
        } else {
            Actuator::velocity(&j.name, &j.name, jidx, 1.0, kd * k)
        };
        model.actuators.push(a);
    }
    // MuJoCo-converted assets carry MjcActuator prims instead.
    if model.actuators.is_empty() {
        for a in &mjc_actuators {
            let prim = stage.prim(a.as_str()).map_err(usd)?;
            let Some(t) = target(&prim, "mjc:target") else {
                continue;
            };
            let Some(bi) = joint_of_body
                .iter()
                .position(|ji| ji.is_some_and(|i| joints[i].path == t))
            else {
                warnings.push(format!(
                    "{a}: mjc:target {t} is not an imported joint; skipped"
                ));
                continue;
            };
            let gear = attr(&prim, "mjc:gear")
                .and_then(|g| g.first().copied())
                .unwrap_or(1.0);
            let mut act = Actuator::motor(
                a.rsplit('/').next().unwrap_or(a),
                &joints[joint_of_body[bi].unwrap()].name,
                model.bodies[bi].joint_idx,
                gear,
            );
            if let (Some(lo), Some(hi)) = (
                attr1(&prim, "mjc:ctrlRange:min"),
                attr1(&prim, "mjc:ctrlRange:max"),
            ) {
                act.ctrl_range = Some([lo, hi]);
            }
            model.actuators.push(act);
        }
    }

    Ok((model, body_paths))
}

fn body_inertia(
    prim: &Prim,
    w_prim: &Pose,
    f_body: &Pose,
    kpu: f64,
    mpu: f64,
    path: &str,
    warnings: &mut Vec<String>,
) -> SpatialInertia {
    let mass = attr1(prim, "physics:mass")
        .filter(|m| *m > 0.0)
        .map(|m| m * kpu);
    let Some(mass) = mass else {
        warnings.push(format!(
            "{path}: no physics:mass; density-from-collider mass is not implemented, using 1 kg"
        ));
        return SpatialInertia::new(1.0, Vec3::zeros(), Mat3::identity() * 1e-3);
    };
    // Prim frame -> phyz body frame.
    let t = f_body.inverse().then(w_prim);
    let com_prim = attr3(prim, "physics:centerOfMass")
        .filter(|c| c.norm() < 1e30) // UsdPhysics sentinel (-inf) = "compute it"
        .map_or_else(Vec3::zeros, |c| c * mpu);
    let diag =
        attr3(prim, "physics:diagonalInertia").filter(|d| d.x > 0.0 || d.y > 0.0 || d.z > 0.0);
    let inertia = match diag {
        Some(d) => {
            let pa = attr_rot(prim, "physics:principalAxes");
            let i_prim = pa * Mat3::from_diagonal(&(d * (kpu * mpu * mpu))) * pa.transpose();
            t.rot * i_prim * t.rot.transpose()
        }
        None => {
            warnings.push(format!(
                "{path}: no physics:diagonalInertia; using a small sphere"
            ));
            Mat3::identity() * (mass * 1e-4)
        }
    };
    SpatialInertia::new(mass, t.apply(com_prim), inertia)
}

fn read_mesh(prim: &Prim, scale: Vec3) -> Option<Geometry> {
    let pts = match prim.attribute("points").get::<Value>().ok().flatten()? {
        Value::Vec3fVec(v) => v
            .iter()
            .map(|p| Vec3::new(p.x as f64, p.y as f64, p.z as f64))
            .collect::<Vec<_>>(),
        Value::Vec3dVec(v) => v.iter().map(|p| Vec3::new(p.x, p.y, p.z)).collect(),
        _ => return None,
    };
    let ints = |n: &str| match prim.attribute(n).get::<Value>().ok().flatten() {
        Some(Value::IntVec(v)) => Some(v),
        _ => None,
    };
    let counts = ints("faceVertexCounts")?;
    let idx = ints("faceVertexIndices")?;
    let vertices: Vec<Vec3> = pts
        .iter()
        .map(|p| Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z))
        .collect();
    let mut faces = Vec::new();
    let mut k = 0usize;
    for &c in &counts {
        let c = c as usize;
        // Fan-triangulate each polygon.
        for t in 1..c.saturating_sub(1) {
            let f = [idx.get(k)?, idx.get(k + t)?, idx.get(k + t + 1)?].map(|&i| i as usize);
            if f.iter().any(|&i| i >= vertices.len()) {
                return None;
            }
            faces.push(f);
        }
        k += c;
    }
    Some(Geometry::Mesh { vertices, faces })
}
