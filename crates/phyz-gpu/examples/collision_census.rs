//! Which shape pairs a humanoid actually offers the self-collision pass.
//!
//! Prints, per model, the collision shapes by type and the number of shape
//! pairs left after `Model::may_collide` (self, parent/child, weld groups,
//! `contact_exclude`) — the static pair table the device contact pass walks.
//!
//! `cargo run --release -p phyz-gpu --example collision_census`

#[path = "../../phyz/tests/support/k1.rs"]
mod k1;

use phyz_model::{Geometry, Model};
use std::collections::BTreeMap;

fn census(name: &str, model: &Model) {
    let welds = model.weld_groups();
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    let mut shapes = Vec::new();
    for (b, body) in model.bodies.iter().enumerate() {
        for g in &body.collisions {
            let k = match g.geometry {
                Geometry::Sphere { .. } => "sphere",
                Geometry::Box { .. } => "box",
                Geometry::Capsule { .. } => "capsule",
                Geometry::Cylinder { .. } => "cylinder",
                _ => "other",
            };
            *kinds.entry(k).or_default() += 1;
            shapes.push((b, k));
        }
    }
    let mut pairs: BTreeMap<String, usize> = BTreeMap::new();
    let mut n = 0;
    for i in 0..shapes.len() {
        for j in i + 1..shapes.len() {
            let (bi, ki) = shapes[i];
            let (bj, kj) = shapes[j];
            if !model.may_collide(bi, bj, &welds) {
                continue;
            }
            let mut ks = [ki, kj];
            ks.sort();
            *pairs.entry(format!("{}-{}", ks[0], ks[1])).or_default() += 1;
            n += 1;
        }
    }
    println!(
        "{name}: bodies {} nv {} shapes {:?} pairs {n} {:?}",
        model.bodies.len(),
        model.nv,
        kinds,
        pairs
    );
}

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/");
    for f in ["humanoid.xml", "unitree_g1/g1_23dof.xml"] {
        match phyz_mjcf::MjcfLoader::from_file(format!("{root}{f}")) {
            Ok(l) => census(f, &l.build_model()),
            Err(e) => println!("{f}: {e}"),
        }
    }
    match k1::urdf_k1(0.002) {
        Some(m) => census("K1 (urdf, ipse rig)", &m),
        None => println!("K1: assets absent (K1_DIR)"),
    }
    if let Some(m) = k1::mjcf_k1(0.002) {
        census("K1 (vendor mjcf)", &m);
    }
}
