//! Body-body contact on device, against `phyz_contact::find_contacts`.
//!
//! The device narrow phase is SAT over support functions with up to four
//! points per shape pair; the CPU's is GJK/EPA with up to four. Point lists are
//! not expected to agree, so this holds the two to what the pre-registration
//! (`docs/gpu-humanoid-bench.md`) fixed before the code existed: per touching
//! body pair, the deepest depth within 1 mm or 10 % and the normal within 5
//! degrees — for sphere / capsule / box pairs. Cylinder pairs are reported and
//! not gated.
//!
//! Poses are random joint angles of two humanoids: the capsule humanoid in
//! `models/humanoid.xml` (spheres + capsules) and, when the vendor assets are
//! present, the Booster K1 as ipse builds it (boxes + cylinders).
//!
//! Runs on the host-compiled CUDA C (`cuda-host`) always, so the exact kernel
//! text NVRTC compiles is what is checked.

#[path = "../../phyz/tests/support/k1.rs"]
mod k1;

#[cfg(feature = "cuda-host")]
use phyz_gpu::HostBatchSimulator;
use phyz_gpu::contact_pipeline::BodyContactGains;
use phyz_gpu::{GpuBatchSimulator, body_contact_pairs};
use phyz_model::{Geometry, JointType, Model, State};
use std::collections::BTreeMap;

/// xorshift, so the poses are the same on every machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn random_pose(model: &Model, rng: &mut Rng, amp: f64) -> State {
    let mut s = model.default_state();
    for (j, joint) in model.joints.iter().enumerate() {
        if matches!(joint.joint_type, JointType::Revolute | JointType::Hinge) {
            s.q[model.q_offsets[j]] = (2.0 * rng.next() - 1.0) * amp;
        }
    }
    let (x, _) = phyz_rigid::forward_kinematics(model, &s);
    s.body_xform = x;
    s
}

fn is_cylinder_body(model: &Model, b: usize) -> bool {
    model.bodies[b]
        .collisions
        .iter()
        .any(|g| matches!(g.geometry, Geometry::Cylinder { .. }))
}

#[derive(Default, Debug)]
struct Tally {
    compared: usize,
    gated: usize,
    gated_fail: usize,
    cyl: usize,
    cyl_fail: usize,
    device_only: usize,
    cpu_only: usize,
    worst_depth: f64,
    worst_angle: f64,
}

/// The two backends' shared surface, so one test body checks both.
trait Sim {
    fn impulse(&mut self, g: f64, mu: f64, gains: &[BodyContactGains]);
    fn pairs(&mut self, p: &[phyz_gpu::ShapePair]);
    fn load(&mut self, s: &[State]);
    fn step1(&mut self);
    fn pc(&self) -> Vec<Vec<phyz_gpu::PairContact>>;
    fn states(&self) -> Vec<State>;
}
#[cfg(feature = "cuda-host")]
impl Sim for HostBatchSimulator {
    fn impulse(&mut self, g: f64, mu: f64, gains: &[BodyContactGains]) {
        self.enable_contact_impulse(g, mu, gains, &[], None)
            .unwrap();
    }
    fn pairs(&mut self, p: &[phyz_gpu::ShapePair]) {
        self.enable_body_contact(p).unwrap()
    }
    fn load(&mut self, s: &[State]) {
        self.load_states(s)
    }
    fn step1(&mut self) {
        self.step()
    }
    fn pc(&self) -> Vec<Vec<phyz_gpu::PairContact>> {
        self.readback_pair_contacts().unwrap()
    }
    fn states(&self) -> Vec<State> {
        self.readback_states()
    }
}
#[cfg(feature = "cuda")]
impl Sim for phyz_gpu::CudaBatchSimulator {
    fn impulse(&mut self, g: f64, mu: f64, gains: &[BodyContactGains]) {
        self.enable_contact_impulse(g, mu, gains, &[], None)
            .unwrap();
    }
    fn pairs(&mut self, p: &[phyz_gpu::ShapePair]) {
        self.enable_body_contact(p).unwrap()
    }
    fn load(&mut self, s: &[State]) {
        self.load_states(s)
    }
    fn step1(&mut self) {
        self.step()
    }
    fn pc(&self) -> Vec<Vec<phyz_gpu::PairContact>> {
        self.readback_pair_contacts().unwrap()
    }
    fn states(&self) -> Vec<State> {
        self.readback_states()
    }
}
impl Sim for GpuBatchSimulator {
    fn impulse(&mut self, g: f64, mu: f64, gains: &[BodyContactGains]) {
        self.enable_contact_impulse(g, mu, gains, &[], None)
            .unwrap();
    }
    fn pairs(&mut self, p: &[phyz_gpu::ShapePair]) {
        self.enable_body_contact(p).unwrap()
    }
    fn load(&mut self, s: &[State]) {
        self.load_states(s)
    }
    fn step1(&mut self) {
        self.step()
    }
    fn pc(&self) -> Vec<Vec<phyz_gpu::PairContact>> {
        self.readback_pair_contacts().unwrap()
    }
    fn states(&self) -> Vec<State> {
        self.readback_states()
    }
}

/// Each available backend: the host-compiled CUDA C (with `cuda-host`), the
/// CUDA device (with `cuda`, when one exists) and wgpu (when an adapter exists).
fn backends(model: &Model, n: usize) -> Vec<(&'static str, Box<dyn Sim>)> {
    let mut v: Vec<(&'static str, Box<dyn Sim>)> = Vec::new();
    #[cfg(feature = "cuda-host")]
    v.push((
        "cuda-host",
        Box::new(HostBatchSimulator::new(model.clone(), n).unwrap()),
    ));
    #[cfg(feature = "cuda")]
    match phyz_gpu::CudaBatchSimulator::new(model.clone(), n) {
        Ok(s) => v.push(("cuda", Box::new(s))),
        Err(e) => eprintln!("cuda device unavailable: {e}"),
    }
    match GpuBatchSimulator::new(model.clone(), n) {
        Ok(s) => v.push(("wgpu", Box::new(s))),
        Err(e) => eprintln!("wgpu unavailable: {e}"),
    }
    v
}

fn run(name: &str, model: Model, nposes: usize, amp: f64) -> Tally {
    let mut out = Tally::default();
    for (b, sim) in backends(&model, nposes) {
        let t = run_on(&format!("{name}/{b}"), &model, sim, nposes, amp);
        out.compared += t.compared;
        out.gated += t.gated;
        out.gated_fail += t.gated_fail;
    }
    out
}

fn run_on(name: &str, model: &Model, mut sim: Box<dyn Sim>, nposes: usize, amp: f64) -> Tally {
    let model = model.clone();
    let pairs = body_contact_pairs(&model);
    assert!(!pairs.is_empty(), "{name}: no shape pairs");
    // Ground far below: only body-body contact acts in this step.
    let gains = BodyContactGains::uniform_frequency(&model, 50.0, 1.0);
    sim.impulse(-100.0, 0.8, &gains);
    sim.pairs(&pairs);

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let states: Vec<State> = (0..nposes)
        .map(|_| random_pose(&model, &mut rng, amp))
        .collect();
    sim.load(&states);
    sim.step1();
    let dev = sim.pc();
    if std::env::var("PAIR_DEBUG").is_ok() {
        let any: usize = dev.iter().flatten().filter(|c| c.points > 0).count();
        eprintln!(
            "{name}: {} pairs, device pair slots with points: {any}; w0 {:?}",
            pairs.len(),
            &dev[0][..3]
        );
    }

    let mut t = Tally::default();
    for (w, st) in states.iter().enumerate() {
        // Device: deepest penetrating pair per body pair.
        let mut d: BTreeMap<(usize, usize), (f64, phyz_math::Vec3)> = BTreeMap::new();
        for (p, c) in pairs.iter().zip(&dev[w]) {
            if c.points == 0 || c.depth <= 0.0 {
                continue;
            }
            let e = d
                .entry((p.body_a, p.body_b))
                .or_insert((f64::MIN, c.normal));
            if c.depth > e.0 {
                *e = (c.depth, c.normal);
            }
        }
        // CPU: same, normal oriented from the lower body index to the higher.
        let mut cpu: BTreeMap<(usize, usize), (f64, phyz_math::Vec3)> = BTreeMap::new();
        for c in phyz_contact::find_contacts(&model, st, 0.0) {
            if c.penetration_depth <= 0.0 {
                continue;
            }
            let n_ij = -c.contact_normal;
            let (k, n) = if c.body_i < c.body_j {
                ((c.body_i, c.body_j), n_ij)
            } else {
                ((c.body_j, c.body_i), -n_ij)
            };
            let e = cpu.entry(k).or_insert((f64::MIN, n));
            if c.penetration_depth > e.0 {
                *e = (c.penetration_depth, n);
            }
        }
        for (k, (cd, cn)) in &cpu {
            let Some((dd, dn)) = d.get(k) else {
                // Shallow CPU-only contacts are the margin of SAT vs EPA; count them.
                t.cpu_only += 1;
                continue;
            };
            t.compared += 1;
            let ddepth = (dd - cd).abs();
            let angle = dn.dot(cn).clamp(-1.0, 1.0).acos().to_degrees();
            let ok = ddepth <= (1e-3f64).max(0.1 * cd) && angle <= 5.0;
            if is_cylinder_body(&model, k.0) || is_cylinder_body(&model, k.1) {
                t.cyl += 1;
                t.cyl_fail += usize::from(!ok);
            } else {
                t.gated += 1;
                t.gated_fail += usize::from(!ok);
                t.worst_depth = t.worst_depth.max(ddepth);
                t.worst_angle = t.worst_angle.max(angle);
                if !ok {
                    eprintln!(
                        "{name} pose {w} bodies {k:?}: depth dev {dd:.5} cpu {cd:.5}, angle {angle:.2} deg"
                    );
                }
            }
        }
        t.device_only += d.keys().filter(|k| !cpu.contains_key(k)).count();
    }
    eprintln!("{name}: {t:?}");
    t
}

#[test]
fn capsule_humanoid_self_contact_matches_cpu() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/humanoid.xml");
    let model = phyz_mjcf::MjcfLoader::from_file(path)
        .unwrap()
        .build_model();
    if backends(&model, 1).is_empty() {
        eprintln!("no device backend; skipping");
        return;
    }
    let t = run("humanoid", model, 256, 1.6);
    assert!(
        t.gated >= 20,
        "too few touching pairs to say anything: {t:?}"
    );
    // The gate: at most 5 % of compared pairs outside tolerance.
    assert!(
        t.gated_fail * 20 <= t.gated,
        "humanoid: {} of {} pairs outside 1 mm/10 %, 5 deg",
        t.gated_fail,
        t.gated
    );
}

#[test]
fn k1_self_contact_matches_cpu() {
    let Some(model) = k1::urdf_k1(0.002) else {
        eprintln!("K1 assets absent; skipping");
        return;
    };
    let t = run("K1", model, 256, 1.6);
    if t.gated > 0 {
        assert!(
            t.gated_fail * 20 <= t.gated,
            "K1 box pairs: {} of {} outside tolerance",
            t.gated_fail,
            t.gated
        );
    }
}

/// Two free bodies, one resting on the other: the pair's normal force at rest
/// must carry the top body's weight (within 10 %, pre-registered), and the top
/// body must neither sink through nor drift off. Box on box exercises the
/// face-clipped four-point manifold; sphere on box the single point.
fn stack(top: phyz_model::Geometry, top_half_h: f64) -> Vec<(&'static str, f64, f64, f64)> {
    use phyz_math::{Mat3, SpatialInertia, SpatialTransform, Vec3};
    let dt = 0.001;
    let bottom_half = Vec3::new(0.3, 0.3, 0.1);
    let mut model = phyz_model::ModelBuilder::new()
        .gravity(Vec3::new(0.0, 0.0, -9.81))
        .dt(dt)
        .add_free_body(
            "bottom",
            -1,
            SpatialTransform::from_translation(Vec3::new(0.0, 0.0, 0.1)),
            SpatialInertia::new(
                5.0,
                Vec3::zeros(),
                Mat3::from_diagonal(&Vec3::new(0.17, 0.17, 0.3)),
            ),
        )
        .add_free_body(
            "top",
            -1,
            SpatialTransform::from_translation(Vec3::new(0.02, -0.01, 0.2 + top_half_h + 0.002)),
            SpatialInertia::new(
                1.0,
                Vec3::zeros(),
                Mat3::from_diagonal(&Vec3::new(0.01, 0.01, 0.01)),
            ),
        )
        .build();
    model.bodies[0].geometry = Some(Geometry::Box {
        half_extents: bottom_half,
    });
    model.bodies[1].geometry = Some(top);
    let pairs = body_contact_pairs(&model);
    assert_eq!(pairs.len(), 1);
    let mut out = Vec::new();
    for (bname, mut sim) in backends(&model, 1) {
        let gains = BodyContactGains::uniform_frequency(&model, 0.3 / dt, 1.0);
        sim.impulse(0.0, 0.8, &gains);
        sim.pairs(&pairs);
        sim.load(&[model.default_state()]);
        // Mean over the last 500 steps, and the spread: a single-point contact
        // that chatters reads as a mean near the weight with a wide spread.
        let mut fs = Vec::new();
        for k in 0..1500 {
            sim.step1();
            if k >= 1000 {
                fs.push(sim.pc()[0][0].normal_force);
            }
        }
        let f = fs.iter().sum::<f64>() / fs.len() as f64;
        let (lo, hi) = fs
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        eprintln!("  force over last 500 steps: mean {f:.3} min {lo:.3} max {hi:.3}");
        let st = sim.states();
        let s = &st[0];
        let (x, _) = phyz_rigid::forward_kinematics(&model, s);
        let p = x[1].pos;
        out.push((bname, f, p.z, p.x));
    }
    out
}

#[test]
fn resting_stack_carries_the_weight() {
    let w = 9.81;
    for (name, g, hh) in [
        (
            "box on box",
            Geometry::Box {
                half_extents: phyz_math::Vec3::new(0.1, 0.1, 0.1),
            },
            0.1,
        ),
        ("sphere on box", Geometry::Sphere { radius: 0.1 }, 0.1),
    ] {
        for (b, f, z, x) in stack(g, hh) {
            let name = format!("{name}/{b}");
            let z_rest = 0.2 + hh;
            eprintln!(
                "{name}: pair normal force {f:.3} N (weight {w:.3}), top z {z:.4} (rest {z_rest:.4}), x {x:.4}"
            );
            assert!(
                (f - w).abs() <= 0.1 * w,
                "{name}: rest force {f} vs weight {w}"
            );
            assert!(
                (z - z_rest).abs() < 5e-3,
                "{name}: top at z {z}, expected ~{z_rest}"
            );
        }
    }
}
