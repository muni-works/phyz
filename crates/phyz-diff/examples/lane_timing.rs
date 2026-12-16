//! Time per backward step of the convex adjoint on kosm's ballistic box (one
//! free body, 400 steps, no contact) and on a box landing and sliding (contact).
//! Run once plain (reverse mode, the default) and once with
//! `PHYZ_SMOOTH_ADJOINT=0` (the central-difference lanes) to compare.
use phyz_contact::{ContactMaterial, ContactSolverConfig};
use phyz_diff::{
    ConvexContactRollout, FinalStateObjective, convex_adjoint_gradient, convex_rollout_objective,
};
use phyz_math::{DVec, GRAVITY, Mat3, SpatialInertia, SpatialTransform, Vec3};
use phyz_model::{Geometry, Model, ModelBuilder};
use std::time::Instant;

fn box_model() -> Model {
    let (m, h) = (0.5, 0.08);
    let i = m * 4.0 * 2.0 * h * h / 12.0;
    let mut model = ModelBuilder::new()
        .gravity(Vec3::new(0.0, 0.0, -GRAVITY))
        .dt(1e-3)
        .add_free_body(
            "box",
            -1,
            SpatialTransform::identity(),
            SpatialInertia::new(m, Vec3::zeros(), Mat3::from_diagonal(&Vec3::new(i, i, i))),
        )
        .build();
    model.bodies[0].geometry = Some(Geometry::Box {
        half_extents: Vec3::new(h, h, h),
    });
    model
}

fn main() {
    let model = box_model();
    let nv = model.nv;
    let ctrl = move |_: usize| DVec::zeros(nv);
    let val = |q: &[f64], _: &[f64]| q[3] + q[5];
    let grad = |q: &[f64], v: &[f64]| {
        let mut g = vec![0.0; q.len()];
        g[3] = 1.0;
        g[5] = 1.0;
        (g, vec![0.0; v.len()])
    };
    let obj = FinalStateObjective {
        value: &val,
        gradient: &grad,
    };
    for (name, ground, z0, vx, vz) in [
        ("ballistic (no contact)", -10.0, 0.5, 1.0, 2.0),
        ("land + slide (contact)", 0.0, 0.11, 1.2, -0.2),
    ] {
        let mut q0 = DVec::zeros(model.nq);
        q0[0] = 0.35;
        q0[1] = -0.5;
        q0[2] = 0.3;
        q0[5] = z0;
        let mut v0 = DVec::zeros(nv);
        v0[3] = vx;
        v0[5] = vz;
        let r = ConvexContactRollout {
            model: &model,
            ground_height: ground,
            material: ContactMaterial {
                friction: 0.4,
                ..Default::default()
            },
            config: ContactSolverConfig::gradients(),
            q0,
            v0,
            steps: 240,
            ctrl: &ctrl,
        };
        let n = 5;
        let t = Instant::now();
        for _ in 0..n {
            std::hint::black_box(convex_rollout_objective(&r, &obj));
        }
        let tf = t.elapsed().as_secs_f64() / n as f64;
        let t = Instant::now();
        let mut g = None;
        for _ in 0..n {
            g = Some(convex_adjoint_gradient(&r, &obj).expect("adjoint"));
        }
        let tg = t.elapsed().as_secs_f64() / n as f64;
        let g = g.unwrap();
        println!(
            "{name}: forward {:.1} µs/step, gradient {:.1} µs/step ({:.1}x forward); d_v0 = [{:+.9e}, {:+.9e}]",
            1e6 * tf / 240.0,
            1e6 * tg / 240.0,
            tg / tf,
            g.d_v0[3],
            g.d_v0[5]
        );
    }
}
