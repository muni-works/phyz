//! FD gates for [`RunningCost`]: `J = g(s_T) + Σ_k c_k(s_k)` in one adjoint
//! pass, through contact. Two references:
//! - central differences of the real forward rollout
//!   ([`convex_rollout_objective_running`]);
//! - the sum of K single-frame adjoints, one per cost term (what a caller
//!   had to do before), which must agree to round-off because it is the same
//!   linear algebra.

use phyz_contact::{ContactMaterial, ContactSolverConfig};
use phyz_diff::{
    ConvexContactRollout, FinalStateObjective, RunningCost, convex_adjoint_gradient,
    convex_adjoint_gradient_with, convex_rollout_objective_running,
};
use phyz_math::{DVec, GRAVITY, Mat3, SpatialInertia, SpatialTransform, Vec3};
use phyz_model::{Geometry, Model, ModelBuilder};

const HALF: f64 = 0.05;
/// Free-joint layout is `[rot(3), pos(3)]`.
const X: usize = 3;
const Z: usize = 5;

fn box_model() -> Model {
    let (m, i) = (1.0, 2.0 / 3.0 * HALF * HALF);
    let mut model = ModelBuilder::new()
        .gravity(Vec3::new(0.0, 0.0, -GRAVITY))
        .dt(1e-3)
        .add_free_body(
            "body",
            -1,
            SpatialTransform::identity(),
            SpatialInertia::new(m, Vec3::zeros(), Mat3::from_diagonal(&Vec3::new(i, i, i))),
        )
        .build();
    model.bodies[0].geometry = Some(Geometry::Box {
        half_extents: Vec3::new(HALF, HALF, HALF),
    });
    model
}

/// A box thrown sideways onto the ground from a little height: it lands
/// around step 80 and slides, so the frames straddle flight and contact.
fn rollout<'a>(
    model: &'a Model,
    v0: &[f64],
    friction: f64,
    ctrl: &'a dyn Fn(usize) -> DVec,
) -> ConvexContactRollout<'a> {
    let mut q0 = DVec::zeros(model.nq);
    q0[Z] = HALF + 0.03;
    q0[2] = 0.3; // yaw
    ConvexContactRollout {
        model,
        ground_height: 0.0,
        material: ContactMaterial {
            friction,
            ..Default::default()
        },
        config: ContactSolverConfig::gradients(),
        q0,
        v0: DVec::from_slice(v0),
        steps: 240,
        ctrl,
    }
}

const FRAMES: [usize; 4] = [60, 120, 180, 240];

/// `c_k = w_k · (x_k + 0.5 z_k) + 0.1 vx_k` at the frames, zero elsewhere.
fn weight(k: usize) -> Option<f64> {
    FRAMES
        .iter()
        .position(|&f| f == k)
        .map(|i| 1.0 + 0.5 * i as f64)
}

fn cost_value(k: usize, q: &[f64], v: &[f64]) -> f64 {
    weight(k).map_or(0.0, |w| w * (q[X] + 0.5 * q[Z]) + 0.1 * v[X])
}

fn cost_grad(k: usize, q: &[f64], v: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let w = weight(k)?;
    let mut gq = vec![0.0; q.len()];
    let mut gv = vec![0.0; v.len()];
    gq[X] = w;
    gq[Z] = 0.5 * w;
    gv[X] = 0.1;
    Some((gq, gv))
}

#[test]
fn running_cost_matches_central_differences_and_summed_single_frames() {
    let model = box_model();
    let nv = model.nv;
    let ctrl = move |_: usize| DVec::zeros(nv);
    let mut v0 = vec![0.0; nv];
    v0[X] = 1.2;
    v0[Z] = -0.2;
    let mu = 0.4;
    let running = RunningCost {
        value: &cost_value,
        gradient: &cost_grad,
    };

    let g = convex_adjoint_gradient_with(&rollout(&model, &v0, mu, &ctrl), None, Some(&running))
        .expect("adjoint");
    let (j, _) = convex_rollout_objective_running(&rollout(&model, &v0, mu, &ctrl), None, &running);
    assert!(
        (g.objective - j).abs() < 1e-12,
        "objective {} vs forward {j}",
        g.objective
    );

    // (a) the sum of one terminal adjoint per frame
    let (mut s_vx, mut s_vz, mut s_mu) = (0.0, 0.0, 0.0);
    for &f in &FRAMES {
        let w = weight(f).unwrap();
        let val = move |q: &[f64], v: &[f64]| w * (q[X] + 0.5 * q[Z]) + 0.1 * v[X];
        let grad = move |q: &[f64], v: &[f64]| cost_grad(f, q, v).unwrap();
        let obj = FinalStateObjective {
            value: &val,
            gradient: &grad,
        };
        let mut r = rollout(&model, &v0, mu, &ctrl);
        r.steps = f;
        let gf = convex_adjoint_gradient(&r, &obj).expect("single-frame adjoint");
        s_vx += gf.d_v0[X];
        s_vz += gf.d_v0[Z];
        s_mu += gf.d_friction;
    }
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
    eprintln!(
        "summed: vx {:+.9e} vs {:+.9e}; vz {:+.9e} vs {:+.9e}; μ {:+.9e} vs {:+.9e}",
        g.d_v0[X], s_vx, g.d_v0[Z], s_vz, g.d_friction, s_mu
    );
    assert!(close(g.d_v0[X], s_vx) && close(g.d_v0[Z], s_vz) && close(g.d_friction, s_mu));

    // (b) central differences of the forward rollout
    let h = 1e-6;
    let jv = |v: &[f64], m: f64| {
        convex_rollout_objective_running(&rollout(&model, v, m, &ctrl), None, &running).0
    };
    let cd_v = |i: usize| {
        let (mut a, mut b) = (v0.clone(), v0.clone());
        a[i] += h;
        b[i] -= h;
        (jv(&a, mu) - jv(&b, mu)) / (2.0 * h)
    };
    let cd = [
        cd_v(X),
        cd_v(Z),
        (jv(&v0, mu + h) - jv(&v0, mu - h)) / (2.0 * h),
    ];
    let ad = [g.d_v0[X], g.d_v0[Z], g.d_friction];
    for (n, (a, c)) in ["vx0", "vz0", "μ"].iter().zip(ad.iter().zip(&cd)) {
        eprintln!("dJ/d{n}: adjoint {a:+.6e}  cd {c:+.6e}");
        assert!(
            (a - c).abs() <= 1e-4 * (1.0 + c.abs()),
            "{n}: adjoint {a} cd {c}"
        );
    }
    assert!(
        s_mu.abs() > 1e-3,
        "the frames must see the slide (μ gradient {s_mu})"
    );
}

/// `k = 0` is priced too: a cost on the initial state flows straight into
/// `d_q0` / `d_v0`.
#[test]
fn running_cost_at_k0_reaches_the_initial_state() {
    let model = box_model();
    let nv = model.nv;
    let ctrl = move |_: usize| DVec::zeros(nv);
    let v0 = vec![0.0; nv];
    let val = |k: usize, _: &[f64], v: &[f64]| if k == 0 { 3.0 * v[X] } else { 0.0 };
    let grad = |k: usize, q: &[f64], v: &[f64]| {
        (k == 0).then(|| {
            let mut gv = vec![0.0; v.len()];
            gv[X] = 3.0;
            (vec![0.0; q.len()], gv)
        })
    };
    let running = RunningCost {
        value: &val,
        gradient: &grad,
    };
    let g = convex_adjoint_gradient_with(&rollout(&model, &v0, 0.4, &ctrl), None, Some(&running))
        .expect("adjoint");
    assert_eq!(g.d_v0[X], 3.0);
    assert!(g.d_q0.iter().all(|x| *x == 0.0));
}
