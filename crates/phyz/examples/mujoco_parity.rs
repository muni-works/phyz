//! phyz side of the MuJoCo parity harness (`docs/mujoco-parity.md`).
//!
//! `cargo run --release -p phyz --example mujoco_parity -- <model.xml>` prints
//! one JSON object: whether the model loads, `nv`, the contact-free
//! generalized acceleration at the initial state on every hinge/slide DOF
//! (keyed by joint name), every body's world position after 1 s with
//! contact, and whether 5 s stays finite. The MuJoCo side and the scoring
//! live in `docs/mujoco-parity/mj_ref.py`.

use phyz::*;
use phyz_model::JointType;

fn json_f(x: f64) -> String {
    if x.is_finite() {
        format!("{x:e}")
    } else {
        "null".into()
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: mujoco_parity <model.xml>");
    let loader = match phyz_mjcf::MjcfLoader::from_file(&path) {
        Ok(l) => l,
        Err(e) => {
            println!("{{\"loads\":false,\"error\":{:?}}}", e.to_string());
            return;
        }
    };
    let mut model = loader.build_model();
    if std::env::var("PARITY_NOEQ").is_ok() {
        model.equalities.clear();
    }
    if std::env::var("PARITY_EXPLICIT_ACT").is_ok() {
        for a in &mut model.actuators {
            a.implicit_velocity = false;
        }
    }
    if let Ok(t) = std::env::var("PARITY_TAU") {
        let t: f64 = t.parse().unwrap();
        for e in &mut model.equalities {
            e.timeconst = t;
        }
    }
    let state0 = if loader.keyframes().is_empty() {
        model.default_state()
    } else {
        loader.keyframe_state(&model, 0).unwrap()
    };
    let notes: Vec<String> = loader
        .unsupported()
        .iter()
        .map(|n| format!("{:?}", format!("{}: {}", n.tag, n.detail)))
        .collect();

    // Metric 2: contact-free acceleration at the initial state.
    // PARITY_DIAG=nodamp: a diagnostic, not the scored metric — zero joint
    // damping and dry friction so the comparison isolates rigid-body dynamics
    // from the two engines' different treatment of those terms.
    let diag_model = {
        let mut m = model.clone();
        if std::env::var("PARITY_DIAG").as_deref() == Ok("nodamp") {
            for j in &mut m.joints {
                j.damping = 0.0;
                j.friction_loss = 0.0;
            }
        }
        m
    };
    let model_a = &diag_model;
    let qacc = if model.equalities.is_empty() {
        phyz_rigid::aba(model_a, &state0)
    } else {
        let (set, _) = phyz_loop::LoopConstraintSet::from_model(&model);
        let cfg = phyz_loop::LoopSolverConfig::for_model(&model);
        phyz_loop::solve(model_a, &state0, &set, &cfg).qdd
    };
    let mut acc = Vec::new();
    for (j, joint) in model.joints.iter().enumerate() {
        if matches!(
            joint.joint_type,
            JointType::Revolute | JointType::Hinge | JointType::Prismatic | JointType::Slide
        ) {
            acc.push(format!(
                "{:?}:{}",
                joint.name,
                json_f(qacc[model.v_offsets[j]])
            ));
        }
    }

    // Metrics 3 and 4: rollout with contact against the z = 0 floor.
    let sim = Simulator::new();
    let mat = phyz_contact::ContactMaterial::default();
    let mut s = state0.clone();
    let steps_1s = (1.0 / model.dt).round() as usize;
    let steps_5s = 5 * steps_1s;
    let mut xpos_1s = Vec::new();
    let mut finite = true;
    let trace = std::env::var("PARITY_TRACE").is_ok();
    let ground: f64 = std::env::var("PARITY_GROUND")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(0.0);
    if trace && !model.equalities.is_empty() {
        let (xk, _) = phyz_rigid::forward_kinematics(
            &model,
            &(if std::env::var("XK0").is_ok() {
                model.default_state()
            } else {
                state0.clone()
            }),
        );
        eprintln!("q0 {:?}", state0.q.as_slice());
        for (b, body) in model.bodies.iter().enumerate() {
            eprintln!(
                "xkey {} {:.5} {:.5} {:.5}",
                body.name, xk[b].pos.x, xk[b].pos.y, xk[b].pos.z
            );
        }
        for e in &model.equalities {
            eprintln!("eq {} {:?}", e.name, e.kind);
        }
        let (set, _) = phyz_loop::LoopConstraintSet::from_model(&model);
        for (name, st) in [("qpos0", model.default_state()), ("key", state0.clone())] {
            let sys = phyz_loop::assemble(&model, &st, &set);
            eprintln!("residual at {name}: {:?}", sys.position_error.as_slice());
        }
    }
    let t0 = std::time::Instant::now();
    for k in 1..=steps_5s {
        sim.step_with_contacts(&model, &mut s, ground, &mat);
        if trace && k % (steps_1s / 20).max(1) == 0 && k <= steps_1s {
            let p = s.body_xform[0].pos;
            let vmax = s.v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            eprintln!(
                "t {:.3} root [{:.4} {:.4} {:.4}] vmax {vmax:.3}",
                k as f64 * model.dt,
                p.x,
                p.y,
                p.z
            );
        }
        if !(s.q.iter().all(|x| x.is_finite()) && s.v.iter().all(|x| x.is_finite())) {
            finite = false;
            if k <= steps_1s {
                break;
            }
        }
        if k == steps_1s {
            for (b, body) in model.bodies.iter().enumerate() {
                let p = s.body_xform[b].pos;
                xpos_1s.push(format!(
                    "{:?}:[{},{},{}]",
                    body.name,
                    json_f(p.x),
                    json_f(p.y),
                    json_f(p.z)
                ));
            }
        }
        if !finite {
            break;
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    println!(
        "{{\"loads\":true,\"nv\":{},\"neq\":{},\"ntendon\":{},\"nexclude\":{},\"qacc\":{{{}}},\"xpos_1s\":{{{}}},\"finite_5s\":{},\"wall_s\":{wall:.2},\"notes\":[{}]}}",
        model.nv,
        model.equalities.len(),
        model.tendons.len(),
        model.contact_exclude.len(),
        acc.join(","),
        xpos_1s.join(","),
        finite,
        notes.join(",")
    );
}
