//! The pre-registered humanoid collection benchmark (`docs/gpu-humanoid-bench.md`).
//!
//! K1 (ipse rig), flat ground, impulse contact, optional full self-collision,
//! PD on all 22 joints, a 2×`H` tanh Gaussian policy, `T`-step rollouts at
//! 50 Hz (dt 2 ms × decimation 10). Two arms:
//!
//! - `host`: the host is in the loop every control period — read states back,
//!   run observation / policy / reward / reset on the CPU (the same f32 code
//!   the kernels mirror, [`phyz_gpu::loco::reference_step`]), upload states and
//!   targets, then step.
//! - `device`: [`loco_period`] — one task launch and `DEC` physics steps per
//!   period, the rollout read back once per rollout (what a learner needs).
//!
//! Reports env-steps/s (control steps × worlds / wall time), collection only.
//!
//! `cargo run --release -p phyz-gpu --example humanoid_collect_bench`
//! env: BACKEND=wgpu|cuda, ARM=device|host, N=4096, BODY=1, H=256, T=24,
//! DEC=10, ROLLOUTS=5

#[path = "../../phyz/tests/support/k1.rs"]
#[allow(dead_code)]
mod k1;

use phyz_gpu::contact_pipeline::BodyContactGains;
use phyz_gpu::loco::{LocoSpec, reference_step};
use phyz_model::{Model, State};
use std::time::Instant;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

trait Sim {
    fn setup(
        &mut self,
        model: &Model,
        spec: &LocoSpec,
        w: &[f32],
        body: bool,
    ) -> Result<(), String>;
    fn load(&mut self, s: &[State]);
    fn states(&self) -> Vec<State>;
    fn period(&mut self, dec: usize);
    fn close(&mut self);
    fn rollout(&self) -> Vec<f32>;
    fn ws(&self) -> Vec<f32>;
    fn targets(&mut self, t: &[Vec<f64>]);
    fn step(&mut self, n: usize);
}

macro_rules! impl_sim {
    ($t:ty, $step:expr) => {
        impl Sim for $t {
            fn setup(
                &mut self,
                model: &Model,
                spec: &LocoSpec,
                w: &[f32],
                body: bool,
            ) -> Result<(), String> {
                let gains = BodyContactGains::uniform_frequency(model, 0.3 / model.dt, 1.0);
                self.enable_contact_impulse(0.0, 1.0, &gains, &[], None)?;
                if body {
                    let pairs = phyz_gpu::body_contact_pairs(model);
                    self.enable_body_contact(&pairs)?;
                }
                let n = spec.n_act();
                let kp: Vec<f64> = k1::KP.to_vec();
                let kd: Vec<f64> = (0..n).map(k1::kd).collect();
                self.enable_pd_control(&spec.pd_dofs(&kp, &kd, &k1::EFFORT))?;
                self.enable_loco(spec.clone(), w, 1)
            }
            fn load(&mut self, s: &[State]) {
                self.load_states(s)
            }
            fn states(&self) -> Vec<State> {
                self.readback_states()
            }
            fn period(&mut self, dec: usize) {
                self.loco_period(dec).unwrap()
            }
            fn close(&mut self) {
                self.loco_close().unwrap()
            }
            fn rollout(&self) -> Vec<f32> {
                self.readback_rollout().unwrap()
            }
            fn ws(&self) -> Vec<f32> {
                self.readback_loco_state().unwrap()
            }
            fn targets(&mut self, t: &[Vec<f64>]) {
                self.set_position_targets(t).unwrap()
            }
            fn step(&mut self, n: usize) {
                ($step)(self, n)
            }
        }
    };
}

impl_sim!(
    phyz_gpu::GpuBatchSimulator,
    |s: &mut phyz_gpu::GpuBatchSimulator, n| {
        for _ in 0..n {
            s.step()
        }
    }
);
#[cfg(feature = "cuda")]
impl_sim!(
    phyz_gpu::CudaBatchSimulator,
    |s: &mut phyz_gpu::CudaBatchSimulator, n| s.step_many(n).unwrap()
);

fn run(sim: &mut dyn Sim, model: &Model, spec: &LocoSpec, w: &[f32], s0: &State) {
    let n: usize = env("N", 4096);
    let dec: usize = env("DEC", 10);
    let rollouts: usize = env("ROLLOUTS", 5);
    let arm: String = env("ARM", "device".to_string());
    let t_len = spec.horizon;
    sim.load(&vec![s0.clone(); n]);

    let timed = |sim: &mut dyn Sim, k: usize| -> f64 {
        let t = Instant::now();
        for _ in 0..k {
            if arm == "host" {
                host_rollout(sim, model, spec, w, n, dec);
            } else {
                for _ in 0..t_len {
                    sim.period(dec);
                }
                sim.close();
                let _ = sim.rollout();
            }
        }
        t.elapsed().as_secs_f64()
    };
    timed(sim, 1); // warm-up: compile, graph capture, first-touch
    let secs = timed(sim, rollouts);
    let steps = (rollouts * t_len * n) as f64;
    let ws = sim.ws();
    let (eps, total) = phyz_gpu::loco::episode_stats(&ws, spec.n_act());
    let mean_ret = total / eps.max(1.0);
    println!(
        "arm {arm} N {n} T {t_len} DEC {dec}: {:.0} env-steps/s ({:.0} physics steps/s), \
         {:.2} ms/period, {eps} episodes, mean return {mean_ret:.2}",
        steps / secs,
        steps * dec as f64 / secs,
        secs * 1e3 / (rollouts * t_len) as f64,
    );
}

/// The host-in-the-loop baseline: one readback and one upload per period.
fn host_rollout(
    sim: &mut dyn Sim,
    model: &Model,
    spec: &LocoSpec,
    w: &[f32],
    n: usize,
    dec: usize,
) {
    use std::cell::RefCell;
    thread_local! {
        static HOST: RefCell<Option<(Vec<f32>, Vec<f32>)>> = const { RefCell::new(None) };
    }
    let task = spec.pack(w).unwrap();
    let na = spec.n_act();
    let (nq, nv) = (model.nq, model.nv);
    HOST.with(|h| {
        let mut h = h.borrow_mut();
        let (ws, ro) = h.get_or_insert_with(|| {
            (
                spec.initial_wstate(n, 1),
                vec![0.0; spec.horizon * n * spec.row()],
            )
        });
        let mut tg = vec![0.0f32; n * na];
        for step in 0..=spec.horizon {
            let states = sim.states();
            let mut q: Vec<f32> = states
                .iter()
                .flat_map(|s| s.q.iter().map(|&x| x as f32))
                .collect();
            let mut v: Vec<f32> = states
                .iter()
                .flat_map(|s| s.v.iter().map(|&x| x as f32))
                .collect();
            let mode = if step == spec.horizon { 1 } else { 0 };
            for wi in 0..n {
                reference_step(
                    &task,
                    n,
                    wi,
                    mode,
                    &mut q[wi * nq..(wi + 1) * nq],
                    &mut v[wi * nv..(wi + 1) * nv],
                    &mut ws[wi * (8 + na)..(wi + 1) * (8 + na)],
                    ro,
                    &mut tg[wi * na..(wi + 1) * na],
                );
            }
            if mode == 1 {
                break;
            }
            let back: Vec<State> = states
                .into_iter()
                .enumerate()
                .map(|(wi, mut s)| {
                    for k in 0..nq {
                        s.q[k] = q[wi * nq + k] as f64;
                    }
                    for k in 0..nv {
                        s.v[k] = v[wi * nv + k] as f64;
                    }
                    s
                })
                .collect();
            sim.load(&back);
            let rows: Vec<Vec<f64>> = (0..n)
                .map(|wi| {
                    tg[wi * na..(wi + 1) * na]
                        .iter()
                        .map(|&x| x as f64)
                        .collect()
                })
                .collect();
            sim.targets(&rows);
            sim.step(dec);
        }
    });
}

fn main() -> Result<(), String> {
    let n: usize = env("N", 4096);
    let body = env("BODY", 1) != 0;
    let h: usize = env("H", 256);
    let backend: String = env("BACKEND", "wgpu".to_string());
    let model = k1::urdf_k1(0.002).ok_or("K1 assets not found (set K1_DIR)")?;
    let map = k1::k1_map(&model);
    let s0 = k1::k1_state(&model, &map);
    let mut spec = LocoSpec::for_free_base(&model, s0.q.as_slice(), h)?;
    // The vendor gain tables are in `k1::JOINTS` order and the task's DOFs
    // come out in model order: put the task in vendor order, or the gains
    // land on the wrong joints.
    spec.q_idx = map.q.to_vec();
    spec.v_idx = map.v.to_vec();
    spec.q_ref = spec.q_idx.iter().map(|&i| s0.q[i]).collect();
    assert_eq!(
        spec.q_idx,
        map.q.to_vec(),
        "task DOF order != vendor joint order"
    );
    assert_eq!(
        spec.v_idx,
        map.v.to_vec(),
        "task DOF order != vendor joint order"
    );
    let z0 = spec.base_z_offset + s0.q[spec.base_q + 5];
    assert!(
        (z0 - k1::TRUNK_Z).abs() < 1e-6,
        "trunk z {z0} != {}",
        k1::TRUNK_Z
    );
    spec.horizon = env("T", 24);
    spec.term_height = 0.45; // pre-registered: trunk z < 0.45 m or tilt > 60° (term_up 0.5)
    let weights = spec.init_weights(3, -1.0);
    println!(
        "K1 urdf: nq {} nv {} bodies {} | self-collision pairs {} ({}) | backend {backend} | policy 2x{h}",
        model.nq,
        model.nv,
        model.nbodies(),
        phyz_gpu::body_contact_pairs(&model).len(),
        if body { "on" } else { "off" },
    );
    match backend.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => {
            let mut sim = phyz_gpu::CudaBatchSimulator::new(model.clone(), n)?;
            sim.setup(&model, &spec, &weights, body)?;
            run(&mut sim, &model, &spec, &weights, &s0);
        }
        _ => {
            let mut sim = phyz_gpu::GpuBatchSimulator::new(model.clone(), n)?;
            sim.setup(&model, &spec, &weights, body)?;
            run(&mut sim, &model, &spec, &weights, &s0);
        }
    }
    Ok(())
}
