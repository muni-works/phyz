//! The device-resident locomotion pass against its Rust f32 reference.
//!
//! Every control period: snapshot the device's `q`, `v` and task state,
//! run `loco::reference_step` on the snapshot, run the device pass, and
//! compare what the pass wrote — PD targets, the rollout row (observation,
//! action, log-prob, and the previous step's reward and done flag) and the
//! per-world state (RNG, counters, returns). The task is tuned so worlds
//! terminate and time out inside the test, so the reset branch is exercised.
//!
//! Same RNG bits, same arithmetic in f32; the tolerance is for `tanh`/`exp`
//! differing between the C++ library and Rust's in the last ulp or two.

use phyz_gpu::loco::{LOCO_WS, LocoSpec, reference_step};
use phyz_model::{Model, State};

fn humanoid() -> Model {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/humanoid.xml");
    let mut m = phyz_mjcf::MjcfLoader::from_file(path)
        .unwrap()
        .build_model();
    m.dt = 0.002;
    m
}

fn spec(model: &Model) -> LocoSpec {
    let mut init_q = vec![0.0; model.nq];
    // Stand the free base up; its position is q[3..6] in parent coordinates.
    init_q[model.q_offsets[0] + 5] = 0.0;
    let mut s = LocoSpec::for_free_base(model, &init_q, 32).unwrap();
    s.horizon = 6;
    s.max_episode = 3; // timeouts inside the test
    s.term_up = 0.999; // and terminals, once the body tips at all
    s.reset_noise = 0.1;
    s
}

trait Sim {
    fn load(&mut self, s: &[State]);
    fn states(&self) -> Vec<State>;
    fn ws(&self) -> Vec<f32>;
    fn rollout(&self) -> Vec<f32>;
    fn targets(&self) -> Vec<f32>;
    fn period(&mut self, dec: usize);
    fn close(&mut self);
}

#[cfg(feature = "cuda-host")]
impl Sim for phyz_gpu::HostBatchSimulator {
    fn load(&mut self, s: &[State]) {
        self.load_states(s)
    }
    fn states(&self) -> Vec<State> {
        self.readback_states()
    }
    fn ws(&self) -> Vec<f32> {
        self.readback_loco_state().unwrap()
    }
    fn rollout(&self) -> Vec<f32> {
        self.readback_rollout().unwrap()
    }
    fn targets(&self) -> Vec<f32> {
        self.readback_targets().unwrap()
    }
    fn period(&mut self, dec: usize) {
        self.loco_period(dec).unwrap()
    }
    fn close(&mut self) {
        self.loco_close().unwrap()
    }
}

#[cfg(feature = "cuda")]
impl Sim for phyz_gpu::CudaBatchSimulator {
    fn load(&mut self, s: &[State]) {
        self.load_states(s)
    }
    fn states(&self) -> Vec<State> {
        self.readback_states()
    }
    fn ws(&self) -> Vec<f32> {
        self.readback_loco_state().unwrap()
    }
    fn rollout(&self) -> Vec<f32> {
        self.readback_rollout().unwrap()
    }
    fn targets(&self) -> Vec<f32> {
        self.readback_targets().unwrap()
    }
    fn period(&mut self, dec: usize) {
        self.loco_period(dec).unwrap()
    }
    fn close(&mut self) {
        self.loco_close().unwrap()
    }
}

impl Sim for phyz_gpu::GpuBatchSimulator {
    fn load(&mut self, s: &[State]) {
        self.load_states(s)
    }
    fn states(&self) -> Vec<State> {
        self.readback_states()
    }
    fn ws(&self) -> Vec<f32> {
        self.readback_loco_state().unwrap()
    }
    fn rollout(&self) -> Vec<f32> {
        self.readback_rollout().unwrap()
    }
    fn targets(&self) -> Vec<f32> {
        self.readback_targets().unwrap()
    }
    fn period(&mut self, dec: usize) {
        self.loco_period(dec).unwrap()
    }
    fn close(&mut self) {
        self.loco_close().unwrap()
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs())) || (a.is_nan() && b.is_nan())
}

fn check(
    name: &str,
    sim: &mut dyn Sim,
    model: &Model,
    spec: &LocoSpec,
    task: &[f32],
    nworld: usize,
) {
    let (nq, nv, na) = (model.nq, model.nv, spec.n_act());
    let rs = spec.row();
    let mut resets = 0;
    for period in 0..(2 * spec.horizon + 1) {
        let last = period % (spec.horizon + 1) == spec.horizon;
        let st = sim.states();
        let mut ws = sim.ws();
        let mut ro = sim.rollout();
        let mut tg = vec![0.0f32; nworld * na];
        for w in 0..nworld {
            let mut q: Vec<f32> = st[w].q.iter().map(|&x| x as f32).collect();
            let mut v: Vec<f32> = st[w].v.iter().map(|&x| x as f32).collect();
            let wsw = &mut ws[w * (LOCO_WS + na)..(w + 1) * (LOCO_WS + na)];
            resets += usize::from(reference_step(
                task,
                nworld,
                w,
                u32::from(last),
                &mut q,
                &mut v,
                wsw,
                &mut ro,
                &mut tg[w * na..(w + 1) * na],
            ));
            assert_eq!(q.len(), nq);
            assert_eq!(v.len(), nv);
        }
        if last {
            sim.close();
        } else {
            sim.period(5);
        }
        let dws = sim.ws();
        for (k, (a, b)) in dws.iter().zip(&ws).enumerate() {
            // Slot 0 is the RNG: compare its bits.
            let ok = if k % (LOCO_WS + na) == 0 {
                a.to_bits() == b.to_bits()
            } else {
                close(*a, *b)
            };
            assert!(
                ok,
                "{name} period {period}: wstate[{k}] device {a} reference {b}"
            );
        }
        let dro = sim.rollout();
        for (k, (a, b)) in dro.iter().zip(&ro).enumerate() {
            assert!(
                close(*a, *b),
                "{name} period {period}: rollout[{k}] (col {}) device {a} reference {b}",
                k % rs
            );
        }
        if !last {
            let dtg = sim.targets();
            for (k, (a, b)) in dtg.iter().zip(&tg).enumerate() {
                assert!(
                    close(*a, *b),
                    "{name} period {period}: target[{k}] device {a} reference {b}"
                );
            }
        }
    }
    let ws = sim.ws();
    let (eps, _) = phyz_gpu::loco::episode_stats(&ws, na);
    eprintln!("{name}: {resets} reference resets, {eps} episodes finished on device");
    assert!(
        resets > 0,
        "{name}: no world reset; the reset branch went untested"
    );
}

fn setup<S: Sim>(
    mut sim: S,
    model: &Model,
    enable: impl FnOnce(&mut S, &LocoSpec, &[f32]),
) -> (S, LocoSpec, Vec<f32>) {
    let spec = spec(model);
    let weights = spec.init_weights(7, -0.5);
    let task = spec.pack(&weights).unwrap();
    enable(&mut sim, &spec, &weights);
    let mut s0 = model.default_state();
    for (i, &x) in spec.init_q.iter().enumerate() {
        s0.q[i] = x;
    }
    sim.load(&vec![s0; 16]);
    (sim, spec, task)
}

#[cfg(feature = "cuda-host")]
#[test]
fn host_cuda_loco_matches_reference() {
    let model = humanoid();
    let sim = phyz_gpu::HostBatchSimulator::new(model.clone(), 16).unwrap();
    let (mut sim, spec, task) = setup(sim, &model, |s, spec, w| {
        let n = spec.n_act();
        s.enable_pd_control(&spec.pd_dofs(&vec![50.0; n], &vec![2.0; n], &vec![100.0; n]))
            .unwrap();
        s.enable_loco(spec.clone(), w, 11).unwrap();
    });
    check("cuda-host", &mut sim, &model, &spec, &task, 16);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_device_loco_matches_reference() {
    let model = humanoid();
    let sim = match phyz_gpu::CudaBatchSimulator::new(model.clone(), 16) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("no CUDA device ({e}); skipping");
            return;
        }
    };
    let (mut sim, spec, task) = setup(sim, &model, |s, spec, w| {
        let n = spec.n_act();
        s.enable_pd_control(&spec.pd_dofs(&vec![50.0; n], &vec![2.0; n], &vec![100.0; n]))
            .unwrap();
        s.enable_loco(spec.clone(), w, 11).unwrap();
    });
    check("cuda", &mut sim, &model, &spec, &task, 16);
}

#[test]
fn wgpu_loco_matches_reference() {
    let model = humanoid();
    let Ok(sim) = phyz_gpu::GpuBatchSimulator::new(model.clone(), 16) else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    let (mut sim, spec, task) = setup(sim, &model, |s, spec, w| {
        let n = spec.n_act();
        s.enable_pd_control(&spec.pd_dofs(&vec![50.0; n], &vec![2.0; n], &vec![100.0; n]))
            .unwrap();
        s.enable_loco(spec.clone(), w, 11).unwrap();
    });
    check("wgpu", &mut sim, &model, &spec, &task, 16);
}
