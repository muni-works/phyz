//! A locomotion task's whole control step, device-resident.
//!
//! `policy_pipeline` moved the observation and the policy on device; reward,
//! termination and reset stayed on the host, fed by one bulk readback per
//! rollout. That was the right cut for ipse's skateboard referee, which is
//! stateful and large. For a plain locomotion task it is the reason the
//! collector is host-bound: in ipse's own measurement at 4096 worlds on a
//! shared 3090, readback was 61.8 % of the time and the host MLP 36.6 %, the
//! device step 0.2 %.
//!
//! This pass does the lot in one launch per control period, one thread per
//! world: close the previous step (reward, terminal, timeout, reset), observe,
//! run the policy, sample, write PD targets. The host reads the rollout buffer
//! once per rollout — for the learner — and nothing per step. The same
//! arithmetic exists three times and is held together by tests:
//!
//! * `cuda/phyz_kernels.cu::loco_thread` — CUDA, and the host-compiled mirror;
//! * `shaders::LOCO_SHADER` — WGSL;
//! * [`reference_step`] — Rust f32, which is also the host-loop baseline the
//!   benchmark compares against (`examples/humanoid_collect_bench.rs`).
//!
//! # Layouts
//!
//! Task buffer (f32; `u32` fields bitcast):
//! ```text
//! [0] n_act  [1] n_in  [2] n_h  [3] T (rollout length)  [4] base q offset
//! [5] base v offset  [6] max episode steps  [7] reserved
//! [8] action scale  [9] commanded forward speed  [10] terminal height
//! [11] terminal up-z  [12] reset noise  [13] base height offset
//! [14] w_vel  [15] w_up  [16] w_alive  [17] w_rate  [18..32] reserved
//! [32..] q_idx[n_act] v_idx[n_act] q_ref[n_act] init_q[nq] init_v[nv]
//!        W1[n_h][n_in] b1[n_h] W2[n_h][n_h] b2[n_h] W3[n_act][n_h]
//!        b3[n_act] log_std[n_act]
//! ```
//! World state, `LOCO_WS + n_act` floats per world:
//! `[rng bits, episode step, rollout slot, pending action-rate, episode
//! return, episodes finished, sum of finished returns, reserved, prev
//! action...]`.
//!
//! Rollout, `[T][nworld][n_in + n_act + 3]`: observation, action, log-prob,
//! reward, done (0 running, 1 terminal, 2 timeout — bootstrap on 2).
//!
//! The observation is proprioception only: gravity in the base frame, base
//! spatial velocity (body frame), joint position error, joint velocity,
//! previous action — `9 + 3 n_act` features.

use phyz_model::{JointType, Model};

/// Header floats before the per-joint tables.
pub const LOCO_HDR: usize = 32;
/// Per-world state floats before the previous-action row.
pub const LOCO_WS: usize = 8;
/// Kernel scratch bounds (`LOCO_MAX_IN`, `LOCO_MAX_H` in the kernels).
pub const LOCO_MAX_IN: usize = 128;
/// See [`LOCO_MAX_IN`].
pub const LOCO_MAX_H: usize = 256;

/// A locomotion task over a free-base robot.
#[derive(Debug, Clone)]
pub struct LocoSpec {
    /// `q` index of each actuated joint, in PD-DOF order.
    pub q_idx: Vec<usize>,
    /// `v` index of each actuated joint.
    pub v_idx: Vec<usize>,
    /// Nominal joint positions; targets are `q_ref + scale * a`.
    pub q_ref: Vec<f64>,
    /// Reset pose, full `q`.
    pub init_q: Vec<f64>,
    /// Reset velocity, full `v`.
    pub init_v: Vec<f64>,
    /// Offset of the free joint in `q` (rotation vector, then position).
    pub base_q: usize,
    /// Offset of the free joint in `v` (angular, then linear, body frame).
    pub base_v: usize,
    /// World height of the base origin when the free joint's z is 0.
    pub base_z_offset: f64,
    /// Hidden width (two layers).
    pub n_h: usize,
    /// Rollout length in control steps.
    pub horizon: usize,
    /// Episode length cap in control steps (timeout, bootstrapped).
    pub max_episode: usize,
    /// Radians of PD target per unit action.
    pub action_scale: f64,
    /// Commanded forward (world +x) speed, m/s.
    pub v_cmd: f64,
    /// Terminal when the base drops below this height, metres.
    pub term_height: f64,
    /// Terminal when the base's z axis has world-z component below this.
    pub term_up: f64,
    /// Uniform reset noise on actuated joints, radians.
    pub reset_noise: f64,
    /// Reward weights: velocity tracking, uprightness, alive, action rate.
    pub w_vel: f64,
    /// See [`Self::w_vel`].
    pub w_up: f64,
    /// See [`Self::w_vel`].
    pub w_alive: f64,
    /// See [`Self::w_vel`].
    pub w_rate: f64,
}

impl LocoSpec {
    /// Actuated joints.
    pub fn n_act(&self) -> usize {
        self.q_idx.len()
    }
    /// Observation width.
    pub fn n_in(&self) -> usize {
        9 + 3 * self.n_act()
    }
    /// Floats per rollout row.
    pub fn row(&self) -> usize {
        self.n_in() + self.n_act() + 3
    }
    /// Policy parameter count: W1 b1 W2 b2 W3 b3 log_std.
    pub fn n_weights(&self) -> usize {
        let (i, h, o) = (self.n_in(), self.n_h, self.n_act());
        h * i + h + h * h + h + o * h + o + o
    }

    /// A spec for every single-DOF joint of `model`, with the model's first
    /// joint as the free base. Reasonable defaults for a humanoid at 50 Hz.
    pub fn for_free_base(model: &Model, init_q: &[f64], n_h: usize) -> Result<Self, String> {
        let f = model
            .joints
            .iter()
            .position(|j| j.joint_type == JointType::Free)
            .ok_or("loco task needs a free-joint base")?;
        let mut q_idx = Vec::new();
        let mut v_idx = Vec::new();
        for (j, joint) in model.joints.iter().enumerate() {
            if matches!(joint.joint_type, JointType::Revolute | JointType::Hinge) {
                q_idx.push(model.q_offsets[j]);
                v_idx.push(model.v_offsets[j]);
            }
        }
        let q_ref = q_idx.iter().map(|&i| init_q[i]).collect();
        let base_z_offset = model.joints[f].parent_to_joint.pos.z;
        Ok(Self {
            q_idx,
            v_idx,
            q_ref,
            init_q: init_q.to_vec(),
            init_v: vec![0.0; model.nv],
            base_q: model.q_offsets[f],
            base_v: model.v_offsets[f],
            base_z_offset,
            n_h,
            horizon: 24,
            max_episode: 1000,
            action_scale: 0.25,
            v_cmd: 0.5,
            term_height: 0.0,
            term_up: 0.5,
            reset_noise: 0.05,
            w_vel: 1.0,
            w_up: 0.5,
            w_alive: 0.2,
            w_rate: 0.01,
        })
    }

    /// Check against the model and the kernels' scratch bounds.
    pub fn validate(&self, model: &Model) -> Result<(), String> {
        let n = self.n_act();
        if n == 0 || self.v_idx.len() != n || self.q_ref.len() != n {
            return Err(
                "loco spec: q_idx, v_idx and q_ref must be the same non-zero length".into(),
            );
        }
        if self.n_in() > LOCO_MAX_IN || self.n_h > LOCO_MAX_H || self.n_h == 0 {
            return Err(format!(
                "loco spec: n_in {} (max {LOCO_MAX_IN}), n_h {} (max {LOCO_MAX_H})",
                self.n_in(),
                self.n_h
            ));
        }
        if self.init_q.len() != model.nq || self.init_v.len() != model.nv {
            return Err("loco spec: init_q / init_v do not match the model".into());
        }
        if self.q_idx.iter().any(|&i| i >= model.nq) || self.v_idx.iter().any(|&i| i >= model.nv) {
            return Err("loco spec: joint index out of range".into());
        }
        Ok(())
    }

    /// The PD DOFs this task drives, in target order.
    pub fn pd_dofs(&self, kp: &[f64], kd: &[f64], max_force: &[f64]) -> Vec<crate::PdDof> {
        (0..self.n_act())
            .map(|k| crate::PdDof {
                q_index: self.q_idx[k],
                v_index: self.v_idx[k],
                kp: kp[k],
                kd: kd[k],
                max_force: max_force[k],
            })
            .collect()
    }

    /// Pack the task buffer with `weights` (see the module docs).
    pub fn pack(&self, weights: &[f32]) -> Result<Vec<f32>, String> {
        if weights.len() != self.n_weights() {
            return Err(format!(
                "loco: {} policy weights, expected {}",
                weights.len(),
                self.n_weights()
            ));
        }
        let mut t = vec![0.0f32; LOCO_HDR];
        let u = |x: usize| f32::from_bits(x as u32);
        t[0] = u(self.n_act());
        t[1] = u(self.n_in());
        t[2] = u(self.n_h);
        t[3] = u(self.horizon);
        t[4] = u(self.base_q);
        t[5] = u(self.base_v);
        t[6] = self.max_episode as f32;
        t[8] = self.action_scale as f32;
        t[9] = self.v_cmd as f32;
        t[10] = self.term_height as f32;
        t[11] = self.term_up as f32;
        t[12] = self.reset_noise as f32;
        t[13] = self.base_z_offset as f32;
        t[14] = self.w_vel as f32;
        t[15] = self.w_up as f32;
        t[16] = self.w_alive as f32;
        t[17] = self.w_rate as f32;
        t.extend(self.q_idx.iter().map(|&i| i as f32));
        t.extend(self.v_idx.iter().map(|&i| i as f32));
        t.extend(self.q_ref.iter().map(|&x| x as f32));
        t.extend(self.init_q.iter().map(|&x| x as f32));
        t.extend(self.init_v.iter().map(|&x| x as f32));
        t.extend_from_slice(weights);
        Ok(t)
    }

    /// Initial world state: one RNG stream per world, everything else zero.
    pub fn initial_wstate(&self, nworld: usize, seed: u64) -> Vec<f32> {
        let stride = LOCO_WS + self.n_act();
        let mut ws = vec![0.0f32; nworld * stride];
        for w in 0..nworld {
            let mut z = crate::policy_pipeline::world_seed(seed, w);
            z ^= z >> 32;
            let mut x = z as u32;
            if x == 0 {
                x = 0x9e37_79b9;
            }
            ws[w * stride] = f32::from_bits(x);
        }
        ws
    }

    /// Small random weights (`seed`), zero biases, log-std `log_std`.
    pub fn init_weights(&self, seed: u64, log_std: f32) -> Vec<f32> {
        let mut x = (seed as u32) | 1;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0
        };
        let (i, h, o) = (self.n_in(), self.n_h, self.n_act());
        let mut w = Vec::with_capacity(self.n_weights());
        let s1 = 1.0 / (i as f32).sqrt();
        w.extend((0..h * i).map(|_| r() * s1));
        w.extend(std::iter::repeat_n(0.0, h));
        let s2 = 1.0 / (h as f32).sqrt();
        w.extend((0..h * h).map(|_| r() * s2));
        w.extend(std::iter::repeat_n(0.0, h));
        w.extend((0..o * h).map(|_| r() * 0.01));
        w.extend(std::iter::repeat_n(0.0, o));
        w.extend(std::iter::repeat_n(log_std, o));
        w
    }
}

/// What a collector reads back for logging: finished episodes and their
/// summed return, accumulated per world since the last reset of the stats.
pub fn episode_stats(wstate: &[f32], n_act: usize) -> (f64, f64) {
    let stride = LOCO_WS + n_act;
    wstate.chunks(stride).fold((0.0, 0.0), |(n, r), ws| {
        (n + ws[5] as f64, r + ws[6] as f64)
    })
}

fn rng(ws: &mut [f32]) -> u32 {
    let mut x = ws[0].to_bits();
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    ws[0] = f32::from_bits(x);
    x
}
fn uniform(ws: &mut [f32]) -> f32 {
    ((rng(ws) >> 8) as f32 + 1.0) * (1.0 / 16_777_216.0)
}
fn normal(ws: &mut [f32]) -> f32 {
    let (u1, u2) = (uniform(ws), uniform(ws));
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// World->body rotation of the free base, row-major (exp(-w), as the kernels).
fn base_rot(q: &[f32], bq: usize) -> [f32; 9] {
    let w = [-q[bq], -q[bq + 1], -q[bq + 2]];
    let angle = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    let (qw, qx, qy, qz) = if angle < 1e-6 {
        (1.0, w[0] * 0.5, w[1] * 0.5, w[2] * 0.5)
    } else {
        let s = (angle * 0.5).sin() / angle;
        ((angle * 0.5).cos(), w[0] * s, w[1] * s, w[2] * s)
    };
    let (x, y, z) = (qx, qy, qz);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - qw * z),
        2.0 * (x * z + qw * y),
        2.0 * (x * y + qw * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - qw * x),
        2.0 * (x * z - qw * y),
        2.0 * (y * z + qw * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// One world's control step on the host, in f32, exactly as the kernels do
/// it. `q`/`v` are this world's rows, `ws` its state, `rollout` the whole
/// buffer, `targets` this world's PD target row. Contact warm starts are not
/// the host's to clear; a caller that resets must zero them itself (the
/// host-loop baseline uploads states, which the device path never does).
///
/// Returns whether the world was reset.
#[allow(clippy::too_many_arguments)]
pub fn reference_step(
    task: &[f32],
    nworld: usize,
    w: usize,
    mode: u32,
    q: &mut [f32],
    v: &mut [f32],
    ws: &mut [f32],
    rollout: &mut [f32],
    targets: &mut [f32],
) -> bool {
    let u = |k: usize| task[k].to_bits() as usize;
    let (na, n_in, n_h, t_len, bq, bv) = (u(0), u(1), u(2), u(3), u(4), u(5));
    let (nq, nv) = (q.len(), v.len());
    let max_ep = task[6];
    let (scale, v_cmd, term_h, term_up, noise, z_off) =
        (task[8], task[9], task[10], task[11], task[12], task[13]);
    let (w_vel, w_up, w_alive, w_rate) = (task[14], task[15], task[16], task[17]);
    let mut o = LOCO_HDR;
    let mut take = |n: usize| {
        let r = o..o + n;
        o += n;
        r
    };
    let q_idx = &task[take(na)];
    let v_idx = &task[take(na)];
    let q_ref = &task[take(na)];
    let init_q = &task[take(nq)];
    let init_v = &task[take(nv)];
    let w1 = &task[take(n_h * n_in)];
    let b1 = &task[take(n_h)];
    let w2 = &task[take(n_h * n_h)];
    let b2 = &task[take(n_h)];
    let w3 = &task[take(na * n_h)];
    let b3 = &task[take(na)];
    let log_std = &task[take(na)];
    let rs = n_in + na + 3;
    let slot = ws[2] as usize;
    let mut reset = false;

    if slot > 0 {
        let row = &mut rollout[((slot - 1) * nworld + w) * rs..][..rs];
        let e = base_rot(q, bq);
        let height = z_off + q[bq + 5];
        let up = e[8];
        let vl = [v[bv + 3], v[bv + 4], v[bv + 5]];
        let vx = e[0] * vl[0] + e[3] * vl[1] + e[6] * vl[2];
        let dv = vx - v_cmd;
        let mut r = w_vel * (-dv * dv / 0.25).exp() + w_up * up + w_alive - w_rate * ws[3];
        let finite = height.is_finite() && up.is_finite() && vx.is_finite();
        let done = if !finite || height < term_h || up < term_up {
            1.0
        } else if ws[1] >= max_ep {
            2.0
        } else {
            0.0
        };
        if !finite {
            r = 0.0;
        }
        row[n_in + na + 1] = r;
        row[n_in + na + 2] = done;
        ws[4] += r;
        if done != 0.0 {
            reset = true;
            ws[5] += 1.0;
            ws[6] += ws[4];
            ws[4] = 0.0;
            ws[1] = 0.0;
            q.copy_from_slice(init_q);
            v.copy_from_slice(init_v);
            for k in 0..na {
                q[q_idx[k] as usize] += noise * (2.0 * uniform(ws) - 1.0);
                ws[LOCO_WS + k] = 0.0;
            }
        }
    }
    if mode == 1 {
        ws[2] = 0.0;
        return reset;
    }
    if slot >= t_len {
        return reset;
    }

    let mut x = vec![0.0f32; n_in];
    {
        let e = base_rot(q, bq);
        x[0] = -e[2];
        x[1] = -e[5];
        x[2] = -e[8];
        x[3..9].copy_from_slice(&v[bv..bv + 6]);
        for k in 0..na {
            x[9 + k] = q[q_idx[k] as usize] - q_ref[k];
            x[9 + na + k] = v[v_idx[k] as usize];
            x[9 + 2 * na + k] = ws[LOCO_WS + k];
        }
    }
    let row = &mut rollout[(slot * nworld + w) * rs..][..rs];
    row[..n_in].copy_from_slice(&x);
    let h1: Vec<f32> = (0..n_h)
        .map(|j| {
            let mut acc = b1[j];
            for k in 0..n_in {
                acc += w1[j * n_in + k] * x[k];
            }
            acc.tanh()
        })
        .collect();
    let h2: Vec<f32> = (0..n_h)
        .map(|j| {
            let mut acc = b2[j];
            for k in 0..n_h {
                acc += w2[j * n_h + k] * h1[k];
            }
            acc.tanh()
        })
        .collect();
    let (mut logp, mut rate) = (0.0f32, 0.0f32);
    for i in 0..na {
        let mut mean = b3[i];
        for k in 0..n_h {
            mean += w3[i * n_h + k] * h2[k];
        }
        let eps = normal(ws);
        let a = mean + log_std[i].exp() * eps;
        logp += -0.5 * eps * eps - log_std[i] - 0.918_938_5;
        row[n_in + i] = a;
        let da = a - ws[LOCO_WS + i];
        rate += da * da;
        ws[LOCO_WS + i] = a;
        targets[i] = q_ref[i] + scale * a.clamp(-3.0, 3.0);
    }
    row[n_in + na] = logp;
    ws[3] = rate;
    ws[1] += 1.0;
    ws[2] = (slot + 1) as f32;
    reset
}
