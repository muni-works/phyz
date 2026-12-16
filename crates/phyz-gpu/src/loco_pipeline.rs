//! The locomotion task pass on wgpu: `LOCO_SHADER` is `loco_thread` from
//! `cuda/phyz_kernels.cu`, line for line, and [`crate::loco`] documents the
//! layouts. Seven storage bindings and one uniform, under the WebGPU
//! baseline of eight.

use crate::gpu_state::GpuState;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

/// WGSL for the locomotion task pass.
pub const LOCO_SHADER: &str = r#"
struct LocoParams {
    nworld: u32,
    nq: u32,
    nv: u32,
    nb: u32,
    npairs: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> lp: LocoParams;
@group(0) @binding(1) var<storage, read> task: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> wstate: array<f32>;
@group(0) @binding(5) var<storage, read_write> rollout: array<f32>;
@group(0) @binding(6) var<storage, read_write> targets: array<f32>;
@group(0) @binding(7) var<storage, read_write> contact_state: array<f32>;

const LOCO_HDR: u32 = 32u;
const LOCO_WS: u32 = 8u;
const CS_STRIDE: u32 = 184u;
const CS_IMPULSE_OFF: u32 = 8u;
const CS_PLANE_RB_OFF: u32 = 80u;
const PAIR_STATE_STRIDE: u32 = 21u;

fn tu(k: u32) -> u32 { return bitcast<u32>(task[k]); }

fn loco_rng(wsb: u32) -> u32 {
    var x = bitcast<u32>(wstate[wsb]);
    x = x ^ (x << 13u);
    x = x ^ (x >> 17u);
    x = x ^ (x << 5u);
    wstate[wsb] = bitcast<f32>(x);
    return x;
}
fn loco_uniform(wsb: u32) -> f32 {
    return (f32(loco_rng(wsb) >> 8u) + 1.0) * (1.0 / 16777216.0);
}
fn loco_normal(wsb: u32) -> f32 {
    let u1 = loco_uniform(wsb);
    let u2 = loco_uniform(wsb);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

// World->body rotation of the free base, row-major: exp(-w).
fn base_rot(qb: u32) -> array<f32, 9> {
    let w = -vec3<f32>(q[qb], q[qb + 1u], q[qb + 2u]);
    let angle = length(w);
    var qt = vec4<f32>(1.0, w.x * 0.5, w.y * 0.5, w.z * 0.5);
    if (angle >= 1e-6) {
        let s = sin(angle * 0.5) / angle;
        qt = vec4<f32>(cos(angle * 0.5), w.x * s, w.y * s, w.z * s);
    }
    let qw = qt.x; let x = qt.y; let y = qt.z; let z = qt.w;
    return array<f32, 9>(
        1.0 - 2.0*(y*y + z*z), 2.0*(x*y - qw*z),       2.0*(x*z + qw*y),
        2.0*(x*y + qw*z),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z - qw*x),
        2.0*(x*z - qw*y),       2.0*(y*z + qw*x),       1.0 - 2.0*(x*x + y*y)
    );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    let nworld = lp.nworld;
    if (w >= nworld) { return; }
    let nq = lp.nq;
    let nv = lp.nv;
    let na = tu(0u); let n_in = tu(1u); let n_h = tu(2u); let T = tu(3u);
    let bq0 = tu(4u); let bv0 = tu(5u);
    let max_ep = task[6];
    let scale = task[8]; let v_cmd = task[9]; let term_h = task[10]; let term_up = task[11];
    let noise = task[12]; let z_off = task[13];
    let w_vel = task[14]; let w_up = task[15]; let w_alive = task[16]; let w_rate = task[17];
    let q_idx = LOCO_HDR;
    let v_idx = q_idx + na;
    let q_ref = v_idx + na;
    let init_q = q_ref + na;
    let init_v = init_q + nq;
    let W1 = init_v + nv;
    let b1 = W1 + n_h * n_in;
    let W2 = b1 + n_h;
    let b2 = W2 + n_h * n_h;
    let W3 = b2 + n_h;
    let b3 = W3 + na * n_h;
    let log_std = b3 + na;

    let ws = w * (LOCO_WS + na);
    let pa = ws + LOCO_WS;
    let qw = w * nq;
    let vw = w * nv;
    let bq = qw + bq0;
    let bv = vw + bv0;
    let RS = n_in + na + 3u;
    let slot = u32(wstate[ws + 2u]);

    if (slot > 0u) {
        let row0 = ((slot - 1u) * nworld + w) * RS;
        let E = base_rot(bq);
        let height = z_off + q[bq + 5u];
        let up = E[8];
        let vl = vec3<f32>(v[bv + 3u], v[bv + 4u], v[bv + 5u]);
        let vx = E[0] * vl.x + E[3] * vl.y + E[6] * vl.z;
        let dv = vx - v_cmd;
        var r = w_vel * exp(-dv * dv / 0.25) + w_up * up + w_alive - w_rate * wstate[ws + 3u];
        let finite = height == height && up == up && vx == vx
            && abs(height) < 3.0e38 && abs(vx) < 3.0e38;
        var done = 0.0;
        if (!finite || height < term_h || up < term_up) { done = 1.0; }
        else if (wstate[ws + 1u] >= max_ep) { done = 2.0; }
        if (!finite) { r = 0.0; }
        rollout[row0 + n_in + na + 1u] = r;
        rollout[row0 + n_in + na + 2u] = done;
        wstate[ws + 4u] += r;
        if (done != 0.0) {
            wstate[ws + 5u] += 1.0;
            wstate[ws + 6u] += wstate[ws + 4u];
            wstate[ws + 4u] = 0.0;
            wstate[ws + 1u] = 0.0;
            for (var k = 0u; k < nq; k++) { q[qw + k] = task[init_q + k]; }
            for (var k = 0u; k < nv; k++) { v[vw + k] = task[init_v + k]; }
            for (var k = 0u; k < na; k++) {
                let qi = qw + u32(task[q_idx + k]);
                q[qi] += noise * (2.0 * loco_uniform(ws) - 1.0);
                wstate[pa + k] = 0.0;
            }
            for (var b = 0u; b < lp.nb; b++) {
                let cs = (w * lp.nb + b) * CS_STRIDE;
                for (var k = CS_IMPULSE_OFF; k < CS_PLANE_RB_OFF; k++) { contact_state[cs + k] = 0.0; }
            }
            let pt = nworld * lp.nb * CS_STRIDE + w * lp.npairs * PAIR_STATE_STRIDE;
            for (var k = 0u; k < lp.npairs * PAIR_STATE_STRIDE; k++) { contact_state[pt + k] = 0.0; }
        }
    }
    if (lp.mode == 1u) { wstate[ws + 2u] = 0.0; return; }
    if (slot >= T) { return; }

    var x: array<f32, 128>;
    {
        let E = base_rot(bq);
        x[0] = -E[2]; x[1] = -E[5]; x[2] = -E[8];
        for (var k = 0u; k < 6u; k++) { x[3u + k] = v[bv + k]; }
        for (var k = 0u; k < na; k++) {
            x[9u + k] = q[qw + u32(task[q_idx + k])] - task[q_ref + k];
            x[9u + na + k] = v[vw + u32(task[v_idx + k])];
            x[9u + 2u * na + k] = wstate[pa + k];
        }
    }
    let row = (slot * nworld + w) * RS;
    for (var k = 0u; k < n_in; k++) { rollout[row + k] = x[k]; }

    var h1: array<f32, 256>;
    var h2: array<f32, 256>;
    for (var j = 0u; j < n_h; j++) {
        var acc = task[b1 + j];
        for (var k = 0u; k < n_in; k++) { acc += task[W1 + j * n_in + k] * x[k]; }
        h1[j] = tanh(acc);
    }
    for (var j = 0u; j < n_h; j++) {
        var acc = task[b2 + j];
        for (var k = 0u; k < n_h; k++) { acc += task[W2 + j * n_h + k] * h1[k]; }
        h2[j] = tanh(acc);
    }
    var logp = 0.0;
    var rate = 0.0;
    for (var i = 0u; i < na; i++) {
        var mean = task[b3 + i];
        for (var k = 0u; k < n_h; k++) { mean += task[W3 + i * n_h + k] * h2[k]; }
        let eps = loco_normal(ws);
        let ls = task[log_std + i];
        let a = mean + exp(ls) * eps;
        logp += -0.5 * eps * eps - ls - 0.91893853;
        rollout[row + n_in + i] = a;
        let da = a - wstate[pa + i];
        rate += da * da;
        wstate[pa + i] = a;
        targets[w * na + i] = task[q_ref + i] + scale * clamp(a, -3.0, 3.0);
    }
    rollout[row + n_in + na] = logp;
    wstate[ws + 3u] = rate;
    wstate[ws + 1u] += 1.0;
    wstate[ws + 2u] = f32(slot + 1u);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LocoParams {
    nworld: u32,
    nq: u32,
    nv: u32,
    nb: u32,
    npairs: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
}

/// The locomotion task pass and its buffers.
pub struct LocoPipeline {
    pipeline: wgpu::ComputePipeline,
    /// Bind groups for mode 0 (control step) and mode 1 (close rollout).
    bind_groups: [wgpu::BindGroup; 2],
    _params: [wgpu::Buffer; 2],
    pub(crate) spec: crate::loco::LocoSpec,
    pub(crate) task: wgpu::Buffer,
    pub(crate) wstate: wgpu::Buffer,
    pub(crate) rollout: wgpu::Buffer,
    nworld: usize,
}

fn storage(device: &wgpu::Device, label: &str, data: &[f32]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
    })
}

impl LocoPipeline {
    /// Build the pass over `state`'s buffers and the PD `targets` buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<wgpu::Device>,
        state: &GpuState,
        targets: &wgpu::Buffer,
        nb: usize,
        npairs: usize,
        spec: crate::loco::LocoSpec,
        weights: &[f32],
        seed: u64,
    ) -> Result<Self, String> {
        use wgpu::util::DeviceExt;
        let nworld = state.nworld;
        let task = storage(device, "loco_task", &spec.pack(weights)?);
        let wstate = storage(device, "loco_wstate", &spec.initial_wstate(nworld, seed));
        let rollout = storage(
            device,
            "loco_rollout",
            &vec![0.0f32; (spec.horizon * nworld * spec.row()).max(1)],
        );
        let params = [0u32, 1].map(|mode| {
            let p = LocoParams {
                nworld: nworld as u32,
                nq: state.nq as u32,
                nv: state.nv as u32,
                nb: nb as u32,
                npairs: npairs as u32,
                mode,
                _p0: 0,
                _p1: 0,
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("loco_params"),
                contents: bytemuck::bytes_of(&p),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loco_shader"),
            source: wgpu::ShaderSource::Wgsl(LOCO_SHADER.into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loco_bgl"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, rw),
                entry(3, rw),
                entry(4, rw),
                entry(5, rw),
                entry(6, rw),
                entry(7, rw),
            ],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("loco_pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("loco_pl"),
                    bind_group_layouts: &[&bgl],
                    push_constant_ranges: &[],
                }),
            ),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_groups = [0usize, 1].map(|m| {
            let bufs: [&wgpu::Buffer; 8] = [
                &params[m],
                &task,
                &state.q_buffer,
                &state.v_buffer,
                &wstate,
                &rollout,
                targets,
                &state.contact_state_buffer,
            ];
            let entries: Vec<wgpu::BindGroupEntry> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loco_bg"),
                layout: &bgl,
                entries: &entries,
            })
        });
        Ok(Self {
            pipeline,
            bind_groups,
            _params: params,
            spec,
            task,
            wstate,
            rollout,
            nworld,
        })
    }

    /// Encode one pass in `mode` (0 = control step, 1 = close the rollout).
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, mode: usize) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("loco_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_groups[mode], &[]);
        pass.dispatch_workgroups((self.nworld as u32).div_ceil(64), 1, 1);
    }
}
