//! Synchronous CubeCL `0.11.4` Stage-1 bridge kernel and [`GpuDirectBodySolver`].
//!
//! # Design & Information Hiding
//! - **Hides**: Pure-Rust CubeCL `stage1_modal_bridge_kernel` replacing retired `wgpu 26` +
//!   `fvk_sav.wgsl`, persistent staging tensors, and exact lazy CPU shadow stepping helpers.
//! - **Contract**: Implements [`amphion_core::BodyCoProcessor`] so legacy `amphion-cli` and
//!   `amphion-vst3` crates compile and pass GPU parity tests cleanly until Wave-2C migrates.

use crate::staging::{persistent_tensor_f32, read_tensor_f32_into, write_tensor_f32_in_place};
use crate::{GpuAdapterInfo, GpuRuntime};
use amphion_core::{
    BODY_MODES, BodyBlockStats, BodyCoProcessor, CoupledDiffGfdn, MAX_BLOCK_FRAMES, PatchState,
    compute_direct_gains, compute_stage1_mode,
};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::time::Instant;

pub(crate) const BRIDGE_UPLOAD_LEN: usize = MAX_BLOCK_FRAMES + 1;
pub(crate) const BRIDGE_OUT_LEN: usize = MAX_BLOCK_FRAMES * 2 + 1 + BODY_MODES * 2;

#[cube(launch)]
fn stage1_modal_bridge_kernel<F: Float>(
    input_drive: &Tensor<F>,
    tables_soa: &Tensor<F>,
    q_state: &mut Tensor<F>,
    p_state: &mut Tensor<F>,
    out_buf: &mut Tensor<F>,
    frames: u32,
) {
    let tid = UNIT_POS_X as usize;
    let n_frames = frames as usize;
    let nonlin = input_drive[256usize];
    let one = F::new(1.0_f32);

    let mut q = q_state[tid];
    let mut p = p_state[tid];
    let cs = tables_soa[tid];
    let sn = tables_soa[256usize + tid];
    let drv = tables_soa[512usize + tid];
    let lq = tables_soa[768usize + tid];
    let lp = tables_soa[1024usize + tid];
    let rq = tables_soa[1280usize + tid];
    let rp = tables_soa[1536usize + tid];

    let mut sh_l = Shared::<[F]>::new_slice(256usize);
    let mut sh_r = Shared::<[F]>::new_slice(256usize);

    for f in 0..n_frames {
        let raw = input_drive[f];
        let force = raw / (one + nonlin * raw.abs());
        let pd = p + drv * force;
        let nq = cs * q + sn * pd;
        let np = cs * pd - sn * q;
        q = nq;
        p = np;

        sh_l[tid] = nq * lq + np * lp;
        sh_r[tid] = nq * rq + np * rp;
        sync_cube();

        #[unroll]
        for lvl in 0..8usize {
            let h = 128usize >> lvl;
            if tid < h {
                let al = sh_l[tid];
                let bl = sh_l[tid + h];
                sh_l[tid] = al + bl;
                let ar = sh_r[tid];
                let br = sh_r[tid + h];
                sh_r[tid] = ar + br;
            }
            sync_cube();
        }
        if tid == 0usize {
            out_buf[f * 2usize] = sh_l[0usize];
            out_buf[f * 2usize + 1usize] = sh_r[0usize];
        }
        sync_cube();
    }

    q_state[tid] = q;
    p_state[tid] = p;
    out_buf[513usize + tid] = q;
    out_buf[769usize + tid] = p;

    sh_l[tid] = F::new(0.5_f32) * (q * q + p * p);
    sync_cube();
    #[unroll]
    for lvl in 0..8usize {
        let h = 128usize >> lvl;
        if tid < h {
            let a = sh_l[tid];
            let b = sh_l[tid + h];
            sh_l[tid] = a + b;
        }
        sync_cube();
    }
    if tid == 0usize {
        out_buf[512usize] = sh_l[0usize];
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BridgeTables {
    pub(crate) soa: [f32; BODY_MODES * 7],
    pub(crate) direct_left: f64,
    pub(crate) direct_right: f64,
    pub(crate) nonlinearity: f32,
    pub(crate) sample_rate_hz: f64,
}

impl BridgeTables {
    pub(crate) fn neutral() -> Self {
        let mut soa = [0.0_f32; BODY_MODES * 7];
        soa[..BODY_MODES].fill(1.0);
        Self {
            soa,
            direct_left: 0.0,
            direct_right: 0.0,
            nonlinearity: 0.0,
            sample_rate_hz: 48_000.0,
        }
    }

    pub(crate) fn build(
        rate: f64,
        frames: usize,
        patch: &PatchState,
    ) -> Result<Self, &'static str> {
        if !rate.is_finite()
            || rate <= 0.0
            || (rate as f32) <= 0.0
            || !(rate as f32).is_finite()
            || !(1..=MAX_BLOCK_FRAMES).contains(&frames)
        {
            return Err("unsupported rate or block capacity");
        }
        let params = patch.params.sanitized();
        let (direct_left, direct_right) = compute_direct_gains(patch);
        let mut soa = [0.0_f32; BODY_MODES * 7];
        for i in 0..BODY_MODES {
            let (c, s, d, lq, lp, rq, rp) = compute_stage1_mode(i, rate, patch);
            soa[i] = c as f32;
            soa[BODY_MODES + i] = s as f32;
            soa[2 * BODY_MODES + i] = d as f32;
            soa[3 * BODY_MODES + i] = lq as f32;
            soa[4 * BODY_MODES + i] = lp as f32;
            soa[5 * BODY_MODES + i] = rq as f32;
            soa[6 * BODY_MODES + i] = rp as f32;
        }
        Ok(Self {
            soa,
            direct_left,
            direct_right,
            nonlinearity: params.body_nonlinearity as f32,
            sample_rate_hz: rate,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BridgeState {
    pub(crate) q: [f32; BODY_MODES],
    pub(crate) p: [f32; BODY_MODES],
}

impl Default for BridgeState {
    fn default() -> Self {
        Self {
            q: [0.0; BODY_MODES],
            p: [0.0; BODY_MODES],
        }
    }
}

pub(crate) fn step_lazy_bridge_shadow(
    state: &mut BridgeState,
    tables: &BridgeTables,
    input: &[f32],
    modal_l: &mut [f32],
    modal_r: &mut [f32],
) -> f64 {
    let nonlin = f64::from(tables.nonlinearity);
    for (f, &raw) in input.iter().enumerate() {
        let x = if raw.is_finite() { f64::from(raw) } else { 0.0 };
        let force = x / (1.0 + nonlin * x.abs());
        let (mut ml, mut mr) = (0.0_f64, 0.0_f64);
        for i in 0..BODY_MODES {
            let q = f64::from(state.q[i]);
            let p = f64::from(state.p[i]) + f64::from(tables.soa[2 * BODY_MODES + i]) * force;
            let (cs, sn) = (
                f64::from(tables.soa[i]),
                f64::from(tables.soa[BODY_MODES + i]),
            );
            let (nq, np) = (cs * q + sn * p, cs * p - sn * q);
            state.q[i] = nq as f32;
            state.p[i] = np as f32;
            ml += nq * f64::from(tables.soa[3 * BODY_MODES + i])
                + np * f64::from(tables.soa[4 * BODY_MODES + i]);
            mr += nq * f64::from(tables.soa[5 * BODY_MODES + i])
                + np * f64::from(tables.soa[6 * BODY_MODES + i]);
        }
        modal_l[f] = ml as f32;
        modal_r[f] = mr as f32;
    }
    state
        .q
        .iter()
        .zip(&state.p)
        .map(|(&q, &p)| 0.5 * (f64::from(q).powi(2) + f64::from(p).powi(2)))
        .sum()
}

pub(crate) fn mix_bridge_stereo(
    tables: &BridgeTables,
    gfdn: &mut CoupledDiffGfdn,
    input: &[f32],
    modal_l: &[f32],
    modal_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) {
    let nonlin = f64::from(tables.nonlinearity);
    for i in 0..input.len() {
        let raw = if input[i].is_finite() {
            f64::from(input[i])
        } else {
            0.0
        };
        let force = raw / (1.0 + nonlin * raw.abs());
        let (ml, mr) = (f64::from(modal_l[i]), f64::from(modal_r[i]));
        let (wl, wr) = gfdn.step(force, ml, mr);
        out_l[i] = (tables.direct_left * force + ml + wl) as f32;
        out_r[i] = (tables.direct_right * force + mr + wr) as f32;
    }
}

/// Synchronous CubeCL `0.11.4` body solver implementing [`amphion_core::BodyCoProcessor`].
pub struct GpuDirectBodySolver {
    runtime: GpuRuntime,
    input_dev: TensorHandle,
    tables_dev: TensorHandle,
    q_dev: TensorHandle,
    p_dev: TensorHandle,
    out_dev: TensorHandle,
    host_in: Box<[f32; BRIDGE_UPLOAD_LEN]>,
    pub(crate) host_out: Box<[f32; BRIDGE_OUT_LEN]>,
    tables: Box<BridgeTables>,
    gfdn: Box<CoupledDiffGfdn>,
    capacity: usize,
    tables_dirty: bool,
    pub(crate) reset_pending: bool,
}

impl GpuDirectBodySolver {
    /// Initializes a synchronous CubeCL body solver on the best available hardware GPU.
    pub fn new() -> Result<Self, String> {
        let runtime = GpuRuntime::auto_hardware()?;
        let tables = Box::new(BridgeTables::neutral());
        let client = runtime.client();
        Ok(Self {
            input_dev: persistent_tensor_f32(client, &[0.0_f32; BRIDGE_UPLOAD_LEN]),
            tables_dev: persistent_tensor_f32(client, &tables.soa),
            q_dev: persistent_tensor_f32(client, &[0.0_f32; BODY_MODES]),
            p_dev: persistent_tensor_f32(client, &[0.0_f32; BODY_MODES]),
            out_dev: persistent_tensor_f32(client, &[0.0_f32; BRIDGE_OUT_LEN]),
            host_in: Box::new([0.0; BRIDGE_UPLOAD_LEN]),
            host_out: Box::new([0.0; BRIDGE_OUT_LEN]),
            runtime,
            tables,
            gfdn: Box::default(),
            capacity: MAX_BLOCK_FRAMES,
            tables_dirty: false,
            reset_pending: false,
        })
    }

    /// Returns metadata for the selected CubeCL hardware GPU adapter.
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        self.runtime.adapter_info()
    }

    pub(crate) fn upload_state(&self, state: &BridgeState) -> Result<(), String> {
        let client = self.runtime.client();
        write_tensor_f32_in_place(client, &self.q_dev, &state.q)?;
        write_tensor_f32_in_place(client, &self.p_dev, &state.p)
    }

    pub(crate) fn dispatch_stage1(
        &mut self,
        input: &[f32],
        tables_override: Option<&BridgeTables>,
    ) -> Result<(f64, u64, BridgeState), String> {
        let client = self.runtime.client();
        if let Some(tbl) = tables_override {
            *self.tables = *tbl;
            self.tables_dirty = true;
        }
        if self.tables_dirty {
            write_tensor_f32_in_place(client, &self.tables_dev, &self.tables.soa)?;
            self.tables_dirty = false;
        }
        if self.reset_pending {
            self.upload_state(&BridgeState::default())?;
            self.reset_pending = false;
        }
        let n = input.len();
        self.host_in[..n].copy_from_slice(input);
        for slot in &mut self.host_in[..n] {
            if !slot.is_finite() {
                *slot = 0.0;
            }
        }
        self.host_in[MAX_BLOCK_FRAMES] = self.tables.nonlinearity;

        let t0 = Instant::now();
        write_tensor_f32_in_place(client, &self.input_dev, self.host_in.as_slice())?;
        stage1_modal_bridge_kernel::launch::<f32>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(BODY_MODES as u32),
            self.input_dev.clone().into_arg(),
            self.tables_dev.clone().into_arg(),
            self.q_dev.clone().into_arg(),
            self.p_dev.clone().into_arg(),
            self.out_dev.clone().into_arg(),
            n as u32,
        );
        read_tensor_f32_into(client, &self.out_dev, self.host_out.as_mut_slice())?;
        let dur_ns = t0.elapsed().as_nanos().max(1).min(u128::from(u64::MAX)) as u64;

        let energy = f64::from(self.host_out[512]);
        if !energy.is_finite() || !self.host_out[..(n * 2)].iter().all(|v| v.is_finite()) {
            return Err("non-finite GPU Stage-1 readback".into());
        }
        let mut end_state = BridgeState::default();
        end_state.q.copy_from_slice(&self.host_out[513..769]);
        end_state.p.copy_from_slice(&self.host_out[769..1025]);
        Ok((energy, dur_ns, end_state))
    }
}

impl BodyCoProcessor for GpuDirectBodySolver {
    fn prepare(
        &mut self,
        rate: f64,
        frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        *self.tables = BridgeTables::build(rate, frames, patch)?;
        self.tables_dirty = true;
        self.gfdn.prepare(rate, patch);
        self.capacity = frames;
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_pending = true;
        self.gfdn.reset();
    }

    fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(
            input.len() <= self.capacity && input.len() == left.len() && input.len() == right.len()
        );
        if input.is_empty() {
            return BodyBlockStats {
                used_gpu: true,
                ..BodyBlockStats::default()
            };
        }
        match self.dispatch_stage1(input, None) {
            Ok((energy, shader_ns, _)) => {
                let (mut ml, mut mr) = ([0.0_f32; MAX_BLOCK_FRAMES], [0.0_f32; MAX_BLOCK_FRAMES]);
                for i in 0..input.len() {
                    ml[i] = self.host_out[i * 2];
                    mr[i] = self.host_out[i * 2 + 1];
                }
                mix_bridge_stereo(
                    &self.tables,
                    &mut self.gfdn,
                    input,
                    &ml[..input.len()],
                    &mr[..input.len()],
                    left,
                    right,
                );
                BodyBlockStats {
                    hamiltonian_energy_j: energy,
                    shader_duration_ns: shader_ns,
                    wakeup_duration_ns: 0,
                    used_gpu: true,
                    deadline_missed: false,
                }
            }
            Err(_) => {
                left.fill(0.0);
                right.fill(0.0);
                BodyBlockStats {
                    used_gpu: false,
                    deadline_missed: true,
                    ..BodyBlockStats::default()
                }
            }
        }
    }
}
