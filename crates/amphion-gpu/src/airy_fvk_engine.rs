//! Persistent GPU engine wrapper for [`crate::airy_fvk_kernel::amphion_airy_fvk_shell_kernel`].
//!
//! # Design & Information Hiding
//! - **Hides**: Persistent VRAM tensor allocation for compiled forward/adjoint CSR tables
//!   in either `f32` (RT default) or native `f64` (CUDA / Vulkan SPIR-V), exact continuous
//!   SAV initialization (`r_s`, `r_H`), zero-upload block execution (`0 B` upload, `1.03 KiB`
//!   readback per 128f `f32` block!), and Hamiltonian diagnostic readback.
//! - **Contract**: All device buffers are allocated once in [`AiryFvkGpuEngine::new`] and
//!   overwritten in place on [`AiryFvkGpuEngine::seed_state`].
//! - **Failure**: Returns `Err(String)` if precision/CSR validation fails or readback errors.

use crate::airy_fvk_kernel::amphion_airy_fvk_shell_kernel;
use crate::airy_fvk_spec::{
    AIRY_WORKGROUP_THREADS, AiryShellConfig, AiryShellDiagnostics, AiryShellTables,
    CompiledAiryTables, eval_shell_potential_f64,
};
use crate::staging::{
    persistent_tensor_float, persistent_tensor_u32, read_tensor_as_f64_into,
    write_tensor_f64_in_place, write_tensor_from_f32,
};
use crate::{GpuBackendKind, GpuPrecision, GpuRuntime};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

fn f32_to_f64(slice: &[f32]) -> Vec<f64> {
    slice.iter().map(|&v| f64::from(v)).collect()
}

/// Persistent GPU engine wrapping [`amphion_airy_fvk_shell_kernel`] (`f32` and native `f64`).
pub struct AiryFvkGpuEngine {
    runtime: GpuRuntime,
    config: AiryShellConfig,
    compiled: CompiledAiryTables,
    q_state: TensorHandle,
    v_state: TensorHandle,
    mallet_sav_state: TensorHandle,
    sim_params: TensorHandle,
    mode_params: TensorHandle,
    mu_p: TensorHandle,
    row_ptr: TensorHandle,
    col_j: TensorHandle,
    col_k: TensorHandle,
    gamma_val: TensorHandle,
    curv_ptr: TensorHandle,
    curv_mode: TensorHandle,
    curv_val: TensorHandle,
    adj_ptr: TensorHandle,
    adj_airy: TensorHandle,
    adj_partner: TensorHandle,
    adj_weight: TensorHandle,
    adj_curv_ptr: TensorHandle,
    adj_curv_airy: TensorHandle,
    adj_curv_weight: TensorHandle,
    audio_diag_out: TensorHandle,
    host_audio_diag: Box<[f64]>,
    host_diag: [f64; 8],
    dispatches: AtomicU64,
}

impl AiryFvkGpuEngine {
    /// Compiles CSR tables and allocates all persistent device tensors once.
    pub fn new(
        runtime: GpuRuntime,
        config: AiryShellConfig,
        tables: &AiryShellTables,
    ) -> Result<Self, String> {
        let compiled = tables.compile(&config).map_err(str::to_string)?;
        runtime.validate_precision(config.precision)?;
        let client = runtime.client();
        let p = config.precision;
        let nm = config.n_modes as usize;
        let init_sav = [
            -0.01_f64,
            0.0_f64,
            (2.0 * f64::from(config.c0_shell)).sqrt(),
            (2.0 * f64::from(config.c0_mallet)).sqrt(),
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        Ok(Self {
            q_state: persistent_tensor_float(client, &vec![0.0; nm], p),
            v_state: persistent_tensor_float(client, &vec![0.0; nm], p),
            mallet_sav_state: persistent_tensor_float(client, &init_sav, p),
            sim_params: persistent_tensor_float(client, &config.pack_sim_params_f64(), p),
            mode_params: persistent_tensor_float(client, &f32_to_f64(&compiled.mode_params_soa), p),
            mu_p: persistent_tensor_float(client, &f32_to_f64(&compiled.mu_p), p),
            row_ptr: persistent_tensor_u32(client, &compiled.row_ptr),
            col_j: persistent_tensor_u32(client, &compiled.col_j),
            col_k: persistent_tensor_u32(client, &compiled.col_k),
            gamma_val: persistent_tensor_float(client, &f32_to_f64(&compiled.gamma_val), p),
            curv_ptr: persistent_tensor_u32(client, &compiled.curv_ptr),
            curv_mode: persistent_tensor_u32(client, &compiled.curv_mode),
            curv_val: persistent_tensor_float(client, &f32_to_f64(&compiled.curv_val), p),
            adj_ptr: persistent_tensor_u32(client, &compiled.adj_ptr),
            adj_airy: persistent_tensor_u32(client, &compiled.adj_airy),
            adj_partner: persistent_tensor_u32(client, &compiled.adj_partner),
            adj_weight: persistent_tensor_float(client, &f32_to_f64(&compiled.adj_weight), p),
            adj_curv_ptr: persistent_tensor_u32(client, &compiled.adj_curv_ptr),
            adj_curv_airy: persistent_tensor_u32(client, &compiled.adj_curv_airy),
            adj_curv_weight: persistent_tensor_float(
                client,
                &f32_to_f64(&compiled.adj_curv_weight),
                p,
            ),
            audio_diag_out: persistent_tensor_float(
                client,
                &vec![0.0; config.frames as usize * 2 + 8],
                p,
            ),
            host_audio_diag: vec![0.0_f64; config.frames as usize * 2 + 8].into_boxed_slice(),
            host_diag: init_sav,
            dispatches: AtomicU64::new(0),
            runtime,
            config,
            compiled,
        })
    }

    /// Returns the active shell configuration.
    #[inline]
    pub fn config(&self) -> AiryShellConfig {
        self.config
    }

    /// Returns total CubeCL kernel launches executed on this engine (Gate G9 telemetry).
    #[inline]
    pub fn gpu_dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    /// Returns `(upload_bytes, readback_bytes)` per steady-state audio block (`0 B` upload!).
    #[inline]
    pub fn pcie_bytes_per_block(&self) -> (usize, usize) {
        let elem = match self.config.precision {
            GpuPrecision::F32 => 4,
            GpuPrecision::F64 => 8,
        };
        (0, (self.config.frames as usize * 2 + 8) * elem)
    }

    /// Seeds initial flexural modal state `(q, v)` and mallet `(z_h, v_h)` in place.
    pub fn seed_state(&mut self, q: &[f32], v: &[f32], z_h: f32, v_h: f32) -> Result<(), String> {
        let nm = self.config.n_modes as usize;
        if q.len() != nm || v.len() != nm {
            return Err("seed_state modal slice lengths must equal n_modes".into());
        }
        let v_shell = eval_shell_potential_f64(&self.compiled, q);
        let wh: f64 = q
            .iter()
            .enumerate()
            .map(|(i, &qi)| f64::from(self.compiled.mode_params_soa[2 * nm + i]) * f64::from(qi))
            .sum();
        let delta = (f64::from(z_h) - wh).max(0.0);
        let a = f64::from(self.config.mallet_exponent);
        let v_mallet = if delta > 0.0 {
            f64::from(self.config.mallet_stiffness) * delta.powf(a + 1.0) / (a + 1.0)
        } else {
            0.0
        };
        let rs = (2.0 * (v_shell + f64::from(self.config.c0_shell))).sqrt();
        let rh = (2.0 * (v_mallet + f64::from(self.config.c0_mallet))).sqrt();
        let mut e_lin = 0.5 * f64::from(self.config.mallet_mass) * f64::from(v_h).powi(2);
        for i in 0..nm {
            let oq = f64::from(self.compiled.mode_params_soa[i]) * f64::from(q[i]);
            e_lin += 0.5 * (oq * oq + f64::from(v[i]).powi(2));
        }
        let (e_rs, e_rh) = (0.5 * rs * rs, 0.5 * rh * rh);
        self.host_diag = [
            f64::from(z_h),
            f64::from(v_h),
            rs,
            rh,
            e_lin + e_rs + e_rh,
            e_lin,
            e_rs,
            e_rh,
        ];
        let client = self.runtime.client();
        let p = self.config.precision;
        write_tensor_from_f32(client, &self.q_state, q, p)?;
        write_tensor_from_f32(client, &self.v_state, v, p)?;
        match p {
            GpuPrecision::F32 => {
                let d32: [f32; 8] = self.host_diag.map(|x| x as f32);
                write_tensor_from_f32(client, &self.mallet_sav_state, &d32, p)
            }
            GpuPrecision::F64 => {
                write_tensor_f64_in_place(client, &self.mallet_sav_state, &self.host_diag)
            }
        }
    }

    /// Launches one persistent block of `frames * oversample` substeps on GPU (`0 B` upload).
    pub fn process_block(
        &mut self,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<AiryShellDiagnostics, String> {
        let frames = self.config.frames as usize;
        if out_l.len() < frames || out_r.len() < frames {
            return Err("output slices smaller than configured frames".into());
        }
        let client = self.runtime.client();
        let t0 = Instant::now();
        let cc = CubeCount::Static(1, 1, 1);
        let cd = CubeDim::new_1d(AIRY_WORKGROUP_THREADS);
        let props = client.properties();
        let hw = &props.hardware;
        let use_plane_ops =
            props.features.plane.contains(cubecl::features::Plane::Ops) && hw.plane_size_min >= 4;
        let fixed_n_planes = if hw.plane_size_min == hw.plane_size_max
            && hw.plane_size_min >= 4
            && AIRY_WORKGROUP_THREADS % hw.plane_size_min == 0
        {
            AIRY_WORKGROUP_THREADS / hw.plane_size_min
        } else {
            0
        };
        let two_a = (f64::from(self.config.mallet_exponent) * 2.0).round();
        let alpha_half_int = if (f64::from(self.config.mallet_exponent) * 2.0 - two_a).abs() < 1e-6
            && (2.0..=8.0).contains(&two_a)
        {
            two_a as u32
        } else {
            0
        };
        let avoid_spirv_pow = self.config.precision == GpuPrecision::F64
            && self.runtime.adapter_info().backend_kind == GpuBackendKind::VulkanSpirv;
        match self.config.precision {
            GpuPrecision::F32 => amphion_airy_fvk_shell_kernel::launch::<f32>(
                client,
                cc,
                cd,
                self.q_state.clone().into_arg(),
                self.v_state.clone().into_arg(),
                self.mallet_sav_state.clone().into_arg(),
                self.sim_params.clone().into_arg(),
                self.mode_params.clone().into_arg(),
                self.mu_p.clone().into_arg(),
                self.row_ptr.clone().into_arg(),
                self.col_j.clone().into_arg(),
                self.col_k.clone().into_arg(),
                self.gamma_val.clone().into_arg(),
                self.curv_ptr.clone().into_arg(),
                self.curv_mode.clone().into_arg(),
                self.curv_val.clone().into_arg(),
                self.adj_ptr.clone().into_arg(),
                self.adj_airy.clone().into_arg(),
                self.adj_partner.clone().into_arg(),
                self.adj_weight.clone().into_arg(),
                self.adj_curv_ptr.clone().into_arg(),
                self.adj_curv_airy.clone().into_arg(),
                self.adj_curv_weight.clone().into_arg(),
                self.audio_diag_out.clone().into_arg(),
                self.config.modes_per_thread(),
                self.config.n_airy,
                self.config.frames,
                self.config.oversample,
                self.config.lossless,
                use_plane_ops,
                fixed_n_planes,
                alpha_half_int,
                false,
            ),
            GpuPrecision::F64 => amphion_airy_fvk_shell_kernel::launch::<f64>(
                client,
                cc,
                cd,
                self.q_state.clone().into_arg(),
                self.v_state.clone().into_arg(),
                self.mallet_sav_state.clone().into_arg(),
                self.sim_params.clone().into_arg(),
                self.mode_params.clone().into_arg(),
                self.mu_p.clone().into_arg(),
                self.row_ptr.clone().into_arg(),
                self.col_j.clone().into_arg(),
                self.col_k.clone().into_arg(),
                self.gamma_val.clone().into_arg(),
                self.curv_ptr.clone().into_arg(),
                self.curv_mode.clone().into_arg(),
                self.curv_val.clone().into_arg(),
                self.adj_ptr.clone().into_arg(),
                self.adj_airy.clone().into_arg(),
                self.adj_partner.clone().into_arg(),
                self.adj_weight.clone().into_arg(),
                self.adj_curv_ptr.clone().into_arg(),
                self.adj_curv_airy.clone().into_arg(),
                self.adj_curv_weight.clone().into_arg(),
                self.audio_diag_out.clone().into_arg(),
                self.config.modes_per_thread(),
                self.config.n_airy,
                self.config.frames,
                self.config.oversample,
                self.config.lossless,
                use_plane_ops,
                fixed_n_planes,
                alpha_half_int,
                avoid_spirv_pow,
            ),
        }
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        read_tensor_as_f64_into(
            client,
            &self.audio_diag_out,
            &mut self.host_audio_diag,
            self.config.precision,
        )?;
        let gpu_duration_ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        for f in 0..frames {
            out_l[f] = self.host_audio_diag[f * 2] as f32;
            out_r[f] = self.host_audio_diag[f * 2 + 1] as f32;
        }
        let diag_base = frames * 2;
        self.host_diag
            .copy_from_slice(&self.host_audio_diag[diag_base..(diag_base + 8)]);
        Ok(AiryShellDiagnostics {
            energy_total_j: self.host_diag[4],
            energy_linear_j: self.host_diag[5],
            energy_shell_sav_j: self.host_diag[6],
            energy_mallet_sav_j: self.host_diag[7],
            mallet_pos_m: self.host_diag[0] as f32,
            mallet_vel_mps: self.host_diag[1] as f32,
            gpu_duration_ns,
        })
    }

    /// Reads back the current GPU modal coordinates `(q, v)` as `f32`.
    pub fn read_modal_state(&self, out_q: &mut [f32], out_v: &mut [f32]) -> Result<(), String> {
        let client = self.runtime.client();
        let p = self.config.precision;
        let (mut q64, mut v64) = (vec![0.0_f64; out_q.len()], vec![0.0_f64; out_v.len()]);
        read_tensor_as_f64_into(client, &self.q_state, &mut q64, p)?;
        read_tensor_as_f64_into(client, &self.v_state, &mut v64, p)?;
        for (to, &from) in out_q.iter_mut().zip(&q64) {
            *to = from as f32;
        }
        for (to, &from) in out_v.iter_mut().zip(&v64) {
            *to = from as f32;
        }
        Ok(())
    }
}
