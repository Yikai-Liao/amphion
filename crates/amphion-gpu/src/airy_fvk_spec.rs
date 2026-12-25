//! Configuration, sparse axisymmetric CSR compiler, and diagnostics for the
//! nonnegative complete-square Airy-stress shallow-shell FvK + mallet MD-SAV solver.
//!
//! # Design & Information Hiding
//! - **Hides**: Exact transpose construction of atomic-free adjoint CSR gather
//!   tables (`adj_*`, `adj_curv_*`) from caller-supplied forward quadratic (`Gamma_{p,jk}`)
//!   and linear curvature (`kappa_{p,k}`) couplings, plus validation of physical
//!   passivity bounds (`mu_p > 0`, `m_H > 0`, `c0 > 0`, `sigma_i >= 0`).
//! - **Contract**: Callers supply only forward sparse CSR entries matching
//!   `ModalNonlinearity::FactoredAiryShell`; [`AiryShellTables::compile`] generates
//!   the exact gradient gather indices deterministically.
//! - **Failure**: Validation returns `Err(&'static str)` before any GPU allocation.

use crate::GpuPrecision;
use std::collections::BTreeMap;

/// Fixed workgroup size for [`crate::airy_fvk_kernel::amphion_airy_fvk_shell_kernel`].
pub const AIRY_WORKGROUP_THREADS: u32 = 256;

/// Maximum supported Airy stress modes (`N_phi <= 64`, 2 full NVIDIA warps).
pub const MAX_AIRY_MODES: u32 = 64;

/// Audio-frame stride for exact passive Relaxation-SAV (`r-SAV`, Russo et al. 2025/2026).
/// At 48 kHz this executes 6 kHz relaxation (16× per 128-frame block), preserving strict
/// per-substep discrete energy passivity while cutting redundant `V(q)` CSR reads by 8×.
pub const AIRY_RSAV_FRAME_STRIDE: u32 = 8;

/// Configuration for the Airy-stress shallow-shell FvK + Hunt-Crossley mallet MD-SAV kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AiryShellConfig {
    /// Flexural mode count (`256`, `512`, `768`, or `1024`; multiple of 256).
    pub n_modes: u32,
    /// Airy in-plane stress mode count (`1..=64`).
    pub n_airy: u32,
    /// Output audio frames per dispatch block (e.g. `128` @ 48 kHz).
    pub frames: u32,
    /// Integer oversampling factor (e.g. `2` -> `256` substeps @ 96 kHz for 128 frames).
    pub oversample: u32,
    /// Substep time step `k = 1.0 / (sample_rate_hz * oversample)` in seconds.
    pub dt_substep: f32,
    /// Shell SAV shift constant `C_s > 0` (J).
    pub c0_shell: f32,
    /// Mallet SAV shift constant `C_H > 0` (J).
    pub c0_mallet: f32,
    /// Mallet effective mass `m_H > 0` (kg).
    pub mallet_mass: f32,
    /// Hunt-Crossley contact stiffness `K_H >= 0` (N / m^alpha).
    pub mallet_stiffness: f32,
    /// Hunt-Crossley contact exponent `alpha_H >= 1.0`.
    pub mallet_exponent: f32,
    /// Hunt-Crossley viscoelastic damping factor `eta_H >= 0` (s / m).
    pub mallet_damping_eta: f32,
    /// Lossless Hamiltonian audit mode (zeros modal & Hunt-Crossley damping, skips r-SAV).
    pub lossless: bool,
    /// Kernel floating-point precision (`F32` RT default, or native `F64` on CUDA / Vulkan SPIR-V).
    pub precision: GpuPrecision,
}

impl AiryShellConfig {
    /// Validates physical and workgroup geometry constraints.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.n_modes == 0 || self.n_modes > 1024 || self.n_modes % AIRY_WORKGROUP_THREADS != 0 {
            return Err("n_modes must be 256, 512, 768, or 1024");
        }
        if self.n_airy == 0 || self.n_airy > MAX_AIRY_MODES {
            return Err("n_airy must be in 1..=64");
        }
        if self.frames == 0 || self.oversample == 0 {
            return Err("frames and oversample must be positive");
        }
        if !self.dt_substep.is_finite() || self.dt_substep <= 0.0 {
            return Err("dt_substep must be finite and positive");
        }
        if !self.c0_shell.is_finite()
            || self.c0_shell <= 0.0
            || !self.c0_mallet.is_finite()
            || self.c0_mallet <= 0.0
        {
            return Err("SAV shift constants must be finite and positive");
        }
        if !self.mallet_mass.is_finite() || self.mallet_mass <= 0.0 {
            return Err("mallet_mass must be finite and positive");
        }
        if !self.mallet_stiffness.is_finite()
            || self.mallet_stiffness < 0.0
            || !self.mallet_exponent.is_finite()
            || self.mallet_exponent < 1.0
            || !self.mallet_damping_eta.is_finite()
            || self.mallet_damping_eta < 0.0
        {
            return Err("mallet Hunt-Crossley parameters out of physical bounds");
        }
        Ok(())
    }

    /// Number of flexural modes assigned per GPU thread (`1..=4`).
    #[inline]
    pub const fn modes_per_thread(&self) -> u32 {
        self.n_modes / AIRY_WORKGROUP_THREADS
    }

    /// Packs scalar runtime parameters into the 8-float `sim_params` GPU buffer (`f64` authority).
    pub fn pack_sim_params_f64(&self) -> [f64; 8] {
        [
            f64::from(self.dt_substep),
            f64::from(self.c0_shell),
            f64::from(self.c0_mallet),
            f64::from(self.mallet_mass),
            f64::from(self.mallet_stiffness),
            f64::from(self.mallet_exponent),
            if self.lossless {
                0.0
            } else {
                f64::from(self.mallet_damping_eta)
            },
            1.0 / f64::from(self.mallet_mass),
        ]
    }

    /// Returns a copy targeting `precision` (`F32` RT default or native `F64`).
    #[inline]
    pub const fn with_precision(mut self, precision: GpuPrecision) -> Self {
        self.precision = precision;
        self
    }
}

/// Forward sparse shallow-shell FvK modal & Airy coupling specification.
#[derive(Clone, Debug)]
pub struct AiryShellTables {
    /// Pre-warped natural angular frequencies `omega_i` `[n_modes]` (rad/s).
    pub omega: Vec<f32>,
    /// Modal damping rates `sigma_i >= 0` `[n_modes]` (1/s).
    pub sigma: Vec<f32>,
    /// Mallet strike-point spatial weights `phi_i(x_H)` `[n_modes]`.
    pub phi_mallet: Vec<f32>,
    /// Left stereo pickup radiation weights `[n_modes]`.
    pub rad_l: Vec<f32>,
    /// Right stereo pickup radiation weights `[n_modes]`.
    pub rad_r: Vec<f32>,
    /// Strictly positive Airy potential stiffness weights `mu_p > 0` `[n_airy]`.
    pub mu_p: Vec<f32>,
    /// Forward CSR row pointers `[n_airy + 1]` for quadratic coupling `Gamma_{p,jk}`.
    pub row_ptr: Vec<u32>,
    /// Forward CSR flexural mode index `j` `[nnz]`.
    pub col_j: Vec<u32>,
    /// Forward CSR flexural mode index `k` `[nnz]`.
    pub col_k: Vec<u32>,
    /// Forward CSR coupling coefficient `Gamma_{p,jk}` `[nnz]`.
    pub gamma_val: Vec<f32>,
    /// Forward curvature CSR row pointers `[n_airy + 1]` for linear shell term `kappa_{p,k}`.
    pub curv_ptr: Vec<u32>,
    /// Forward curvature CSR flexural mode index `k` `[curv_nnz]`.
    pub curv_mode: Vec<u32>,
    /// Forward curvature CSR coefficient `kappa_{p,k}` `[curv_nnz]`.
    pub curv_val: Vec<f32>,
}

/// Compiled SoA + transposed atomic-free Adjoint CSR tables ready for GPU upload.
#[derive(Clone, Debug)]
pub struct CompiledAiryTables {
    /// `[5][n_modes]` SoA planes: `omega, sigma, phi_mallet, rad_l, rad_r`.
    pub mode_params_soa: Vec<f32>,
    /// `[n_airy]` Airy stiffness weights.
    pub mu_p: Vec<f32>,
    /// Forward quadratic CSR row pointers.
    pub row_ptr: Vec<u32>,
    /// Forward quadratic CSR column `j`.
    pub col_j: Vec<u32>,
    /// Forward quadratic CSR column `k`.
    pub col_k: Vec<u32>,
    /// Forward quadratic CSR values.
    pub gamma_val: Vec<f32>,
    /// Forward curvature CSR row pointers.
    pub curv_ptr: Vec<u32>,
    /// Forward curvature CSR mode indices.
    pub curv_mode: Vec<u32>,
    /// Forward curvature CSR values.
    pub curv_val: Vec<f32>,
    /// Adjoint quadratic CSR pointers `[n_modes + 1]` (zero-atomic per-mode gather).
    pub adj_ptr: Vec<u32>,
    /// Adjoint quadratic CSR Airy index `p`.
    pub adj_airy: Vec<u32>,
    /// Adjoint quadratic CSR partner flexural mode index.
    pub adj_partner: Vec<u32>,
    /// Adjoint quadratic CSR derivative weight (`0.5 * Gamma` merged on duplicates).
    pub adj_weight: Vec<f32>,
    /// Adjoint curvature CSR pointers `[n_modes + 1]`.
    pub adj_curv_ptr: Vec<u32>,
    /// Adjoint curvature CSR Airy index `p`.
    pub adj_curv_airy: Vec<u32>,
    /// Adjoint curvature CSR derivative weight (`0.5 * kappa`).
    pub adj_curv_weight: Vec<f32>,
}

impl AiryShellTables {
    /// Validates CSR indices/positivity and builds exact atomic-free adjoint CSR tables.
    pub fn compile(&self, cfg: &AiryShellConfig) -> Result<CompiledAiryTables, &'static str> {
        cfg.validate()?;
        let (nm, na) = (cfg.n_modes as usize, cfg.n_airy as usize);
        let nnz = *self.row_ptr.last().unwrap_or(&0) as usize;
        let cnnz = *self.curv_ptr.last().unwrap_or(&0) as usize;
        if self.omega.len() != nm
            || self.sigma.len() != nm
            || self.phi_mallet.len() != nm
            || self.rad_l.len() != nm
            || self.rad_r.len() != nm
            || self.mu_p.len() != na
            || self.row_ptr.len() != na + 1
            || self.curv_ptr.len() != na + 1
            || self.col_j.len() != nnz
            || self.col_k.len() != nnz
            || self.gamma_val.len() != nnz
            || self.curv_mode.len() != cnnz
            || self.curv_val.len() != cnnz
        {
            return Err("AiryShellTables slice lengths do not match config or CSR pointers");
        }
        if self.mu_p.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.sigma.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.omega.iter().any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err("AiryShellTables contain invalid mu_p, omega, or sigma");
        }

        let mut mode_params_soa = Vec::with_capacity(nm * 5);
        mode_params_soa.extend_from_slice(&self.omega);
        mode_params_soa.extend_from_slice(&self.sigma);
        mode_params_soa.extend_from_slice(&self.phi_mallet);
        mode_params_soa.extend_from_slice(&self.rad_l);
        mode_params_soa.extend_from_slice(&self.rad_r);

        let quad = self.build_adj_quad(nm, na, nnz)?;
        let curv = self.build_adj_curv(nm, na, cnnz)?;

        Ok(CompiledAiryTables {
            mode_params_soa,
            mu_p: self.mu_p.clone(),
            row_ptr: self.row_ptr.clone(),
            col_j: self.col_j.clone(),
            col_k: self.col_k.clone(),
            gamma_val: self.gamma_val.clone(),
            curv_ptr: self.curv_ptr.clone(),
            curv_mode: self.curv_mode.clone(),
            curv_val: self.curv_val.clone(),
            adj_ptr: quad.ptr,
            adj_airy: quad.airy,
            adj_partner: quad.partner,
            adj_weight: quad.weight,
            adj_curv_ptr: curv.ptr,
            adj_curv_airy: curv.airy,
            adj_curv_weight: curv.weight,
        })
    }

    fn build_adj_quad(&self, nm: usize, na: usize, nnz: usize) -> Result<AdjQuadCsr, &'static str> {
        let mut adj_maps: Vec<BTreeMap<(u32, u32), f64>> = vec![BTreeMap::new(); nm];
        for p in 0..na {
            let (s, e) = (self.row_ptr[p] as usize, self.row_ptr[p + 1] as usize);
            if s > e || e > nnz {
                return Err("non-monotonic forward CSR row_ptr");
            }
            for idx in s..e {
                let (j, k, c) = (
                    self.col_j[idx] as usize,
                    self.col_k[idx] as usize,
                    f64::from(self.gamma_val[idx]),
                );
                if j >= nm || k >= nm || !c.is_finite() {
                    return Err("forward CSR mode index out of bounds or non-finite");
                }
                *adj_maps[j].entry((p as u32, k as u32)).or_insert(0.0) += 0.5 * c;
                *adj_maps[k].entry((p as u32, j as u32)).or_insert(0.0) += 0.5 * c;
            }
        }
        let (mut ptr, mut airy, mut partner, mut weight) = (
            Vec::with_capacity(nm + 1),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        ptr.push(0u32);
        for map in adj_maps {
            for ((p, par), w) in map {
                airy.push(p);
                partner.push(par);
                weight.push(w as f32);
            }
            ptr.push(airy.len() as u32);
        }
        Ok(AdjQuadCsr {
            ptr,
            airy,
            partner,
            weight,
        })
    }

    fn build_adj_curv(
        &self,
        nm: usize,
        na: usize,
        cnnz: usize,
    ) -> Result<AdjCurvCsr, &'static str> {
        let mut maps: Vec<BTreeMap<u32, f64>> = vec![BTreeMap::new(); nm];
        for p in 0..na {
            let (s, e) = (self.curv_ptr[p] as usize, self.curv_ptr[p + 1] as usize);
            if s > e || e > cnnz {
                return Err("non-monotonic curvature CSR curv_ptr");
            }
            for idx in s..e {
                let (k, kv) = (self.curv_mode[idx] as usize, f64::from(self.curv_val[idx]));
                if k >= nm || !kv.is_finite() {
                    return Err("curvature CSR mode index out of bounds or non-finite");
                }
                *maps[k].entry(p as u32).or_insert(0.0) += 0.5 * kv;
            }
        }
        let (mut ptr, mut airy, mut weight) = (Vec::with_capacity(nm + 1), Vec::new(), Vec::new());
        ptr.push(0u32);
        for map in maps {
            for (p, w) in map {
                airy.push(p);
                weight.push(w as f32);
            }
            ptr.push(airy.len() as u32);
        }
        Ok(AdjCurvCsr { ptr, airy, weight })
    }
}

struct AdjQuadCsr {
    ptr: Vec<u32>,
    airy: Vec<u32>,
    partner: Vec<u32>,
    weight: Vec<f32>,
}

struct AdjCurvCsr {
    ptr: Vec<u32>,
    airy: Vec<u32>,
    weight: Vec<f32>,
}

/// Evaluates `V_shell(q) = 0.25 * sum_p mu_p * eta_p(q)^2` in `f64`.
pub(crate) fn eval_shell_potential_f64(compiled: &CompiledAiryTables, q: &[f32]) -> f64 {
    let mut v_shell = 0.0_f64;
    for (p, &mu) in compiled.mu_p.iter().enumerate() {
        let mut eta = 0.0_f64;
        for idx in (compiled.row_ptr[p] as usize)..(compiled.row_ptr[p + 1] as usize) {
            let (j, k) = (compiled.col_j[idx] as usize, compiled.col_k[idx] as usize);
            eta += f64::from(compiled.gamma_val[idx]) * f64::from(q[j]) * f64::from(q[k]);
        }
        for idx in (compiled.curv_ptr[p] as usize)..(compiled.curv_ptr[p + 1] as usize) {
            let km = compiled.curv_mode[idx] as usize;
            eta += f64::from(compiled.curv_val[idx]) * f64::from(q[km]);
        }
        v_shell += 0.25 * f64::from(mu) * eta * eta;
    }
    v_shell
}

/// End-of-block energy & timing diagnostics emitted by [`crate::airy_fvk_kernel::AiryFvkGpuEngine`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AiryShellDiagnostics {
    /// Total discrete modified Hamiltonian `E_lin + 0.5*(r_s^2 + r_H^2)` (J).
    pub energy_total_j: f64,
    /// Linear modal + mallet kinetic energy (J).
    pub energy_linear_j: f64,
    /// Airy-FvK shell SAV energy `0.5 * r_s^2` (J).
    pub energy_shell_sav_j: f64,
    /// Hunt-Crossley mallet SAV energy `0.5 * r_H^2` (J).
    pub energy_mallet_sav_j: f64,
    /// End-of-block mallet displacement `z_H` (m).
    pub mallet_pos_m: f32,
    /// End-of-block mallet velocity `v_H` (m/s).
    pub mallet_vel_mps: f32,
    /// Measured GPU dispatch + readback wall-clock duration (ns).
    pub gpu_duration_ns: u64,
}
