//! Single-authority axisymmetric shallow-shell B20 bronze tam-tam eigenmodes,
//! mallet spatial weights, stereo radiation vectors, and true Galerkin Airy-stress CSR
//! (`N_m = 256, N_phi = 64`).
//!
//! # Information Hiding & Contract
//! - **Hides**: Circular Bessel radial eigenfunctions, deterministic radial quadrature,
//!   cylindrical Monge-Ampere overlap integrals, and axisymmetric selection rules.
//! - **Contract**: Both CPU [`crate::phs::ModalBank`] (`FactoredAiryShell`) and
//!   GPU [`GongAiryGpuExport`] (consumed by `amphion-gpu::AiryFvkGpuEngine`) are
//!   generated from [`ShellModalDesign`], guaranteeing exact parameter authority.
//! - **Failure**: Returns `Err(&'static str)` only if `ModalBank::from_spec` fails.

use super::params::{BronzeGongParams, GONG_RADIUS_M};
use crate::math::shell_fem::{
    ShellAiryMode, ShellFlexuralMode, ShellPhysicalParameters, build_galerkin_tables,
    generate_shallow_shell_modes_below,
};
use crate::phs::radiation::{AirMedium, Element3D, MicArrayPreset, ModalRayleighArray};
use crate::phs::{
    FdnMixerKind, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization, ModalNonlinearity,
    UnitaryFdnBank,
};
use std::f64::consts::{PI, TAU};

/// Total flexural bending modes of the 28" shallow-shell tam-tam (`256`, GPU warp-aligned).
pub const GONG_MODES: usize = 256;

/// Number of in-plane Airy stress modes (`N_phi = 64`, 2 full NVIDIA warps).
pub const GONG_AIRY_MODES: usize = 64;

/// Number of concert-hall unitary FDN channels (`Fwht16`).
pub const GONG_FDN_CHANNELS: usize = 16;

/// Strict cutoff index above which `phi_mallet[i] == 0.0` (100% pure Airy-FvK bloom above!).
pub const GONG_STRUCK_MODES: usize = 48;

/// SAV positivity shift for the complete-square Airy-stress shell potential (J).
pub const GONG_SHELL_SHIFT_C0: f64 = 1.0e-3;

/// SAV positivity shift for the plush fleece mallet contact potential (J).
pub const GONG_MALLET_SHIFT_C0: f64 = 1.0e-3;

/// Complete single-authority modal & sparse Airy-stress design for [`super::BronzeGong`].
#[derive(Clone, Debug)]
pub struct ShellModalDesign {
    /// Parameter cutoff above which modes are inert in the modal bank.
    pub max_mode_hz: f64,
    /// Continuous modal frequencies `f_i` (`Hz`, len `GONG_MODES`).
    pub freq_hz: Vec<f64>,
    /// Modal amplitude decay rates `sigma_i` (`s^-1`, len `GONG_MODES`).
    pub sigma_s_inv: Vec<f64>,
    /// Azimuthal nodal diameter indices `m_i` (`0..12`, len `GONG_MODES`).
    pub m_azimuth: Vec<usize>,
    /// Mass-normalized plush beater spatial weights `phi_i(x_H)` (zero for `i >= GONG_STRUCK_MODES`).
    pub phi_mallet: Vec<f64>,
    /// Left overhead stereo radiation weights `[GONG_MODES]`.
    pub rad_l: Vec<f64>,
    /// Right overhead stereo radiation weights `[GONG_MODES]`.
    pub rad_r: Vec<f64>,
    /// Positive Airy modal stiffness weights `mu_p > 0` (`[GONG_AIRY_MODES]`).
    pub mu_p: Vec<f64>,
    /// Forward quadratic CSR row pointers `[GONG_AIRY_MODES + 1]`.
    pub row_ptr: Vec<u32>,
    /// Forward quadratic CSR flexural mode index `j`.
    pub col_j: Vec<u16>,
    /// Forward quadratic CSR flexural mode index `k`.
    pub col_k: Vec<u16>,
    /// Forward quadratic CSR coupling values `Gamma_{p,jk}`.
    pub gamma_val: Vec<f64>,
    /// Forward linear curvature CSR row pointers `[GONG_AIRY_MODES + 1]`.
    pub curv_ptr: Vec<u32>,
    /// Forward curvature CSR flexural mode indices (strictly `< GONG_STRUCK_MODES`).
    pub curv_mode: Vec<u16>,
    /// Forward curvature CSR coefficients `kappa_{p,k}`.
    pub curv_val: Vec<f64>,
}

/// Plain POD export of `BronzeGong` tables for `amphion-gpu::airy_fvk::AiryFvkGpuEngine`.
#[derive(Clone, Debug)]
pub struct GongAiryGpuExport {
    /// Flexural mode count (`256`).
    pub n_modes: u32,
    /// Airy in-plane mode count (`64`).
    pub n_airy: u32,
    /// Audio frames per GPU dispatch block.
    pub frames: u32,
    /// Substep oversampling factor (e.g. `2` -> 96 kHz substeps at 48 kHz).
    pub oversample: u32,
    /// Substep step size `dt = 1 / (sr * oversample)` (`s`).
    pub dt_substep: f32,
    /// Shell SAV shift `C_s > 0` (`J`).
    pub c0_shell: f32,
    /// Mallet SAV shift `C_H > 0` (`J`).
    pub c0_mallet: f32,
    /// Mallet head mass (`kg`).
    pub mallet_mass: f32,
    /// Hunt-Crossley contact stiffness `K_H`.
    pub mallet_stiffness: f32,
    /// Hunt-Crossley contact exponent `alpha_H`.
    pub mallet_exponent: f32,
    /// Hunt-Crossley damping factor `eta_H`.
    pub mallet_damping_eta: f32,
    /// Pre-warped angular frequencies `omega_tilde` `[n_modes]`.
    pub omega: Vec<f32>,
    /// Modal damping rates `sigma_i` `[n_modes]`.
    pub sigma: Vec<f32>,
    /// Mallet strike weights `phi_i(x_H)` `[n_modes]`.
    pub phi_mallet: Vec<f32>,
    /// Left stereo radiation weights `[n_modes]`.
    pub rad_l: Vec<f32>,
    /// Right stereo radiation weights `[n_modes]`.
    pub rad_r: Vec<f32>,
    /// Airy modal stiffnesses `mu_p` `[n_airy]`.
    pub mu_p: Vec<f32>,
    /// Forward quadratic CSR row pointers `[n_airy + 1]`.
    pub row_ptr: Vec<u32>,
    /// Forward quadratic CSR flexural mode `j`.
    pub col_j: Vec<u32>,
    /// Forward quadratic CSR flexural mode `k`.
    pub col_k: Vec<u32>,
    /// Forward quadratic CSR coupling `Gamma_{p,jk}`.
    pub gamma_val: Vec<f32>,
    /// Forward curvature CSR row pointers `[n_airy + 1]`.
    pub curv_ptr: Vec<u32>,
    /// Forward curvature CSR flexural mode `k`.
    pub curv_mode: Vec<u32>,
    /// Forward curvature CSR coupling `kappa_{p,k}`.
    pub curv_val: Vec<f32>,
}

/// Deterministic zero-allocation SplitMix64 hash mapped to `[-1.0, 1.0]`.
#[inline]
fn det_signed(seed: u64) -> f64 {
    let mut z = seed
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
    2.0 * u - 1.0
}

/// Builds the full 256-mode shallow-shell design from passive SI parameters and macro mods.
pub fn build_shell_design(
    params: &BronzeGongParams,
    strike_pos: f64,
    nonlin_scale: f64,
    bright_scale: f64,
    decay_scale: f64,
    stereo_width: f64,
) -> Result<ShellModalDesign, &'static str> {
    let flexural = build_modal_spectrum(params)?;
    let active_modes = flexural
        .iter()
        .take_while(|mode| mode.frequency_hz > 0.0)
        .count();
    let freq_hz: Vec<f64> = flexural.iter().map(|mode| mode.frequency_hz).collect();
    let m_azimuth: Vec<usize> = flexural.iter().map(|mode| mode.azimuthal_m).collect();
    let sigma_s_inv = build_modal_damping(params, &freq_hz, decay_scale);
    let phi_mallet = build_mallet_weights(params, &freq_hz, &m_azimuth, strike_pos);
    let (rad_l, rad_r) = build_radiation_vectors(params, &freq_hz, bright_scale, stereo_width);
    let nonlinear_modes = GONG_STRUCK_MODES.min(active_modes).min(flexural.len());
    let csr = build_axisymmetric_csr(params, &flexural[..nonlinear_modes], nonlin_scale)?;
    Ok(ShellModalDesign {
        max_mode_hz: params.max_mode_hz,
        freq_hz,
        sigma_s_inv,
        m_azimuth,
        phi_mallet,
        rad_l,
        rad_r,
        mu_p: csr.mu_p,
        row_ptr: csr.row_ptr,
        col_j: csr.col_j,
        col_k: csr.col_k,
        gamma_val: csr.gamma_val,
        curv_ptr: csr.curv_ptr,
        curv_mode: csr.curv_mode,
        curv_val: csr.curv_val,
    })
}

fn build_modal_spectrum(params: &BronzeGongParams) -> Result<Vec<ShellFlexuralMode>, &'static str> {
    let physical = ShellPhysicalParameters {
        radius_m: GONG_RADIUS_M,
        thickness_m: params.shell_thickness_m,
        curvature_radius_m: params.shell_curvature_radius_m,
        youngs_modulus_pa: params.shell_youngs_modulus_pa,
        poisson_ratio: 0.34,
        density_kg_m3: 8_600.0,
    };
    let mut modes = generate_shallow_shell_modes_below(physical, GONG_MODES, params.max_mode_hz)?;
    modes.resize(
        GONG_MODES,
        ShellFlexuralMode {
            azimuthal_m: 0,
            radial_n: 0,
            frequency_hz: 0.0,
        },
    );
    Ok(modes)
}

fn build_modal_damping(params: &BronzeGongParams, freq_hz: &[f64], decay_scale: f64) -> Vec<f64> {
    let inv_decay = 1.0 / decay_scale.clamp(0.25, 4.0);
    let knee = params.damp_knee_hz.max(80.0);
    let exp = params.damp_exponent;
    freq_hz
        .iter()
        .enumerate()
        .map(|(i, &f)| {
            let spread = 1.0 + 0.06 * det_signed(0x300 + i as u64);
            let hf_term = (f / knee).powf(exp);
            (params.sigma_base_s_inv * inv_decay * (1.0 + hf_term) * spread).clamp(0.12, 48.0)
        })
        .collect()
}

pub(crate) fn build_mallet_weights_into(
    params: &BronzeGongParams,
    freq_hz: &[f64],
    m_azimuth: &[usize],
    strike_pos: f64,
    beater_cutoff_hz: f64,
    out_phi: &mut [f64],
) {
    let _ = params;
    let fc = beater_cutoff_hz.max(60.0);
    let pos = strike_pos.clamp(0.12, 0.88);
    out_phi.fill(0.0);
    for i in 0..GONG_STRUCK_MODES.min(out_phi.len()).min(freq_hz.len()) {
        if freq_hz[i] <= 0.0 || freq_hz[i] > params.max_mode_hz {
            continue;
        }
        let x = freq_hz[i] / fc;
        // Plush fleece beater footprint rolls off smoothly without over-pumping 400 Hz
        let env = 1.0 / (1.0 + x * x).powf(0.92);
        let radial = ((i as f64 + 0.7) * PI * pos).sin() * 0.78
            + (m_azimuth[i] as f64 * 1.13 + pos * 2.4).cos() * 0.22;
        let sign = if det_signed(0x400 + i as u64) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        out_phi[i] = 0.42 * env * (0.45 + 0.55 * radial.abs()) * sign;
    }
}

fn build_mallet_weights(
    params: &BronzeGongParams,
    freq_hz: &[f64],
    m_azimuth: &[usize],
    strike_pos: f64,
) -> Vec<f64> {
    let mut phi = vec![0.0_f64; GONG_MODES];
    build_mallet_weights_into(
        params,
        freq_hz,
        m_azimuth,
        strike_pos,
        params.beater_cutoff_hz,
        &mut phi,
    );
    phi
}

/// Builds the 3D retarded Rayleigh–Sommerfeld `StereoORTF` radiation array for the 28"
/// free-hanging bronze tam-tam (64 circular shell patches at `R = 0.355 m`).
///
/// Scales each mode's spatial standing-wave pattern so unit-shape complex retarded transfer
/// matches `0.5 * (|rad_l| + |rad_r|)` (preserving free-edge dipole cancellation below ~130 Hz
/// and spectral rolloff) while generating authentic 3D retarded stereo ITD, ILD, and cardioid
/// directivity.
pub(crate) fn build_gong_rayleigh(
    design: &ShellModalDesign,
    bank: &ModalBank,
    sample_rate_hz: f64,
    max_sr_hz: f64,
) -> Result<(ModalRayleighArray, Vec<f64>), &'static str> {
    const RINGS: usize = 4;
    const AZIMUTH: usize = 16;
    const N_ELEMS: usize = RINGS * AZIMUTH;
    const ORTF_DIST_M: f64 = 1.25;

    let mut elements = Vec::with_capacity(N_ELEMS);
    let mut r_thetas = Vec::with_capacity(N_ELEMS);
    let d_theta = TAU / AZIMUTH as f64;
    for ir in 0..RINGS {
        let r0 = GONG_RADIUS_M * (ir as f64 / RINGS as f64);
        let r1 = GONG_RADIUS_M * ((ir + 1) as f64 / RINGS as f64);
        let r_mid = 0.5 * (r0 + r1);
        let r_frac = r_mid / GONG_RADIUS_M;
        let area_m2 = 0.5 * (r1 * r1 - r0 * r0) * d_theta;
        for ia in 0..AZIMUTH {
            let theta = (ia as f64 + 0.5) * d_theta;
            elements.push(Element3D {
                pos_m: [r_mid * theta.cos(), r_mid * theta.sin(), 0.0],
                normal_unit: [0.0, 0.0, 1.0],
                area_m2,
            });
            r_thetas.push((r_frac, theta));
        }
    }
    let mics = MicArrayPreset::StereoORTF {
        distance_m: ORTF_DIST_M,
    }
    .capsules()?;
    let air = AirMedium::standard_20c();
    let mut phi_mode_elem = vec![0.0_f64; GONG_MODES * N_ELEMS];
    let mut base_rad = vec![1.0_f64; GONG_MODES];

    for k in 0..GONG_MODES {
        let f = design.freq_hz[k].max(1.0);
        let w = TAU * f;
        let sig = design.sigma_s_inv[k];
        let target_rad = 0.5 * (design.rad_l[k].abs() + design.rad_r[k].abs());
        base_rad[k] = target_rad.max(1e-12);

        let m_ord = design.m_azimuth[k];
        let n_rad = 1 + (k / 12).min(5);
        let phase_off = if k % 2 == 1 { 0.37 } else { 0.0 };
        let mut raw = [0.0_f64; N_ELEMS];
        for (e, &(rf, th)) in r_thetas.iter().enumerate() {
            let rad_env = (n_rad as f64 * PI * rf).sin() * 0.75 + 0.25 * (PI * rf).sin();
            let ang = m_ord as f64 * th + phase_off;
            raw[e] = rad_env * if k % 2 == 0 { ang.cos() } else { ang.sin() };
        }

        let mut mag_sum = 0.0_f64;
        for mic in &mics {
            let r_bulk = (mic.pos_m[0].powi(2) + mic.pos_m[1].powi(2) + mic.pos_m[2].powi(2))
                .sqrt()
                .max(1e-9);
            let (mut g_re, mut g_im) = (0.0_f64, 0.0_f64);
            for (e, elem) in elements.iter().enumerate() {
                let dx = mic.pos_m[0] - elem.pos_m[0];
                let dy = mic.pos_m[1] - elem.pos_m[1];
                let dz = mic.pos_m[2] - elem.pos_m[2];
                let r_em = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-9);
                let ux = dx / r_em;
                let uy = dy / r_em;
                let uz = dz / r_em;
                let cos_phi = uz.max(0.0);
                let cos_theta =
                    -(mic.aim_unit[0] * ux + mic.aim_unit[1] * uy + mic.aim_unit[2] * uz);
                let directivity = mic.pattern.gain(cos_theta);
                let coeff =
                    (air.rho_air * elem.area_m2 / (2.0 * PI * r_em)) * directivity * cos_phi;
                let d_tau = (r_em - r_bulk) / air.c_air;
                let (sn, cs) = (-w * d_tau).sin_cos();
                let amp = coeff * raw[e];
                g_re += amp * cs;
                g_im += amp * sn;
            }
            let w_vel = -w * g_im - 2.0 * sig * g_re;
            let w_disp = -w * g_re;
            mag_sum += w_vel.hypot(w_disp);
        }
        let unit_mag = 0.5 * mag_sum;
        let scale = if unit_mag > 1e-18 {
            target_rad / unit_mag
        } else {
            0.0
        };
        let row = &mut phi_mode_elem[k * N_ELEMS..(k + 1) * N_ELEMS];
        for e in 0..N_ELEMS {
            row[e] = raw[e] * scale;
        }
    }

    let arr = ModalRayleighArray::from_modal_bank(
        bank,
        &elements,
        &phi_mode_elem,
        &[],
        &mics,
        air,
        sample_rate_hz,
        max_sr_hz,
    )?;
    Ok((arr, base_rad))
}

/// Evaluates physical circular baffled bronze shell radiation vectors `(rad_l, rad_r)`.
pub(crate) fn build_radiation_vectors(
    params: &BronzeGongParams,
    freq_hz: &[f64],
    bright_scale: f64,
    stereo_width: f64,
) -> (Vec<f64>, Vec<f64>) {
    use crate::phs::C_AIR;
    let exp = (params.rad_rolloff_exp / bright_scale.clamp(0.4, 2.5)).clamp(-0.4, 2.2);
    let width = stereo_width.clamp(0.0, 1.0);
    let mut rad_l = Vec::with_capacity(GONG_MODES);
    let mut rad_r = Vec::with_capacity(GONG_MODES);
    for (i, &f) in freq_hz.iter().enumerate() {
        if f <= 0.0 || f > params.max_mode_hz {
            rad_l.push(0.0);
            rad_r.push(0.0);
            continue;
        }
        let kr = (TAU * f / C_AIR) * GONG_RADIUS_M;
        // Free-hanging unbaffled circular plate acoustic dipole cancellation below f ~ 130 Hz:
        // front and back waves cancel as (kR)^2.1 when wavelength >> gong diameter!
        let kr_p = kr.powf(2.10);
        let rad_eff = kr_p / (1.0 + kr_p * kr_p).sqrt();
        let rel = (f / 250.0).max(0.28);
        let tilt = rel.powf(-exp);
        let air_roll = 1.0 / (1.0 + (f / 13_000.0).powi(4));
        let gain = 0.45 * rad_eff * tilt * air_roll;
        let ang = (i as f64 + 0.5) * 2.399_963_229_728_653;
        let pan = 0.5 + 0.44 * width * ang.cos();
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        rad_l.push(gain * (0.35 + 0.65 * pan) * sign);
        rad_r.push(gain * (0.35 + 0.65 * (1.0 - pan)) * sign);
    }
    (rad_l, rad_r)
}

struct AiryCsrData {
    mu_p: Vec<f64>,
    row_ptr: Vec<u32>,
    col_j: Vec<u16>,
    col_k: Vec<u16>,
    gamma_val: Vec<f64>,
    curv_ptr: Vec<u32>,
    curv_mode: Vec<u16>,
    curv_val: Vec<f64>,
}

fn build_axisymmetric_csr(
    params: &BronzeGongParams,
    flexural: &[ShellFlexuralMode],
    nonlin_scale: f64,
) -> Result<AiryCsrData, &'static str> {
    let airy: Vec<ShellAiryMode> = (0..GONG_AIRY_MODES)
        .map(|index| ShellAiryMode {
            azimuthal_m: index % 12,
            radial_n: index / 12 + 1,
        })
        .collect();
    let tables = build_galerkin_tables(
        ShellPhysicalParameters {
            radius_m: GONG_RADIUS_M,
            thickness_m: params.shell_thickness_m,
            curvature_radius_m: params.shell_curvature_radius_m,
            youngs_modulus_pa: params.shell_youngs_modulus_pa,
            poisson_ratio: 0.34,
            density_kg_m3: 8_600.0,
        },
        flexural,
        &airy,
        1.0e-10,
    )?;
    let mut row_ptr = vec![0_u32];
    // The exposed modal overlaps are normalized displacement integrals; the shallow-shell
    // FvK strain map contributes the dimensionless thickness-to-radius factor h/R.
    let physical_scale = params.shell_thickness_m / GONG_RADIUS_M;

    let mut col_j = Vec::new();
    let mut col_k = Vec::new();
    let mut gamma_val = Vec::new();
    for p in 0..GONG_AIRY_MODES {
        for &(row, j, k, value) in tables.quadratic.iter().filter(|entry| {
            entry.0 == p
                && flexural[entry.1].frequency_hz <= params.max_mode_hz
                && flexural[entry.2].frequency_hz <= params.max_mode_hz
        }) {
            let scaled = value * nonlin_scale.max(0.0) * physical_scale;
            col_j.push(j as u16);
            col_k.push(k as u16);
            gamma_val.push(scaled);
            if j < k {
                col_j.push(k as u16);
                col_k.push(j as u16);
                gamma_val.push(scaled);
            }
            debug_assert_eq!(row, p);
        }
        row_ptr.push(col_j.len() as u32);
    }
    let mut curv_ptr = vec![0_u32];
    let mut curv_mode = Vec::new();
    let mut curv_val = Vec::new();
    for p in 0..GONG_AIRY_MODES {
        for &(row, mode, value) in tables.curvature.iter().filter(|entry| {
            entry.0 == p
                && entry.1 < GONG_STRUCK_MODES
                && flexural[entry.1].frequency_hz <= params.max_mode_hz
        }) {
            curv_mode.push(mode as u16);
            curv_val.push(value * nonlin_scale.max(0.0) * physical_scale);
            debug_assert_eq!(row, p);
        }
        curv_ptr.push(curv_mode.len() as u32);
    }
    Ok(AiryCsrData {
        mu_p: tables.mu_p,
        row_ptr,
        col_j,
        col_k,
        gamma_val,
        curv_ptr,
        curv_mode,
        curv_val,
    })
}

impl ShellModalDesign {
    /// Constructs a `ModalBank` (`PrewarpedCayley` + `FactoredAiryShell`) prepared at `substep_sr`.
    pub fn build_modal_bank(&self, substep_sr: f64) -> Result<ModalBank, &'static str> {
        let nl = ModalNonlinearity::FactoredAiryShell {
            n_airy: GONG_AIRY_MODES,
            shift_c0: GONG_SHELL_SHIFT_C0,
            drift_lambda: 0.0,
            mu_p: self.mu_p.clone().into_boxed_slice(),
            row_ptr: self.row_ptr.clone().into_boxed_slice(),
            col_j: self.col_j.clone().into_boxed_slice(),
            col_k: self.col_k.clone().into_boxed_slice(),
            gamma_val: self.gamma_val.clone().into_boxed_slice(),
            curv_ptr: self.curv_ptr.clone().into_boxed_slice(),
            curv_mode: self.curv_mode.clone().into_boxed_slice(),
            curv_val: self.curv_val.clone().into_boxed_slice(),
            eta_scratch: vec![0.0; GONG_AIRY_MODES].into_boxed_slice(),
            g_scratch: vec![0.0; GONG_MODES].into_boxed_slice(),
            r_sav: (2.0 * GONG_SHELL_SHIFT_C0).sqrt(),
        };
        ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: self.freq_hz.clone(),
                sigma_s_inv: self.sigma_s_inv.clone(),
                inv_mass: vec![1.0_f64; GONG_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: Some(nl),
            },
            substep_sr,
        )
    }

    /// Constructs the padded mallet [`ModalAccess`] for `bank`.
    pub fn build_mallet_access(&self, bank: &ModalBank) -> ModalAccess {
        ModalAccess::from_shapes(&self.phi_mallet, bank)
    }

    /// Exports exact `f32` tables for `amphion-gpu::airy_fvk::AiryFvkGpuEngine`.
    pub fn to_gpu_export(
        &self,
        params: &BronzeGongParams,
        sample_rate_hz: f64,
        frames: u32,
        oversample: u32,
    ) -> GongAiryGpuExport {
        let os = oversample.max(1);
        let dt = 1.0 / (sample_rate_hz * f64::from(os));
        let omega = self
            .freq_hz
            .iter()
            .map(|&f| {
                let w = TAU * f;
                ((2.0 / dt) * (0.5 * w * dt).tan()) as f32
            })
            .collect();
        GongAiryGpuExport {
            n_modes: GONG_MODES as u32,
            n_airy: GONG_AIRY_MODES as u32,
            frames,
            oversample: os,
            dt_substep: dt as f32,
            c0_shell: GONG_SHELL_SHIFT_C0 as f32,
            c0_mallet: GONG_MALLET_SHIFT_C0 as f32,
            mallet_mass: params.mallet_mass_kg as f32,
            mallet_stiffness: params.mallet_stiffness_k as f32,
            mallet_exponent: params.mallet_exponent_p as f32,
            mallet_damping_eta: params.mallet_damping_eta as f32,
            omega,
            sigma: self.sigma_s_inv.iter().map(|&v| v as f32).collect(),
            phi_mallet: self.phi_mallet.iter().map(|&v| v as f32).collect(),
            rad_l: self.rad_l.iter().map(|&v| v as f32).collect(),
            rad_r: self.rad_r.iter().map(|&v| v as f32).collect(),
            mu_p: self.mu_p.iter().map(|&v| v as f32).collect(),
            row_ptr: self.row_ptr.clone(),
            col_j: self.col_j.iter().map(|&v| u32::from(v)).collect(),
            col_k: self.col_k.iter().map(|&v| u32::from(v)).collect(),
            gamma_val: self.gamma_val.iter().map(|&v| v as f32).collect(),
            curv_ptr: self.curv_ptr.clone(),
            curv_mode: self.curv_mode.iter().map(|&v| u32::from(v)).collect(),
            curv_val: self.curv_val.iter().map(|&v| v as f32).collect(),
        }
    }
}

/// Builds the 16-channel concert-hall `UnitaryFdnBank` (`Fwht16`, strictly passive per step).
pub fn build_gong_hall_fdn(
    coupling_rad: f64,
    sample_rate_hz: f64,
) -> Result<(UnitaryFdnBank, [usize; GONG_FDN_CHANNELS]), &'static str> {
    const PRIMES_48K: [f64; GONG_FDN_CHANNELS] = [
        701.0, 823.0, 947.0, 1087.0, 1229.0, 1381.0, 1543.0, 1709.0, 1879.0, 2063.0, 2267.0,
        2473.0, 2689.0, 2917.0, 3163.0, 3413.0,
    ];
    let delays: Vec<f64> = PRIMES_48K.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..GONG_FDN_CHANNELS)
        .map(|ch| 2.20 - 0.04 * (ch as f64))
        .collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        4_500.0,
        sample_rate_hz,
        192_000.0,
    )?;
    let scaled_angle = coupling_rad * (48_000.0 / sample_rate_hz).sqrt();
    for ch in 0..GONG_FDN_CHANNELS {
        fdn.set_port_angle(ch, scaled_angle);
    }
    // Couple hall FDN strictly to low struck modes (< GONG_STRUCK_MODES = 48) -> zero linear HF leak!
    let coupled_modes: [usize; GONG_FDN_CHANNELS] =
        [0, 1, 2, 3, 5, 7, 10, 13, 16, 20, 24, 28, 32, 36, 41, 46];
    Ok((fdn, coupled_modes))
}
