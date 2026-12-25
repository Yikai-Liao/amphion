//! Upper 3,536-mode orthotropic spruce modal bank and 64-channel unitary FWHT FDN stage.
//!
//! Routes the CPU reference strictly through [`ModalBank`] (`RationalCayley`) and
//! [`UnitaryFdnBank`] (`Fwht64`) while exposing packed [`GpuVibroTablesF32`] for `amphion-gpu`.

use super::piano_spec::{
    DT_HOST, FDN_CHANNELS, GpuVibroTablesF32, SB_MODES, SR_HOST, UPPER_GPU_MODES, VibroOperatorsF64,
};
use super::voice::PianoMacroMods;
use crate::math::{pad_to_simd, simd};
use crate::phs::cavity_fdn::apply_unitary_mixer;
use crate::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PrimitiveUsageCounters, UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::PI;

const MAX_UPPER_FDN_SR: f64 = 192_000.0;

/// Expands 192 calibrated upper prototypes energy-isometrically into `3,536` modes + `GpuVibroTablesF32`.
pub fn build_full_4096_tables(ops: &VibroOperatorsF64) -> (Vec<[f64; 8]>, GpuVibroTablesF32) {
    let mut upper_rows = Vec::with_capacity(UPPER_GPU_MODES);
    for p in 0..FDN_CHANNELS {
        upper_rows.push([
            ops.proto_freqs_hz[p],
            ops.proto_cos[p],
            ops.proto_sin[p],
            ops.proto_decay[p],
            ops.proto_bw_v[p],
            ops.proto_bw_h[p],
            ops.proto_rad_l[p],
            ops.proto_rad_r[p],
        ]);
    }
    for idx in 0..128 {
        let p = FDN_CHANNELS + idx;
        let mult = if idx < 16 { 28usize } else { 27usize };
        let inv_sqrt_m = 1.0 / (mult as f64).sqrt();
        let f_base = ops.proto_freqs_hz[p];
        for j in 0..mult {
            let cent_jit = (j as f64 / (mult - 1).max(1) as f64 - 0.5) * 0.0028;
            let fj = (f_base * (1.0 + cent_jit)).min(20_500.0);
            let a = 0.5 * (2.0 * PI * fj) * DT_HOST;
            let den = 1.0 + a * a;
            upper_rows.push([
                fj,
                (1.0 - a * a) / den,
                (2.0 * a) / den,
                ops.proto_decay[p],
                ops.proto_bw_v[p] * inv_sqrt_m,
                ops.proto_bw_h[p] * inv_sqrt_m,
                ops.proto_rad_l[p] * inv_sqrt_m,
                ops.proto_rad_r[p] * inv_sqrt_m,
            ]);
        }
    }
    let mut upper_params = Vec::with_capacity(UPPER_GPU_MODES * 7);
    for row in &upper_rows {
        for &v in &row[1..] {
            upper_params.push(v as f32);
        }
    }
    let mut core_rad = Vec::with_capacity(SB_MODES * 4);
    for i in 0..SB_MODES {
        core_rad.push(ops.core_rad_lv[i] as f32);
        core_rad.push(ops.core_rad_ld[i] as f32);
        core_rad.push(ops.core_rad_rv[i] as f32);
        core_rad.push(ops.core_rad_rd[i] as f32);
    }
    let mut fdn_params = Vec::with_capacity(FDN_CHANNELS * 5);
    for c in 0..FDN_CHANNELS {
        fdn_params.push(ops.fdn_cos[c] as f32);
        fdn_params.push(ops.fdn_sin[c] as f32);
        fdn_params.push(ops.fdn_gain[c] as f32);
        fdn_params.push(ops.fdn_rad_l[c] as f32);
        fdn_params.push(ops.fdn_rad_r[c] as f32);
    }
    let gpu = GpuVibroTablesF32 {
        upper_params,
        core_rad,
        fdn_lens: ops.fdn_lens.clone(),
        fdn_params,
    };
    (upper_rows, gpu)
}

/// CPU reference stage owning the 3,536-mode upper spruce [`ModalBank`] and 64-ch [`UnitaryFdnBank`].
#[derive(Clone, Debug)]
pub(crate) struct UpperBodyStage {
    pub upper_bank: ModalBank,
    pub upper_fdn: UnitaryFdnBank,
    pub coupled_modes: [usize; FDN_CHANNELS],
    pub base_upper_sigma: Box<[f64]>,
    pub bw_v: Box<[f64]>,
    pub bw_h: Box<[f64]>,
    pub rad_l: Box<[f64]>,
    pub rad_r: Box<[f64]>,
    pub core_rad_lv: Box<[f64]>,
    pub core_rad_ld: Box<[f64]>,
    pub core_rad_rv: Box<[f64]>,
    pub core_rad_rd: Box<[f64]>,
    pub gpu_tables: GpuVibroTablesF32,
    pub dt_drive_scale: f64,
    pub lossless_audit: bool,
    simd_level: Level,
}

impl UpperBodyStage {
    pub(crate) fn from_operators(ops: &VibroOperatorsF64, sr: f64) -> Result<Self, &'static str> {
        let (rows, gpu_tables) = build_full_4096_tables(ops);
        let pad_u = pad_to_simd(UPPER_GPU_MODES);
        let pad_c = pad_to_simd(SB_MODES);
        let mut freqs = Vec::with_capacity(UPPER_GPU_MODES);
        let mut sigmas = Vec::with_capacity(UPPER_GPU_MODES);
        let (mut bw_v, mut bw_h) = (vec![0.0; pad_u], vec![0.0; pad_u]);
        let (mut rad_l, mut rad_r) = (vec![0.0; pad_u], vec![0.0; pad_u]);
        for (m, r) in rows.iter().enumerate() {
            freqs.push(r[0]);
            sigmas.push(-r[3].clamp(1e-9, 0.999_999_999).ln() * SR_HOST);
            bw_v[m] = r[4];
            bw_h[m] = r[5];
            rad_l[m] = r[6];
            rad_r[m] = r[7];
        }
        let base_upper_sigma = sigmas.clone().into_boxed_slice();
        let upper_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; UPPER_GPU_MODES],
                discretization: ModalDiscretization::RationalCayley,
                nonlinear: None,
            },
            sr,
        )?;
        let upper_fdn = build_upper_fdn_bank(ops, sr)?;
        let mut core_rad_lv = vec![0.0; pad_c].into_boxed_slice();
        let mut core_rad_ld = vec![0.0; pad_c].into_boxed_slice();
        let mut core_rad_rv = vec![0.0; pad_c].into_boxed_slice();
        let mut core_rad_rd = vec![0.0; pad_c].into_boxed_slice();
        core_rad_lv[..SB_MODES].copy_from_slice(&ops.core_rad_lv[..SB_MODES]);
        core_rad_ld[..SB_MODES].copy_from_slice(&ops.core_rad_ld[..SB_MODES]);
        core_rad_rv[..SB_MODES].copy_from_slice(&ops.core_rad_rv[..SB_MODES]);
        core_rad_rd[..SB_MODES].copy_from_slice(&ops.core_rad_rd[..SB_MODES]);
        let coupled_modes = std::array::from_fn(|c| c);
        Ok(Self {
            upper_bank,
            upper_fdn,
            coupled_modes,
            base_upper_sigma,
            bw_v: bw_v.into_boxed_slice(),
            bw_h: bw_h.into_boxed_slice(),
            rad_l: rad_l.into_boxed_slice(),
            rad_r: rad_r.into_boxed_slice(),
            core_rad_lv,
            core_rad_ld,
            core_rad_rv,
            core_rad_rd,
            gpu_tables,
            dt_drive_scale: SR_HOST / sr,
            lossless_audit: false,
            simd_level: Level::new(),
        })
    }

    pub(crate) fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        self.upper_bank.prepare(sr)?;
        self.upper_fdn.prepare(sr)?;
        self.dt_drive_scale = SR_HOST / sr;
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.upper_bank.reset();
        self.upper_fdn.reset();
    }

    pub(crate) fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.upper_bank.set_lossless_audit(enabled);
        self.upper_fdn.set_lossless_audit(enabled);
    }

    pub(crate) fn apply_decay_scale(&mut self, decay_scale: f64, sr: f64) {
        for (k, &s0) in self.base_upper_sigma.iter().enumerate() {
            self.upper_bank.sigma_s_inv[k] = s0 * decay_scale;
        }
        let _ = self.upper_bank.prepare(sr);
    }

    /// Advances 3,536 upper spruce modes + 64-ch FWHT FDN and sums stereo Rayleigh radiation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_frame(
        &mut self,
        core_q: &[f64],
        core_v: &[f64],
        fv: f64,
        fh: f64,
        core_fdn_lr: [f64; 2],
        mods: &PianoMacroMods,
    ) -> [f64; 2] {
        self.upper_bank.step_exact_simd(None);
        if !self.lossless_audit && (fv != 0.0 || fh != 0.0) {
            let fv_s = fv * self.dt_drive_scale * mods.bridge_upper_scale;
            let fh_s = fh * self.dt_drive_scale * mods.bridge_upper_scale;
            for m in 0..UPPER_GPU_MODES {
                self.upper_bank.p[m] += fv_s * self.bw_v[m] + fh_s * self.bw_h[m];
            }
        }
        let (ufdn_l, ufdn_r) = self
            .upper_fdn
            .step_coupled_modal(&mut self.upper_bank.p, &self.coupled_modes);

        let u_l =
            simd::dot_f64(self.simd_level, &self.upper_bank.p, &self.rad_l) * mods.upper_rad_scale;
        let u_r =
            simd::dot_f64(self.simd_level, &self.upper_bank.p, &self.rad_r) * mods.upper_rad_scale;
        let c_l = simd::dot_f64(self.simd_level, core_v, &self.core_rad_lv)
            + simd::dot_f64(self.simd_level, core_q, &self.core_rad_ld);
        let c_r = simd::dot_f64(self.simd_level, core_v, &self.core_rad_rv)
            + simd::dot_f64(self.simd_level, core_q, &self.core_rad_rd);
        let pl =
            (c_l + u_l) * mods.direct_dry_scale + (core_fdn_lr[0] + ufdn_l) * mods.fdn_wet_scale;
        let pr =
            (c_r + u_r) * mods.direct_dry_scale + (core_fdn_lr[1] + ufdn_r) * mods.fdn_wet_scale;
        if (mods.stereo_width - 1.0).abs() <= 1e-12 {
            [pl, pr]
        } else {
            let mid = 0.5 * (pl + pr);
            let side = 0.5 * (pl - pr) * mods.stereo_width;
            [mid + side, mid - side]
        }
    }

    pub(crate) fn energies(&self) -> (f64, f64) {
        (
            self.upper_bank.hamiltonian_energy_j(),
            self.upper_fdn.hamiltonian_energy_j(),
        )
    }

    pub(crate) fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.upper_bank.usage_counters();
        c.merge(self.upper_fdn.usage_counters());
        c
    }
}

fn build_upper_fdn_bank(ops: &VibroOperatorsF64, sr: f64) -> Result<UnitaryFdnBank, &'static str> {
    let mut delays_s = [0.0_f64; FDN_CHANNELS];
    let mut rt60s = [0.0_f64; FDN_CHANNELS];
    let mut rad_l = [0.0_f64; FDN_CHANNELS];
    let mut rad_r = [0.0_f64; FDN_CHANNELS];
    for c in 0..FDN_CHANNELS {
        let d_s = ops.fdn_lens[c] as f64 / SR_HOST;
        delays_s[c] = d_s;
        let g = ops.fdn_gain[c].clamp(1e-6, 0.999_999);
        rt60s[c] = (-6.907_755_278_982_137 * d_s / g.ln()).max(0.02);
        rad_l[c] = ops.fdn_rad_l[c];
        rad_r[c] = ops.fdn_rad_r[c];
    }
    apply_unitary_mixer(FdnMixerKind::Fwht64, &mut rad_l);
    apply_unitary_mixer(FdnMixerKind::Fwht64, &mut rad_r);
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht64,
        &delays_s,
        &rt60s,
        0.0,
        sr,
        sr.max(MAX_UPPER_FDN_SR),
    )?;
    for c in 0..FDN_CHANNELS {
        fdn.cos_port[c] = ops.fdn_cos[c];
        fdn.sin_port[c] = ops.fdn_sin[c];
        if (sr - SR_HOST).abs() <= 1e-6 {
            fdn.gain[c] = ops.fdn_gain[c];
        }
        fdn.rad_l[c] = rad_l[c];
        fdn.rad_r[c] = rad_r[c];
    }
    Ok(fdn)
}
