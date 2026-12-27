//! Coupled classical guitar spruce top-plate + rosewood back-plate + rank-1 pneumatic
//! soundhole [`HelmholtzCavityPort`] (`A_0 ~ 97 Hz`, `T_1 ~ 196 Hz`) + stereo [`UnitaryFdnBank`].

use super::params::GuitarPhysicalParams;
use crate::instruments::BodyGpuSpec;
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use std::f64::consts::PI;

/// Number of orthotropic fan-braced spruce top-plate modes (multiple of `SIMD_PAD = 8`).
pub const GUITAR_TOP_MODES: usize = 128;
/// Number of rosewood back-plate modes (multiple of `SIMD_PAD = 8`).
pub const GUITAR_BACK_MODES: usize = 16;
/// Number of unitary recital-room FDN channels (`Fwht16`).
pub const GUITAR_FDN_CH: usize = 16;

/// Coupled classical guitar body (spruce top + rosewood back + Helmholtz soundhole + FDN).
#[derive(Clone, Debug)]
pub struct GuitarBody {
    /// Orthotropic fan-braced spruce top plate (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Rosewood back plate coupled via the shared compressible air cavity (`PrewarpedCayley`).
    pub back_bank: ModalBank,
    /// Soundhole Helmholtz cavity oscillator (`A_0 ~ 97 Hz`).
    pub cavity: HelmholtzCavityPort,
    /// Concert-room 16-channel unitary FWHT FDN (`lp_cutoff_hz = 0.0` for exact passivity).
    pub fdn: UnitaryFdnBank,
    /// Top-plate mode indices coupled 2-way via Givens ports to the FDN.
    pub fdn_modes: [usize; GUITAR_FDN_CH],
    /// Saddle vertical-force access into `top_bank`.
    pub bridge_v_acc: ModalAccess,
    /// Saddle horizontal-torque access into `top_bank`.
    pub bridge_h_acc: ModalAccess,
    /// Effective spruce top-plate piston area access for rank-1 pneumatic Helmholtz coupling.
    pub top_area_acc: ModalAccess,
    /// Effective rosewood back-plate piston area access for rank-1 pneumatic Helmholtz coupling.
    pub back_area_acc: ModalAccess,
    /// Left stereo Rayleigh acoustic radiation weights across `top_bank`.
    pub rad_l: Box<[f64]>,
    /// Right stereo Rayleigh acoustic radiation weights across `top_bank`.
    pub rad_r: Box<[f64]>,
    /// Back-plate subtle dipole radiation weights.
    pub back_rad: Box<[f64]>,
    /// Current sample rate (`Hz`).
    sample_rate_hz: f64,
    /// Base FDN port coupling angle (`rad`).
    fdn_port_angle: f64,
}

impl GuitarBody {
    /// Builds a coupled concert classical guitar body from `params` at `sample_rate_hz`.
    pub fn new(params: &GuitarPhysicalParams, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let top_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![200.0; GUITAR_TOP_MODES],
                sigma_s_inv: vec![12.0; GUITAR_TOP_MODES],
                inv_mass: vec![1.0; GUITAR_TOP_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let back_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![245.0; GUITAR_BACK_MODES],
                sigma_s_inv: vec![14.0; GUITAR_BACK_MODES],
                inv_mass: vec![1.0; GUITAR_BACK_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let cavity = build_guitar_cavity(params.body_a0_freq_hz, params.body_damping_scale);
        let fdn = build_guitar_fdn(params.room_fdn_rt60_s, sample_rate_hz)?;

        let zt = vec![0.0; GUITAR_TOP_MODES];
        let zb = vec![0.0; GUITAR_BACK_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let top_area_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let back_area_acc = ModalAccess::from_normalized(&zb, back_bank.padded_len);
        let fdn_modes: [usize; GUITAR_FDN_CH] = core::array::from_fn(|c| 1 + c * 2);

        let mut body = Self {
            top_bank,
            back_bank,
            cavity,
            fdn,
            fdn_modes,
            bridge_v_acc,
            bridge_h_acc,
            top_area_acc,
            back_area_acc,
            rad_l: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            rad_r: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            back_rad: vec![0.0; GUITAR_BACK_MODES].into_boxed_slice(),
            sample_rate_hz,
            fdn_port_angle: 0.036,
        };
        body.apply_params(params, 1.0);
        Ok(body)
    }

    /// Re-discretizes top plate, back plate, Helmholtz cavity, and FDN without allocating.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.top_bank.prepare(sample_rate_hz)?;
        self.back_bank.prepare(sample_rate_hz)?;
        self.cavity.prepare(sample_rate_hz)?;
        self.fdn.prepare(sample_rate_hz)?;
        let scaled = self.fdn_port_angle * (48_000.0 / sample_rate_hz).sqrt();
        for ch in 0..GUITAR_FDN_CH {
            self.fdn.set_port_angle(ch, scaled);
        }
        Ok(())
    }

    /// Clears dynamic state across plates, Helmholtz cavity, and FDN without allocating.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        self.back_bank.reset();
        self.cavity.reset();
        self.fdn.reset();
    }

    /// Rebuilds top-plate, back-plate, Helmholtz cavity, and FDN parameters strictly in place.
    pub fn apply_params(&mut self, params: &GuitarPhysicalParams, size_scale: f64) {
        let inv_sz = (1.0 / size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let a0_hz = params.body_a0_freq_hz * inv_sz;
        let t1_hz = params.body_t1_freq_hz * inv_sz;
        let b1_hz = params.body_back_freq_hz * inv_sz;

        let cav_new = build_guitar_cavity(a0_hz, params.body_damping_scale);
        self.cavity.mass_h = cav_new.mass_h;
        self.cavity.k_air = cav_new.k_air;
        self.cavity.r_h = cav_new.r_h;

        let sr = self.sample_rate_hz;
        for ch in 0..GUITAR_FDN_CH {
            let tau = self.fdn.lens[ch] as f64 / sr;
            let rt_ch = params.room_fdn_rt60_s * (0.86 + 0.018 * ch as f64);
            self.fdn.gain[ch] = (-6.907_755_278_982_137 * tau / rt_ch)
                .exp()
                .clamp(1e-6, 0.999_999_999);
        }

        self.configure_top_plate(params, t1_hz);
        self.configure_back_plate(params, b1_hz);
    }

    fn configure_top_plate(&mut self, params: &GuitarPhysicalParams, t1_hz: f64) {
        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);
        self.top_area_acc.phi.fill(0.0);

        // Canonical Torres fan-braced spruce top-plate low eigenmodes (A0-coupled bout + T(1,1) + B3/C4 transition).
        // Consistent monopole radiation polarity prevents an artificial anti-resonance notch at 240-270 Hz!
        let low_top: [(f64, f64, f64, f64, f64); 4] = [
            (t1_hz * 0.56, 36.0, 0.10, 0.010, 0.08),    // Tamed lower bout (no B2/E2 sub-boom)
            (t1_hz, 28.0, 0.54, 0.022, 0.68),           // T(1,1) primary monopole
            (t1_hz * 1.24, 28.0, 0.72, 0.012, 1.05),    // Singing upper-bout mode (~245 Hz A3/B3/C4)
            (t1_hz * 1.48, 30.0, 0.62, 0.005, 0.88),    // Transition mode (~295 Hz)
        ];

        for (k, &(hz, sig, br, area, rad)) in low_top.iter().enumerate() {
            self.top_bank.freq_hz[k] = hz;
            self.top_bank.sigma_s_inv[k] = sig * params.body_damping_scale;
            let pan_sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            self.bridge_v_acc.phi[k] = br;
            self.bridge_h_acc.phi[k] = 0.34 * br * pan_sign;
            self.top_area_acc.phi[k] = area;
            let pan = 0.08 * pan_sign;
            self.rad_l[k] = rad * (1.0 + pan);
            self.rad_r[k] = rad * (1.0 - pan);
        }

        // Continuous Skudrzyk 2D spruce top continuum (315 Hz..14.5 kHz, modal overlap >= 1.5).
        let f_start = (t1_hz * 1.62).max(310.0);
        let f_end = 14_500.0_f64;
        let rem = (GUITAR_TOP_MODES - low_top.len()) as f64;
        for idx in low_top.len()..GUITAR_TOP_MODES {
            let u = (idx - low_top.len()) as f64 / (rem - 1.0).max(1.0);
            let jitter = 1.0 + 0.018 * ((idx as f64 * 1.618_033_988_7) * PI).sin();
            let hz = (f_start * (f_end / f_start).powf(u) * jitter).min(15_200.0);
            self.top_bank.freq_hz[idx] = hz;

            let skudrzyk = (hz / 190.0).sqrt().clamp(1.0, 6.2);
            // Singing concert spruce dipole midrange (600..2400 Hz) + balanced lower-mid warmth.
            let mid_band = (-0.5 * ((hz / 1_100.0).ln() / 0.62).powi(2)).exp();
            let mid_boost = if params.body_mid_sculpt > 1.0 {
                1.0 + (params.body_mid_sculpt - 1.0) * mid_band
            } else {
                1.0 - (1.0 - params.body_mid_sculpt) * mid_band
            };
            let warm_body = (-0.5 * ((hz / 360.0).ln() / 0.36).powi(2)).exp();
            let upper_zone = ((hz - 1_800.0) / 1_800.0).clamp(0.0, 1.0);
            let hf_tilt = (1.0 / (1.0 + (hz / 6_200.0).powi(2))).sqrt();

            let q_val = if hz < 1_400.0 { 4.4 } else { 5.2 };
            let sigma = (PI * hz / q_val) * params.body_damping_scale;
            self.top_bank.sigma_s_inv[idx] = sigma.clamp(34.0, 6_200.0);

            let dens_scale = (80.0 / GUITAR_TOP_MODES as f64).sqrt();
            let ph = (idx as f64 * 2.399_963_229_7).sin();
            let br_shape = 0.28 * mid_boost
                + 0.04 * warm_body
                + 0.16 * upper_zone * params.body_spruce_sheen.sqrt();
            let br_v = (skudrzyk * br_shape * hf_tilt * dens_scale)
                * (0.86 + 0.14 * ph.abs())
                * if idx % 2 == 0 { 1.0 } else { -1.0 };
            self.bridge_v_acc.phi[idx] = br_v;
            self.bridge_h_acc.phi[idx] = 0.32 * br_v * (idx as f64 * 1.414).cos();
            self.top_area_acc.phi[idx] = 0.0;

            let rad_shape = 0.42 * mid_boost
                + 0.05 * warm_body
                + 0.30 * upper_zone * params.body_spruce_sheen;
            let rad_amp = (skudrzyk * rad_shape * hf_tilt * dens_scale)
                * if idx % 2 == 0 { 1.0 } else { -1.0 };
            let pan = 0.24 * (idx as f64 * 1.29).sin();
            self.rad_l[idx] = rad_amp * (1.0 + pan);
            self.rad_r[idx] = rad_amp * (1.0 - pan);
        }

        let _ = self.top_bank.prepare(self.sample_rate_hz);
        self.bridge_v_acc.eff_inv_mass = self.bridge_v_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_h_acc.eff_inv_mass = self.bridge_h_acc.phi.iter().map(|v| v * v).sum();
        self.top_area_acc.eff_inv_mass = self.top_area_acc.phi[..4].iter().map(|v| v * v).sum();
        self.bridge_v_acc.window = 0..self.top_bank.padded_len;
        self.bridge_h_acc.window = 0..self.top_bank.padded_len;
        self.top_area_acc.window = 0..4;
    }

    fn configure_back_plate(&mut self, params: &GuitarPhysicalParams, b1_hz: f64) {
        self.back_area_acc.phi.fill(0.0);
        for k in 0..GUITAR_BACK_MODES {
            let u = k as f64 / (GUITAR_BACK_MODES - 1) as f64;
            let hz = if k == 0 {
                b1_hz
            } else {
                (b1_hz * 1.38) * (4_200.0 / (b1_hz * 1.38)).powf(u)
            };
            self.back_bank.freq_hz[k] = hz;
            let q = if k == 0 { 26.0 } else { 22.0 };
            self.back_bank.sigma_s_inv[k] =
                ((PI * hz / q) * params.body_damping_scale).clamp(12.0, 950.0);
            // Back-plate monopole piston couples strongly into the Helmholtz air cavity.
            self.back_area_acc.phi[k] = if k == 0 {
                0.015
            } else if k < 4 {
                0.004 / k as f64
            } else {
                0.0
            };
            self.back_rad[k] = (0.35 / (1.0 + 0.25 * k as f64))
                * if k % 2 == 0 { 1.0 } else { -1.0 };
        }
        let _ = self.back_bank.prepare(self.sample_rate_hz);
        self.back_area_acc.eff_inv_mass = self.back_area_acc.phi[..4].iter().map(|v| v * v).sum();
        self.back_area_acc.window = 0..4;
    }

    /// Injects the physical fingernail-on-nylon release transient into upper spruce top modes
    /// right at the `note_on` release instant (exact initial kinetic energy before free decay).
    pub fn inject_nail_release_impulse(
        &mut self,
        velocity: f64,
        is_wound_bass: bool,
        params: &GuitarPhysicalParams,
        lossless_audit: bool,
    ) {
        if lossless_audit || params.pluck_nail_click <= 1e-6 {
            return;
        }
        let amp = 0.0005
            * params.pluck_nail_click
            * velocity.clamp(0.05, 1.0).powf(1.30)
            * if is_wound_bass { 0.55 } else { 1.0 };
        for k in 10..GUITAR_TOP_MODES {
            let hz = self.top_bank.freq_hz[k];
            if !(1_500.0..=6_500.0).contains(&hz) || self.top_bank.omega_prewarped[k] <= 0.0 {
                continue;
            }
            let phase = (k as f64 * 1.618_033_988_7 * PI).sin();
            let weight = (-0.5 * ((hz / 3_100.0).ln() / 0.50).powi(2)).exp();
            self.top_bank.p[k] += phase * amp * weight;
        }
    }

    /// Advances the coupled top-plate + back-plate + rank-1 pneumatic Helmholtz soundhole port.
    pub fn step_plates_and_cavity(&mut self, dt: f64) -> f64 {
        DiracJunction::step_pneumatic_cavity_port(
            &mut self.cavity,
            &mut self.top_bank,
            &self.top_area_acc,
            Some((&mut self.back_bank, &self.back_area_acc)),
            dt,
        )
    }

    /// Advances the 2-way Givens-coupled concert-room unitary FDN in exact O(16) time.
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        let mut e_head_before = 0.0_f64;
        let mut idxs = [0_usize; GUITAR_FDN_CH];
        for ch in 0..GUITAR_FDN_CH {
            let idx = self.fdn.offsets[ch] + self.fdn.ptrs[ch];
            idxs[ch] = idx;
            let s = self.fdn.buf[idx];
            let pm = self.top_bank.p[self.fdn_modes[ch]];
            e_head_before += 0.5 * (s * s + pm * pm);
        }
        let lr = self
            .fdn
            .step_coupled_modal(&mut self.top_bank.p, &self.fdn_modes);
        let mut e_head_after = 0.0_f64;
        for ch in 0..GUITAR_FDN_CH {
            let s = self.fdn.buf[idxs[ch]];
            let pm = self.top_bank.p[self.fdn_modes[ch]];
            e_head_after += 0.5 * (s * s + pm * pm);
        }
        (lr, (e_head_before - e_head_after).max(0.0))
    }

    /// Evaluates stereo acoustic radiation (spruce top + back plate + Helmholtz soundhole + FDN).
    pub fn radiate_stereo(
        &self,
        p_cav_mid: f64,
        fdn_lr: (f64, f64),
        params: &GuitarPhysicalParams,
        mic_wet_scale: f64,
    ) -> (f64, f64) {
        let mut l = 0.0_f64;
        let mut r = 0.0_f64;
        for k in 0..GUITAR_TOP_MODES {
            let pk = self.top_bank.p[k];
            l += self.rad_l[k] * pk;
            r += self.rad_r[k] * pk;
        }
        let mut back_s = 0.0_f64;
        for k in 0..GUITAR_BACK_MODES {
            back_s += self.back_rad[k] * self.back_bank.p[k];
        }
        // Christensen-Vistisen monopole soundhole radiation matching spruce top T(1,1) source strength.
        let cav_rad = -1.8e-3 * params.cavity_rad_mix * p_cav_mid;
        let wet = params.room_fdn_wet * mic_wet_scale;
        (
            l + 0.18 * back_s + cav_rad + wet * fdn_lr.0,
            r - 0.18 * back_s + cav_rad + wet * fdn_lr.1,
        )
    }

    /// Enables or disables lossless Hamiltonian audit mode across plates, cavity, and FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        self.back_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.fdn.set_lossless_audit(enabled);
    }

    /// Exact coupled energy of top plate + back plate + pneumatic Helmholtz cavity (J).
    pub fn plates_and_cavity_energy_j(&self) -> f64 {
        let vol = self.top_bank.current_port_displacement(&self.top_area_acc)
            + self.back_bank.current_port_displacement(&self.back_area_acc);
        self.top_bank.hamiltonian_energy_j()
            + self.back_bank.hamiltonian_energy_j()
            + self.cavity.kinetic_energy_j()
            + self.cavity.coupled_potential_energy_j(vol)
    }

    /// Stored FDN concert-room acoustic energy (J).
    pub fn fdn_energy_j(&self) -> f64 {
        self.fdn.hamiltonian_energy_j()
    }

    /// Gate G9 narrow-waist primitive execution counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        c.merge(self.back_bank.usage_counters());
        c.merge(self.cavity.usage_counters());
        c.merge(self.fdn.usage_counters());
        c
    }

    /// CubeCL GPU body coprocessor layout specification for Gate G5.
    pub fn gpu_spec() -> BodyGpuSpec {
        BodyGpuSpec {
            core_modes: (GUITAR_TOP_MODES + GUITAR_BACK_MODES) as u32,
            upper_modes: 512,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        }
    }
}

fn build_guitar_cavity(a0_hz: f64, damping_scale: f64) -> HelmholtzCavityPort {
    // Classical guitar internal cavity ~ 15.5 liters, 85 mm diameter circular soundhole.
    // Uncoupled cavity tuned ~12% above target A0 so pneumatic top/back coupling splits down to A0.
    const RHO_AIR: f64 = 1.204;
    const C_AIR: f64 = 343.2;
    let vol_m3 = 0.0155;
    let area_m2 = PI * 0.0425 * 0.0425;
    let omega_uncoupled = 2.0 * PI * (a0_hz * 1.12).clamp(70.0, 150.0);
    let l_eff = (C_AIR * C_AIR * area_m2 / (vol_m3 * omega_uncoupled * omega_uncoupled))
        .clamp(0.025, 0.16);
    let mass_h = RHO_AIR * l_eff / area_m2;
    let r_h = (mass_h * omega_uncoupled / 14.0) * damping_scale;
    HelmholtzCavityPort::from_geometry(vol_m3, area_m2, l_eff, r_h)
}

fn build_guitar_fdn(rt60_s: f64, sr: f64) -> Result<UnitaryFdnBank, &'static str> {
    let primes_48k = [
        241.0, 283.0, 331.0, 383.0, 439.0, 491.0, 547.0, 601.0, 659.0, 719.0, 773.0, 829.0,
        887.0, 947.0, 1009.0, 1069.0,
    ];
    let delays: Vec<f64> = primes_48k.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..GUITAR_FDN_CH)
        .map(|c| rt60_s * (0.86 + 0.018 * c as f64))
        .collect();
    // lp_cutoff_hz = 0.0 preserves strict sample-by-sample Lyapunov passivity.
    let mut fdn = UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &rt60s, 0.0, sr, 96_000.0)?;
    let angle = 0.036 * (48_000.0 / sr).sqrt();
    for ch in 0..GUITAR_FDN_CH {
        fdn.set_port_angle(ch, angle);
    }
    Ok(fdn)
}
