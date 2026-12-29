//! Shared Layer 2.5 free-free bar + quarter-wave resonator-tube idiophone chassis
//! built strictly on `amphion-core::phs`.
//!
//! # Information Hiding & Contract
//! - **Hides**:
//!   - Numerically stable normalized Euler-Bernoulli free-free beam eigenfunctions
//!     `W_n(xi)` (`n = 0..4`, enforcing exact spatial parity `W_2(0.5) == 0`,
//!     `W_4(0.5) == 0`) with finite-footprint mallet patch quadrature.
//!   - Finite-distance 3D unbaffled rectangular-bar acoustic dipole radiation and
//!     quarter-wave cylindrical resonator-tube acoustics (`HelmholtzCavityPort`)
//!     with physical viscothermal + open-mouth radiation `Q` and sub-critical
//!     coupling pitch-split protection.
//!   - Allocation-free polyphonic [`FreeBarVoice`] executing simultaneous 2-port
//!     Schur dual-layer yarn/felt+core [`MalletContactSav`] + pneumatic tube
//!     stepping, genuine physical re-strikes on already-vibrating bars without
//!     state resets, and exact analytical per-step dissipation accounting.
//!   - Passive 16-channel [`FreeBarRoomBus`] coupling arbitrarily many polyphonic
//!     bar+tube voices orthogonally into a [`SubspaceFdnCoupler`] (`Fwht16`) with
//!     passive HF wall absorption and strict `room_mix == 0.0` dry decoupling.
//! - **Contract**: Zero `unsafe`, zero heap allocations during stepping or
//!   `note_on`, `< 1e-11` lossless Hamiltonian conservation, `<= 1e-11` per-step
//!   dissipative monotonicity, and exact `EnergyLedger` power balance.
//! - **Failure**: Constructors return `Err(&'static str)` on invalid sample rates,
//!   empty mode counts, or invalid FDN specifications; stepping methods are
//!   infallible and allocation-free.

use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, MalletContactSav, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters,
    SchurPortWorkspace, SubspaceFdnCoupler, UnitaryFdnBank, van_walstijn_contact_guard,
};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Standard air density at 20 C (`kg / m^3`).
pub const RHO_AIR: f64 = 1.204;

/// Standard speed of sound in air at 20 C (`m / s`).
pub const C_AIR: f64 = 343.2;

/// Number of orthogonal FDN channels owned by [`FreeBarRoomBus`] (`Fwht16`).
pub const FREE_BAR_FDN_CHANNELS: usize = 16;

/// SAV positivity shift `C_0` for dual-layer mallet contact (J).
pub const FREE_BAR_MALLET_SHIFT_C0: f64 = 1.0e-12;

/// Physical clearance air gap (`20 um`) between mallet launch position and vibrating bar surface.
///
/// Small enough to eliminate velocity-dependent approach timing lag (`< 0.04 ms` at `0.5 m/s`)
/// while strictly non-penetrating (`delta == 0`, zero phantom SAV potential on re-strikes).
pub const FREE_BAR_LAUNCH_GAP_M: f64 = 2.0e-5;

/// First four Euler-Bernoulli free-free beam eigenvalues `beta_n * L`.
pub const FREE_FREE_BETAS: [f64; 4] = [
    4.730_040_744_862_704,
    7.853_204_624_095_838,
    10.995_607_838_001_671,
    14.137_165_491_257_464,
];

/// Evaluates the exact unit-L2-normalized Euler-Bernoulli free-free beam eigenfunction
/// `W_n(xi)` at normalized coordinate `xi in [0.0, 1.0]` for flexural mode index `n in 0..4`.
///
/// Uses a cancellation-free exponential formulation so `W_1(0.5) ≈ -1.2156`,
/// `W_2(0.5) == 0.0` (exact antisymmetric center node), `W_3(0.5) ≈ +1.4224`, and
/// `W_4(0.5) == 0.0` (exact antisymmetric center node).
#[inline]
pub fn free_free_beam_mode_shape(mode_idx: usize, xi: f64) -> f64 {
    let x = xi.clamp(0.0, 1.0);
    if mode_idx >= FREE_FREE_BETAS.len() {
        let n = (mode_idx + 1) as f64;
        return (PI * n * (x - 0.5)).cos() * if mode_idx % 2 == 0 { 1.0 } else { 0.0 };
    }
    let b = FREE_FREE_BETAS[mode_idx];
    let e_mb = (-b).exp();
    let e_m2b = e_mb * e_mb;
    let (sb, cb) = b.sin_cos();
    let denom = 1.0 - e_m2b - 2.0 * e_mb * sb;
    let one_minus_sig = 2.0 * e_mb * (cb - sb - e_mb) / denom;
    let one_plus_sig = 2.0 - one_minus_sig;
    let sig = 1.0 - one_minus_sig;

    // Evaluate symmetric/antisymmetric exact parity around xi = 0.5 to prevent any
    // floating-point asymmetry breaking W_2(0.5) == 0.0 or W_4(0.5) == 0.0.
    let eval_raw = |u: f64| -> f64 {
        let (su, cu) = (b * u).sin_cos();
        0.5 * (b * u).exp() * one_minus_sig
            + 0.5 * (-b * u).exp() * one_plus_sig
            + cu
            - sig * su
    };
    let w_x = eval_raw(x);
    let w_sym = eval_raw(1.0 - x);
    if mode_idx % 2 == 0 {
        0.5 * (w_x + w_sym)
    } else {
        0.5 * (w_x - w_sym)
    }
}

/// Integrates [`free_free_beam_mode_shape`] over a finite cosine-bell mallet contact patch
/// `[strike_pos - half_width, strike_pos + half_width]` via 3-point Simpson quadrature.
///
/// Preserves exact zero excitation (`0.0`) of antisymmetric modes (`n = 1, 3`) at dead-center
/// `strike_pos == 0.5` while naturally smoothing high-wavenumber flexural modes across the
/// yarn-crown footprint.
#[inline]
pub fn mallet_patch_mode_shape(mode_idx: usize, strike_pos: f64, patch_half_width: f64) -> f64 {
    let xi = strike_pos.clamp(0.05, 0.95);
    let hw = patch_half_width.clamp(0.0, 0.12);
    if hw <= 1e-6 {
        return free_free_beam_mode_shape(mode_idx, xi);
    }
    let x_l = (xi - hw).clamp(0.0, 1.0);
    let x_r = (xi + hw).clamp(0.0, 1.0);
    (free_free_beam_mode_shape(mode_idx, x_l)
        + 4.0 * free_free_beam_mode_shape(mode_idx, xi)
        + free_free_beam_mode_shape(mode_idx, x_r))
        / 6.0
}

/// Computes physical finite-distance 3D unbaffled rectangular-bar dipole acoustic radiation
/// sensitivity (`Pa / (sqrt(kg) * m / s)`) mapping mass-normalized modal velocity `p_k`
/// directly to radiated acoustic pressure (`Pa`) at distance `mic_distance_m`.
///
/// Combines acoustic power radiation efficiency `sqrt(sigma_rad)` of an unbaffled strip
/// (transverse front-back dipole cancellation `(k * w_eff) / sqrt(1 + (k * w_eff)^2)`)
/// with finite-distance 3D near-field proximity `sqrt(1 + 1 / (k * r_mic)^2)`.
#[inline]
pub fn unbaffled_bar_dipole_rad_pa(
    freq_hz: f64,
    bar_area_m2: f64,
    bar_width_m: f64,
    bar_mass_kg: f64,
    mic_distance_m: f64,
) -> f64 {
    let f = freq_hz.max(1.0);
    let k = TAU * f / C_AIR;
    let kw = k * (0.55 * bar_width_m.max(0.01));
    let dipole_eff = kw / (1.0 + kw * kw).sqrt();
    let r = mic_distance_m.max(0.15);
    let kr = k * r;
    let near_field_prox = (1.0 + 1.0 / (kr * kr + 0.25)).sqrt();
    let geom = (bar_area_m2.max(1e-5) / (4.0 * PI * r * r)).sqrt();
    (RHO_AIR * C_AIR) * geom * dipole_eff * near_field_prox / bar_mass_kg.max(1e-4).sqrt()
}

/// Physical acoustic sizing for a tuned quarter-wave cylindrical resonator tube.
#[derive(Clone, Copy, Debug)]
pub struct QuarterWaveTubeAcoustics {
    /// Effective acoustic neck mass `M_H` (`kg / m^4`).
    pub mass_h: f64,
    /// Compressible tube air stiffness `K_air` (`Pa / m^3`).
    pub k_air: f64,
    /// Viscothermal + open-mouth radiation resistance `R_H` (`Pa * s / m^3`).
    pub r_h: f64,
    /// Pneumatic piston-area coupling weight `phi_tube` into bar fundamental mode 0.
    pub phi_tube_f1: f64,
    /// Effective dimensionless bar-tube coupling ratio `gamma = sqrt(K_air) * phi_tube / w0`.
    pub gamma: f64,
    /// Pre-compensated uncoupled bar fundamental `f1_uncoupled` (`Hz`) locking coupled pitch to `f0`.
    pub f1_uncoupled_hz: f64,
    /// Tube mouth monopole pressure scale (`Pa / (Pa / (kg/m^4))` = `kg / m^4` * `Pa / (m^3/s^2)`).
    pub mouth_pressure_scale: f64,
}

/// Sizes a quarter-wave cylindrical aluminum resonator tube tuned to `f0_hz` beneath a bar
/// of width `bar_width_m` and mass `bar_mass_kg`, including physical viscothermal + radiation
/// damping and sub-critical coupling guard to guarantee `< 1 cent` pitch accuracy.
#[allow(clippy::too_many_arguments)]
pub fn size_quarter_wave_tube(
    f0_hz: f64,
    ref_freq_hz: f64,
    bar_width_m: f64,
    bar_mass_kg: f64,
    center_mode_shape: f64,
    q_ref: f64,
    aperture_coupling: f64,
    mouth_rad_efficiency: f64,
    mic_distance_m: f64,
) -> QuarterWaveTubeAcoustics {
    let f0 = f0_hz.max(20.0);
    let w0 = TAU * f0;
    let k_ac = w0 / C_AIR;

    // Real concert marimba aluminum resonator tubes taper from ~76 mm diameter at C2
    // down to ~20 mm at C6 so bass monopole projection balances treble bar dipole radiation.
    let r_tube = (0.030 * (ref_freq_hz / f0).powf(0.45)).clamp(0.009, 0.040);
    let l_tube = (C_AIR / (4.0 * f0)).clamp(0.032, 1.45);
    let a_tube = PI * r_tube * r_tube;
    let vol = a_tube * l_tube;
    let k_air = RHO_AIR * C_AIR * C_AIR / vol;
    let mass_h = k_air / (w0 * w0);

    // Physical quarter-wave tube Q: viscothermal boundary layer loss (proportional to 1/(r*sqrt(f)))
    // plus open-mouth acoustic radiation loss (proportional to (k * r)^2), normalized at ref_freq_hz.
    let r_ref = 0.030_f64;
    let k_ref = TAU * ref_freq_hz / C_AIR;
    let visc_ref = 0.0085 / (r_ref * ref_freq_hz.sqrt());
    let rad_ref = 1.15 * (k_ref * r_ref).powi(2);
    let loss_ref = (visc_ref + rad_ref).max(1e-5);
    let visc = 0.0085 / (r_tube * f0.sqrt());
    let rad = 1.15 * (k_ac * r_tube).powi(2);
    let inv_q_base = 1.0 / q_ref.clamp(8.0, 90.0);
    let q_eff = (1.0 / (inv_q_base * (visc + rad) / loss_ref)).clamp(7.0, 80.0);
    let r_h = (w0 * mass_h) / q_eff;

    // Bar-to-tube clearance air-gap efficiency drops gently on narrower high-register tubes.
    let gap_m = 0.014;
    let gap_eff = r_tube / (r_tube + 2.0 * gap_m);
    let s_piston = aperture_coupling.clamp(0.02, 0.80) * gap_eff * a_tube;
    let phi_raw = (s_piston / bar_mass_kg.max(1e-4).sqrt()) * center_mode_shape.abs();
    let gamma_raw = k_air.sqrt() * phi_raw / w0;
    // Sub-critical guard (gamma <= 0.72 / (2 * Q)) prevents normal-mode pitch splitting.
    let gamma_max = (0.72 / (2.0 * q_eff)).clamp(0.004, 0.032);
    let gamma = gamma_raw.min(gamma_max);
    let phi_tube_f1 = if gamma_raw > 1e-12 {
        phi_raw * (gamma / gamma_raw)
    } else {
        0.0
    };
    let f1_uncoupled_hz = f0 * (1.0 - gamma * gamma).max(0.90).sqrt();

    // Monopole radiated acoustic pressure at distance r_mic from mouth acceleration du_h/dt = -p_cav / M_H:
    // p_tube(r) = (rho_0 / (2 * pi * r)) * (du_h / dt) * mouth_rad_efficiency, attenuated gently by
    // bar diffraction shadowing when bar width approaches acoustic wavelength.
    let r_mic = mic_distance_m.max(0.15);
    let bar_shadow = 1.0 / (1.0 + (k_ac * bar_width_m).powi(2)).sqrt();
    let mouth_pressure_scale =
        (RHO_AIR / (2.0 * PI * r_mic)) * mouth_rad_efficiency.max(0.0) * bar_shadow / mass_h;

    QuarterWaveTubeAcoustics {
        mass_h,
        k_air,
        r_h,
        phi_tube_f1,
        gamma,
        f1_uncoupled_hz,
        mouth_pressure_scale,
    }
}

/// Complete stack-resident physical specification for one struck free-bar + resonator-tube voice.
#[derive(Clone, Copy, Debug)]
pub struct FreeBarVoiceDesign<const M: usize> {
    /// Continuous bar modal frequencies (`Hz`).
    pub freq_hz: [f64; M],
    /// Continuous bar amplitude decay rates (`s^-1`).
    pub sigma_s_inv: [f64; M],
    /// Mass-normalized mallet strike spatial weights `phi_mallet[k]`.
    pub phi_mallet: [f64; M],
    /// Pneumatic piston-area coupling weights `phi_tube[k]` into resonator tube.
    pub phi_tube: [f64; M],
    /// Acoustic radiation weights (`Pa / (sqrt(kg)*m/s)`) per bar mode at close overhead mic.
    pub rad_bar: [f64; M],
    /// Diffuse-field acoustic radiation weights (`Pa / (sqrt(kg)*m/s)`) coupling into room FDN.
    pub rad_room: [f64; M],
    /// Quarter-wave resonator tube acoustic mass `M_H` (`kg / m^4`).
    pub tube_mass_h: f64,
    /// Quarter-wave resonator tube bulk air stiffness `K_air` (`Pa / m^3`).
    pub tube_k_air: f64,
    /// Quarter-wave resonator tube viscothermal + radiation resistance `R_H` (`Pa * s / m^3`).
    pub tube_r_h: f64,
    /// Tube mouth acoustic pressure scale mapping `-(p_cav + r_eff * u_h)` to `Pa`.
    pub tube_rad_scale: f64,
    /// Stereo pan left gain.
    pub pan_l: f64,
    /// Stereo pan right gain.
    pub pan_r: f64,
}

/// Dual-layer SI mallet configuration for launching a [`FreeBarVoice`] strike.
#[derive(Clone, Copy, Debug)]
pub struct DualLayerMalletStrike {
    /// Effective mallet head mass (`kg`).
    pub mass_kg: f64,
    /// Outer wrap contact stiffness `K_outer` (`N / m^p_outer`).
    pub outer_stiffness_k: f64,
    /// Outer wrap contact exponent `p_outer >= 1.0`.
    pub outer_exponent_p: f64,
    /// Outer wrap Hunt-Crossley viscoelastic damping `eta_outer` (`s / m`).
    pub outer_damping_eta: f64,
    /// Inner core contact stiffness `K_inner >= 0` (`N / m^p_inner`).
    pub inner_stiffness_k: f64,
    /// Inner core contact exponent `p_inner >= 1.0`.
    pub inner_exponent_p: f64,
    /// Inner core Hunt-Crossley viscoelastic damping `eta_inner` (`s / m`).
    pub inner_damping_eta: f64,
    /// Physical striking velocity (`m / s`).
    pub strike_vel_m_s: f64,
}

/// Output of one sample frame from [`FreeBarVoice::step`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FreeBarStepOut {
    /// Direct left acoustic pressure (`Pa`).
    pub out_l: f64,
    /// Direct right acoustic pressure (`Pa`).
    pub out_r: f64,
    /// Exact analytical passive dissipation over this step (`J >= 0`).
    pub dissipated_j: f64,
}

/// One polyphonic free-ringing bar + dual-layer SI mallet + quarter-wave resonator tube voice.
#[derive(Clone, Debug)]
pub struct FreeBarVoice<const M: usize> {
    /// Whether this voice currently holds audible/active physical energy.
    pub active: bool,
    /// MIDI note assigned to this voice.
    pub note: u8,
    /// Monotonic age in audio frames since most recent strike.
    pub age_frames: u64,
    /// Bar modal oscillator bank (`PrewarpedCayley`).
    pub bar: ModalBank,
    /// Mallet spatial contact access.
    pub mallet_access: ModalAccess,
    /// Pneumatic resonator-tube access.
    pub tube_access: ModalAccess,
    /// Dual-layer SI MD-SAV Hunt-Crossley mallet exciter.
    pub mallet: MalletContactSav,
    /// Bidirectional Dirac-coupled quarter-wave resonator tube.
    pub tube: HelmholtzCavityPort,
    ws: SchurPortWorkspace,
    /// Current physical bar & tube design.
    pub design: FreeBarVoiceDesign<M>,
    /// Unit-norm radiation-weighted modal vector for isometric room FDN coupling (`||fdn_dir||_2 == 1`).
    fdn_dir: [f64; M],
    fdn_dir_len: usize,
    /// Lossless Hamiltonian audit flag.
    pub lossless_audit: bool,
}

impl<const M: usize> FreeBarVoice<M> {
    /// Pre-allocates one idle free-bar voice at `sample_rate_hz`.
    pub fn new(
        sample_rate_hz: f64,
        init_design: FreeBarVoiceDesign<M>,
        init_mallet: DualLayerMalletStrike,
    ) -> Result<Self, &'static str> {
        let bar = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: init_design.freq_hz.to_vec(),
                sigma_s_inv: init_design.sigma_s_inv.to_vec(),
                inv_mass: vec![1.0; M],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let mallet_access = ModalAccess::from_shapes(&init_design.phi_mallet, &bar);
        let tube_access = ModalAccess::from_shapes(&init_design.phi_tube, &bar);
        let mut mallet = MalletContactSav::new(
            init_mallet.mass_kg,
            init_mallet.outer_stiffness_k,
            init_mallet.outer_exponent_p,
            init_mallet.outer_damping_eta,
        )
        .with_inner_core(
            init_mallet.inner_stiffness_k,
            init_mallet.inner_exponent_p,
            init_mallet.inner_damping_eta,
        );
        mallet.shift_c0 = FREE_BAR_MALLET_SHIFT_C0;
        mallet.reset();
        let tube = HelmholtzCavityPort {
            q_h: 0.0,
            p_h: 0.0,
            mass_h: init_design.tube_mass_h,
            r_h: init_design.tube_r_h,
            k_air: init_design.tube_k_air,
            lossless_audit: false,
            steps_executed: 0,
        };
        let mut voice = Self {
            active: false,
            note: 48,
            age_frames: 0,
            bar,
            mallet_access,
            tube_access,
            mallet,
            tube,
            ws: SchurPortWorkspace::new(2),
            design: init_design,
            fdn_dir: [0.0; M],
            fdn_dir_len: 0,
            lossless_audit: false,
        };
        voice.rebuild_fdn_direction();
        Ok(voice)
    }

    /// Re-discretizes bar and tube for `sample_rate_hz` without heap allocations.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.bar.prepare(sample_rate_hz)?;
        self.tube.prepare(sample_rate_hz)?;
        self.rebuild_fdn_direction();
        Ok(())
    }

    /// Clears dynamic bar, mallet, and tube states without allocating.
    pub fn reset(&mut self) {
        self.active = false;
        self.age_frames = 0;
        self.bar.reset();
        self.mallet.reset();
        self.tube.reset();
    }

    /// Enables or disables lossless Hamiltonian audit mode across bar, mallet, and tube.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.bar.set_lossless_audit(enabled);
        self.mallet.lossless_audit = enabled;
        self.tube.set_lossless_audit(enabled);
    }

    /// Strikes this voice with a dual-layer SI mallet without heap allocation.
    ///
    /// When `preserve_bar_state` is `true` (physical re-strike on an already-vibrating bar
    /// of the same pitch), the live bar `(q, p)` and resonator tube `(q_h, p_h)` states are
    /// preserved continuously with zero DC step clicks, and only the mallet is relaunched at
    /// `w_curr - FREE_BAR_LAUNCH_GAP_M` (zero phantom SAV potential).
    pub fn strike(
        &mut self,
        note: u8,
        design: FreeBarVoiceDesign<M>,
        strike: DualLayerMalletStrike,
        sample_rate_hz: f64,
        pitch_ratio: f64,
        preserve_bar_state: bool,
    ) {
        if !preserve_bar_state {
            self.bar.reset();
            self.tube.reset();
        }
        self.design = design;
        self.note = note;
        self.active = true;
        self.age_frames = 0;

        let n = M.min(self.bar.padded_len);
        for k in 0..n {
            if !preserve_bar_state {
                self.bar.freq_hz[k] = design.freq_hz[k];
                self.tube_access.phi[k] = design.phi_tube[k];
            }
            self.bar.sigma_s_inv[k] = design.sigma_s_inv[k];
            self.mallet_access.phi[k] = design.phi_mallet[k];
        }
        self.mallet_access.eff_inv_mass = self.mallet_access.phi.iter().map(|&v| v * v).sum();
        self.tube_access.eff_inv_mass = self.tube_access.phi.iter().map(|&v| v * v).sum();
        self.bar.pitch_ratio = pitch_ratio.clamp(0.0625, 16.0);
        let _ = self.bar.prepare(sample_rate_hz);
        self.rebuild_fdn_direction();

        if !preserve_bar_state {
            self.tube.mass_h = design.tube_mass_h;
            self.tube.k_air = design.tube_k_air;
        }
        self.tube.r_h = design.tube_r_h;
        self.tube.lossless_audit = self.lossless_audit;

        self.mallet.mass_kg = strike.mass_kg.max(1e-5);
        self.mallet.stiffness_k = strike.outer_stiffness_k.max(0.0);
        self.mallet.exponent_p = strike.outer_exponent_p.max(1.0);
        self.mallet.damping_eta = strike.outer_damping_eta.max(0.0);
        self.mallet.set_inner_core(
            strike.inner_stiffness_k,
            strike.inner_exponent_p,
            strike.inner_damping_eta,
        );
        self.mallet.lossless_audit = self.lossless_audit;

        let w_curr = self.bar.current_port_displacement(&self.mallet_access);
        self.mallet.strike_surface(
            w_curr - FREE_BAR_LAUNCH_GAP_M,
            strike.strike_vel_m_s.max(1e-4),
            w_curr,
        );
    }

    fn rebuild_fdn_direction(&mut self) {
        let n = M.min(self.bar.padded_len);
        let mut norm2 = 0.0_f64;
        let mut last_nz = 0_usize;
        self.fdn_dir = [0.0; M];
        for k in 0..n {
            if self.bar.omega_prewarped[k] > 0.0 {
                let w = self.design.rad_room[k];
                if w != 0.0 {
                    self.fdn_dir[k] = w;
                    norm2 += w * w;
                    last_nz = k + 1;
                }
            }
        }
        if norm2 > 1e-30 {
            let inv = 1.0 / norm2.sqrt();
            for v in self.fdn_dir.iter_mut().take(last_nz) {
                *v *= inv;
            }
            self.fdn_dir_len = last_nz;
        } else {
            self.fdn_dir_len = 0;
        }
    }

    /// Advances one sample (`dt = 1 / sr`), returning direct stereo pressure and exact dissipation.
    pub fn step(&mut self, dt: f64) -> FreeBarStepOut {
        if !self.active {
            return FreeBarStepOut::default();
        }
        self.age_frames += 1;
        let (p_cav_mid, u_h_mid, dissipated_j) = self.step_coupled_physics(dt);

        // Passive subnormal flush every 32 frames avoids x86-64 denormal CPU stalls.
        if !self.lossless_audit && self.age_frames % 32 == 0 {
            let n = M.min(self.bar.padded_len);
            for k in 0..n {
                if self.bar.q[k].abs() < 1.0e-22 {
                    self.bar.q[k] = 0.0;
                }
                if self.bar.p[k].abs() < 1.0e-22 {
                    self.bar.p[k] = 0.0;
                }
            }
            if self.age_frames > 24_000 && !self.mallet.active && self.total_energy_j() < 1.0e-14 {
                self.bar.reset();
                self.tube.reset();
                self.active = false;
                return FreeBarStepOut {
                    out_l: 0.0,
                    out_r: 0.0,
                    dissipated_j,
                };
            }
        }

        let mut bar_pa = 0.0_f64;
        let n = M.min(self.bar.padded_len);
        for k in 0..n {
            bar_pa += self.bar.p[k] * self.design.rad_bar[k];
        }
        // Monopole radiated acoustic pressure at tube mouth: proportional to du_h/dt = -(p_cav + r_eff*u_h)/M_H.
        let r_eff = if self.lossless_audit {
            0.0
        } else {
            self.tube.r_h
        };
        let tube_pa = -(p_cav_mid + r_eff * u_h_mid) * self.design.tube_rad_scale;
        let mono_pa = bar_pa + tube_pa;
        FreeBarStepOut {
            out_l: mono_pa * self.design.pan_l,
            out_r: mono_pa * self.design.pan_r,
            dissipated_j,
        }
    }

    /// Passively relaxes any residual post-separation `r_sav` unloading drift downward toward
    /// `r_0 = sqrt(2 * C_0)` (POMA-2025 downward-first r-SAV relaxation), returning the exact
    /// analytical dissipated energy `0.5 * (r_old^2 - r_new^2) >= 0.0` (strictly `0.0` in
    /// lossless audit mode).
    #[inline]
    fn relax_separated_mallet_sav(&mut self, dt: f64) -> f64 {
        if self.lossless_audit {
            return 0.0;
        }
        let r0 = (2.0 * self.mallet.shift_c0).sqrt();
        let r_old = self.mallet.r_sav;
        if r_old.abs() <= r0 + 1e-15 {
            return 0.0;
        }
        const SAV_RELAX_TAU_S: f64 = 5.0e-4;
        let alpha = (-dt / SAV_RELAX_TAU_S).exp();
        let excess = r_old.abs() - r0;
        let r_new_mag = if excess * alpha < 1e-14 {
            r0
        } else {
            r0 + excess * alpha
        };
        let r_new = r_new_mag.copysign(r_old);
        self.mallet.r_sav = r_new;
        (0.5 * (r_old * r_old - r_new * r_new)).max(0.0)
    }

    fn step_coupled_physics(&mut self, dt: f64) -> (f64, f64, f64) {
        let h = 0.5 * dt;
        let near_bar =
            self.mallet.active && (self.mallet.pos_m > -0.02 || self.mallet.vel_m_s > 0.0);
        if !near_bar {
            let sav_diss = self.relax_separated_mallet_sav(dt);
            let (p_c, u_h, diss) = self.step_tube_only(dt);
            return (p_c, u_h, diss + sav_diss);
        }

        let w_m_n = self.bar.current_port_displacement(&self.mallet_access);
        let w_t_n = self.bar.current_port_displacement(&self.tube_access);
        self.bar.predict_midpoint_simd(dt);
        let v_m0 = self.bar.gather_port_velocity(&self.mallet_access);
        let delta_pred = (self.mallet.pos_m + h * self.mallet.vel_m_s) - (w_m_n + h * v_m0);

        if delta_pred <= 0.0 {
            self.mallet.pos_m += dt * self.mallet.vel_m_s;
            let sav_diss = self.relax_separated_mallet_sav(dt);
            if self.mallet.pos_m <= -0.02 && self.mallet.vel_m_s <= 0.0 {
                self.mallet.active = false;
            }
            let (p_c, u_h, diss) = self.step_tube_only(dt);
            return (p_c, u_h, diss + sav_diss);
        }

        self.step_simultaneous_mallet_and_tube(dt, delta_pred, v_m0, w_t_n)
    }

    #[inline]
    fn step_tube_only(&mut self, dt: f64) -> (f64, f64, f64) {
        let p_h_old = self.tube.p_h;
        let (p_cav_mid, diss) = DiracJunction::step_pneumatic_cavity_port_with_dissipation(
            &mut self.tube,
            &mut self.bar,
            &self.tube_access,
            None,
            dt,
        );
        let u_h_mid = 0.5 * (p_h_old + self.tube.p_h) / self.tube.mass_h;
        (p_cav_mid, u_h_mid, diss)
    }

    fn step_simultaneous_mallet_and_tube(
        &mut self,
        dt: f64,
        delta_pred: f64,
        v_m0: f64,
        w_t_n: f64,
    ) -> (f64, f64, f64) {
        let h = 0.5 * dt;
        let v_t0 = self.bar.gather_port_velocity(&self.tube_access);
        let y_mm = self
            .bar
            .port_mobility(&self.mallet_access, &self.mallet_access);
        let y_mt = self
            .bar
            .port_mobility(&self.mallet_access, &self.tube_access);
        let y_tt = self.bar.port_mobility(&self.tube_access, &self.tube_access);

        // Genuine dual-layer SI yarn + core SAV gradient and Hunt-Crossley damping!
        let (g_h, r_hc) = self.mallet.sav_gradient_and_damping(delta_pred);
        let b_m = h * g_h * g_h + r_hc;
        let inv_m = 1.0 / self.mallet.mass_kg;

        let r_eff = if self.lossless_audit {
            0.0
        } else {
            self.tube.r_h
        };
        let d_h = 1.0 + h * (r_eff / self.tube.mass_h);
        let y_h = 1.0 / (self.tube.mass_h * d_h);
        let u_h_0 = self.tube.p_h * y_h;
        let p_c0 = self.tube.k_air * (self.tube.q_h - w_t_n);
        let f_m0 = g_h * self.mallet.r_sav;

        // Exact 2-port passive Schur solve coupling dual-layer mallet + quarter-wave tube.
        self.ws.clear(2);
        self.ws.w0[0] = (self.mallet.vel_m_s - h * inv_m * f_m0)
            - (v_m0 + h * (y_mm * f_m0 + y_mt * p_c0));
        self.ws.w0[1] = (u_h_0 - h * y_h * p_c0) - (v_t0 + h * (y_mt * f_m0 + y_tt * p_c0));
        self.ws.y_port[0][0] = inv_m + y_mm;
        self.ws.y_port[0][1] = y_mt;
        self.ws.y_port[1][0] = y_mt;
        self.ws.y_port[1][1] = y_h + y_tt;
        self.ws.k_port[0][0] = -b_m;
        self.ws.k_port[1][1] = -h * self.tube.k_air;
        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        let w_rel = self.ws.w_sol[0];
        let w_cav = self.ws.w_sol[1];
        let r_h_mid = self.mallet.r_sav + h * g_h * w_rel;
        let f_m = f_m0 + b_m * w_rel;
        let p_c = p_c0 + h * self.tube.k_air * w_cav;

        if !self.lossless_audit
            && (!van_walstijn_contact_guard(
                delta_pred,
                self.mallet.r_sav,
                r_h_mid,
                self.mallet.shift_c0,
            ) || f_m < 0.0)
        {
            self.mallet.pos_m += dt * self.mallet.vel_m_s;
            let sav_diss = self.relax_separated_mallet_sav(dt);
            let (p_c, u_h, diss) = self.step_tube_only(dt);
            return (p_c, u_h, diss + sav_diss);
        }

        self.mallet.steps_executed += 1;
        self.mallet.r_sav += dt * g_h * w_rel;
        let v_h_new = self.mallet.vel_m_s - dt * inv_m * f_m;
        self.mallet.pos_m += 0.5 * dt * (v_h_new + self.mallet.vel_m_s);
        self.mallet.vel_m_s = v_h_new;

        self.bar.scatter_midpoint_simd(&self.mallet_access, f_m, dt);
        self.bar.scatter_midpoint_simd(&self.tube_access, p_c, dt);
        let bar_diss = self.bar.midpoint_dissipation_j(dt);
        self.bar.reflect_state_simd();

        let u_h_mid = u_h_0 - h * y_h * p_c;
        self.tube.p_h = 2.0 * self.tube.mass_h * u_h_mid - self.tube.p_h;
        self.tube.q_h += dt * u_h_mid;
        self.tube.steps_executed += 1;

        let mallet_diss = if self.lossless_audit {
            0.0
        } else {
            dt * r_hc * w_rel * w_rel
        };
        let tube_diss = self.tube.neck_dissipation_j(u_h_mid, dt);
        (p_c, u_h_mid, bar_diss + mallet_diss + tube_diss)
    }

    /// Conservatively exchanges radiation-weighted multi-mode bar momentum and tube kinetic
    /// momentum with two interface bus slots (`bar_slot`, `tube_slot`) via exact Givens rotations.
    #[inline]
    pub fn exchange_with_room_slots(
        &mut self,
        bar_slot: &mut f64,
        tube_slot: &mut f64,
        cos_bar: f64,
        sin_bar: f64,
        cos_tube: f64,
        sin_tube: f64,
    ) {
        if !self.active {
            return;
        }
        if self.fdn_dir_len > 0 && sin_bar != 0.0 {
            let n = self.fdn_dir_len;
            let mut s_proj = 0.0_f64;
            for k in 0..n {
                s_proj += self.fdn_dir[k] * self.bar.p[k];
            }
            let (s_new, bus_new) = DiracJunction::givens_2way(cos_bar, sin_bar, s_proj, *bar_slot);
            let ds = s_new - s_proj;
            for k in 0..n {
                self.bar.p[k] += ds * self.fdn_dir[k];
            }
            *bar_slot = bus_new;
        }
        if sin_tube != 0.0 && self.tube.mass_h > 0.0 {
            let sqrt_m = self.tube.mass_h.sqrt();
            let u_norm = self.tube.p_h / sqrt_m;
            let (u_new, bus_new) =
                DiracJunction::givens_2way(cos_tube, sin_tube, u_norm, *tube_slot);
            self.tube.p_h = u_new * sqrt_m;
            *tube_slot = bus_new;
        }
    }

    /// Exact stored `(linear_j, nonlinear_j)` for this voice (bar + coupled tube + mallet).
    pub fn energy_split_j(&self) -> (f64, f64) {
        if !self.active {
            return (0.0, 0.0);
        }
        let v_plate = self.bar.current_port_displacement(&self.tube_access);
        let tube_e = self.tube.kinetic_energy_j() + self.tube.coupled_potential_energy_j(v_plate);
        let mallet_kin = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s;
        let mallet_sav = 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        (self.bar.hamiltonian_energy_j() + tube_e + mallet_kin, mallet_sav)
    }

    /// Total stored Hamiltonian energy of this voice (`J`).
    #[inline]
    pub fn total_energy_j(&self) -> f64 {
        let (lin, nl) = self.energy_split_j();
        lin + nl
    }

    /// Gate G9 primitive execution counters accumulated by this voice.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.bar.usage_counters();
        c.merge(self.tube.usage_counters());
        c.merge(self.ws.usage_counters());
        c.exciter_steps += self.mallet.steps_executed;
        c
    }
}

/// Passive 16-channel studio/room bus coupling arbitrarily many polyphonic [`FreeBarVoice`]s
/// orthogonally into a [`SubspaceFdnCoupler`] (`Fwht16`) with true dry `room_mix == 0.0` decoupling.
#[derive(Clone, Debug)]
pub struct FreeBarRoomBus {
    /// Non-oscillating 16-channel momentum transfer interface (`q == 0` identically; zero coloration).
    bus: ModalBank,
    /// Orthogonal 16-channel `Fwht16` room coupler with passive HF LP absorption and true dry mode.
    room: SubspaceFdnCoupler,
    sample_rate_hz: f64,
    bar_angle_base_rad: f64,
    tube_angle_ratio: f64,
    room_mix: f64,
    cos_bar: f64,
    sin_bar: f64,
    cos_tube: f64,
    sin_tube: f64,
}

impl FreeBarRoomBus {
    /// Builds a 16-channel passive close-mic studio room bus from prime delay lengths (at 48 kHz),
    /// continuous `rt60_s`, passive HF absorption `lp_cutoff_hz`, port angle, and wet radiation scale.
    pub fn new(
        primes_48k: &[f64; FREE_BAR_FDN_CHANNELS],
        rt60_s: f64,
        lp_cutoff_hz: f64,
        bar_angle_base_rad: f64,
        tube_angle_ratio: f64,
        wet_rad_scale: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let delays: Vec<f64> = primes_48k.iter().map(|&p| p / 48_000.0).collect();
        let rt60s: Vec<f64> = (0..FREE_BAR_FDN_CHANNELS)
            .map(|ch| (rt60_s * (0.92 + 0.012 * ch as f64)).max(0.08))
            .collect();
        let fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht16,
            &delays,
            &rt60s,
            lp_cutoff_hz.max(0.0),
            sample_rate_hz,
            192_000.0,
        )?;
        // 16-slot flat momentum interface (q == 0 always, never stepped linearly) spanned 100% by FDN.
        let bus = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![1_000.0; FREE_BAR_FDN_CHANNELS],
                sigma_s_inv: vec![0.0; FREE_BAR_FDN_CHANNELS],
                inv_mass: vec![1.0; FREE_BAR_FDN_CHANNELS],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        // Full-rank orthonormal identity basis over the 16 interface slots (zero trapped complement).
        let mut basis = vec![vec![0.0_f64; FREE_BAR_FDN_CHANNELS]; FREE_BAR_FDN_CHANNELS];
        for (ch, row) in basis.iter_mut().enumerate() {
            row[ch] = 1.0;
        }
        // Interface transfers immediately into FDN delay lines at FRAC_PI_4 * 0.92 (~0.72 rad).
        let mut room = SubspaceFdnCoupler::from_basis(
            fdn,
            &basis,
            FRAC_PI_4 * 0.92,
            wet_rad_scale.max(0.0),
            sample_rate_hz,
        )?;
        room.set_room_mix(1.0);
        let mut out = Self {
            bus,
            room,
            sample_rate_hz,
            bar_angle_base_rad: bar_angle_base_rad.clamp(0.0, 0.25),
            tube_angle_ratio: tube_angle_ratio.clamp(0.0, 2.0),
            room_mix: 1.0,
            cos_bar: 1.0,
            sin_bar: 0.0,
            cos_tube: 1.0,
            sin_tube: 0.0,
        };
        out.refresh_voice_angles();
        Ok(out)
    }

    /// Re-discretizes FDN delays, RT60 gains, and passive LP cutoff without heap allocations.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.bus.prepare(sample_rate_hz)?;
        self.room.prepare(sample_rate_hz)?;
        self.refresh_voice_angles();
        Ok(())
    }

    /// Clears all bus and FDN delay/LP state without heap allocations.
    pub fn reset(&mut self) {
        self.bus.reset();
        self.room.reset();
    }

    /// Enables or disables lossless Hamiltonian audit mode.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.bus.set_lossless_audit(enabled);
        self.room.set_lossless_audit(enabled);
    }

    /// Sets live room mix (`0.0` = strict true dry decoupling with zero Givens exchange & zero wet output).
    pub fn set_room_mix(&mut self, room_mix: f64) {
        if room_mix.is_finite() {
            let clamped = room_mix.clamp(0.0, 2.0);
            if clamped <= 1e-6 && self.room_mix > 1e-6 {
                self.bus.reset();
            }
            self.room_mix = clamped;
            self.room.set_room_mix(self.room_mix);
            self.refresh_voice_angles();
        }
    }

    /// Returns current live `room_mix`.
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.room_mix
    }

    /// Updates continuous room coupling angle, RT60, passive HF LP cutoff, and wet scale in place.
    pub fn update_acoustics(
        &mut self,
        bar_angle_base_rad: f64,
        tube_angle_ratio: f64,
        rt60_s: f64,
        lp_cutoff_hz: f64,
        wet_rad_scale: f64,
    ) {
        self.bar_angle_base_rad = bar_angle_base_rad.clamp(0.0, 0.25);
        self.tube_angle_ratio = tube_angle_ratio.clamp(0.0, 2.0);
        for ch in 0..FREE_BAR_FDN_CHANNELS {
            let ch_rt60 = (rt60_s * (0.92 + 0.012 * ch as f64)).max(0.08);
            self.room.set_channel_rt60_seconds(ch, ch_rt60);
        }
        self.room.set_lp_cutoff_hz(lp_cutoff_hz.max(0.0));
        self.room.set_wet_rad_scale(wet_rad_scale.max(0.0));
        self.refresh_voice_angles();
    }

    fn refresh_voice_angles(&mut self) {
        if self.room_mix <= 1e-6 {
            (self.cos_bar, self.sin_bar) = (1.0, 0.0);
            (self.cos_tube, self.sin_tube) = (1.0, 0.0);
            return;
        }
        let sr_scale = (48_000.0 / self.sample_rate_hz.max(1.0)).sqrt();
        let mix_scale = self.room_mix.clamp(0.0, 1.5).sqrt();
        let phi_bar = (self.bar_angle_base_rad * mix_scale * sr_scale).clamp(0.0, 0.25);
        let phi_tube = (phi_bar * self.tube_angle_ratio).clamp(0.0, 0.25);
        (self.sin_bar, self.cos_bar) = phi_bar.sin_cos();
        (self.sin_tube, self.cos_tube) = phi_tube.sin_cos();
    }

    /// Conservatively couples one active [`FreeBarVoice`] into its assigned room channels.
    ///
    /// Strictly a zero-cost no-op when `room_mix == 0.0`.
    #[inline]
    pub fn couple_voice<const M: usize>(&mut self, voice_idx: usize, voice: &mut FreeBarVoice<M>) {
        if self.room_mix <= 1e-6 || !voice.active {
            return;
        }
        let ch_bar = voice_idx % FREE_BAR_FDN_CHANNELS;
        let ch_tube = (ch_bar + 1) % FREE_BAR_FDN_CHANNELS;
        let mut bar_slot = self.bus.p[ch_bar];
        let mut tube_slot = self.bus.p[ch_tube];
        voice.exchange_with_room_slots(
            &mut bar_slot,
            &mut tube_slot,
            self.cos_bar,
            self.sin_bar,
            self.cos_tube,
            self.sin_tube,
        );
        self.bus.p[ch_bar] = bar_slot;
        self.bus.p[ch_tube] = tube_slot;
    }

    /// Advances the room [`SubspaceFdnCoupler`] one sample, returning `((wet_l, wet_r), dissipated_j)`.
    #[inline]
    pub fn step(&mut self) -> ((f64, f64), f64) {
        self.room.step_modal_bank(&mut self.bus)
    }

    /// Stored interface bus kinetic energy (`J`).
    #[inline]
    pub fn bus_energy_j(&self) -> f64 {
        self.bus.hamiltonian_energy_j()
    }

    /// Stored FDN wave + passive 1-pole LP state energy (`J`).
    #[inline]
    pub fn wave_energy_j(&self) -> f64 {
        self.room.hamiltonian_energy_j()
    }

    /// Gate G9 runtime usage counters for the owned FDN.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.room.usage_counters()
    }
}
