//! Shared stiff 2-polarization transverse + torsional bowed string built on
//! [`ModalBank`] (`PrewarpedCayley` + `QuarticStretching` SAV) and 3-point
//! guaranteed-passive [`ElastoPlasticBowRibbon`] (Theorem 2), coupled via
//! exact physical bridge-slope (`beta_k * q_k`) Dirac Schur ports.

use super::params::{BowedFamilyProfile, BowedPhysicalParams, BowedStringSpec};
use crate::phs::{
    ElastoPlasticBowRibbon, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization,
    ModalNonlinearity, PassiveSubsystem, PrimitiveUsageCounters,
};
use std::f64::consts::{PI, TAU};

/// Transverse modes in the vertical (bowed) plane per string.
pub const TRANS_MODES: usize = 56;
/// Torsional modes coupled simultaneously to the 3-point bow ribbon.
pub const TORS_MODES: usize = 8;
/// Total modes packed into `bowed_bank` (`56 + 8 = 64`, multiple of `SIMD_PAD = 8`).
pub const BOWED_BANK_MODES: usize = TRANS_MODES + TORS_MODES;
/// Horizontal-polarization transverse modes carrying `QuarticStretching` SAV.
pub const HORIZ_MODES: usize = 16;
/// Finite-width bow ribbon contact points (`3` equal-weight quadrature points).
pub const BOW_RIBBON_PTS: usize = 3;

/// One coupled stiff bowed string shared by [`crate::instruments::chordophones::BowedCello`]
/// and [`crate::instruments::chordophones::ConcertViolin`].
#[derive(Clone, Debug)]
pub struct BowedString {
    /// Static SI string geometry and material specification.
    pub spec: BowedStringSpec,
    /// Linear mass density `mu = rho * pi * r^2` (`kg / m`).
    pub mu_kg_m: f64,
    /// Characteristic transverse wave impedance `Z_0 = sqrt(T_0 * mu)` (`N * s / m`).
    pub z0_n_s_m: f64,
    /// Open-string inharmonicity coefficient `B = pi^2 * E * I / (T_0 * L^2)`.
    pub inharm_b_open: f64,
    /// Currently stopped vibrating length (`m`).
    pub active_length_m: f64,
    /// Currently active MIDI note on this string.
    pub active_midi: u8,
    /// Smoothly tracked fingerboard MIDI pitch for click-free legato shifts.
    pub cur_pitch_midi: f64,
    /// Target fingerboard MIDI pitch.
    pub target_pitch_midi: f64,
    /// Latched bow-bristle intonation compensation (semitones) — held steady across release.
    pub cur_intonation_comp_semi: f64,
    /// Equal-bridge-force string-impedance bow-speed factor `Z_ref / Z_0` (`1.0` at geometric mean).
    pub z_power_comp: f64,
    /// Tension-scaled bristle-stiffening intonation compensation for this string (semitones).
    pub string_intonation_comp_semi: f64,
    /// Normalized note-on velocity in `[0.05, 1.0]` before continuous `CC11` expression scaling.
    pub note_vel_norm: f64,
    /// Dynamic bow-bridge position offset (`beta_dyn`) from SI sounding-point shift.
    pub dyn_beta_delta: f64,
    /// Whether the player's finger is actively holding a note on this string.
    pub held: bool,
    /// Current alternating bow stroke direction (`+1.0` down-bow, `-1.0` up-bow).
    pub bow_dir: f64,
    /// Target signed bow velocity (`m / s`).
    pub target_vel: f64,
    /// Target Schelleng normal bow force (`N`).
    pub target_force: f64,
    /// Smoothed bow velocity (`m / s`).
    pub cur_vel: f64,
    /// Smoothed bow normal force (`N`).
    pub cur_force: f64,
    /// Elapsed note hold duration (`s`) for natural vibrato & bow-grab shaping.
    pub note_age_s: f64,
    /// Time elapsed since last bow reversal (`s`).
    pub turn_age_s: f64,
    /// Time elapsed since `release_bow` (`s`).
    pub release_age_s: f64,
    /// Primary bowed-plane transverse (`0..56`) + torsional (`56..64`) `ModalBank` (2x OS < 64 kHz).
    pub bowed_bank: ModalBank,
    /// Orthogonal horizontal-polarization `ModalBank` with DAFx25 drift-regulated SAV.
    pub horiz_bank: ModalBank,
    /// 3-point finite-width guaranteed-passive Dupont elasto-plastic bow ribbon.
    pub bow: ElastoPlasticBowRibbon,
    /// Pre-allocated 3-point bow surface accesses `(u_v + a_s * theta)` into `bowed_bank`.
    pub bow_accesses: [ModalAccess; BOW_RIBBON_PTS],
    /// Exact open-string vertical bridge-slope weights `beta_k = (-1)^(k+1) sqrt(2T/L) / sqrt(1+Bk^2)`.
    pub bridge_v_beta: Box<[f64]>,
    /// Exact open-string horizontal bridge-slope weights for `horiz_bank`.
    pub bridge_h_beta: Box<[f64]>,
    seed_init: u64,
    sample_rate_hz: f64,
    bow_oversample: usize,
    decay_mod_cached: f64,
    stopped_ratio_cached: f64,
    /// Passive rest-damping multiplier when a string is damped after release.
    rest_damp_mode: u8,
}

impl BowedString {
    /// Constructs a bowed string from `spec`, `profile`, and `params` at `sample_rate_hz`.
    pub fn new(
        spec: BowedStringSpec,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        sample_rate_hz: f64,
        seed_offset: u64,
    ) -> Result<Self, &'static str> {
        let mu_kg_m = spec.density_kg_m3 * PI * spec.radius_m * spec.radius_m;
        let z0_n_s_m = (spec.tension_n * mu_kg_m).sqrt();
        let z0_ref = profile_ref_z0(profile);
        // Equal-bridge-force string-impedance compensation (`F_bridge = 2 Z_0 v_b / beta`):
        // real bowed-string players draw slightly faster bow speeds on lighter upper strings
        // (`E5`) than heavier lower strings (`G3/D4`) so Helmholtz bridge force stays balanced.
        let z_power_comp = (z0_ref / z0_n_s_m.max(1e-6)).clamp(0.72, 1.42);
        let t_ref = profile.strings.iter().map(|s| s.tension_n).sum::<f64>()
            / profile.strings.len().max(1) as f64;
        let string_intonation_comp_semi =
            profile.intonation_comp_semi * (t_ref / spec.tension_n.max(1.0)).clamp(0.70, 1.35);
        let bow_oversample = if sample_rate_hz < 64_000.0 { 2 } else { 1 };
        let (bowed_bank, horiz_bank) =
            build_bowed_string_banks(spec, params, sample_rate_hz, bow_oversample)?;
        let zb = vec![0.0; BOWED_BANK_MODES];
        let bow_accesses =
            core::array::from_fn(|_| ModalAccess::from_normalized(&zb, bowed_bank.padded_len));
        let bridge_v_beta = vec![0.0; bowed_bank.padded_len].into_boxed_slice();
        let bridge_h_beta = vec![0.0; horiz_bank.padded_len].into_boxed_slice();
        let mut bow = ElastoPlasticBowRibbon::new(BOW_RIBBON_PTS);
        bow.weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0];
        bow.refinement_iters = 1; // 2 coupled 10-port Schur passes after 3x3 pre-predictor.
        let seed_init = 0x9E37_79B9_7F4A_7C15 ^ seed_offset.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        bow.asperity_seed = seed_init;
        let open_f = f64::from(spec.open_midi);
        let mut st = Self {
            spec,
            mu_kg_m,
            z0_n_s_m,
            inharm_b_open: 0.0,
            active_length_m: spec.open_length_m,
            active_midi: spec.open_midi,
            cur_pitch_midi: open_f,
            target_pitch_midi: open_f,
            cur_intonation_comp_semi: string_intonation_comp_semi,
            z_power_comp,
            string_intonation_comp_semi,
            note_vel_norm: 0.75,
            dyn_beta_delta: 0.0,
            held: false,
            bow_dir: 1.0,
            target_vel: 0.0,
            target_force: 0.0,
            cur_vel: 0.0,
            cur_force: 0.0,
            note_age_s: 0.0,
            turn_age_s: 1.0,
            release_age_s: 1.0,
            bowed_bank,
            horiz_bank,
            bow,
            bow_accesses,
            bridge_v_beta,
            bridge_h_beta,
            seed_init,
            sample_rate_hz,
            bow_oversample,
            decay_mod_cached: 1.0,
            stopped_ratio_cached: 1.0,
            rest_damp_mode: 0,
        };
        st.apply_params(profile, params, 1.0, 1.0);
        st.tune_open_base(profile, params, 1.0, 1.0, 0.0);
        Ok(st)
    }

    /// Re-discretizes both modal banks and rebuilds Nyquist-masked bow/bridge accesses
    /// for `sample_rate_hz` without allocating.
    pub fn prepare(
        &mut self,
        sample_rate_hz: f64,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
    ) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.bow_oversample = if sample_rate_hz < 64_000.0 { 2 } else { 1 };
        self.bowed_bank
            .prepare(sample_rate_hz * self.bow_oversample as f64)?;
        self.horiz_bank.prepare(sample_rate_hz)?;
        self.rebuild_accesses(profile, params, beta_offset, self.stopped_ratio_cached);
        Ok(())
    }

    /// Active oversampling factor (`2` below 64 kHz, `1` at >= 64 kHz).
    #[inline]
    pub fn oversample(&self) -> usize {
        self.bow_oversample
    }

    /// Resets string modal, SAV, RNG, and bow bristle state without allocating.
    pub fn reset(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        friction_mod: f64,
        inharm_mod: f64,
        decay_mod: f64,
        beta_offset: f64,
    ) {
        self.held = false;
        self.rest_damp_mode = 0;
        self.bow_dir = 1.0;
        self.note_vel_norm = 0.75;
        self.dyn_beta_delta = 0.0;
        self.cur_intonation_comp_semi = self.string_intonation_comp_semi;
        (self.target_vel, self.target_force, self.cur_vel, self.cur_force) = (0.0, 0.0, 0.0, 0.0);
        (self.note_age_s, self.turn_age_s, self.release_age_s) = (0.0, 1.0, 1.0);
        self.active_midi = self.spec.open_midi;
        self.cur_pitch_midi = f64::from(self.spec.open_midi);
        self.target_pitch_midi = f64::from(self.spec.open_midi);
        self.stopped_ratio_cached = 1.0;
        (self.bowed_bank.pitch_ratio, self.horiz_bank.pitch_ratio) = (1.0, 1.0);
        self.bowed_bank.reset();
        self.horiz_bank.reset();
        self.bow.reset();
        (self.bow.bow_force_n, self.bow.bow_vel_m_s) = (0.0, 0.0);
        self.apply_params(profile, params, friction_mod, inharm_mod);
        self.tune_open_base(profile, params, inharm_mod, decay_mod, beta_offset);
    }

    /// Updates thermal elasto-plastic bow tribology, compliant hair, spatial rosin asperity,
    /// and SAV stiffness parameters without heap allocation.
    pub fn apply_params(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        friction_mod: f64,
        inharm_mod: f64,
    ) {
        self.bow.mu_s = (params.bow_mu_static * friction_mod).clamp(0.70, 1.60);
        self.bow.mu_d = (params.bow_mu_dynamic * friction_mod).clamp(0.18, self.bow.mu_s - 0.15);
        self.bow.v_stribeck = params.bow_v_stribeck;
        self.bow.weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0];
        self.bow.sigma_0 = profile.bow_sigma_0;
        self.bow.sigma_1_base = profile.bow_sigma_1;
        self.bow.sigma_2 = profile.bow_sigma_2;
        self.bow.thermal_cap_j_per_k = params.bow_thermal_cap_j_per_k;
        self.bow.thermal_res_k_per_w = params.bow_thermal_res_k_per_w;
        self.bow.thermal_softening_per_k = params.bow_thermal_softening_per_k;
        self.bow.thermal_stribeck_expand = profile.thermal_stribeck_expand;
        self.bow.hair_mass_kg = profile.bow_hair_mass_kg;
        self.bow.hair_stiffness_n_m = params.bow_hair_stiffness_n_m;
        self.bow.hair_damping_kg_s = params.bow_hair_damping_kg_s;
        self.bow.rosin_grain_wavelength_m = params.bow_rosin_grain_wavelength_m;
        self.bow.rosin_asperity_depth = params.bow_rosin_asperity_depth;
        self.bow.rosin_long_coupling = params.bow_rosin_long_coupling;
        self.bow.asperity_seed = self.seed_init;
        if let Some(ModalNonlinearity::QuarticStretching { alpha, .. }) =
            &mut self.horiz_bank.nonlinear
        {
            let area = PI * self.spec.radius_m * self.spec.radius_m;
            let raw = params.string_sav_alpha_scale
                * (self.spec.young_pa * inharm_mod * area)
                / (2.0 * self.spec.open_length_m.max(0.10));
            *alpha = raw.clamp(1.0, 5.0e6);
        }
    }

    /// Builds the open-string stiff modal basis (stopping uses continuous `pitch_ratio`).
    pub fn tune_open_base(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        inharm_mod: f64,
        decay_mod: f64,
        beta_offset: f64,
    ) {
        let f0 = self.spec.open_freq_hz;
        let young = self.spec.young_pa * inharm_mod;
        let ei = young * PI * self.spec.radius_m.powi(4) / 4.0;
        let a_disp = ei / self.mu_kg_m;
        let b_disp = self.spec.tension_n / self.mu_kg_m;
        let w1 = TAU * f0;
        let k2 = 2.0 * w1 * w1 / (b_disp + (b_disp * b_disp + 4.0 * a_disp * w1 * w1).sqrt());
        let len = (PI / k2.sqrt()).clamp(0.10, 0.90);
        self.active_length_m = len;
        self.inharm_b_open = (PI * PI * ei / (self.spec.tension_n * len * len)).max(0.0);
        self.decay_mod_cached = decay_mod;

        for k in 0..TRANS_MODES {
            let n = (k + 1) as f64;
            let wn = (b_disp * (n * PI / len).powi(2) + a_disp * (n * PI / len).powi(4)).sqrt();
            let hz = wn / TAU;
            self.bowed_bank.freq_hz[k] = hz;
            if k < HORIZ_MODES {
                self.horiz_bank.freq_hz[k] = hz * 1.0016;
            }
        }
        for m in 0..TORS_MODES {
            let idx = TRANS_MODES + m;
            let f_tors = ((m + 1) as f64) * self.spec.torsion_speed_ratio * f0;
            self.bowed_bank.freq_hz[idx] = f_tors;
        }
        self.rest_damp_mode = if !self.held && !self.bowed_bank.lossless_audit {
            1
        } else {
            0
        };
        self.stopped_ratio_cached = 1.0;
        self.update_string_sigmas(profile, params, 1.0);
        self.rebuild_accesses(profile, params, beta_offset, 1.0);
    }

    /// Stops this string to `midi_note` smoothly (instant when resting, click-free glide if active).
    pub fn tune_to_midi(
        &mut self,
        midi_note: u8,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
    ) {
        let clamped = midi_note.max(self.spec.open_midi);
        self.active_midi = clamped;
        self.target_pitch_midi = f64::from(clamped);
        let ratio = 2.0_f64.powf((self.target_pitch_midi - f64::from(self.spec.open_midi)) / 12.0);
        self.stopped_ratio_cached = ratio;
        if !self.held && self.release_age_s > 0.12 {
            self.cur_pitch_midi = self.target_pitch_midi;
            self.bowed_bank.set_pitch_ratio(ratio);
            self.bowed_bank.sync_sav_from_state();
            self.horiz_bank.set_pitch_ratio(ratio);
            self.horiz_bank.sync_sav_from_state();
        }
        self.update_string_sigmas(profile, params, ratio);
        self.rebuild_accesses(profile, params, beta_offset, ratio);
    }

    /// Recomputes stopped-frequency viscoelastic, fingertip-flesh, and optional rest damping
    /// strictly in place (zero allocation, zero multiply/divide round-trip drift).
    pub fn update_string_sigmas(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        pitch_ratio: f64,
    ) {
        let ratio = pitch_ratio.clamp(0.8, 4.0);
        let is_stopped = self.active_midi > self.spec.open_midi;
        let decay_mod = self.decay_mod_cached;

        for k in 0..TRANS_MODES {
            let f_stopped = self.bowed_bank.freq_hz[k] * ratio;
            let wn_stopped = TAU * f_stopped;
            let mut sig = self.compute_transverse_sigma(wn_stopped, params, decay_mod);
            if is_stopped && profile.fingertip_hf_damp > 0.0 {
                // Soft human fingertip boundary damping (viscoelastic flesh loss rising with f).
                let finger = profile.fingertip_hf_damp
                    * (0.35 + 1.8e-4 * f_stopped + 4.5e-8 * f_stopped * f_stopped);
                sig += finger * decay_mod;
            }
            if self.rest_damp_mode > 0 {
                // Mode 1: natural unbowed string ringdown into wooden corpus during phrase rests.
                // Mode 2: active left-hand finger-lift damping on vacated adjacent string crossings.
                let (scale_m, floor_base) = if self.rest_damp_mode >= 2 {
                    (profile.rest_damp_scale * 10.0, (profile.rest_damp_floor_s_inv * 10.0).max(32.0))
                } else {
                    (profile.rest_damp_scale, profile.rest_damp_floor_s_inv)
                };
                let floor = floor_base * (1.0 + 4.0e-4 * f_stopped);
                sig = (sig * scale_m).max(floor);
            }
            sig = sig.clamp(0.22, 1_800.0);
            self.bowed_bank.sigma_s_inv[k] = sig;
            if k < HORIZ_MODES {
                self.horiz_bank.sigma_s_inv[k] = (sig * 1.12).clamp(0.22, 1_800.0);
            }
        }
        for m in 0..TORS_MODES {
            let idx = TRANS_MODES + m;
            let f_tors = self.bowed_bank.freq_hz[idx] * ratio;
            let mut sig = (28.0 + 0.015 * TAU * f_tors) * decay_mod;
            if self.rest_damp_mode > 0 {
                let mode_mult = if self.rest_damp_mode >= 2 { 6.0 } else { 1.0 };
                sig = (sig * profile.rest_damp_scale * mode_mult)
                    .max(profile.rest_damp_floor_s_inv * mode_mult * 1.5);
            }
            self.bowed_bank.sigma_s_inv[idx] = sig.clamp(1.0, 2_500.0);
        }
        let _ = self
            .bowed_bank
            .prepare(self.sample_rate_hz * self.bow_oversample as f64);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    fn compute_transverse_sigma(
        &self,
        omega: f64,
        params: &BowedPhysicalParams,
        decay_mod: f64,
    ) -> f64 {
        let r = self.spec.radius_m;
        let rho = self.spec.density_kg_m3;
        let sig_air = 2.0 * 1.225 * 1.619e-5 / (rho * r * r)
            + 2.0 * 1.225 * (2.0 * 1.619e-5_f64).sqrt() * omega.sqrt() / (rho * r);
        // First-principles viscoelastic internal string damping (`sigma_int = 0.5 * tan(delta) * omega`,
        // Valette & Cuesta 1993 / Woodhouse & Galluzzo 2004 / Desvages 2018 Table 2.1) plus
        // high-frequency bending-stiffness viscoelastic dissipation.
        let eta_core = self.spec.viscoelastic_loss_factor.clamp(1.0e-4, 8.0e-3);
        let sig_int = (0.18 + 0.5 * eta_core * omega + 3.5e-10 * eta_core * omega * omega)
            * params.string_hf_loss_scale;
        ((sig_air + sig_int) * params.string_damping_scale * decay_mod).clamp(0.22, 1_200.0)
    }

    /// Rebuilds 3-point finite-width bow ribbon accesses and exact physical `bridge_slope` weights.
    pub fn rebuild_accesses(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
        pitch_ratio: f64,
    ) {
        let ratio = pitch_ratio.clamp(0.8, 4.0);
        let eff_len = (self.spec.open_length_m / ratio).clamp(0.08, 0.80);
        self.active_length_m = eff_len;
        let norm_t = (2.0 / (self.mu_kg_m * eff_len)).sqrt();
        let norm_r = params.string_torsion_couple * norm_t;
        let beta = (params.bow_position_beta + beta_offset + self.dyn_beta_delta).clamp(0.06, 0.22);
        let half_ribbon = (profile.ribbon_half_width_m / eff_len).clamp(0.005, 0.025);
        let pts = [
            (beta - half_ribbon).max(0.025),
            beta,
            (beta + half_ribbon).min(0.42),
        ];

        let max_bow_hz = (0.40 * self.sample_rate_hz * self.bow_oversample as f64).min(20_500.0);
        for (j, &xb) in pts.iter().enumerate() {
            let acc = &mut self.bow_accesses[j];
            acc.phi.fill(0.0);
            let mut eff = 0.0_f64;
            for k in 0..TRANS_MODES {
                if self.bowed_bank.omega_prewarped[k] > 0.0
                    && self.bowed_bank.freq_hz[k] * ratio < max_bow_hz
                {
                    let s = norm_t * (PI * (k + 1) as f64 * xb).sin();
                    acc.phi[k] = s;
                    eff += s * s;
                }
            }
            for m in 0..TORS_MODES {
                let idx = TRANS_MODES + m;
                if self.bowed_bank.omega_prewarped[idx] > 0.0
                    && self.bowed_bank.freq_hz[idx] * ratio < max_bow_hz
                {
                    let s = norm_r * (PI * (m + 1) as f64 * xb).sin();
                    acc.phi[idx] = s;
                    eff += s * s;
                }
            }
            acc.eff_inv_mass = eff;
            acc.window = 0..self.bowed_bank.padded_len;
        }

        // Exact physical bridge-slope weights `beta_k = (-1)^(k+1) sqrt(2T/L_open) / sqrt(1 + B k^2)`
        // with gentle maple-bridge inertia rolloff and strict host-Nyquist culling for high E5..E6.
        let max_bridge_hz = (0.42 * self.sample_rate_hz).min(19_800.0);
        let base_beta = (2.0 * self.spec.tension_n / self.spec.open_length_m).sqrt();
        let f_notch = profile.bridge_notch_hz.max(1_000.0);
        self.bridge_v_beta.fill(0.0);
        for k in 0..TRANS_MODES {
            let hz_stopped = self.bowed_bank.freq_hz[k] * ratio;
            if self.bowed_bank.omega_prewarped[k] > 0.0 && hz_stopped < max_bridge_hz {
                let kf = (k + 1) as f64;
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let stiff = (1.0 + self.inharm_b_open * kf * kf).sqrt();
                let notch = 1.0 / (1.0 + (hz_stopped / f_notch).powi(2)).powf(0.32);
                self.bridge_v_beta[k] = sign * (base_beta / stiff) * notch;
            }
        }
        self.bridge_h_beta.fill(0.0);
        for k in 0..HORIZ_MODES {
            let hz_stopped = self.horiz_bank.freq_hz[k] * ratio;
            if self.horiz_bank.omega_prewarped[k] > 0.0 && hz_stopped < max_bridge_hz {
                let kf = (k + 1) as f64;
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let stiff = (1.0 + self.inharm_b_open * kf * kf).sqrt();
                let notch = 1.0 / (1.0 + (hz_stopped / (0.90 * f_notch)).powi(2)).powf(0.32);
                self.bridge_h_beta[k] = sign * (base_beta / stiff) * notch;
            }
        }
    }

    /// Engages a lyrical or détaché bow stroke strictly inside the Schelleng Helmholtz corridor.
    #[allow(clippy::too_many_arguments)]
    pub fn engage_bow(
        &mut self,
        velocity: f64,
        expression: f64,
        use_gm2_vel_curve: bool,
        carry_vel_abs: f64,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
        lossless_audit: bool,
    ) {
        let is_legato_same = self.held
            || (profile.slur_gap_max_s > 0.0 && self.release_age_s < profile.slur_gap_max_s);
        let reversing = !is_legato_same || self.note_age_s > 0.90;
        if reversing {
            self.bow_dir = -self.bow_dir;
        }
        self.set_rest_damping(0, profile, params);
        self.held = true;
        self.cur_intonation_comp_semi = self.string_intonation_comp_semi;
        self.note_age_s = 0.0;
        if reversing {
            self.turn_age_s = 0.0;
        }
        if lossless_audit {
            self.release_bow(true, false, profile, params);
            let amp = 0.04 * velocity.clamp(0.1, 1.0);
            for k in 0..12 {
                if self.bowed_bank.omega_prewarped[k] > 0.0 {
                    self.bowed_bank.p[k] += amp / (k as f64 + 1.0);
                }
                if k < HORIZ_MODES && self.horiz_bank.omega_prewarped[k] > 0.0 {
                    self.horiz_bank.p[k] += 0.35 * amp / (k as f64 + 1.0);
                }
            }
            self.horiz_bank.sync_sav_from_state();
            return;
        }
        self.note_vel_norm = velocity.clamp(0.05, 1.0);
        let (v_mag, effort, lift) =
            self.compute_si_bow_kinematics(expression, use_gm2_vel_curve, params);
        self.update_dynamic_beta(effort, profile, params, beta_offset);
        self.set_schelleng_targets(v_mag, lift, profile, params, beta_offset);

        let f_pre = profile.bow_preengage_force;
        let v_pre = profile.bow_preengage_vel;
        let target_v_abs = self.target_vel.abs();
        if !is_legato_same {
            // Coordinate pre-engaged bow velocity and force so F(0)/v(0) <= F_target/v_target
            // while preserving realistic ~6-9 ms violin bow-arm acceleration rise time.
            let reversing_from_opposite = self.cur_vel * self.bow_dir < 0.0;
            let v_start_mag = (v_pre * target_v_abs)
                .max(0.15 * carry_vel_abs)
                .min(0.35 * target_v_abs);
            if reversing_from_opposite {
                // On a contiguous détaché bow reversal at `note_on`, the bow has reached its
                // turn point and starts accelerating into the new stroke direction with light
                // initial Schelleng-corridor contact force (no backward drag or static crunch).
                self.cur_vel = self.bow_dir * (0.75 * v_start_mag);
                self.cur_force = self.cur_force.min(0.70 * f_pre * self.target_force);
            } else {
                if self.cur_vel.abs() < v_start_mag {
                    self.cur_vel = self.bow_dir * v_start_mag;
                }
                let v_frac = (self.cur_vel.abs() / target_v_abs.max(1e-6)).clamp(0.0, 1.0);
                let f_start =
                    (f_pre * self.target_force).min(self.target_force * (1.25 * v_frac).min(1.0));
                if self.cur_force < f_start {
                    self.cur_force = f_start;
                }
            }
        } else if !reversing && profile.slur_vel_dip < 1.0 {
            self.cur_vel *= profile.slur_vel_dip;
        }
    }

    /// Gently lifts the bow off this string and engages passive finger/bow-lift rest damping.
    ///
    /// `string_crossing = false` lets the unbowed wooden string ring out naturally into a phrase
    /// rest; `string_crossing = true` applies left-hand finger-lift damping on the vacated string
    /// so it does not bleed dissonant semitone beating into the newly bowed adjacent string.
    pub fn release_bow(
        &mut self,
        lossless_audit: bool,
        string_crossing: bool,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
    ) {
        self.held = false;
        self.release_age_s = 0.0;
        (self.target_vel, self.target_force) = (0.0, 0.0);
        if lossless_audit {
            self.set_rest_damping(0, profile, params);
            (
                self.cur_vel,
                self.cur_force,
                self.bow.bow_vel_m_s,
                self.bow.bow_force_n,
            ) = (0.0, 0.0, 0.0, 0.0);
        } else {
            self.set_rest_damping(if string_crossing { 2 } else { 1 }, profile, params);
        }
    }

    fn set_rest_damping(
        &mut self,
        mode: u8,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
    ) {
        if mode == self.rest_damp_mode {
            return;
        }
        self.rest_damp_mode = mode;
        self.update_string_sigmas(profile, params, self.stopped_ratio_cached);
    }

    /// Maps MIDI `(note_vel_norm, expression)` directly onto physical SI bow velocity
    /// across `[bow.velocity_min, bow.velocity_max]` (`m / s`) obeying the official MMA
    /// General MIDI 2 / DLS-2 square-law dynamic transducer (`40 * log10(val / 127)` dB):
    /// when continuous `CC11` expression is active (`use_gm2_vel_curve == false`), `expr^2`
    /// carries the square-law phrasing curve; on velocity-only MIDI streams (`CC11` absent),
    /// `note_vel_norm^2` carries the standard GM2 square-law dynamic range.
    #[inline]
    fn compute_si_bow_kinematics(
        &self,
        expression: f64,
        use_gm2_vel_curve: bool,
        params: &BowedPhysicalParams,
    ) -> (f64, f64, f64) {
        let expr = expression.clamp(0.0, 1.5);
        if expr <= 1e-4 {
            return (0.0, 0.0, 0.0);
        }
        let v_min = params.bow_velocity_min.max(1e-3);
        let v_max = params.bow_velocity_max.max(v_min * 1.25);
        let vel_drive = if use_gm2_vel_curve {
            self.note_vel_norm * self.note_vel_norm
        } else {
            self.note_vel_norm
        };
        let v_stroke = v_min + (v_max - v_min) * vel_drive;
        let expr_gm2 = expr * expr;
        let v_req = (v_stroke * expr_gm2 * self.z_power_comp).clamp(0.0, v_max * 1.65);
        let effort = ((v_stroke / v_max) * expr_gm2).clamp(0.0, 1.40);
        // Smooth *al niente* bow-lift feathering only when bow speed falls below physical stick-slip threshold.
        let v_lift_thresh = (0.35 * v_min).max(0.012);
        let lift = (v_req / v_lift_thresh).clamp(0.0, 1.0);
        (v_req, effort, lift)
    }

    /// Idempotently applies continuous `CC11` expression scaling on an actively bowed string.
    pub fn update_expression(
        &mut self,
        expression: f64,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
        lossless_audit: bool,
    ) {
        if lossless_audit {
            if expression <= 1e-6 {
                self.release_bow(true, false, profile, params);
            }
            return;
        }
        if !self.held {
            return;
        }
        if expression <= 1e-4 {
            (self.target_vel, self.target_force) = (0.0, 0.0);
            return;
        }
        let (v_mag, effort, lift) = self.compute_si_bow_kinematics(expression, false, params);
        self.update_dynamic_beta(effort, profile, params, beta_offset);
        self.set_schelleng_targets(v_mag, lift, profile, params, beta_offset);
    }

    /// Computes idempotent physical SI bow-bridge sounding-point shift (`sul tasto` in *pp*,
    /// closer to bridge in *ff*) directly from `params.bow_bridge_shift_m`.
    fn update_dynamic_beta(
        &mut self,
        effort: f64,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
    ) {
        let e_norm = effort.clamp(0.0, 1.2);
        let shift_beta = params.bow_bridge_shift_m / self.spec.open_length_m.max(0.10);
        let new_delta = -shift_beta * (e_norm - 0.5);
        if (new_delta - self.dyn_beta_delta).abs() > 5e-4 {
            self.dyn_beta_delta = new_delta;
            self.rebuild_accesses(profile, params, beta_offset, self.stopped_ratio_cached);
        }
    }

    fn set_schelleng_targets(
        &mut self,
        v_mag: f64,
        bow_contact_lift: f64,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_off: f64,
    ) {
        let beta_nom = (params.bow_position_beta + beta_off).clamp(0.065, 0.20);
        let beta = (beta_nom + self.dyn_beta_delta).clamp(0.065, 0.20);
        let d_mu = (self.bow.mu_s - self.bow.mu_d).max(0.22);
        let len_scale = (self.active_length_m / self.spec.open_length_m)
            .clamp(0.35, 1.0)
            .powf(profile.stop_force_len_exp);
        let f_max = 2.0 * self.z0_n_s_m * v_mag * len_scale / (beta * d_mu);
        // Schelleng (1973) wedge geometry: F_min ~ 1/beta^2 rises faster than F_max ~ 1/beta
        // when bowing closer to the bridge, so the geometric corridor center shifts as sqrt(beta_nom / beta).
        let corridor_frac = (params.bow_force_schelleng * (beta_nom / beta).sqrt()).clamp(0.10, 0.68);
        self.target_vel = self.bow_dir * v_mag;
        // Below `bow.velocity_min`, bow normal force feathers smoothly toward zero (*al niente* lift-off).
        let lift_sq = bow_contact_lift * bow_contact_lift;
        let f_min_clamp = if bow_contact_lift < 0.999 {
            0.0
        } else {
            profile.bow_force_clamp.0
        };
        self.target_force = (corridor_frac * f_max * lift_sq)
            .clamp(f_min_clamp, profile.bow_force_clamp.1);
    }

    /// Advances bow gesture envelope and pitch tracking over frame `dt`.
    ///
    /// All rosin thermal softening, compliant bow-hair dynamics, and spatial horsehair micro-asperity
    /// friction are solved directly inside [`ElastoPlasticBowRibbon`] at the oversampled substep rate.
    pub fn advance_frame_controls(
        &mut self,
        dt: f64,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        beta_offset: f64,
        is_active: bool,
        lossless_audit: bool,
    ) {
        if self.held {
            self.note_age_s += dt;
        } else {
            self.release_age_s += dt;
        }
        self.turn_age_s += dt;
        let p_alpha = 1.0 - (-dt / profile.pitch_glide_tau_s.max(1e-4)).exp();
        self.cur_pitch_midi += p_alpha * (self.target_pitch_midi - self.cur_pitch_midi);

        if lossless_audit || !is_active {
            if !is_active {
                (self.cur_vel, self.cur_force) = (0.0, 0.0);
            }
            (self.bow.bow_vel_m_s, self.bow.bow_force_n) = (0.0, 0.0);
            return;
        }

        let is_reversing = self.cur_vel * self.target_vel < 0.0;
        let tau_v = if is_reversing {
            (profile.bow_tau_v.0 * 0.55).max(0.0035)
        } else if self.held && self.target_vel.abs() >= self.cur_vel.abs() {
            profile.bow_tau_v.0
        } else {
            profile.bow_tau_v.1
        };
        let tau_f = if is_reversing {
            (profile.bow_tau_f.0 * 0.45).max(0.0022)
        } else if self.held && self.target_force >= self.cur_force {
            profile.bow_tau_f.0
        } else {
            profile.bow_tau_f.1
        };

        // Clean Guettler (2002) coordinated attack impulse: symmetric 1:1 (1 + grab_env) on
        // bow velocity and normal force preserves F / F_max identically inside Schelleng's
        // corridor while producing realistic bow speak without transient scratch or overshoot.
        let t_grab = self.note_age_s.min(self.turn_age_s);
        let grab_env = if self.held && !is_reversing && profile.attack_grab_force_boost > 0.0 {
            profile.attack_grab_force_boost
                * (-t_grab / profile.attack_grab_tau_s.max(1e-3)).exp()
        } else {
            0.0
        };
        let grab_boost = 1.0 + grab_env;
        let turn_shape = if self.held && self.turn_age_s < profile.bow_turn_dip_s {
            0.80 + 0.20 * (self.turn_age_s / profile.bow_turn_dip_s.max(1e-4))
        } else {
            1.0
        };
        let f_peak_raw = self.target_force * grab_boost * turn_shape;
        let clamp_scale = if f_peak_raw > profile.bow_force_clamp.1 && f_peak_raw > 1e-6 {
            profile.bow_force_clamp.1 / f_peak_raw
        } else {
            1.0
        };
        let v_goal = self.target_vel * grab_boost * clamp_scale;
        self.cur_vel += (v_goal - self.cur_vel) * (-(-dt / tau_v).exp_m1());
        let beta_eff =
            (params.bow_position_beta + beta_offset + self.dyn_beta_delta).clamp(0.065, 0.20);
        let d_mu = (self.bow.mu_s - self.bow.mu_d).max(0.22);
        let len_scale = (self.active_length_m / self.spec.open_length_m)
            .clamp(0.35, 1.0)
            .powf(profile.stop_force_len_exp);
        // Guettler (2002) / Schelleng instantaneous corridor ceiling: normal force stays
        // strictly inside Schelleng's corridor throughout attacks, string crossings, and
        // bow-reversal zero crossings (lightening pressure as speed passes through zero).
        let (v_for_ceil, ceil_frac) = if is_reversing {
            (self.cur_vel.abs().max(0.03), 0.62)
        } else {
            (self.cur_vel.abs().max(0.025), 0.78)
        };
        let f_max_inst = 2.0 * self.z0_n_s_m * v_for_ceil * len_scale / (beta_eff * d_mu);
        let f_goal = (self.target_force * grab_boost * turn_shape)
            .min(ceil_frac * f_max_inst)
            .clamp(0.0, profile.bow_force_clamp.1);
        self.cur_force += (f_goal - self.cur_force) * (-(-dt / tau_f).exp_m1());
        if !self.held && self.cur_force < 2.0e-3 {
            // Clean bow hair lift-off: disengage completely before bow speed reaches zero so
            // stationary horsehair never brakes natural unbowed string ringdown.
            self.cur_force = 0.0;
            if self.cur_vel.abs() < 1.0e-3 {
                self.cur_vel = 0.0;
            }
        }

        self.bow.bow_vel_m_s = self.cur_vel;
        self.bow.bow_force_n = self.cur_force.max(0.0);
    }

    /// Advances the horizontal polarization `QuarticStretching` SAV bank by `dt`.
    #[inline]
    pub fn step_horiz_sav(&mut self, dt: f64) -> f64 {
        self.horiz_bank.step_nonlinear_sav_simd(dt)
    }

    /// Sets lossless Hamiltonian audit mode across modal banks and bow ribbon.
    pub fn set_lossless_audit(
        &mut self,
        enabled: bool,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
    ) {
        if enabled {
            self.set_rest_damping(0, profile, params);
        }
        self.bowed_bank.set_lossless_audit(enabled);
        self.horiz_bank.set_lossless_audit(enabled);
        self.bow.lossless_audit = enabled;
        if enabled {
            self.bow.reset_mechanical_state();
            (
                self.cur_vel,
                self.cur_force,
                self.bow.bow_vel_m_s,
                self.bow.bow_force_n,
            ) = (0.0, 0.0, 0.0, 0.0);
        }
    }

    /// Returns `(linear_j, nonlinear_and_bristle_j)` stored in this string.
    pub fn energies_j(&self) -> (f64, f64) {
        let h_sav = self.horiz_bank.sav_energy_j();
        let h_lin = (self.horiz_bank.hamiltonian_energy_j() - h_sav).max(0.0);
        (
            self.bowed_bank.hamiltonian_energy_j() + h_lin,
            h_sav + self.bow.hamiltonian_energy_j(),
        )
    }

    /// Returns narrow-waist execution counters for Gate G9.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.bowed_bank.usage_counters();
        c.merge(self.horiz_bank.usage_counters());
        c.exciter_steps += self.bow.steps_executed;
        c
    }
}

fn profile_ref_z0(profile: &BowedFamilyProfile) -> f64 {
    let mut prod = 1.0_f64;
    for s in &profile.strings {
        let mu = s.density_kg_m3 * PI * s.radius_m * s.radius_m;
        prod *= (s.tension_n * mu).sqrt().max(1e-6);
    }
    prod.powf(1.0 / profile.strings.len().max(1) as f64)
}

fn build_bowed_string_banks(
    spec: BowedStringSpec,
    params: &BowedPhysicalParams,
    sample_rate_hz: f64,
    bow_oversample: usize,
) -> Result<(ModalBank, ModalBank), &'static str> {
    let bowed = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![spec.open_freq_hz; BOWED_BANK_MODES],
            sigma_s_inv: vec![1.0; BOWED_BANK_MODES],
            inv_mass: vec![1.0; BOWED_BANK_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sample_rate_hz * bow_oversample as f64,
    )?;
    let mu = spec.density_kg_m3 * PI * spec.radius_m * spec.radius_m;
    let gamma: Vec<f64> = (0..HORIZ_MODES)
        .map(|k| (((k + 1) as f64) * PI / spec.open_length_m).powi(2) / mu)
        .collect();
    let alpha_kc = params.string_sav_alpha_scale
        * (spec.young_pa * PI * spec.radius_m * spec.radius_m)
        / (2.0 * spec.open_length_m);
    let horiz = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![spec.open_freq_hz; HORIZ_MODES],
            sigma_s_inv: vec![1.0; HORIZ_MODES],
            inv_mass: vec![1.0; HORIZ_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: Some(ModalNonlinearity::QuarticStretching {
                alpha: alpha_kc.clamp(1.0, 5.0e6),
                shift_c0: 1.0e-9,
                drift_lambda: 35.0,
                gamma: gamma.into_boxed_slice(),
                g_scratch: vec![0.0; HORIZ_MODES].into_boxed_slice(),
                r_sav: 0.0,
            }),
        },
        sample_rate_hz,
    )?;
    Ok((bowed, horiz))
}
