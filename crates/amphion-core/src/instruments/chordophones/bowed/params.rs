//! Shared parameter schema and physical family profiles for 4-string bowed chordophones
//! (`BowedCello`, `ConcertViolin`).

use crate::instruments::registry::{merge_strict_preset_into_slice, validate_bounded_params};
use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Number of physical strings in the violin/cello family (`4`).
pub const NUM_BOWED_STRINGS: usize = 4;

/// Number of calibratable SI physical parameters for bowed violin-family instruments.
pub const BOWED_PARAM_COUNT: usize = 32;

/// Open bowed-string physical specification (Desvages PhD 2018 / Woodhouse & Galluzzo 2004).
#[derive(Clone, Copy, Debug)]
pub struct BowedStringSpec {
    /// Open MIDI note (`C2=36..A3=57` cello; `G3=55..E5=76` violin).
    pub open_midi: u8,
    /// Open fundamental frequency in hertz.
    pub open_freq_hz: f64,
    /// Open vibrating length in meters (`0.690 m` cello, `0.325 m` violin).
    pub open_length_m: f64,
    /// Outer string radius in meters.
    pub radius_m: f64,
    /// Effective volumetric density in `kg / m^3` (`mu = density * pi * r^2`).
    pub density_kg_m3: f64,
    /// Nominal tension in newtons.
    pub tension_n: f64,
    /// Effective bending Young's modulus in pascals.
    pub young_pa: f64,
    /// Torsional-to-transverse wave speed ratio `c_theta / c_trans`.
    pub torsion_speed_ratio: f64,
    /// Core material viscoelastic internal loss factor `tan(delta)` (Desvages 2018:
    /// synthetic/gut-core wound strings `~1.5e-3..2.5e-3`, solid steel `E5` `~3.5e-4`).
    pub viscoelastic_loss_factor: f64,
}

/// Number of signature low arched-plate corpus modes parameterized explicitly per family.
pub const LOW_CORPUS_MODES: usize = 8;

/// Calibrated low-corpus resonance anchoring a signature arched-plate mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowModeAnchor {
    /// Scales proportionally to calibrated Helmholtz `corpus.a0_freq_hz` (`B_0` / neck modes).
    A0,
    /// Scales proportionally to calibrated `corpus.b1_minus_hz` (`CBR`, `B_1^-`).
    B1Minus,
    /// Scales proportionally to calibrated `corpus.b1_plus_hz` (`B_1^+`, wood valley, lower plate).
    B1Plus,
}

/// Physical template for one signature low arched-plate corpus mode.
#[derive(Clone, Copy, Debug)]
pub struct BowedLowModeSpec {
    /// Calibrated low resonance anchoring this mode's frequency.
    pub anchor: LowModeAnchor,
    /// Frequency multiplier relative to `anchor`.
    pub freq_ratio: f64,
    /// Nominal wooden shell quality factor `Q` (before `corpus.damping_scale`).
    pub q_factor: f64,
    /// Signed mass-normalized vertical bridge driving-point shape (`kg^(-1/2)`).
    pub bridge_v: f64,
    /// Mass-normalized horizontal bridge rocking coupling multiplier relative to `|bridge_v|`.
    pub bridge_h_ratio: f64,
    /// Mass-normalized pneumatic plate piston breathing area `A_eff / sqrt(m_k)` (`m^2 / kg^(1/2)`).
    pub cavity_area: f64,
    /// Signed Rayleigh acoustic far-field radiation weight.
    pub rad: f64,
}

/// Static acoustic & geometric profile distinguishing [`super::super::BowedCello`]
/// from [`super::super::ConcertViolin`] while sharing one exact PHS engine.
#[derive(Clone, Copy, Debug)]
pub struct BowedFamilyProfile {
    /// Canonical registry slug (e.g. `"concert_violin"`, `"bowed_cello"`).
    pub slug: &'static str,
    /// Four open-string SI specifications from lowest to highest string.
    pub strings: [BowedStringSpec; NUM_BOWED_STRINGS],
    /// Static calibration bounds (length `BOWED_PARAM_COUNT`).
    pub param_bounds: &'static [PhysicalParamBound; BOWED_PARAM_COUNT],
    /// Default active string index on startup (`2` = D3 cello / A4 violin).
    pub default_active_string: usize,
    /// Signature low arched-plate structural modes (no fake `A_0` structural mode).
    pub low_modes: [BowedLowModeSpec; LOW_CORPUS_MODES],
    /// Air cavity internal volume (`m^3`).
    pub cavity_vol_m3: f64,
    /// Combined two f-hole aperture area (`m^2`, `~11–13 cm^2` violin, `~20–24 cm^2` cello).
    pub fhole_area_m2: f64,
    /// Helmholtz f-hole quality factor `Q_{A0}` before `corpus.damping_scale`.
    pub cavity_q: f64,
    /// Helmholtz f-hole monopole radiation scalar multiplier.
    pub cavity_rad_scale: f64,
    /// Frequency ratio relative to `B1+` where the arched-plate modal continuum begins.
    pub continuum_start_ratio: f64,
    /// Reference frequency (`Hz`) anchoring Skudrzyk modal continuum scaling.
    pub continuum_ref_hz: f64,
    /// Nominal upper-plate wooden shell quality factor `Q` around `1 kHz`.
    pub continuum_q_base: f64,
    /// High-frequency wood viscoelastic `Q` reduction factor at `2.5 kHz`.
    pub continuum_q_hf_drop: f64,
    /// Upper continuum driving-point bridge mobility scale (`kg^(-1/2)`).
    pub continuum_bridge_scale: f64,
    /// Upper continuum acoustic radiation scale.
    pub continuum_rad_scale: f64,
    /// Mid-body warmth prominence center frequency (`Hz`).
    pub chest_center_hz: f64,
    /// Mid-body prominence weight in upper shell continuum.
    pub continuum_mid_weight: f64,
    /// Bridge Hill log-frequency width (nepers).
    pub continuum_bh_width: f64,
    /// Bridge Hill modal weight in upper shell continuum.
    pub continuum_bh_weight: f64,
    /// Bridge inertia / maple-bridge driving-point rolloff corner (`Hz`).
    pub continuum_bridge_lp_hz: f64,
    /// Smooth spruce-plate high-frequency radiation rolloff corner (`Hz`).
    pub plate_lp_hz: f64,
    /// Upper rosin/spruce air zone start frequency (`Hz`).
    pub upper_air_start_hz: f64,
    /// Maximum corpus shell modal frequency (`Hz`).
    pub corpus_f_max_hz: f64,
    /// Maple bridge string-notch rolloff reference (`Hz`).
    pub bridge_notch_hz: f64,
    /// Conversion from calibrated `bridge.coupling_kappa` to dimensionless bridge lever ratio `c_b`.
    pub bridge_lever_per_kappa: f64,
    /// Dupont bow bristle elastic stiffness `sigma_0` (`N / m`).
    pub bow_sigma_0: f64,
    /// Dupont bow bristle nominal damping `sigma_1_base` (`N * s / m`).
    pub bow_sigma_1: f64,
    /// Dupont viscous rosin damping `sigma_2` (`N * s / m`).
    pub bow_sigma_2: f64,
    /// Minimum and maximum normal bow force clamp (`N`).
    pub bow_force_clamp: (f64, f64),
    /// Half-width of finite-width horsehair ribbon (`m`, `~4.5 mm` cello, `~3.3 mm` violin).
    pub ribbon_half_width_m: f64,
    /// Stopped-string length exponent scaling bow force on high positions (`0.0`..`0.5`).
    pub stop_force_len_exp: f64,
    /// Attack/release bow velocity smoothing time constants `(attack_s, release_s)`.
    pub bow_tau_v: (f64, f64),
    /// Attack/release bow force smoothing time constants `(attack_s, release_s)`.
    pub bow_tau_f: (f64, f64),
    /// Initial pre-engaged bow force fraction on non-slurred strokes.
    pub bow_preengage_force: f64,
    /// Initial pre-engaged bow velocity fraction on non-slurred strokes.
    pub bow_preengage_vel: f64,
    /// Maximum inter-note release gap (`s`) treated as a same-bow slur (`0.0` = overlap only).
    pub slur_gap_max_s: f64,
    /// Brief velocity dip multiplier on true slurred finger-stop transitions (`1.0` = none).
    pub slur_vel_dip: f64,
    /// Brief initial bow-grab normal-force boost fraction (`0.0..0.25`, stays inside Schelleng corridor).
    pub attack_grab_force_boost: f64,
    /// Decay time constant (`s`) of initial bow-grab rosin bite.
    pub attack_grab_tau_s: f64,
    /// Effective active horsehair ribbon modal mass `m_h` (`kg`, Matusiak et al. 2025).
    pub bow_hair_mass_kg: f64,
    /// Thermal Stribeck crossover expansion factor as rosin warms toward glass transition.
    pub thermal_stribeck_expand: f64,
    /// Base longitudinal bridge-top / arched-spruce driving-point admittance scale (`kg^(-1/2)`).
    pub long_bridge_scale: f64,
    /// Left-hand stopped fingertip viscoelastic HF damping multiplier.
    pub fingertip_hf_damp: f64,
    /// Passive rest-damping multiplicative scale when bow lifts off string.
    pub rest_damp_scale: f64,
    /// Passive rest-damping minimum fundamental decay rate (`s^-1`, `~30 => RT60 ~ 0.23 s`).
    pub rest_damp_floor_s_inv: f64,
    /// Brief bow-turn dip duration (`s`).
    pub bow_turn_dip_s: f64,
    /// Left-hand continuous pitch tracking time constant (`s`).
    pub pitch_glide_tau_s: f64,
    /// Default automatic vibrato amplitude in semitones (muted when live pitchwheel is active).
    pub auto_vibrato_semi: f64,
    /// Subtle bow-bristle stiffening intonation compensation at nominal reference tension (semitones).
    pub intonation_comp_semi: f64,
    /// Prime FDN delay-line lengths at `48 kHz`.
    pub fdn_primes_48k: [f64; 16],
    /// Corpus mode indices coupled 2-way via Givens wave ports to the 16-ch studio FDN.
    pub fdn_modes: [usize; 16],
    /// Built-in 1-pole HF air absorption cutoff (`Hz`) inside `UnitaryFdnBank` (`0.0` = bypass).
    pub fdn_lp_cutoff_hz: f64,
    /// Base unitary FDN Givens port coupling angle (`rad`).
    pub fdn_port_angle: f64,
    /// Direct concert studio output gain (calibrated for ~-18 LUFS VST3 direct-out headroom).
    pub output_gain: f64,
}

/// Calibratable physical SI parameters shared across violin-family bowed instruments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BowedPhysicalParams {
    /// Relative bow-bridge distance `beta`.
    pub bow_position_beta: f64,
    /// Dimensionless Schelleng corridor normal-force multiplier.
    pub bow_force_schelleng: f64,
    /// Fortissimo bow velocity (`m / s`).
    pub bow_velocity_max: f64,
    /// Pianissimo bow velocity (`m / s`).
    pub bow_velocity_min: f64,
    /// Physical sounding-point shift toward the bridge from *pp* to *ff* (`m`).
    pub bow_bridge_shift_m: f64,
    /// Cold-rosin static friction coefficient `mu_s`.
    pub bow_mu_static: f64,
    /// Dynamic sliding friction coefficient `mu_d`.
    pub bow_mu_dynamic: f64,
    /// Cold-rosin Stribeck characteristic slip velocity `v_s` (`m / s`).
    pub bow_v_stribeck: f64,
    /// Contact-zone thermal capacitance `c_th` (`J / K`, Acta Acustica 2026).
    pub bow_thermal_cap_j_per_k: f64,
    /// Contact-zone thermal resistance `R_th` (`K / W`, Acta Acustica 2026).
    pub bow_thermal_res_k_per_w: f64,
    /// Rosin glass-transition thermal softening rate `beta_T` (`1 / K`).
    pub bow_thermal_softening_per_k: f64,
    /// Compliant horsehair ribbon longitudinal/contact stiffness `k_h` (`N / m`).
    pub bow_hair_stiffness_n_m: f64,
    /// Compliant horsehair viscoelastic damping `r_h` (`kg / s`).
    pub bow_hair_damping_kg_s: f64,
    /// Spatial horsehair keratin scale / rosin grain wavelength `lambda_g` (`m`).
    pub bow_rosin_grain_wavelength_m: f64,
    /// Spatial horsehair-scale micro-asperity roughness depth modulating `mu_s(T, x_bow)`.
    pub bow_rosin_asperity_depth: f64,
    /// Strictly passive longitudinal rosin micro-asperity bridge traction coupling.
    pub bow_rosin_long_coupling: f64,
    /// Global string damping multiplier.
    pub string_damping_scale: f64,
    /// High-frequency viscoelastic string loss multiplier.
    pub string_hf_loss_scale: f64,
    /// Torsional-to-transverse bow surface coupling scale.
    pub string_torsion_couple: f64,
    /// Kirchhoff-Carrier quartic stretching stiffness scale.
    pub string_sav_alpha_scale: f64,
    /// Bidirectional string-to-corpus bridge Dirac coupling (`N * s / m`).
    pub bridge_coupling_kappa: f64,
    /// Helmholtz f-hole cavity target resonance `A_0` (`Hz`).
    pub corpus_a0_freq_hz: f64,
    /// Main lower corpus bending resonance `B_1^-` (`Hz`).
    pub corpus_b1_minus_hz: f64,
    /// Main upper corpus bending resonance `B_1^+` (`Hz`).
    pub corpus_b1_plus_hz: f64,
    /// Maple bridge-hill resonance center frequency (`Hz`).
    pub corpus_bridge_hill_hz: f64,
    /// Bridge-hill modal radiation weight multiplier.
    pub corpus_bridge_hill_gain: f64,
    /// Upper spruce/rosin sheen radiation weight multiplier.
    pub corpus_upper_sheen_gain: f64,
    /// Longitudinal bridge-to-spruce transmission high-pass corner frequency (`Hz`).
    pub corpus_long_bridge_hp_hz: f64,
    /// Corpus shell damping multiplier.
    pub corpus_damping_scale: f64,
    /// Helmholtz f-hole monopole radiation mix.
    pub cavity_rad_mix: f64,
    /// Intimate studio unitary FDN RT60 (`s`).
    pub room_fdn_rt60_s: f64,
    /// Intimate studio unitary FDN wet radiation mix.
    pub room_fdn_wet: f64,
}

impl BowedPhysicalParams {
    /// Builds default SI parameters from `bounds`.
    pub fn defaults_from_bounds(bounds: &[PhysicalParamBound; BOWED_PARAM_COUNT]) -> Self {
        let mut vals = [0.0_f64; BOWED_PARAM_COUNT];
        for (dst, spec) in vals.iter_mut().zip(bounds) {
            *dst = spec.default_value;
        }
        Self::from_slice_with_bounds(&vals, bounds).expect("default bowed params inside bounds")
    }

    /// Strictly validates and decodes a parameter vector against `bounds` and cross-parameter
    /// friction/velocity invariants.
    pub fn from_slice_with_bounds(
        theta: &[f64],
        bounds: &[PhysicalParamBound; BOWED_PARAM_COUNT],
    ) -> Result<Self, &'static str> {
        validate_bounded_params(
            theta,
            bounds,
            "bowed calibration parameter vector length mismatch",
        )?;
        let mu_s = theta[5];
        let mu_d = theta[6];
        if mu_d > mu_s - 0.15 {
            return Err("bowed bow.mu_dynamic must be at least 0.15 below bow.mu_static");
        }
        let v_max = theta[2];
        let v_min = theta[3];
        if v_min > v_max * 0.70 {
            return Err("bowed bow.velocity_min must not exceed 0.70 * bow.velocity_max");
        }
        Ok(Self {
            bow_position_beta: theta[0],
            bow_force_schelleng: theta[1],
            bow_velocity_max: v_max,
            bow_velocity_min: v_min,
            bow_bridge_shift_m: theta[4],
            bow_mu_static: mu_s,
            bow_mu_dynamic: mu_d,
            bow_v_stribeck: theta[7],
            bow_thermal_cap_j_per_k: theta[8],
            bow_thermal_res_k_per_w: theta[9],
            bow_thermal_softening_per_k: theta[10],
            bow_hair_stiffness_n_m: theta[11],
            bow_hair_damping_kg_s: theta[12],
            bow_rosin_grain_wavelength_m: theta[13],
            bow_rosin_asperity_depth: theta[14],
            bow_rosin_long_coupling: theta[15],
            string_damping_scale: theta[16],
            string_hf_loss_scale: theta[17],
            string_torsion_couple: theta[18],
            string_sav_alpha_scale: theta[19],
            bridge_coupling_kappa: theta[20],
            corpus_a0_freq_hz: theta[21],
            corpus_b1_minus_hz: theta[22],
            corpus_b1_plus_hz: theta[23],
            corpus_bridge_hill_hz: theta[24],
            corpus_bridge_hill_gain: theta[25],
            corpus_upper_sheen_gain: theta[26],
            corpus_long_bridge_hp_hz: theta[27],
            corpus_damping_scale: theta[28],
            cavity_rad_mix: theta[29],
            room_fdn_rt60_s: theta[30],
            room_fdn_wet: theta[31],
        })
    }

    /// Exports current SI parameters into `out` (`out.len() >= BOWED_PARAM_COUNT`).
    pub fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.bow_position_beta,
            self.bow_force_schelleng,
            self.bow_velocity_max,
            self.bow_velocity_min,
            self.bow_bridge_shift_m,
            self.bow_mu_static,
            self.bow_mu_dynamic,
            self.bow_v_stribeck,
            self.bow_thermal_cap_j_per_k,
            self.bow_thermal_res_k_per_w,
            self.bow_thermal_softening_per_k,
            self.bow_hair_stiffness_n_m,
            self.bow_hair_damping_kg_s,
            self.bow_rosin_grain_wavelength_m,
            self.bow_rosin_asperity_depth,
            self.bow_rosin_long_coupling,
            self.string_damping_scale,
            self.string_hf_loss_scale,
            self.string_torsion_couple,
            self.string_sav_alpha_scale,
            self.bridge_coupling_kappa,
            self.corpus_a0_freq_hz,
            self.corpus_b1_minus_hz,
            self.corpus_b1_plus_hz,
            self.corpus_bridge_hill_hz,
            self.corpus_bridge_hill_gain,
            self.corpus_upper_sheen_gain,
            self.corpus_long_bridge_hp_hz,
            self.corpus_damping_scale,
            self.cavity_rad_mix,
            self.room_fdn_rt60_s,
            self.room_fdn_wet,
        ];
        let n = out.len().min(BOWED_PARAM_COUNT);
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Strictly applies a [`PhysicalCalibrationPreset`] validated against `expected_slug` and `bounds`
    /// (rejects wrong slug, unknown keys, duplicate keys, non-finite values, and out-of-bounds values).
    pub fn from_preset_with_bounds(
        expected_slug: &'static str,
        preset: &PhysicalCalibrationPreset,
        bounds: &[PhysicalParamBound; BOWED_PARAM_COUNT],
    ) -> Result<Self, &'static str> {
        let mut theta = [0.0_f64; BOWED_PARAM_COUNT];
        Self::defaults_from_bounds(bounds).write_slice(&mut theta);
        merge_strict_preset_into_slice(expected_slug, preset, bounds, &mut theta)
            .map_err(|_| "strict bowed calibration preset validation failed")?;
        Self::from_slice_with_bounds(&theta, bounds)
    }
}
