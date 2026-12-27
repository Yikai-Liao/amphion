//! Shared parameter schema and physical family profiles for 4-string bowed chordophones
//! (`BowedCello`, `ConcertViolin`).

use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Number of physical strings in the violin/cello family (`4`).
pub const NUM_BOWED_STRINGS: usize = 4;

/// Number of calibratable SI physical parameters for bowed violin-family instruments.
pub const BOWED_PARAM_COUNT: usize = 24;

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
}

/// Static acoustic & geometric profile distinguishing [`super::super::BowedCello`]
/// from [`super::super::ConcertViolin`] while sharing one exact PHS engine.
#[derive(Clone, Copy, Debug)]
pub struct BowedFamilyProfile {
    /// Four open-string SI specifications from lowest to highest string.
    pub strings: [BowedStringSpec; NUM_BOWED_STRINGS],
    /// Static calibration bounds (length `BOWED_PARAM_COUNT`).
    pub param_bounds: &'static [PhysicalParamBound; BOWED_PARAM_COUNT],
    /// Default active string index on startup (`2` = D3 cello / A4 violin).
    pub default_active_string: usize,
    /// Air cavity internal volume (`m^3`).
    pub cavity_vol_m3: f64,
    /// Combined f-hole aperture area (`m^2`).
    pub fhole_area_m2: f64,
    /// Helmholtz f-hole radiation scalar multiplier.
    pub cavity_rad_scale: f64,
    /// Reference frequency (`Hz`) anchoring Skudrzyk modal continuum scaling.
    pub continuum_ref_hz: f64,
    /// Warm lower-chest/body prominence center frequency (`Hz`).
    pub chest_center_hz: f64,
    /// Smooth spruce-plate high-frequency rolloff corner (`Hz`).
    pub plate_lp_hz: f64,
    /// Upper rosin/spruce air zone start frequency (`Hz`).
    pub upper_air_start_hz: f64,
    /// Maximum corpus shell modal frequency (`Hz`).
    pub corpus_f_max_hz: f64,
    /// Maple bridge string-notch rolloff reference (`Hz`).
    pub bridge_notch_hz: f64,
    /// Dupont bow bristle elastic stiffness `sigma_0` (`N / m`).
    pub bow_sigma_0: f64,
    /// Dupont bow bristle nominal damping `sigma_1_base` (`N * s / m`).
    pub bow_sigma_1: f64,
    /// Dupont viscous rosin damping `sigma_2` (`N * s / m`).
    pub bow_sigma_2: f64,
    /// Minimum and maximum normal bow force clamp (`N`).
    pub bow_force_clamp: (f64, f64),
    /// Half-width of finite-width horsehair ribbon (`m`, `~4.5 mm` cello, `~3.5 mm` violin).
    pub ribbon_half_width_m: f64,
    /// Stopped-string length exponent scaling bow force on high positions (`0.0`..`0.5`).
    pub stop_force_len_exp: f64,
    /// Attack/release bow velocity smoothing time constants `(attack_s, release_s)`.
    pub bow_tau_v: (f64, f64),
    /// Attack/release bow force smoothing time constants `(attack_s, release_s)`.
    pub bow_tau_f: (f64, f64),
    /// Brief bow-turn dip duration (`s`).
    pub bow_turn_dip_s: f64,
    /// Left-hand continuous pitch tracking time constant (`s`).
    pub pitch_glide_tau_s: f64,
    /// Default automatic vibrato amplitude in semitones (muted when live pitchwheel is active).
    pub auto_vibrato_semi: f64,
    /// Subtle bow-bristle stiffening intonation compensation (semitones).
    pub intonation_comp_semi: f64,
    /// Continuous expression curve exponent (`1.0`..`1.6`).
    pub expression_gamma: f64,
    /// Prime FDN delay-line lengths at `48 kHz`.
    pub fdn_primes_48k: [f64; 16],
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
    /// Velocity-to-bow-speed response exponent.
    pub bow_vel_gamma: f64,
    /// Rosin static friction coefficient `mu_s`.
    pub bow_mu_static: f64,
    /// Rosin dynamic sliding friction coefficient `mu_d`.
    pub bow_mu_dynamic: f64,
    /// Stribeck characteristic slip velocity `v_s` (`m / s`).
    pub bow_v_stribeck: f64,
    /// Passive horsehair/rosin micro-asperity texture depth.
    pub bow_rosin_texture: f64,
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

    /// Decodes a parameter vector strictly clamped to `bounds`.
    pub fn from_slice_with_bounds(
        theta: &[f64],
        bounds: &[PhysicalParamBound; BOWED_PARAM_COUNT],
    ) -> Result<Self, &'static str> {
        if theta.len() != BOWED_PARAM_COUNT {
            return Err("bowed calibration parameter vector length mismatch");
        }
        let s = |i: usize| bounds[i].sanitize(theta[i]);
        let mu_s = s(5);
        let mu_d = s(6).min(mu_s - 0.15).max(bounds[6].min);
        let v_max = s(2);
        let v_min = s(3).min(v_max * 0.70).max(bounds[3].min);
        Ok(Self {
            bow_position_beta: s(0),
            bow_force_schelleng: s(1),
            bow_velocity_max: v_max,
            bow_velocity_min: v_min,
            bow_vel_gamma: s(4),
            bow_mu_static: mu_s,
            bow_mu_dynamic: mu_d,
            bow_v_stribeck: s(7),
            bow_rosin_texture: s(8),
            string_damping_scale: s(9),
            string_hf_loss_scale: s(10),
            string_torsion_couple: s(11),
            string_sav_alpha_scale: s(12),
            bridge_coupling_kappa: s(13),
            corpus_a0_freq_hz: s(14),
            corpus_b1_minus_hz: s(15),
            corpus_b1_plus_hz: s(16),
            corpus_bridge_hill_hz: s(17),
            corpus_bridge_hill_gain: s(18),
            corpus_upper_sheen_gain: s(19),
            corpus_damping_scale: s(20),
            cavity_rad_mix: s(21),
            room_fdn_rt60_s: s(22),
            room_fdn_wet: s(23),
        })
    }

    /// Exports current SI parameters into `out` (`out.len() >= BOWED_PARAM_COUNT`).
    pub fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.bow_position_beta,
            self.bow_force_schelleng,
            self.bow_velocity_max,
            self.bow_velocity_min,
            self.bow_vel_gamma,
            self.bow_mu_static,
            self.bow_mu_dynamic,
            self.bow_v_stribeck,
            self.bow_rosin_texture,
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
            self.corpus_damping_scale,
            self.cavity_rad_mix,
            self.room_fdn_rt60_s,
            self.room_fdn_wet,
        ];
        let n = out.len().min(BOWED_PARAM_COUNT);
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Applies a [`PhysicalCalibrationPreset`] clamped against `bounds`.
    pub fn from_preset_with_bounds(
        preset: &PhysicalCalibrationPreset,
        bounds: &[PhysicalParamBound; BOWED_PARAM_COUNT],
    ) -> Result<Self, &'static str> {
        let mut theta = [0.0_f64; BOWED_PARAM_COUNT];
        Self::defaults_from_bounds(bounds).write_slice(&mut theta);
        for (name, val) in &preset.params {
            if let Some(idx) = bounds.iter().position(|b| b.name == name) {
                theta[idx] = bounds[idx].sanitize(*val);
            }
        }
        Self::from_slice_with_bounds(&theta, bounds)
    }
}
