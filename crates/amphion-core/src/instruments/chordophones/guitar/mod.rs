//! Multiphysics **Classical Guitar** (`ClassicalGuitar`) built strictly on the 4-primitive
//! Port-Hamiltonian narrow waist and shared [`super::plucked`] string/bridge/radiation
//! substrate: 6 coupled 2-polarization nylon/wound strings with Risse-Hélie-Bilbao (DAFx25)
//! drift-regulated `QuarticStretching` SAV, live real-time distributed flesh+nail
//! viscoelastic `PluckExciter`, passive unilateral `UnilateralBarrierBedSav` fret-buzz
//! barriers, simultaneous 7-port conservative `DiracJunction::solve_schur_ports` bridge-slope
//! saddle coupling (`F = -T dy/dx`), orthotropic fan-braced spruce top plate + rosewood back
//! plate + rank-1 pneumatic `HelmholtzCavityPort` (`A_0 ~ 98 Hz`, `T(1,1) ~ 210 Hz`,
//! B(1,1) ~ 256 Hz`), 3D retarded Rayleigh-Sommerfeld stereo radiation
//! (`phs::radiation::ModalRayleighArray` with `StereoORTF` + true soundhole monopole
//! `AperturePort3D`), strictly feed-forward `room::FeedForwardRoom` (bit-exact dry at
//! `room_mix == 0.0`), and zero-alloc Stage-2 `PassiveBodyBpttPreset` support.

/// Coupled spruce top plate, rosewood back plate, Helmholtz soundhole cavity, and studio FDN.
pub type GuitarBody = super::plucked::PluckedResonator;
/// Physical SI parameters, passive bounds, and 6-string nylon/wound specs.
pub mod params;

pub use params::{
    GUITAR_PARAM_BOUNDS, GUITAR_PARAM_COUNT, GUITAR_STRING_SPECS, GuitarPhysicalParams,
    GuitarStringSpec, NUM_GUITAR_STRINGS,
};
/// Alias to the shared 2-polarization stiff plucked string powering [`ClassicalGuitar`].
pub type GuitarString = PluckedString;

use super::gpu_tables::ChordophoneGpuBodyTables;
use super::plucked::{
    PluckTriggerParams, PluckedBackModeSpec, PluckedBackPlateProfile, PluckedBodyProfile,
    PluckedBodyTuning, PluckedBridgeCoupling, PluckedCavityKind, PluckedContinuumZone,
    PluckedCoupledBackPlateConfig, PluckedEngine, PluckedEngineConfig, PluckedLowModeSpec,
    PluckedMacroMods, PluckedString, PluckedStringParams, PluckedStringSpec, SoundboardShape,
    hertz_contact_stiffness,
};
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset, PhysicalCalibrationPreset,
    PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

const OUTPUT_GAIN: f64 = 0.55;
const GUITAR_TOP_MODES: usize = 128;
const GUITAR_BACK_MODES: usize = 16;
const GUITAR_LOW_MODES: [PluckedLowModeSpec; 8] = [
    PluckedLowModeSpec {
        freq_ratio: 0.98,
        q_rel: 7.1 / 9.5,
        zone_weights: [0.96, 0.0, 0.0],
        area_m2: 0.035,
        rad_weight: 0.39,
    },
    PluckedLowModeSpec {
        freq_ratio: 1.20,
        q_rel: 7.0 / 9.5,
        zone_weights: [0.62, 0.0, 0.0],
        area_m2: 0.012,
        rad_weight: 1.25,
    },
    PluckedLowModeSpec {
        freq_ratio: 1.63,
        q_rel: 5.2 / 9.5,
        zone_weights: [0.64, 0.0, 0.0],
        area_m2: 0.004,
        rad_weight: 2.48,
    },
    PluckedLowModeSpec {
        freq_ratio: 1.84,
        q_rel: 5.3 / 9.5,
        zone_weights: [0.43, 0.0, 0.0],
        area_m2: 0.002,
        rad_weight: 1.02,
    },
    PluckedLowModeSpec {
        freq_ratio: 2.14,
        q_rel: 5.4 / 9.5,
        zone_weights: [0.38, 0.0, 0.0],
        area_m2: 0.001,
        rad_weight: 0.84,
    },
    PluckedLowModeSpec {
        freq_ratio: 2.48,
        q_rel: 5.8 / 9.5,
        zone_weights: [0.60, 0.0, 0.0],
        area_m2: 0.002,
        rad_weight: 1.80,
    },
    PluckedLowModeSpec {
        freq_ratio: 2.86,
        q_rel: 5.5 / 9.5,
        zone_weights: [0.56, 0.0, 0.0],
        area_m2: 0.001,
        rad_weight: 1.75,
    },
    PluckedLowModeSpec {
        freq_ratio: 3.36,
        q_rel: 5.8 / 9.5,
        zone_weights: [0.44, 0.0, 0.0],
        area_m2: 0.000,
        rad_weight: 1.05,
    },
];
const GUITAR_LOW_ORDERS: [(usize, usize); 8] = [
    (1, 1),
    (1, 1),
    (2, 1),
    (1, 2),
    (1, 2),
    (3, 1),
    (2, 2),
    (3, 2),
];
const GUITAR_BACK_LOW: [PluckedBackModeSpec; 4] = [
    PluckedBackModeSpec {
        q_rel: 20.0 / 9.5,
        area_m2: 0.024,
    },
    PluckedBackModeSpec {
        q_rel: 18.0 / 9.5,
        area_m2: 0.005,
    },
    PluckedBackModeSpec {
        q_rel: 18.0 / 9.5,
        area_m2: 0.0025,
    },
    PluckedBackModeSpec {
        q_rel: 18.0 / 9.5,
        area_m2: 0.005 / 3.0,
    },
];
const GUITAR_BACK_PROFILE: PluckedBackPlateProfile = PluckedBackPlateProfile {
    modes: GUITAR_BACK_MODES,
    low_modes: &GUITAR_BACK_LOW,
    cont_end_hz: 4_200.0,
    cont_start_ratio: 1.38,
    mass_ratio: 1.55,
    thickness_m: 0.0024,
    density_kg_m3: 850.0,
    length_x_m: 0.36,
    length_y_m: 0.47,
    youngs_x_pa: 11.0e9,
    youngs_y_pa: 1.2e9,
    shear_pa: 0.75e9,
    poisson_xy: 0.32,
    surface_offset_m: 0.075,
};
const GUITAR_CONT_ZONES: [PluckedContinuumZone; 1] = [PluckedContinuumZone {
    base: 1.0,
    slope: 0.0,
    min_weight: 1.0,
}];
const GUITAR_BODY_PROFILE: PluckedBodyProfile = PluckedBodyProfile {
    top_modes: GUITAR_TOP_MODES,
    bridge_zones: 1,
    soundboard_shape: SoundboardShape::FigureEight {
        lower_bout_m: 0.37,
        waist_m: 0.24,
        upper_bout_m: 0.28,
        length_y_m: 0.48,
        aperture_pos_m: [0.0, 0.085, 0.0],
        aperture_area_m2: std::f64::consts::PI * 0.0425 * 0.0425,
        x_shift_m: -0.14,
        tilt_rad: 48.0_f64.to_radians(),
        nx: 5,
        ny: 6,
    },
    low_modes: &GUITAR_LOW_MODES,
    low_mode_orders: &GUITAR_LOW_ORDERS,
    continuum_zones: &GUITAR_CONT_ZONES,
    low_freq_clamp_hz: (50.0, 12_000.0),
    low_q_floor: 1.0,
    low_sigma_clamp: (12.0, 4_000.0),
    bridge_h_ratio_low: 0.32,
    bridge_h_ratio_cont: 0.30,
    cont_start_from_last_low: false,
    cont_start_ratio: 3.65,
    cont_start_min_hz: 720.0,
    cont_end_hz: 14_000.0,
    cont_max_hz: 14_600.0,
    cont_jitter: 0.014,
    cont_q_scale: 1.0,
    cont_q_hf_drop: 0.30,
    cont_q_ref_hz: 2_500.0,
    cont_q_floor: 8.0,
    cont_sigma_clamp: (36.0, 9_500.0),
    cont_wood_lp_exp: 0.60,
    cont_bridge_lp_hz: 8_500.0,
    cont_bridge_lp_exp: 0.25,
    cont_bridge_amp: 0.56,
    cont_rad_amp: 1.62,
    fdn_subspace_modes: 64,
    fdn_port_angle: 0.036,
    fdn_rt60_clamp: (0.05, 0.55),
    cav_q_ratio: 22.0 / 9.5,
    cav_q_clamp: (4.0, 100.0),
    cav_a0_clamp_hz: (65.0, 165.0),
};

fn to_plucked_spec(s: GuitarStringSpec) -> PluckedStringSpec {
    PluckedStringSpec {
        open_midi: s.open_midi,
        open_freq_hz: s.open_freq_hz,
        open_length_m: s.open_length_m,
        linear_mass_kg_m: s.linear_mass_kg_m,
        tension_n: s.tension_n,
        inharm_b: s.inharm_b,
        axial_ea_n: s.axial_ea_n,
        is_wound: s.is_wound_bass,
    }
}

fn guitar_string_params(p: &GuitarPhysicalParams, is_wound: bool) -> PluckedStringParams {
    // Woodhouse (2004) / Chaigne nylon viscoelastic loss constants converted from Hz to kHz units.
    let (base_s0, base_s1_khz, base_visco_khz2) = if is_wound {
        (0.42, 1.05, 0.115)
    } else {
        (0.38, 0.95, 0.190)
    };
    PluckedStringParams {
        sigma0_s_inv: base_s0 * p.string_damping_scale,
        sigma1_s_inv_khz: base_s1_khz * p.string_damping_scale,
        hf_loss_s_inv_khz2: base_visco_khz2 * p.string_hf_loss_scale * p.string_damping_scale,
        release_damp_s_inv: p.string_release_mute_s_inv,
        pol_detune_ratio: p.string_pol_detune,
        axial_ea_ratio: p.string_sav_alpha_scale,
        horiz_damp_ratio: 0.58,
        // Downstream buzz fret sits ~1 semitone (5.6%) past the stopped fret.
        fret_barrier: Some((p.fret_clearance_mm * 1.0e-3, p.fret_stiffness_k, 0.056)),
    }
}

#[inline]
fn pluck_beta(p: &GuitarPhysicalParams, dist_offset_m: f64, active_len_m: f64) -> f64 {
    let x_m = (p.pluck_distance_m + dist_offset_m).clamp(0.055, 0.30);
    (x_m / active_len_m).clamp(0.08, 0.485)
}

fn guitar_body_tuning(
    p: &GuitarPhysicalParams,
    size_scale: f64,
    room_mix: f64,
) -> PluckedBodyTuning {
    PluckedBodyTuning {
        cavity: PluckedCavityKind::HelmholtzOpen {
            cavity_vol_m3: 0.0155,
            a0_hz: p.body_a0_freq_hz,
            cav_rad_ratio: p.cavity_rad_mix,
        },
        t1_freq_hz: p.body_t1_freq_hz,
        top_mass_kg: p.body_top_mass_kg,
        q_factor: 9.5,
        hf_rolloff_hz: p.body_hf_rolloff_hz,
        mic_distance_m: p.body_mic_distance_m * 0.72,
        room_rt60_s: p.room_fdn_rt60_s,
        size_scale,
        room_mix: if p.room_fdn_wet > 1.0e-12 {
            room_mix
        } else {
            0.0
        },
        zone_gains: [1.0; 3],
    }
}

/// Multiphysics 6-string Classical Nylon Guitar implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct ClassicalGuitar {
    params: GuitarPhysicalParams,
    engine: PluckedEngine,
}

impl ClassicalGuitar {
    /// Constructs a new [`ClassicalGuitar`] with verified SI parameters at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, GuitarPhysicalParams::default())
    }

    /// Constructs a [`ClassicalGuitar`] from a deserialized [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        let params = GuitarPhysicalParams::from_preset(preset)?;
        Self::with_params(sample_rate_hz, params)
    }

    /// Constructs a [`ClassicalGuitar`] from a Stage-1 SI preset and optional Stage-2 passive
    /// [`PassiveBodyBpttPreset`].
    pub fn from_presets(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<Self, &'static str> {
        let mut g = Self::from_preset(sample_rate_hz, preset)?;
        if let Some(bp) = bptt_preset {
            g.apply_body_bptt_preset(bp)?;
        }
        Ok(g)
    }

    /// Constructs a [`ClassicalGuitar`] from explicit [`GuitarPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: GuitarPhysicalParams,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let string_specs: Vec<PluckedStringSpec> = GUITAR_STRING_SPECS
            .iter()
            .copied()
            .map(to_plucked_spec)
            .collect();
        let string_params = guitar_string_params(&params, false);
        let body_tuning = guitar_body_tuning(&params, 1.0, 1.0);
        let engine = PluckedEngine::with_coupled_back_plate(
            PluckedEngineConfig {
                string_specs: &string_specs,
                string_params: &string_params,
                body_profile: &GUITAR_BODY_PROFILE,
                body_tuning: &body_tuning,
                bridge_coupling: PluckedBridgeCoupling {
                    v_clamp: (0.02, 3.0),
                    h_ratio: 0.24,
                    pol_ratio: 1.8,
                },
                default_last_string: 0,
                output_gain: OUTPUT_GAIN,
                sympathetic_bridge_coupling: false,
            },
            sample_rate_hz,
            PluckedCoupledBackPlateConfig {
                profile: GUITAR_BACK_PROFILE,
                t1_freq_hz: params.body_back_freq_hz,
            },
        )?;
        let mut guitar = Self { params, engine };
        guitar.apply_all_params_internal();
        Ok(guitar)
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &GuitarPhysicalParams {
        &self.params
    }

    /// Enables or disables physical rosewood back-plate radiation for verification.
    pub fn set_back_radiation_enabled(&mut self, enabled: bool) {
        self.engine.body_mut().set_back_radiation_enabled(enabled);
    }

    /// Returns the coupled rosewood modal mass (`kg`).
    pub fn back_plate_modal_mass_kg(&self) -> f64 {
        self.engine.body().back_plate_modal_mass_kg()
    }

    /// Returns active rosewood back-plate modal energy (`J`).
    pub fn back_plate_energy_j(&self) -> f64 {
        self.engine.body().back_plate_energy_j()
    }

    /// Returns the unified coupled guitar body.
    pub fn body(&self) -> &GuitarBody {
        self.engine.body()
    }

    /// Exports guitar-modal and FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.engine.body().gpu_body_tables()
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.engine.last_bridge_drive()
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.engine.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled body.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        if preset.instrument != "classical_guitar" {
            return Err("BPTT preset instrument slug mismatch");
        }
        self.engine.apply_body_bptt_preset(preset)
    }

    /// Clears any active Stage-2 BPTT overlay and restores pure Stage-1 SI operators.
    pub fn clear_body_bptt_preset(&mut self) {
        self.engine.clear_body_bptt_preset();
    }

    /// Returns `true` if a string is currently executing live finger planting or pluck draw.
    #[inline]
    pub fn any_pluck_engaged(&self) -> bool {
        self.engine
            .strings()
            .iter()
            .any(PluckedString::is_pluck_active)
    }

    /// Steps one frame returning stereo output and bridge impulses.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        self.engine.step_frame_with_bridge_drive()
    }

    /// Steps one frame in `f64` precision through the shared plucked engine.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        self.engine.step_frame_f64()
    }

    fn allocate_string_for_note(&self, midi: u8) -> usize {
        let strings = self.engine.strings();
        for (idx, st) in strings.iter().enumerate() {
            if st.spec.open_midi == midi {
                return idx;
            }
        }
        let mut best_idx = 0;
        let mut best_cost = f64::INFINITY;
        for (idx, st) in strings.iter().enumerate() {
            if midi < st.spec.open_midi {
                continue;
            }
            let fret = midi - st.spec.open_midi;
            if fret > 19 {
                continue;
            }
            let same_note_bonus = if st.active_midi == midi && st.last_pluck_seq > 0 {
                -4.0
            } else {
                0.0
            };
            let busy_penalty = if st.key_down && st.active_midi != midi {
                if st.active_fret == 0 { 4.2 } else { 3.0 }
            } else {
                0.0
            };
            let energy = st.total_energy_j();
            let ring_penalty = if st.active_midi != midi {
                let weight = if st.active_fret == 0 { 2.0 } else { 1.4 };
                weight * (energy / (energy + 1.0e-5))
            } else {
                0.0
            };
            let recent_open_penalty = if st.active_fret == 0
                && st.last_pluck_seq > 0
                && self
                    .engine
                    .pluck_sequence()
                    .saturating_sub(st.last_pluck_seq)
                    <= 1
                && fret > 0
            {
                5.5
            } else {
                0.0
            };
            let fret_f = f64::from(fret);
            let fret_cost = if fret <= 7 {
                fret_f * 0.90
            } else {
                7.0 * 0.90 + (fret_f - 7.0) * 1.85
            };
            let recency_tie = st.last_pluck_seq as f64 * 1.0e-6;
            let cost = fret_cost
                + busy_penalty
                + ring_penalty
                + recent_open_penalty
                + same_note_bonus
                + recency_tie;
            if cost < best_cost {
                best_cost = cost;
                best_idx = idx;
            }
        }
        if best_cost.is_finite() {
            best_idx
        } else if midi < GUITAR_STRING_SPECS[0].open_midi {
            0
        } else {
            NUM_GUITAR_STRINGS - 1
        }
    }

    fn macro_modifiers(&self) -> PluckedMacroMods {
        self.engine.macro_modifiers()
    }

    fn apply_all_params_internal(&mut self) {
        let m = self.macro_modifiers();
        let lossless_audit = self.engine.lossless_audit();
        let mut work_j = 0.0;
        for st in self.engine.strings_mut() {
            let sparams = guitar_string_params(&self.params, st.spec.is_wound);
            let beta = pluck_beta(&self.params, m.exciter_pos_delta * 0.08, st.active_length_m);
            let nail_w = self
                .params
                .pluck_nail_width_m
                .clamp(0.00025, self.params.pluck_flesh_width_m);
            work_j += st.tune_fretted(
                st.active_midi,
                &sparams,
                m.inharm,
                m.decay,
                beta,
                self.params.pluck_flesh_width_m,
                nail_w,
                0.22,
            );
            if !st.key_down && !lossless_audit {
                st.apply_release_damping(self.params.string_release_mute_s_inv);
            }
        }
        self.engine.record_external_work_j(work_j);
        self.engine
            .set_bridge_lever_ratio(self.params.bridge_lever_ratio);
        let tuning = guitar_body_tuning(&self.params, m.size, m.mic_wet);
        self.engine.apply_body_tuning(&tuning);
    }
}

impl Instrument for ClassicalGuitar {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        self.engine.prepare(sample_rate_hz)
    }

    fn reset(&mut self) {
        let string_params = guitar_string_params(&self.params, false);
        let beta = pluck_beta(&self.params, 0.0, 0.650);
        self.engine.reset(
            &string_params,
            |_| beta,
            Some(self.params.string_release_mute_s_inv),
        );
        self.apply_all_params_internal();
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let s_idx = self.allocate_string_for_note(note);
        let m = self.macro_modifiers();
        let dist_off_m = m.exciter_pos_delta * 0.08;
        let seq = self.engine.next_pluck_seq();
        let expression = self.engine.expression();
        let pitch_bend = self.engine.pitch_bend_semi();
        let lossless_audit = self.engine.lossless_audit();
        self.engine.set_last_plucked_string_for_channel(0, s_idx);
        let vel_eff = (velocity * expression).clamp(0.0, 1.0);
        if vel_eff <= 0.0 {
            return;
        }
        let vel_dist_shift_m = -self.params.pluck_vel_shift_m * (vel_eff - 0.50);
        let work_j = {
            let st = &mut self.engine.strings_mut()[s_idx];
            let sparams = guitar_string_params(&self.params, st.spec.is_wound);
            st.last_pluck_seq = seq;
            st.active_channel = 0;
            let fret_len = st.spec.open_length_m
                * 2.0_f64.powf(-f64::from(note.saturating_sub(st.spec.open_midi)) / 12.0);
            let beta = pluck_beta(
                &self.params,
                dist_off_m + vel_dist_shift_m,
                fret_len.clamp(0.14, 0.72),
            );
            let digit_scale = if st.spec.is_wound { 1.35 } else { 1.0 };
            let flesh_w = self.params.pluck_flesh_width_m * digit_scale;
            let nail_w = (self.params.pluck_nail_width_m * digit_scale).clamp(0.00025, flesh_w);
            let nail_share =
                ((0.14 + 0.10 * vel_eff) * m.hardness.clamp(0.5, 1.8)).clamp(0.08, 0.25);
            let mut work_j = st.tune_fretted(
                note, &sparams, m.inharm, m.decay, beta, flesh_w, nail_w, nail_share,
            );
            work_j += st.update_tension_bend(0.0, pitch_bend);
            let angle = if st.spec.is_wound {
                self.params.pluck_angle_apoyando
            } else {
                self.params.pluck_angle_tirando
            };
            let rho_str = if st.spec.is_wound { 5_800.0 } else { 1_140.0 };
            let string_radius_m = (st.spec.linear_mass_kg_m / (std::f64::consts::PI * rho_str))
                .sqrt()
                .clamp(8.0e-5, 2.0e-3);
            let tip_radius_m = self.params.pluck_tip_radius_m;
            let mu_k = self.params.pluck_friction_mu_kinetic;
            let mu_s = mu_k + self.params.pluck_friction_delta_mu;
            let contact_stiffness_hertz = hertz_contact_stiffness(
                self.params.pluck_youngs_modulus_pa,
                tip_radius_m,
                string_radius_m,
            );
            let trigger = PluckTriggerParams {
                velocity: vel_eff,
                beta,
                primary_width_m: flesh_w,
                edge_width_m: nail_w,
                edge_share: nail_share,
                force_min_n: self.params.pluck_force_min_n,
                force_max_n: self.params.pluck_force_max_n,
                stiffness_n_m: self.params.pluck_stiffness_k * m.hardness,
                damping_ns_m: self.params.pluck_damping_c,
                release_time_s: self.params.pluck_release_time_s,
                angle_rad: angle,
                plant_duration_s: 0.0016,
                plant_damp_s_inv: 2_600.0,
                inharm_mod: m.inharm,
                slip_width_m: tip_radius_m,
                tip_mass_kg: self.params.pluck_tip_mass_kg,
                friction_mu_static: mu_s,
                friction_mu_kinetic: mu_k,
                contact_stiffness_hertz,
                string_radius_m,
                bevel_angle_rad: self.params.pluck_bevel_angle_rad,
            };
            st.trigger_pluck(&trigger, lossless_audit);
            work_j
        };
        self.engine.record_external_work_j(work_j);
    }

    fn note_off(&mut self, note: u8) {
        self.engine.note_off(note, |st| {
            let mult = if st.active_fret == 0 { 0.48 } else { 1.0 };
            self.params.string_release_mute_s_inv * mult
        });
    }

    fn set_pedal(&mut self, pedal: f64) {
        self.engine.set_pedal(pedal);
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        self.engine.set_global_pitch_bend(semitones);
    }

    fn set_expression(&mut self, value: f64) {
        self.engine.set_expression(value);
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if self.engine.set_macros(params) {
            self.apply_all_params_internal();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.engine.process_block(out_left, out_right);
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.engine.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        self.engine.energy_ledger()
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        self.engine.primitive_usage()
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        match preset {
            Some(preset) => ClassicalGuitar::apply_body_bptt_preset(self, preset),
            None => {
                self.clear_body_bptt_preset();
                Ok(())
            }
        }
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &GUITAR_PARAM_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        let params = GuitarPhysicalParams::from_slice(theta)?;
        self.params = params;
        self.apply_all_params_internal();
        let mods = self.macro_modifiers();
        self.engine
            .rebuild_body_radiation(self.params.body_mic_distance_m * 0.72, mods.size)?;
        Ok(())
    }
}
