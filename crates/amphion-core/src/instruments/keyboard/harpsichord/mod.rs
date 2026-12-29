//! Multiphysics Baroque **Concert Harpsichord** (`Harpsichord` — 羽管键琴) declared cleanly
//! over the shared Layer-2.5 [`super::chassis::PluckedKeyboardEngine`].
//!
//! # Physical Model (French Double-Manual Taskin/Blanchet Inspired, 61 Keys `F1..=F6`)
//! - **Soundboard**: 2.6–3.8 mm tapered orthotropic Alpine spruce curved-bight Reissner-Mindlin
//!   ribbed FEM (`16 x 16 = 256` core eigenmodes with separate physical `8'` and `4'` bridges) +
//!   `128` upper spruce continuum modes (`384` conservatively coupled modes) with Patch-Sinc Rayleigh.
//! - **Strings**: 61-key (`F1..=F6`, MIDI `29..=89`) low-tension yellow-brass bass (`F1..=B2`)
//!   and historical iron treble (`C3..=F6`) wire in switchable `8'` / `8'+4'` choir disposition,
//!   true low Euler-Bernoulli inharmonicity `B`, dual polarization, and Kirchhoff-Carrier SAV.
//! - **Exciter & Damper**: Live real-time compliant quill/delrin [`crate::phs::PluckExciter`]
//!   coupled simultaneously to the soundboard (pre-release chiff, baroque velocity contour,
//!   staggered `8'`/`4'` slip-off), exact passive implicit-midpoint jack-felt cloth dampers,
//!   and subtle passive wooden jack-fall landing tap on key release.
//! - **Room & Workload**: Close-mic 16-ch FWHT [`crate::phs::SubspaceFdnCoupler`] with true dry
//!   `room_mix == 0.0`, exact Gate-G3 [`EnergyLedger`] passivity, and `CpuSimdNative` execution
//!   (single fastest backend, zero duplicate averaged GPU shadow).

use super::chassis::{PluckedKeyboardConfig, PluckedKeyboardEngine};
use super::piano_spec::{
    RadiationAndCavitySpec, RibAndBridgeSpec, SolverConfigSpec, SoundboardPanelSpec,
};
use super::soundboard_fem::{BridgeKeyPoint, SoundboardEigenDiagnostics};
use super::string_scale::{PluckedChoirSpec, PluckedKeySpec};
use super::upper_body::CoupledSoundboardBodyConfig;
use crate::MacroParams;
use crate::instruments::{BodyGpuSpec, Instrument, PhysicalParamBound};
use crate::math::geometry::eval_smooth_rim_y;
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};
use std::f64::consts::PI;

/// Lowest MIDI note of the 61-key French baroque harpsichord (`F1`, `43.65 Hz`).
pub const HARPSICHORD_LOWEST_MIDI: u8 = 29;
/// Highest MIDI note of the 61-key French baroque harpsichord (`F6`, `1396.91 Hz`).
pub const HARPSICHORD_HIGHEST_MIDI: u8 = 89;
/// Total key count (`F1..=F6` = 61 keys).
pub const HARPSICHORD_NUM_KEYS: usize = 61;
/// Number of calibratable SI physical parameters for [`Harpsichord`].
pub const HARPSICHORD_PARAM_COUNT: usize = 16;

/// Switchable harpsichord choir registration (`8'` solo vs coupled `8' + 4'` concert plein-jeu).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HarpsichordDisposition {
    /// Single 8' manual stop (warm cantabile dual-polarization brass/iron choir).
    EightFoot,
    /// Coupled 8' + 4' baroque concert registration (staggered octave shimmer).
    #[default]
    EightPlusFour,
}

/// Strictly bounded SI physical parameters for [`Harpsichord`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarpsichordPhysicalParams {
    /// Compliant quill/delrin plectrum tip bending stiffness (`N / m`).
    pub pluck_stiffness_k: f64,
    /// Compliant plectrum viscoelastic damping (`N * s / m`).
    pub pluck_damping_c: f64,
    /// Nominal mid-keyboard plectrum slip-off force (`N`).
    pub pluck_slip_force_n: f64,
    /// Global pluck point ratio offset `Delta(x_p / L)`.
    pub pluck_beta_offset: f64,
    /// Pluck angle relative to soundboard normal (`rad`).
    pub pluck_angle_rad: f64,
    /// Physical quill tip contact width (`m`).
    pub pluck_tip_width_m: f64,
    /// Secondary 4' octave choir slip-force balance ratio.
    pub choir4_level_scale: f64,
    /// Mean physical jack stagger between 8' and 4' slip-off (`s`).
    pub choir4_stagger_s: f64,
    /// Global brass/iron string modal damping multiplier.
    pub string_damping_scale: f64,
    /// High-frequency thermoelastic + bridge-pin loss multiplier.
    pub string_hf_loss_scale: f64,
    /// Kirchhoff-Carrier SAV axial stretching multiplier.
    pub string_sav_scale: f64,
    /// Bridge characteristic impedance coupling scale.
    pub bridge_coupling_scale: f64,
    /// Resistive jack-felt damper impedance ratio relative to string `Z_char`.
    pub damper_impedance_ratio: f64,
    /// Passive wooden jack-fall mechanical tap amplitude on key release (`N`).
    pub action_jack_fall_n: f64,
    /// Close-mic studio FDN low-frequency RT60 (`s`).
    pub room_fdn_rt60_s: f64,
    /// Close-mic studio FDN wet radiation scale (`0.0` = anechoic dry).
    pub room_fdn_wet_mix: f64,
}

/// Passive SI parameter bounds for [`Harpsichord`].
pub const HARPSICHORD_PARAM_BOUNDS: [PhysicalParamBound; HARPSICHORD_PARAM_COUNT] = [
    PhysicalParamBound { name: "pluck.stiffness_k", unit: "N/m", min: 120.0, max: 1_200.0, default_value: 290.0, log_scale: true },
    PhysicalParamBound { name: "pluck.damping_c", unit: "N*s/m", min: 0.001, max: 0.050, default_value: 0.0055, log_scale: true },
    PhysicalParamBound { name: "pluck.slip_force_n", unit: "N", min: 0.30, max: 1.20, default_value: 0.68, log_scale: false },
    PhysicalParamBound { name: "pluck.beta_offset", unit: "ratio", min: -0.05, max: 0.06, default_value: 0.0, log_scale: false },
    PhysicalParamBound { name: "pluck.angle_rad", unit: "rad", min: 0.08, max: 0.85, default_value: 0.28, log_scale: false },
    PhysicalParamBound { name: "pluck.tip_width_m", unit: "m", min: 0.0003, max: 0.0025, default_value: 0.00065, log_scale: true },
    PhysicalParamBound { name: "choir4.level_scale", unit: "ratio", min: 0.0, max: 1.40, default_value: 0.96, log_scale: false },
    PhysicalParamBound { name: "choir4.stagger_s", unit: "s", min: 0.0002, max: 0.0055, default_value: 0.0024, log_scale: true },
    PhysicalParamBound { name: "string.damping_scale", unit: "ratio", min: 0.40, max: 2.20, default_value: 1.00, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_scale", unit: "ratio", min: 0.40, max: 2.50, default_value: 1.00, log_scale: true },
    PhysicalParamBound { name: "string.sav_scale", unit: "ratio", min: 0.20, max: 2.50, default_value: 1.00, log_scale: true },
    PhysicalParamBound { name: "bridge.coupling_scale", unit: "ratio", min: 0.40, max: 2.00, default_value: 1.00, log_scale: true },
    PhysicalParamBound { name: "damper.impedance_ratio", unit: "ratio", min: 0.50, max: 8.00, default_value: 3.20, log_scale: true },
    PhysicalParamBound { name: "action.jack_fall_n", unit: "N", min: 0.0, max: 0.25, default_value: 0.018, log_scale: false },
    PhysicalParamBound { name: "room.fdn_rt60_s", unit: "s", min: 0.14, max: 0.85, default_value: 0.46, log_scale: true },
    PhysicalParamBound { name: "room.fdn_wet_mix", unit: "ratio", min: 0.0, max: 0.45, default_value: 0.24, log_scale: false },
];

impl Default for HarpsichordPhysicalParams {
    fn default() -> Self {
        let d = |i: usize| HARPSICHORD_PARAM_BOUNDS[i].default_value;
        Self {
            pluck_stiffness_k: d(0), pluck_damping_c: d(1), pluck_slip_force_n: d(2),
            pluck_beta_offset: d(3), pluck_angle_rad: d(4), pluck_tip_width_m: d(5),
            choir4_level_scale: d(6), choir4_stagger_s: d(7), string_damping_scale: d(8),
            string_hf_loss_scale: d(9), string_sav_scale: d(10), bridge_coupling_scale: d(11),
            damper_impedance_ratio: d(12), action_jack_fall_n: d(13), room_fdn_rt60_s: d(14),
            room_fdn_wet_mix: d(15),
        }
    }
}

impl HarpsichordPhysicalParams {
    fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.pluck_stiffness_k, self.pluck_damping_c, self.pluck_slip_force_n,
            self.pluck_beta_offset, self.pluck_angle_rad, self.pluck_tip_width_m,
            self.choir4_level_scale, self.choir4_stagger_s, self.string_damping_scale,
            self.string_hf_loss_scale, self.string_sav_scale, self.bridge_coupling_scale,
            self.damper_impedance_ratio, self.action_jack_fall_n, self.room_fdn_rt60_s,
            self.room_fdn_wet_mix,
        ];
        for (dst, src) in out.iter_mut().zip(vals) {
            *dst = src;
        }
    }

    fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        if theta.len() != HARPSICHORD_PARAM_COUNT {
            return Err("Harpsichord expects 16 SI physical parameters");
        }
        for (&val, bound) in theta.iter().zip(HARPSICHORD_PARAM_BOUNDS.iter()) {
            if !bound.is_valid(val) {
                return Err("Harpsichord parameter outside passive SI bounds");
            }
        }
        Ok(Self {
            pluck_stiffness_k: theta[0], pluck_damping_c: theta[1], pluck_slip_force_n: theta[2],
            pluck_beta_offset: theta[3], pluck_angle_rad: theta[4], pluck_tip_width_m: theta[5],
            choir4_level_scale: theta[6], choir4_stagger_s: theta[7], string_damping_scale: theta[8],
            string_hf_loss_scale: theta[9], string_sav_scale: theta[10], bridge_coupling_scale: theta[11],
            damper_impedance_ratio: theta[12], action_jack_fall_n: theta[13], room_fdn_rt60_s: theta[14],
            room_fdn_wet_mix: theta[15],
        })
    }
}

/// 61-key French Baroque Concert Harpsichord implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct Harpsichord {
    engine: PluckedKeyboardEngine,
    params: HarpsichordPhysicalParams,
    disposition: HarpsichordDisposition,
    sample_rate_hz: f64,
}

impl Harpsichord {
    /// Constructs a 61-key French Baroque Concert Harpsichord (`8'+4'`) at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, HarpsichordPhysicalParams::default())
    }

    /// Constructs a [`Harpsichord`] from explicit SI [`HarpsichordPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: HarpsichordPhysicalParams,
    ) -> Result<Self, &'static str> {
        let cfg = build_harpsichord_config(&params);
        let engine = PluckedKeyboardEngine::new(cfg, sample_rate_hz)?;
        Ok(Self {
            engine,
            params,
            disposition: HarpsichordDisposition::EightPlusFour,
            sample_rate_hz,
        })
    }

    /// Returns a fast fresh clone with zeroed dynamic state without re-solving the FEM.
    pub fn clone_fresh(&self) -> Self {
        Self {
            engine: self.engine.clone_fresh(),
            params: self.params,
            disposition: self.disposition,
            sample_rate_hz: self.sample_rate_hz,
        }
    }

    /// Switches choir registration between `8'` solo and coupled `8' + 4'` without reallocating.
    #[inline]
    pub fn set_disposition(&mut self, disposition: HarpsichordDisposition) {
        self.disposition = disposition;
        let enable_4 = disposition == HarpsichordDisposition::EightPlusFour
            && self.params.choir4_level_scale > 1e-4;
        self.engine.set_octave_choir_enabled(enable_4);
    }

    /// Returns the active choir registration.
    #[inline]
    pub fn disposition(&self) -> HarpsichordDisposition {
        self.disposition
    }

    /// Sets explicit close-mic `room_mix` (`0.0` = true anechoic dry decoupling, zero FDN leak).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.engine.set_room_mix(room_mix);
    }

    /// Returns current close-mic `room_mix`.
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.engine.room_mix()
    }

    /// Returns physical Euler-Bernoulli inharmonicity coefficient `B` for `midi_note` (`29..=89`).
    pub fn inharmonicity_b(&self, midi_note: u8) -> f64 {
        self.engine.inharmonicity_b(midi_note)
    }

    /// Borrows the active SI [`HarpsichordPhysicalParams`].
    #[inline]
    pub fn physical_params(&self) -> &HarpsichordPhysicalParams {
        &self.params
    }

    /// Returns the most recent net vertical and horizontal bridge forces `(fv, fh)` (`N`).
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.engine.last_bridge_drive()
    }

    /// Runs a full `256x256` harpsichord soundboard FEM eigenresidual and M-orthonormality audit.
    pub fn soundboard_diagnostics(&self) -> Result<SoundboardEigenDiagnostics, &'static str> {
        self.engine.soundboard_diagnostics()
    }

    /// Steps one frame in full `f64` precision with exact Gate-G3 energy telemetry.
    #[inline]
    pub fn step_frame_f64(&mut self) -> [f64; 2] {
        self.engine.step_frame_f64()
    }
}

impl Instrument for Harpsichord {
    fn prepare(&mut self, sample_rate_hz: f64, _max_block_frames: usize) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.engine.prepare(sample_rate_hz)
    }
    fn reset(&mut self) { self.engine.reset(); }
    fn note_on(&mut self, note: u8, velocity: f64) { self.engine.note_on(note, velocity); }
    fn note_off(&mut self, note: u8) { self.engine.note_off(note); }
    fn set_pedal(&mut self, pedal: f64) { self.engine.set_pedal(pedal); }
    fn set_pitch_bend(&mut self, semitones: f64) { self.engine.set_pitch_bend(semitones); }
    fn set_expression(&mut self, value: f64) { self.engine.set_expression(value); }
    fn set_macros(&mut self, params: &MacroParams) { self.engine.set_macros(params); }
    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.engine.process_block(out_left, out_right);
    }
    fn set_lossless_audit(&mut self, enabled: bool) { self.engine.set_lossless_audit(enabled); }
    fn energy_ledger(&self) -> EnergyLedger { self.engine.energy_ledger() }
    fn primitive_usage(&self) -> PrimitiveUsageCounters { self.engine.primitive_usage() }
    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> { None }
    fn physical_param_specs(&self) -> &[PhysicalParamBound] { &HARPSICHORD_PARAM_BOUNDS }
    fn get_physical_params(&self, out: &mut [f64]) { self.params.write_slice(out); }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        let next = HarpsichordPhysicalParams::from_slice(theta)?;
        let key_specs = build_harpsichord_key_specs(&next);
        let enable_4 = self.disposition == HarpsichordDisposition::EightPlusFour
            && next.choir4_level_scale > 1e-4;
        self.engine.apply_physical_updates(
            &key_specs,
            next.pluck_beta_offset,
            next.action_jack_fall_n,
            next.room_fdn_rt60_s,
            next.room_fdn_wet_mix,
            enable_4,
        )?;
        self.params = next;
        Ok(())
    }
}

fn build_harpsichord_config(params: &HarpsichordPhysicalParams) -> PluckedKeyboardConfig {
    let panel = SoundboardPanelSpec {
        length_x_m: 1.44, width_y_m: 0.82, bight_curve_depth: 0.60, bight_curve_exp: 1.50,
        thickness_edge_m: 0.0026, thickness_crown_add_m: 0.0012, crown_shape_exp: 0.85,
        crown_radius_l_m: 0.0, crown_radius_r_m: 0.0, grain_angle_deg: 0.0,
        density_kg_m3: 400.0, young_l_pa: 12.6e9, young_r_pa: 0.78e9, shear_lr_pa: 0.82e9,
        shear_lt_pa: 0.76e9, shear_rt_pa: 0.046e9, poisson_lr: 0.37,
        // Total mounted harpsichord soundboard loss (spruce + liner joint + acoustic air radiation: Q ~ 22..38).
        loss_eta_l: 0.0240, loss_eta_r: 0.0420, loss_eta_lr: 0.0460, loss_eta_rt_shear: 0.0720,
        // 2.6 mm thin spruce harpsichord plate: Mindlin shear softening starts near ~19 kHz.
        mindlin_ref_freq_hz: 19_000.0, mindlin_soft_exp: 1.15, rim_rot_stiffness_nm_rad_m: 1_900.0,
    };
    let ribs_bridge = RibAndBridgeSpec {
        rib_count: 10, rib_width_m: 0.012, rib_height_center_m: 0.016, rib_scallop_margin: 0.12,
        rib_young_pa: 12.6e9, rib_density_kg_m3: 400.0, rib_loss_eta: 0.0240,
        treble_bridge_width_m: 0.011, treble_bridge_height_m: 0.013, treble_bridge_taper: 0.28,
        bass_bridge_width_m: 0.012, bass_bridge_height_m: 0.014, bridge_young_pa: 13.8e9,
        bridge_density_kg_m3: 720.0, bridge_loss_eta: 0.0240,
        bridge_cutoff_bass_hz: 11_500.0, bridge_cutoff_treble_hz: 18_500.0,
        bridge_horiz_admittance_ratio: 0.22,
    };
    let radiation = RadiationAndCavitySpec {
        air_sound_speed_m_s: 343.0, air_density_kg_m3: 1.204, cavity_stiffness_n_m5: 1.85e5,
        cavity_loss_eta: 0.055, rim_skirt_depth_m: 0.19, dipole_lowpass_hz: 260.0,
        dipole_gain: 0.44, lid_angle_deg: 36.0, lid_reflect_gain: 0.36,
        mic_l_xyz_m: [0.54, 0.33, 0.54], mic_r_xyz_m: [0.88, 0.47, 0.54],
        pa_to_fullscale: 0.36, dc_blocker_hz: 22.0, room_fdn_coupling: 0.052,
        room_fdn_t60_s: params.room_fdn_rt60_s, room_fdn_hf_damping_hz: 7_200.0,
        room_fdn_wet_mix: params.room_fdn_wet_mix,
    };
    let solver = SolverConfigSpec {
        // Fine 128x72 Rayleigh patch grid (<= 1.13 cm cell) avoids Patch-Sinc null below 15 kHz.
        quad_nx: 32, quad_ny: 24, rad_grid_nx: 128, rad_grid_ny: 72,
        hammer_substeps: 4, max_part_freq_hz: 17_500.0, worker_threads: 2, block_frames: 128,
    };
    let bridge_points = build_harpsichord_bridge_points(&panel, &ribs_bridge);
    let body_cfg = CoupledSoundboardBodyConfig {
        upper_continuum_modes: 96, upper_f_max_hz: 17_500.0, upper_loss_eta_lo: 0.012,
        upper_loss_eta_hi: 0.030, mindlin_ref_freq_hz: 19_000.0, mindlin_soft_exp: 1.12,
        upper_admittance_scale: 1.40, upper_rad_scale: 3.15, board_damping_scale: 1.0,
        fdn_delays_48k: [227, 269, 313, 359, 409, 463, 521, 577, 641, 709, 773, 839, 911, 983, 1051, 1123],
        fdn_rt60_s: params.room_fdn_rt60_s, fdn_lp_cutoff_hz: 7_200.0,
        fdn_port_angle_rad: 0.052, fdn_wet_mix: params.room_fdn_wet_mix,
    };
    PluckedKeyboardConfig {
        lowest_midi: HARPSICHORD_LOWEST_MIDI,
        panel,
        ribs_bridge,
        radiation,
        solver,
        fem_nx: 16,
        fem_ny: 16,
        mobility_ref_key: 31, // C4 (MIDI 60)
        bridge_points,
        body_cfg,
        key_specs: build_harpsichord_key_specs(params),
        symp_gains: (0.018, 0.0, 0.045),
        base_pluck_beta_offset: params.pluck_beta_offset,
        jack_fall_gain_n: params.action_jack_fall_n,
        damper_slew_tau_s: 0.0055,
        octave_choir_enabled: params.choir4_level_scale > 1e-4,
    }
}

/// Builds both the primary `8'` bridge (`0..61`) and the separate French `4'` bridge (`61..122`)
/// glued forward toward the belly rail so both bridges contribute physical mass/stiffness and
/// distinct FEM mode shapes on the soundboard.
fn build_harpsichord_bridge_points(
    panel: &SoundboardPanelSpec,
    rb: &RibAndBridgeSpec,
) -> Vec<BridgeKeyPoint> {
    let ds = 1.05 / HARPSICHORD_NUM_KEYS as f64;
    let mut pts = Vec::with_capacity(2 * HARPSICHORD_NUM_KEYS);
    for ki in 0..HARPSICHORD_NUM_KEYS {
        let s = ki as f64 / (HARPSICHORD_NUM_KEYS - 1) as f64;
        let u = 0.84 - 0.64 * s.powf(0.88);
        let v = (0.24 + 0.50 * s + 0.05 * (PI * s).sin()).clamp(0.10, 0.88);
        let (y_r, _, _) = eval_smooth_rim_y(
            u, panel.length_x_m, panel.width_y_m, panel.bight_curve_depth, panel.bight_curve_exp,
        );
        pts.push(BridgeKeyPoint {
            u, v,
            width_m: rb.treble_bridge_width_m * (1.0 - 0.20 * s),
            height_m: rb.treble_bridge_height_m * (1.0 - rb.treble_bridge_taper * s),
            segment_len_m: ds,
            tangent_angle_rad: (0.50 * y_r).atan2(-0.64 * panel.length_x_m),
            cutoff_hz: rb.bridge_cutoff_bass_hz
                + (rb.bridge_cutoff_treble_hz - rb.bridge_cutoff_bass_hz) * s,
            horiz_admittance_ratio: rb.bridge_horiz_admittance_ratio,
        });
    }
    for ki in 0..HARPSICHORD_NUM_KEYS {
        let s = ki as f64 / (HARPSICHORD_NUM_KEYS - 1) as f64;
        let u4 = (0.71 - 0.56 * s.powf(0.88)).clamp(0.08, 0.82);
        let v4 = (0.20 + 0.48 * s + 0.04 * (PI * s).sin()).clamp(0.08, 0.86);
        let (y_r, _, _) = eval_smooth_rim_y(
            u4, panel.length_x_m, panel.width_y_m, panel.bight_curve_depth, panel.bight_curve_exp,
        );
        pts.push(BridgeKeyPoint {
            u: u4, v: v4,
            width_m: 0.0085 * (1.0 - 0.18 * s),
            height_m: 0.0105 * (1.0 - 0.24 * s),
            segment_len_m: 0.88 * ds,
            tangent_angle_rad: (0.48 * y_r).atan2(-0.56 * panel.length_x_m),
            cutoff_hz: 14_500.0 + 5_500.0 * s,
            // Low-profile 4' bridge transmits dual-pol energy via bridge cant into vertical axis.
            horiz_admittance_ratio: 0.0,
        });
    }
    pts
}

fn build_harpsichord_key_specs(params: &HarpsichordPhysicalParams) -> Vec<PluckedKeySpec> {
    (0..HARPSICHORD_NUM_KEYS)
        .map(|ki| {
            let midi = (HARPSICHORD_LOWEST_MIDI as usize + ki) as f64;
            let kt = ki as f64 / (HARPSICHORD_NUM_KEYS - 1) as f64;
            let f0_8 = 440.0 * ((midi - 69.0) / 12.0).exp2();
            let is_brass = midi < 48.0;
            let len_8 = if is_brass {
                1.72 * (1.42 / 1.72_f64).powf((midi - 29.0) / 19.0)
            } else {
                (0.355 * (523.251_13 / f0_8)).clamp(0.130, 1.44)
            };
            let (young, density, thermo) = if is_brass {
                (1.02e11, 8_500.0, 8.5e-5)
            } else {
                (1.95e11, 7_800.0, 5.5e-5)
            };
            let tension_8 = 56.0 - 12.0 * kt;
            let mu_8 = tension_8 / (4.0 * len_8 * len_8 * f0_8 * f0_8);
            let z_char_8 = (tension_8 * mu_8).sqrt();
            let beta_8 = (0.085 + 0.125 * kt.powf(1.15) + params.pluck_beta_offset).clamp(0.05, 0.38);
            let slip_8 = params.pluck_slip_force_n * (1.16 - 0.32 * kt);

            // Subtle historical 4' octave voicing stretch (+1.4 cents) over separate 4' bridge.
            let f0_4 = 2.0 * f0_8 * 1.000_81;
            let len_4 = (0.50 * len_8).clamp(0.066, 0.88);
            let tension_4 = 0.78 * tension_8;
            let mu_4 = tension_4 / (4.0 * len_4 * len_4 * f0_4 * f0_4);
            let z_char_4 = (tension_4 * mu_4).sqrt();
            let beta_4 = (0.115 + 0.140 * kt.powf(1.15) + params.pluck_beta_offset).clamp(0.07, 0.42);
            let stagger_jit = 0.82 + 0.36 * (((ki * 17 + 3) % 11) as f64 / 10.0);

            PluckedKeySpec {
                main_choir: PluckedChoirSpec {
                    f0_hz: f0_8, length_m: len_8, tension_n: tension_8, young_pa: young,
                    density_kg_m3: density,
                    air_loss_s_inv: (0.20 + 0.85 * kt.powf(1.30)) * params.string_damping_scale,
                    thermoelastic_eta: thermo * 0.72 * params.string_hf_loss_scale,
                    bending_visco_tau_s: 3.0e-9 * params.string_hf_loss_scale,
                    bridge_pin_shear_1khz_s: 0.016 * params.string_hf_loss_scale,
                    bridge_term_frac: 0.0010 + 0.0022 * kt,
                    bridge_coupling_scale: params.bridge_coupling_scale,
                    pol_detune_cents: 0.35 + 0.45 * kt, horiz_decay_ratio: 0.72,
                    pluck_beta: beta_8, pluck_tip_width_m: params.pluck_tip_width_m,
                    pluck_stiffness_k: params.pluck_stiffness_k * (0.90 + 0.28 * kt),
                    pluck_damping_c: params.pluck_damping_c, pluck_slip_force_n: slip_8,
                    pluck_angle_rad: params.pluck_angle_rad,
                    damper_pos_ratio: (beta_8 + 0.073).clamp(0.11, 0.44),
                    damper_pad_width_m: 0.024,
                    damper_resistance_ns_m: params.damper_impedance_ratio * z_char_8,
                    stagger_s: 0.0,
                },
                octave_choir: Some(PluckedChoirSpec {
                    f0_hz: f0_4, length_m: len_4, tension_n: tension_4, young_pa: 1.95e11,
                    density_kg_m3: 7_800.0,
                    air_loss_s_inv: (0.30 + 1.15 * kt.powf(1.25)) * params.string_damping_scale,
                    thermoelastic_eta: 4.2e-5 * params.string_hf_loss_scale,
                    bending_visco_tau_s: 3.2e-9 * params.string_hf_loss_scale,
                    bridge_pin_shear_1khz_s: 0.020 * params.string_hf_loss_scale,
                    bridge_term_frac: 0.0012 + 0.0024 * kt,
                    bridge_coupling_scale: params.bridge_coupling_scale * 0.96,
                    pol_detune_cents: 0.50 + 0.55 * kt, horiz_decay_ratio: 0.74,
                    pluck_beta: beta_4, pluck_tip_width_m: params.pluck_tip_width_m * 0.90,
                    pluck_stiffness_k: params.pluck_stiffness_k * (0.95 + 0.30 * kt),
                    pluck_damping_c: params.pluck_damping_c * 0.85,
                    pluck_slip_force_n: slip_8 * params.choir4_level_scale.max(0.05),
                    pluck_angle_rad: (params.pluck_angle_rad * 0.92).clamp(0.08, 0.85),
                    damper_pos_ratio: (beta_4 + 0.073).clamp(0.14, 0.46),
                    damper_pad_width_m: 0.018,
                    damper_resistance_ns_m: params.damper_impedance_ratio * z_char_4,
                    stagger_s: params.choir4_stagger_s * stagger_jit,
                }),
                bridge_cant_rad: 0.16,
                max_part_freq_hz: 17_500.0,
                sav_scale: params.string_sav_scale,
            }
        })
        .collect()
}
