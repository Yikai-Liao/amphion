//! Multiphysics **Classical Guitar** (`ClassicalGuitar`) built strictly on the 4-primitive
//! Port-Hamiltonian narrow waist: 6 coupled 2-polarization nylon/wound strings with
//! Risse-Hélie-Bilbao (DAFx25) drift-regulated `QuarticStretching` SAV, live real-time
//! distributed flesh+nail viscoelastic `PluckExciter`, passive unilateral
//! `UnilateralBarrierBedSav` fret-buzz barriers, simultaneous 7-port conservative
//! `DiracJunction::solve_schur_ports` bridge-slope saddle coupling (`F = -T dy/dx`),
//! orthotropic fan-braced spruce top plate + rosewood back plate + rank-1 pneumatic
//! `HelmholtzCavityPort` (`A_0 ~ 98 Hz`, `T(1,1) ~ 210 Hz`, `B(1,1) ~ 256 Hz`),
//! causal finite-distance 3D Rayleigh radiation, close-mic studio `SubspaceFdnCoupler` with
//! true dry `room_mix == 0.0`, and zero-alloc Stage-2 `PassiveBodyBpttPreset` support.

/// Coupled spruce top plate, rosewood back plate, Helmholtz soundhole cavity, and studio FDN.
pub mod body;
/// Physical SI parameters, passive bounds, and 6-string nylon/wound specs.
pub mod params;
mod schur;
/// 2-polarization classical guitar string with SAV stretching, pluck, and fret buzz.
pub mod string;

pub use body::GuitarBody;
pub use params::{
    GUITAR_PARAM_BOUNDS, GUITAR_PARAM_COUNT, GUITAR_STRING_SPECS, GuitarPhysicalParams,
    GuitarStringSpec, NUM_GUITAR_STRINGS,
};
pub use string::GuitarString;

use super::bowed::couple_banks_cayley_2way;
use super::gpu_tables::ChordophoneGpuBodyTables;
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset,
    PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};
use schur::GuitarSchurBridge;

/// Nominal concert output level scaling (headroom-preserving close-mic VST3 output ~ -18 LUFS).
const OUTPUT_GAIN: f64 = 18.0;

/// Multiphysics 6-string Classical Nylon Guitar implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct ClassicalGuitar {
    sample_rate_hz: f64,
    dt: f64,
    params: GuitarPhysicalParams,
    strings: Box<[GuitarString]>,
    body: GuitarBody,
    bridge: GuitarSchurBridge,
    pluck_seq: u64,
    pedal: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    lossless_audit: bool,
    dirac_counters: PrimitiveUsageCounters,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    last_bridge_drive: (f64, f64),
    rad_b0: f64,
    rad_b1: f64,
    rad_a1: f64,
    rad_prev_x_l: f64,
    rad_prev_x_r: f64,
    rad_prev_y_l: f64,
    rad_prev_y_r: f64,
    rad_dc_alpha: f64,
    rad_dc_l: f64,
    rad_dc_r: f64,
}

/// Bilinear (Tustin) coefficients `(b0, b1, a1)` for finite-distance 3D spherical-wave Rayleigh
/// acoustic radiation `H(s) = (s + c_air / r_mic) / (s + c_air / a_eff)` (Kinsler & Frey Ch. 7):
/// `y[n] = b0 * x[n] + b1 * x[n-1] + a1 * y[n-1]`.
#[inline]
fn rayleigh_nearfield_coeffs(plate_radius_m: f64, mic_distance_m: f64, dt: f64) -> (f64, f64, f64) {
    const C_AIR: f64 = 343.2;
    let a_eff = plate_radius_m.clamp(0.10, 0.28);
    let r_mic = mic_distance_m.clamp(0.20, 2.0);
    let ha = 0.5 * (C_AIR / a_eff) * dt;
    let hr = 0.5 * (C_AIR / r_mic) * dt;
    let inv = 1.0 / (1.0 + ha);
    ((1.0 + hr) * inv, (hr - 1.0) * inv, (1.0 - ha) * inv)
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
        let mut strings_vec = Vec::with_capacity(NUM_GUITAR_STRINGS);
        for &spec in &GUITAR_STRING_SPECS {
            let mut st = GuitarString::new(spec, &params, sample_rate_hz)?;
            // Idle unplucked strings rest gently under guitarist thumb/palm damping until plucked.
            st.apply_release_damping(params.string_release_mute_s_inv);
            strings_vec.push(st);
        }
        let body = GuitarBody::new(&params, sample_rate_hz)?;
        let dt = 1.0 / sample_rate_hz;
        let (rad_b0, rad_b1, rad_a1) =
            rayleigh_nearfield_coeffs(params.body_plate_radius_m, params.body_mic_distance_m, dt);
        Ok(Self {
            sample_rate_hz,
            dt,
            params,
            strings: strings_vec.into_boxed_slice(),
            body,
            bridge: GuitarSchurBridge::new(),
            pluck_seq: 0,
            pedal: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            last_bridge_drive: (0.0, 0.0),
            rad_b0,
            rad_b1,
            rad_a1,
            rad_prev_x_l: 0.0,
            rad_prev_x_r: 0.0,
            rad_prev_y_l: 0.0,
            rad_prev_y_r: 0.0,
            rad_dc_alpha: 1.0 - (-std::f64::consts::TAU * 42.0 * dt).exp(),
            rad_dc_l: 0.0,
            rad_dc_r: 0.0,
        })
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &GuitarPhysicalParams {
        &self.params
    }

    /// Borrows the coupled classical guitar body.
    pub fn body(&self) -> &GuitarBody {
        &self.body
    }

    /// Exports 512-mode GPU spruce top + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.body.gpu_body_tables()
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.last_bridge_drive
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.body.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled body.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        let (_, _, _, _, _, size_sc, mic_wet) = self.macro_modifiers();
        self.body
            .apply_bptt_preset(&self.params, size_sc, mic_wet, preset)
    }

    /// Returns `true` if any string is currently executing live finger planting or pluck draw.
    #[inline]
    pub fn any_pluck_engaged(&self) -> bool {
        self.strings.iter().any(GuitarString::is_pluck_active)
    }

    /// Steps one frame returning `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h))`.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        let lr = self.step_frame_f64();
        (lr, self.last_bridge_drive)
    }

    /// Classical-guitarist ergonomic 6-string fingering allocator:
    /// - Re-plucks an exact matching open or already-stopped pitch on the same string.
    /// - Strongly preserves open campanella pedal / bass strings while allowing natural
    ///   1st..5th-position fretted voice-leading along the same string.
    fn allocate_string_for_note(&self, midi: u8) -> usize {
        // 1. Re-pluck exact matching open string immediately.
        for (idx, st) in self.strings.iter().enumerate() {
            if st.spec.open_midi == midi {
                return idx;
            }
        }
        // 2. Score all strings capable of stopping `midi` within `0..=19` frets.
        let mut best_idx = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (idx, st) in self.strings.iter().enumerate() {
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
            // Protect immediately preceding open arpeggio/campanella pedal strings from fretted
            // stealing (e.g. open B3 before C4), while allowing natural 1st..5th-position fretted
            // voice-leading along the same string (e.g. G3 -> A3 or C4 -> A3 on the G string)
            // rather than forcing unplayable fret-7..12 jumps onto lower strings.
            let busy_penalty = if st.key_down && st.active_midi != midi {
                if st.active_fret == 0 {
                    4.2
                } else {
                    3.0
                }
            } else {
                0.0
            };
            let e = st.total_energy_j();
            let ring_penalty = if st.active_midi != midi {
                let weight = if st.active_fret == 0 { 2.0 } else { 1.4 };
                weight * (e / (e + 1.0e-5))
            } else {
                0.0
            };
            let recent_open_penalty = if st.active_fret == 0
                && st.last_pluck_seq > 0
                && self.pluck_seq.saturating_sub(st.last_pluck_seq) <= 1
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
            let recency_tie = (st.last_pluck_seq as f64) * 1.0e-6;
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

    fn macro_modifiers(&self) -> (f64, f64, f64, f64, f64, f64, f64) {
        let m = &self.macros;
        let hardness = 0.65 + 0.70 * m.exciter_hardness;
        let dist_off_m = (m.exciter_position - 0.5) * 0.08;
        let inharm = 0.50 + 1.00 * m.resonator_inharmonicity;
        let decay = 1.0 / (0.60 + 0.80 * m.resonator_decay_time);
        let bridge = 0.50 + 1.00 * m.body_coupling;
        let size = 0.85 + 0.30 * m.body_size;
        // True dry decoupling at `body_mic_distance == 0.0` (default 0.5 -> 1.0).
        let mic_wet = 2.0 * m.body_mic_distance;
        (hardness, dist_off_m, inharm, decay, bridge, size, mic_wet)
    }

    /// Steps one frame in `f64` precision across all 6 strings, bridge Schur junctions,
    /// spruce/back plates, Helmholtz soundhole cavity, and studio `SubspaceFdnCoupler`.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let (_, _, _, _, bridge_mod, _, _) = self.macro_modifiers();
        let c_bridge_v = (self.params.bridge_lever_ratio * bridge_mod).clamp(0.02, 3.0);
        let c_bridge_h = 0.24 * c_bridge_v;
        let kappa_vh = 1.8 * c_bridge_v;

        let mut step_diss_j = 0.0_f64;
        let mut step_ext_work_j = 0.0_f64;

        // 1. Local 2-polarization string evolution (live flesh planting / live viscoelastic
        //    PluckExciter draw & slip release / unilateral fret buzz + DAFx25 SAV) with exact
        //    analytical per-step dissipation and finger port work.
        for s in 0..NUM_GUITAR_STRINGS {
            let (d, w) = self.strings[s].step_local(dt, self.lossless_audit);
            step_diss_j += d;
            step_ext_work_j += w;
        }

        // 2. Conservative saddle polarization exchange (vertical <-> horizontal) + simultaneous
        //    7-port conservative bridge-slope Schur coupling (`F_bridge = -T dy/dx` -> top plate).
        for s in 0..NUM_GUITAR_STRINGS {
            let st = &mut self.strings[s];
            couple_banks_cayley_2way(
                &mut st.vert_bank,
                &st.pol_v_acc,
                &mut st.horiz_bank,
                &st.pol_h_acc,
                kappa_vh,
                dt,
                &mut self.dirac_counters,
            );
        }
        let imp_v = self
            .bridge
            .couple_vertical_bridge(&mut self.strings, &mut self.body, c_bridge_v, dt);
        let imp_h = self
            .bridge
            .couple_horizontal_bridge(&mut self.strings, &mut self.body, c_bridge_h, dt);
        self.last_bridge_drive = (imp_v, imp_h);

        // 3. Coupled spruce top + rosewood back + rank-1 pneumatic Helmholtz soundhole cavity
        //    with exact analytical dissipation (zero back-solving).
        let (u_h_mid, bc_diss) = self.body.step_plates_and_cavity_with_diss(dt);
        if !self.lossless_audit {
            step_diss_j += bc_diss;
        }

        // 4. Orthogonal modal-subspace studio FDN (exact analytical dissipation & true dry 0.0).
        let (fdn_lr, fdn_diss) = self.body.step_fdn_with_diss();
        if !self.lossless_audit {
            step_diss_j += fdn_diss;
        }

        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j += step_ext_work_j;

        let (rad_l, rad_r) = self.body.radiate_stereo(u_h_mid, fdn_lr, &self.params);
        // Causal finite-distance 3D spherical-wave Rayleigh radiation impedance
        // `H(s) = (s + c_air / r_mic) / (s + c_air / a_eff)` + finite-baffle DC zero (`28 Hz`).
        let y_l = self.rad_b0 * rad_l + self.rad_b1 * self.rad_prev_x_l + self.rad_a1 * self.rad_prev_y_l;
        let y_r = self.rad_b0 * rad_r + self.rad_b1 * self.rad_prev_x_r + self.rad_a1 * self.rad_prev_y_r;
        self.rad_prev_x_l = rad_l;
        self.rad_prev_x_r = rad_r;
        self.rad_prev_y_l = y_l;
        self.rad_prev_y_r = y_r;
        self.rad_dc_l += self.rad_dc_alpha * (y_l - self.rad_dc_l);
        self.rad_dc_r += self.rad_dc_alpha * (y_r - self.rad_dc_r);
        let p_l = y_l - self.rad_dc_l;
        let p_r = y_r - self.rad_dc_r;
        let bright_scale = 0.70 + 0.60 * self.macros.resonator_brightness;
        let gain = OUTPUT_GAIN * bright_scale;
        (p_l * gain, p_r * gain)
    }

    fn apply_all_params_internal(&mut self) {
        let (_, dist_off_m, inharm, decay, _, size, mic_wet) = self.macro_modifiers();
        for st in self.strings.iter_mut() {
            st.apply_params(&self.params, inharm, decay, dist_off_m);
            if !st.key_down && !self.lossless_audit {
                st.apply_release_damping(self.params.string_release_mute_s_inv);
            }
        }
        self.body.apply_params(&self.params, size, mic_wet);
        let (b0, b1, a1) = rayleigh_nearfield_coeffs(
            self.params.body_plate_radius_m * size,
            self.params.body_mic_distance_m,
            self.dt,
        );
        self.rad_b0 = b0;
        self.rad_b1 = b1;
        self.rad_a1 = a1;
    }
}

impl Instrument for ClassicalGuitar {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        let (_, _, _, _, _, size, _) = self.macro_modifiers();
        let (b0, b1, a1) = rayleigh_nearfield_coeffs(
            self.params.body_plate_radius_m * size,
            self.params.body_mic_distance_m,
            self.dt,
        );
        self.rad_b0 = b0;
        self.rad_b1 = b1;
        self.rad_a1 = a1;
        self.rad_dc_alpha = 1.0 - (-std::f64::consts::TAU * 42.0 * self.dt).exp();
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.body.prepare(sample_rate_hz)?;
        Ok(())
    }

    fn reset(&mut self) {
        for st in self.strings.iter_mut() {
            st.reset(&self.params);
            if !self.lossless_audit {
                st.apply_release_damping(self.params.string_release_mute_s_inv);
            }
        }
        self.body.reset();
        self.pluck_seq = 0;
        self.pedal = 0.0;
        self.pitch_bend_semi = 0.0;
        self.expression = 1.0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.last_bridge_drive = (0.0, 0.0);
        self.rad_prev_x_l = 0.0;
        self.rad_prev_x_r = 0.0;
        self.rad_prev_y_l = 0.0;
        self.rad_prev_y_r = 0.0;
        self.rad_dc_l = 0.0;
        self.rad_dc_r = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let s_idx = self.allocate_string_for_note(note);
        let (hardness, dist_off_m, inharm, decay, _, _, _) = self.macro_modifiers();
        self.pluck_seq += 1;
        let st = &mut self.strings[s_idx];
        st.last_pluck_seq = self.pluck_seq;
        st.tune_to_midi(note, &self.params, inharm, decay, dist_off_m);
        let ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        st.vert_bank.set_pitch_ratio(ratio);
        st.horiz_bank.set_pitch_ratio(ratio);
        let vel_eff = (velocity * self.expression.clamp(0.25, 1.35)).clamp(0.05, 1.0);
        st.trigger_pluck(
            vel_eff,
            &self.params,
            hardness,
            dist_off_m,
            inharm,
            self.lossless_audit,
        );
    }

    fn note_off(&mut self, note: u8) {
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    st.apply_release_damping(self.params.string_release_mute_s_inv);
                }
            }
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
        }
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            let ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
            for st in self.strings.iter_mut() {
                st.vert_bank.set_pitch_ratio(ratio);
                st.horiz_bank.set_pitch_ratio(ratio);
            }
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            // Keep expression neutral at 1.0 when zeroed by unforced passive audits.
            self.expression = if value <= 1e-6 {
                1.0
            } else {
                value.clamp(0.1, 1.5)
            };
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if params.is_valid() {
            self.macros = *params;
            self.apply_all_params_internal();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        let frames = out_left.len().min(out_right.len());
        for f in 0..frames {
            let (l, r) = self.step_frame_f64();
            out_left[f] = l as f32;
            out_right[f] = r as f32;
        }
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for st in self.strings.iter_mut() {
            st.set_lossless_audit(enabled);
        }
        self.body.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let mut linear_j = self.body.plates_and_cavity_energy_j();
        let mut nonlinear_j = 0.0_f64;
        for st in self.strings.iter() {
            let (sl, snl) = st.energies_j();
            linear_j += sl;
            nonlinear_j += snl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: self.body.fdn_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.dirac_counters;
        total.merge(self.bridge.usage_counters());
        total.merge(self.body.usage_counters());
        for st in self.strings.iter() {
            total.merge(st.usage_counters());
        }
        total
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        Some(GuitarBody::gpu_spec())
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &GUITAR_PARAM_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = GuitarPhysicalParams::from_slice(theta)?;
        self.apply_all_params_internal();
        Ok(())
    }
}
