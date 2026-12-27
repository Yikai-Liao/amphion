//! Multiphysics **Classical Guitar** (`ClassicalGuitar`) built strictly on the 4-primitive
//! Port-Hamiltonian narrow waist: 6 coupled 2-polarization nylon/wound strings with
//! Risse-Hélie-Bilbao (DAFx25) drift-regulated `QuarticStretching` SAV, viscoelastic
//! fingertip+nail `PluckExciter`, unilateral `UnilateralBarrierBedSav` fret-buzz barriers,
//! bidirectional `DiracJunction` saddle coupling, orthotropic spruce top-plate + rosewood
//! back-plate + rank-1 pneumatic `HelmholtzCavityPort` (`A_0 ~ 97 Hz, T_1 ~ 196 Hz`),
//! and stereo recital-room `UnitaryFdnBank`.

/// Coupled spruce top plate, rosewood back plate, Helmholtz soundhole cavity, and studio FDN.
pub mod body;
/// Physical SI parameters, passive bounds, and 6-string nylon/wound specs.
pub mod params;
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
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

/// Nominal concert output level scaling (headroom-preserving VST3 direct output ~ -18 LUFS).
const OUTPUT_GAIN: f64 = 34.0;

/// Multiphysics 6-string Classical Nylon Guitar implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct ClassicalGuitar {
    sample_rate_hz: f64,
    dt: f64,
    params: GuitarPhysicalParams,
    strings: Box<[GuitarString]>,
    body: GuitarBody,
    pluck_seq: u64,
    pedal: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    lossless_audit: bool,
    dirac_counters: PrimitiveUsageCounters,
    last_dissipated_j: f64,
    rad_dc_alpha: f64,
    rad_dc_l: f64,
    rad_dc_r: f64,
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
            strings_vec.push(GuitarString::new(spec, &params, sample_rate_hz)?);
        }
        let body = GuitarBody::new(&params, sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            strings: strings_vec.into_boxed_slice(),
            body,
            pluck_seq: 0,
            pedal: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            last_dissipated_j: 0.0,
            rad_dc_alpha: 1.0 - (-std::f64::consts::TAU * 28.0 / sample_rate_hz).exp(),
            rad_dc_l: 0.0,
            rad_dc_r: 0.0,
        })
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &GuitarPhysicalParams {
        &self.params
    }

    /// Exports 512-mode GPU spruce top + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        ChordophoneGpuBodyTables::from_modal_and_fdn(
            &self.body.top_bank,
            &self.body.bridge_v_acc.phi,
            &self.body.bridge_h_acc.phi,
            &self.body.rad_l,
            &self.body.rad_r,
            &self.body.fdn,
            &self.body.fdn_modes,
            512,
            self.sample_rate_hz,
        )
    }

    /// Guitarist-aware 6-string fingering allocator (prefers open strings, avoids note stealing).
    fn allocate_string_for_note(&self, midi: u8) -> usize {
        // 1. Re-pluck exact same open string immediately (e.g. repeated B3 pedal in Asturias).
        for (idx, st) in self.strings.iter().enumerate() {
            if st.spec.open_midi == midi {
                return idx;
            }
        }
        // 2. Score all strings that can fret `midi` within `0..=19` frets.
        let mut best_idx = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (idx, st) in self.strings.iter().enumerate() {
            if midi < st.spec.open_midi {
                continue;
            }
            let fret = midi - st.spec.open_midi;
            if fret > 20 {
                continue;
            }
            let same_note_bonus = if st.active_midi == midi { -4.0 } else { 0.0 };
            // Strongly avoid stealing another currently held pitch (e.g. keep B3 ringing when C4 arrives).
            let busy_penalty = if st.key_down && st.active_midi != midi {
                25.0
            } else {
                0.0
            };
            let fret_cost = f64::from(fret) * 1.15;
            let recency_tie = (st.last_pluck_seq as f64) * 1.0e-6;
            let cost = fret_cost + busy_penalty + same_note_bonus + recency_tie;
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
        let beta_off = (m.exciter_position - 0.5) * 0.14;
        let inharm = 0.50 + 1.00 * m.resonator_inharmonicity;
        let decay = 1.0 / (0.60 + 0.80 * m.resonator_decay_time);
        let bridge = 0.50 + 1.00 * m.body_coupling;
        let size = 0.85 + 0.30 * m.body_size;
        let mic_wet = 0.40 + 1.20 * m.body_mic_distance;
        (hardness, beta_off, inharm, decay, bridge, size, mic_wet)
    }

    /// Steps one frame in `f64` precision across all 6 strings, spruce/back plates, Helmholtz, and FDN.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let (_, _, _, _, bridge_mod, _, mic_wet) = self.macro_modifiers();
        let kappa_v = self.params.bridge_coupling_kappa * bridge_mod;
        let kappa_h = 0.34 * kappa_v;
        let kappa_vh = 0.14 * kappa_v;

        let mut step_diss_j = 0.0_f64;

        // 1. Local 2-polarization string evolution (unilateral fret buzz + DAFx25 SAV).
        for s in 0..NUM_GUITAR_STRINGS {
            step_diss_j += self.strings[s].step_local(dt, self.lossless_audit);
        }

        // 2. Exact conservative bidirectional saddle Dirac junctions across all 6 strings
        //    (gives spruce body coupling + sympathetic open-string resonance!).
        for s in 0..NUM_GUITAR_STRINGS {
            let st = &mut self.strings[s];
            couple_banks_cayley_2way(
                &mut st.vert_bank,
                &st.bridge_v_acc,
                &mut st.horiz_bank,
                &st.bridge_h_acc,
                kappa_vh,
                dt,
                &mut self.dirac_counters,
            );
            couple_banks_cayley_2way(
                &mut st.vert_bank,
                &st.bridge_v_acc,
                &mut self.body.top_bank,
                &self.body.bridge_v_acc,
                kappa_v,
                dt,
                &mut self.dirac_counters,
            );
            couple_banks_cayley_2way(
                &mut st.horiz_bank,
                &st.bridge_h_acc,
                &mut self.body.top_bank,
                &self.body.bridge_h_acc,
                kappa_h,
                dt,
                &mut self.dirac_counters,
            );
        }

        // 3. Coupled spruce top + rosewood back + rank-1 pneumatic Helmholtz soundhole cavity.
        let e_bc_before = self.body.plates_and_cavity_energy_j();
        let p_cav_mid = self.body.step_plates_and_cavity(dt);
        let e_bc_after = self.body.plates_and_cavity_energy_j();
        if !self.lossless_audit {
            step_diss_j += (e_bc_before - e_bc_after).max(0.0);
        }

        // 4. Coupled top plate <-> recital-room unitary FDN (exact O(16) Givens dissipation).
        let (fdn_lr, fdn_diss) = self.body.step_fdn_with_diss();
        if !self.lossless_audit {
            step_diss_j += fdn_diss;
        }

        self.last_dissipated_j += step_diss_j;

        let (rad_l, rad_r) = self
            .body
            .radiate_stereo(p_cav_mid, fdn_lr, &self.params, mic_wet);
        // Physical finite-baffle radiation zero (`f_0 = 28 Hz`): far-field pressure vanishes at DC.
        self.rad_dc_l += self.rad_dc_alpha * (rad_l - self.rad_dc_l);
        self.rad_dc_r += self.rad_dc_alpha * (rad_r - self.rad_dc_r);
        let p_l = rad_l - self.rad_dc_l;
        let p_r = rad_r - self.rad_dc_r;
        let bright_scale = 0.70 + 0.60 * self.macros.resonator_brightness;
        let gain = OUTPUT_GAIN * bright_scale;
        (p_l * gain, p_r * gain)
    }

    fn apply_all_params_internal(&mut self) {
        let (_, beta_off, inharm, decay, _, size, _) = self.macro_modifiers();
        for st in self.strings.iter_mut() {
            st.apply_params(&self.params, inharm, decay, beta_off);
        }
        self.body.apply_params(&self.params, size);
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
        self.rad_dc_alpha = 1.0 - (-std::f64::consts::TAU * 28.0 * self.dt).exp();
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.body.prepare(sample_rate_hz)?;
        Ok(())
    }

    fn reset(&mut self) {
        for st in self.strings.iter_mut() {
            st.reset(&self.params);
        }
        self.body.reset();
        self.pluck_seq = 0;
        self.pedal = 0.0;
        self.pitch_bend_semi = 0.0;
        self.expression = 1.0;
        self.last_dissipated_j = 0.0;
        self.rad_dc_l = 0.0;
        self.rad_dc_r = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let s_idx = self.allocate_string_for_note(note);
        let (hardness, beta_off, inharm, decay, _, _, _) = self.macro_modifiers();
        self.pluck_seq += 1;
        let st = &mut self.strings[s_idx];
        st.last_pluck_seq = self.pluck_seq;
        st.tune_to_midi(note, &self.params, inharm, decay, beta_off);
        let ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        st.vert_bank.set_pitch_ratio(ratio);
        st.horiz_bank.set_pitch_ratio(ratio);
        let vel_eff = (velocity * self.expression.clamp(0.25, 1.35)).clamp(0.05, 1.0);
        st.trigger_pluck(
            vel_eff,
            &self.params,
            hardness,
            beta_off,
            self.lossless_audit,
        );
        let is_wound = st.spec.is_wound_bass;
        self.body
            .inject_nail_release_impulse(vel_eff, is_wound, &self.params, self.lossless_audit);
    }

    fn note_off(&mut self, note: u8) {
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    // Natural left-hand lift muting on fretted strings + gentle articulation on open strings.
                    st.apply_release_damping(2.4);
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
            external_work_j: 0.0,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.dirac_counters;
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
