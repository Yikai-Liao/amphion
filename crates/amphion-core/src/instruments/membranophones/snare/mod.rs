//! Multiphysics 14-inch Concert [`SnareDrum`] built on the shared membranophone chassis.

/// Precomputed modal/shell/cavity/wire assembly and allocation-free parameter updates.
pub mod assembly;
mod builders;
mod schur;
/// Passive SI physical parameters, bounds, and JSON presets.
pub mod spec;
mod step;

pub use spec::{SNARE_PARAM_COUNT, SNARE_PARAM_SPECS, SnarePhysicalParams};

use assembly::{STRIKE_SLOTS, SnareAssembly};
use builders::build_snare_bptt_bundle;
use crate::MacroParams;
use crate::instruments::membranophones::chassis::MembranophoneBpttBundle;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBpttPreset, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PassiveSubsystem, PrimitiveUsageCounters};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use step::{SnareStepScratch, compute_snare_energy_ledger, step_snare_frame};

/// Multiphysics Concert Snare Drum built strictly on `amphion-core::{math, phs}` and the shared
/// [`crate::instruments::membranophones::chassis`].
#[derive(Clone, Debug)]
pub struct SnareDrum {
    sr: f64,
    params: SnarePhysicalParams,
    asm: SnareAssembly,
    scratch: SnareStepScratch,
    macros: MacroParams,
    bptt_preset: Option<PassiveBodyBpttPreset>,
    pitch_bend_semi: f64,
    expression: f64,
    strike_count: usize,
    active_strike_slot: usize,
    lossless_audit: bool,
    last_dissipated_j: f64,
}

impl SnareDrum {
    /// Constructs a concert snare drum with default nominal SI parameters at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::from_params(SnarePhysicalParams::default(), sample_rate_hz)
    }

    /// Constructs a concert snare drum from explicit passive SI parameters (validated strictly
    /// against [`SNARE_PARAM_SPECS`] so `from_params(p, sr) == new(sr) + apply_physical_params(p)`).
    pub fn from_params(
        params: SnarePhysicalParams,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let params = SnarePhysicalParams::from_slice(&params.to_array())?;
        let asm = SnareAssembly::build(&params, sample_rate_hz)?;
        let scratch = SnareStepScratch::new();
        Ok(Self {
            sr: sample_rate_hz,
            params,
            asm,
            scratch,
            macros: MacroParams::default(),
            bptt_preset: None,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            strike_count: 0,
            active_strike_slot: 0,
            lossless_audit: false,
            last_dissipated_j: 0.0,
        })
    }

    /// Constructs a concert snare drum from a [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        preset: &PhysicalCalibrationPreset,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let params = SnarePhysicalParams::from_preset(preset)?;
        Self::from_params(params, sample_rate_hz)
    }

    /// Constructs a concert snare drum from a calibrated preset JSON file on disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_preset_file(path: &Path, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let params = SnarePhysicalParams::load_preset_file(path)?;
        Self::from_params(params, sample_rate_hz)
    }

    /// Borrows the active passive SI parameter set.
    pub fn params(&self) -> &SnarePhysicalParams {
        &self.params
    }

    /// Exports current SI parameters as a [`PhysicalCalibrationPreset`].
    pub fn to_preset(&self) -> PhysicalCalibrationPreset {
        self.params.to_preset()
    }

    /// Applies an optional strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the live
    /// radiating heads, wooden shell, wire coils, and FDN (`None` clears the overlay).
    pub fn apply_bptt_preset(
        &mut self,
        preset: Option<PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        if let Some(ref p) = preset {
            if p.instrument != "snare_drum" {
                return Err("BPTT preset instrument slug mismatch");
            }
            p.validate()?;
        }
        let prev = self.bptt_preset.take();
        self.bptt_preset = preset;
        if let Err(e) = self.apply_macro_state() {
            self.bptt_preset = prev;
            return Err(e);
        }
        Ok(())
    }

    /// Loads and applies a Stage-2 [`PassiveBodyBpttPreset`] JSON file from disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_bptt_preset_file(&mut self, path: &Path) -> Result<(), &'static str> {
        let text =
            std::fs::read_to_string(path).map_err(|_| "failed to read snare BPTT preset file")?;
        let preset: PassiveBodyBpttPreset =
            serde_json::from_str(&text).map_err(|_| "failed to parse snare BPTT preset JSON")?;
        self.apply_bptt_preset(Some(preset))
    }

    /// Returns the currently loaded Stage-2 BPTT preset, if any.
    pub fn bptt_preset(&self) -> Option<&PassiveBodyBpttPreset> {
        self.bptt_preset.as_ref()
    }

    /// Exports a genuine radiating modal + FDN snapshot from the live snare drum for Stage-2
    /// BPTT calibration (`ModalFdnBpttModel::from_membranophone_bptt_bundle`).
    pub fn bptt_body_bundle(&self) -> MembranophoneBpttBundle {
        build_snare_bptt_bundle(&self.asm, &self.params, self.sr)
    }

    /// Advances one block while also recording genuine nonlinear stick contact force (`drive_v`)
    /// and snare wire bed momentum drive (`drive_h`) for Stage-2 BPTT calibration.
    pub fn process_block_with_excitation_tap(
        &mut self,
        out_left: &mut [f32],
        out_right: &mut [f32],
        tap_stick_force: &mut [f64],
        tap_wire_drive: &mut [f64],
    ) {
        let n = out_left
            .len()
            .min(out_right.len())
            .min(tap_stick_force.len())
            .min(tap_wire_drive.len());
        let mut block_diss = 0.0_f64;
        for i in 0..n {
            let f = step_snare_frame(
                &mut self.asm,
                &mut self.scratch,
                &self.params,
                self.active_strike_slot,
                self.sr,
                self.lossless_audit,
            );
            out_left[i] = f.out_l as f32;
            out_right[i] = f.out_r as f32;
            tap_stick_force[i] = f.tap_stick_force;
            tap_wire_drive[i] = f.tap_wire_drive;
            block_diss += f.dissipated_j;
        }
        self.last_dissipated_j = if self.lossless_audit { 0.0 } else { block_diss };
    }

    /// Returns current dual-layer stick SAV scalar `r_sav` for rapid buzz-roll stability audits.
    #[inline]
    pub fn stick_sav_r(&self) -> f64 {
        self.asm.stick.sav.r_sav
    }

    /// Returns current wire-bed SAV scalar `r_sav` for unilateral contact stability audits.
    #[inline]
    pub fn wire_bed_sav_r(&self) -> f64 {
        self.asm.wire_bed.r_sav
    }

    fn apply_macro_state(&mut self) -> Result<(), &'static str> {
        let decay_mult = 2.0_f64.powf(0.8 * (0.5 - self.macros.resonator_decay_time));
        let bright_shift = 0.65 * (self.macros.resonator_brightness - 0.5);
        let hard_scale = 2.0_f64.powf(1.4 * (self.macros.exciter_hardness - 0.5));
        let pitch_ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        self.asm.apply_params_in_place(
            &self.params,
            self.sr,
            decay_mult,
            bright_shift,
            hard_scale,
            pitch_ratio,
            self.macros.room_mix,
            self.bptt_preset.as_ref(),
        )?;
        if self.lossless_audit {
            self.set_lossless_audit(true);
        }
        self.asm.hall.coupler.sync_banks(&[
            &self.asm.batter.bank,
            &self.asm.resonant.bank,
            &self.asm.shell_wall.bank,
            &self.asm.wire_coil_bank,
        ]);
        self.scratch.invalidate_wire_disp_cache();
        Ok(())
    }
}

impl Instrument for SnareDrum {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sr = sample_rate_hz;
        self.apply_macro_state()?;
        self.set_lossless_audit(self.lossless_audit);
        Ok(())
    }

    fn reset(&mut self) {
        self.asm.batter.reset();
        self.asm.resonant.reset();
        self.asm.shell_wall.reset();
        self.asm.cavity.reset();
        self.asm.stick.reset();
        self.asm.wire_bed.reset();
        self.asm.wire_coil_bank.reset();
        self.asm.wire_rad_prev_v = 0.0;
        self.asm.wire_rad_prev_p = 0.0;
        self.asm.hall.reset();
        self.strike_count = 0;
        self.active_strike_slot = 0;
        self.last_dissipated_j = 0.0;
        self.scratch.invalidate_wire_disp_cache();
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        // Modulate impact velocity smoothly by normalized CC11 expression (`default = 1.0`).
        let eff_vel = (velocity * self.expression).clamp(0.0, 1.0);
        if eff_vel <= 0.0 {
            return;
        }
        // Select alternating L/R strike position deterministically for realistic stroke nuance.
        let slot = (self.strike_count + usize::from(note % 4)) % STRIKE_SLOTS;
        if self.asm.stick.strike_head(&self.asm.batter, slot, eff_vel, 1.0e-5) {
            self.strike_count = self.strike_count.wrapping_add(1);
            self.active_strike_slot = slot;
        }
    }

    fn note_off(&mut self, _note: u8) {}

    fn set_pedal(&mut self, _pedal: f64) {}

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            let ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
            // MembraneHead::set_pitch_ratio calls sync_sav_from_state() automatically!
            self.asm.batter.set_pitch_ratio(ratio);
            self.asm.resonant.set_pitch_ratio(ratio);
            self.asm.hall.coupler.sync_banks(&[
                &self.asm.batter.bank,
                &self.asm.resonant.bank,
                &self.asm.shell_wall.bank,
                &self.asm.wire_coil_bank,
            ]);
            self.asm.refresh_schur_mobilities();
            self.scratch.invalidate_wire_disp_cache();
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if !params.is_valid() {
            return;
        }
        let prev = self.macros;
        self.macros = *params;
        if self.apply_macro_state().is_err() {
            self.macros = prev;
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let n = out_left.len().min(out_right.len());
        let mut block_diss = 0.0_f64;
        for i in 0..n {
            let f = step_snare_frame(
                &mut self.asm,
                &mut self.scratch,
                &self.params,
                self.active_strike_slot,
                self.sr,
                self.lossless_audit,
            );
            out_left[i] = f.out_l as f32;
            out_right[i] = f.out_r as f32;
            block_diss += f.dissipated_j;
        }
        self.last_dissipated_j = if self.lossless_audit { 0.0 } else { block_diss };
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.asm.batter.set_lossless_audit(enabled);
        self.asm.resonant.set_lossless_audit(enabled);
        self.asm.shell_wall.set_lossless_audit(enabled);
        self.asm.cavity.set_lossless_audit(enabled);
        self.asm.stick.set_lossless_audit(enabled);
        self.asm.wire_bed.lossless_audit = enabled;
        self.asm.wire_coil_bank.set_lossless_audit(enabled);
        self.asm.hall.set_lossless_audit(enabled);
        self.asm.refresh_schur_mobilities();
    }

    fn energy_ledger(&self) -> EnergyLedger {
        compute_snare_energy_ledger(&self.asm, self.last_dissipated_j)
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.asm.batter.bank.usage_counters();
        c.merge(self.asm.resonant.bank.usage_counters());
        c.merge(self.asm.shell_wall.bank.usage_counters());
        c.merge(self.asm.cavity.usage_counters());
        c.merge(self.asm.wire_coil_bank.usage_counters());
        c.merge(self.asm.hall.usage_counters());
        c.merge(self.scratch.ws.usage_counters());
        c.merge(self.scratch.dirac_counters);
        c.exciter_steps += self.asm.stick.sav.steps_executed + self.asm.wire_bed.steps_executed;
        c
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        self.apply_bptt_preset(preset.cloned())
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &SNARE_PARAM_SPECS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_to_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = SnarePhysicalParams::from_slice(theta)?;
        self.apply_macro_state()
    }
}
