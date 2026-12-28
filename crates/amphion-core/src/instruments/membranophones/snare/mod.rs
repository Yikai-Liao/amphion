//! Multiphysics 14-inch Concert [`SnareDrum`] implementing [`crate::instruments::Instrument`].

/// Precomputed modal/cavity/wire assembly and allocation-free parameter updates.
pub mod assembly;
mod builders;
mod schur;
/// Passive SI physical parameters, bounds, and JSON presets.
pub mod spec;
mod step;

pub use spec::{SNARE_PARAM_COUNT, SNARE_PARAM_SPECS, SnarePhysicalParams};

use assembly::{BATTER_MODES, STRIKE_SLOTS, SnareAssembly};
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, FdnMixerKind, PassiveSubsystem, PrimitiveUsageCounters};
use std::path::Path;
use step::{SnareStepScratch, compute_snare_energy_ledger, step_snare_frame};

/// Multiphysics Concert Snare Drum built strictly on `amphion-core::{math, phs}`.
#[derive(Clone, Debug)]
pub struct SnareDrum {
    sr: f64,
    params: SnarePhysicalParams,
    asm: SnareAssembly,
    scratch: SnareStepScratch,
    macros: MacroParams,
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

    /// Constructs a concert snare drum from explicit passive SI parameters.
    pub fn from_params(
        params: SnarePhysicalParams,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let asm = SnareAssembly::build(&params, sample_rate_hz)?;
        let scratch = SnareStepScratch::new(asm.batter_bank.padded_len);
        Ok(Self {
            sr: sample_rate_hz,
            params,
            asm,
            scratch,
            macros: MacroParams::default(),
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

    fn apply_macro_state(&mut self) {
        let decay_mult = 2.0_f64.powf(0.8 * (0.5 - self.macros.resonator_decay_time));
        let bright_shift = 0.65 * (self.macros.resonator_brightness - 0.5);
        let _ = self
            .asm
            .apply_params_in_place(&self.params, self.sr, decay_mult, bright_shift);
        let hard_scale = 2.0_f64.powf(1.4 * (self.macros.exciter_hardness - 0.5));
        self.asm.stick.stiffness_k = (self.params.stick_stiffness_k * hard_scale).clamp(1e5, 5e8);
        let ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        self.asm.batter_bank.set_pitch_ratio(ratio);
        self.asm.resonant_bank.set_pitch_ratio(ratio);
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
        self.apply_macro_state();
        self.asm.batter_bank.set_lossless_audit(self.lossless_audit);
        self.asm.resonant_bank.set_lossless_audit(self.lossless_audit);
        self.asm.cavity_bank.set_lossless_audit(self.lossless_audit);
        self.asm
            .wire_coil_bank
            .set_lossless_audit(self.lossless_audit);
        self.asm.cavity_port.set_lossless_audit(self.lossless_audit);
        self.asm.hall_fdn.set_lossless_audit(self.lossless_audit);
        Ok(())
    }

    fn reset(&mut self) {
        self.asm.batter_bank.reset();
        self.asm.resonant_bank.reset();
        self.asm.cavity_bank.reset();
        self.asm.wire_coil_bank.reset();
        self.asm.cavity_port.reset();
        self.asm.stick.reset();
        self.asm.wire_bed.reset();
        self.asm.hall_fdn.reset();
        self.scratch.prev_u_h = 0.0;
        self.scratch.vent_lp = 0.0;
        self.scratch.rad_hp_in = [0.0; 2];
        self.scratch.rad_hp_out = [0.0; 2];
        self.scratch.air_lp = [0.0; 2];
        self.scratch.air_lp2 = [0.0; 2];
        self.strike_count = 0;
        self.active_strike_slot = 0;
        self.last_dissipated_j = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        let vel = velocity.clamp(0.02, 1.0);
        // Select alternating L/R strike position deterministically for realistic stroke nuance.
        let slot = (self.strike_count + usize::from(note % 4)) % STRIKE_SLOTS;
        self.strike_count = self.strike_count.wrapping_add(1);
        self.active_strike_slot = slot;

        // Physical drumstick velocity mapping: ~0.4 m/s (pp) up to ~9.5 m/s (ff).
        let v_stick = 0.32 + 9.2 * vel.powf(1.55);
        // Start just above the current head displacement at the strike point so re-strikes
        // never teleport inside an already deflected head.
        let w_curr = self
            .asm
            .batter_bank
            .current_port_displacement(&self.asm.strike_accesses[slot]);
        self.asm
            .stick
            .strike_surface(w_curr - 1.0e-5, v_stick, w_curr);
    }

    fn note_off(&mut self, _note: u8) {}

    fn set_pedal(&mut self, _pedal: f64) {}

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            let ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
            self.asm.batter_bank.set_pitch_ratio(ratio);
            self.asm.resonant_bank.set_pitch_ratio(ratio);
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        self.macros = params.sanitized();
        self.apply_macro_state();
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let n = out_left.len().min(out_right.len());
        let e_before = self.energy_ledger().total_j();
        for i in 0..n {
            let (l, r, _diss) = step_snare_frame(
                &mut self.asm,
                &mut self.scratch,
                &self.params,
                self.active_strike_slot,
                self.sr,
                self.lossless_audit,
            );
            out_left[i] = l as f32;
            out_right[i] = r as f32;
        }
        let e_after = self.energy_ledger().total_j();
        self.last_dissipated_j = if self.lossless_audit {
            0.0
        } else {
            (e_before - e_after).max(0.0)
        };
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.asm.batter_bank.set_lossless_audit(enabled);
        self.asm.resonant_bank.set_lossless_audit(enabled);
        self.asm.cavity_bank.set_lossless_audit(enabled);
        self.asm.wire_coil_bank.set_lossless_audit(enabled);
        self.asm.cavity_port.set_lossless_audit(enabled);
        self.asm.stick.lossless_audit = enabled;
        self.asm.wire_bed.lossless_audit = enabled;
        self.asm.hall_fdn.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        compute_snare_energy_ledger(&self.asm, self.last_dissipated_j)
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.asm.batter_bank.usage_counters();
        c.merge(self.asm.resonant_bank.usage_counters());
        c.merge(self.asm.cavity_bank.usage_counters());
        c.merge(self.asm.wire_coil_bank.usage_counters());
        c.merge(self.asm.cavity_port.usage_counters());
        c.merge(self.asm.hall_fdn.usage_counters());
        c.merge(self.scratch.ws.usage_counters());
        c.merge(self.scratch.dirac_counters);
        c.exciter_steps += self.asm.stick.steps_executed + self.asm.wire_bed.steps_executed;
        c
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        Some(BodyGpuSpec {
            core_modes: BATTER_MODES as u32,
            upper_modes: 256,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        })
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &SNARE_PARAM_SPECS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_to_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = SnarePhysicalParams::from_slice(theta)?;
        self.apply_macro_state();
        Ok(())
    }
}
