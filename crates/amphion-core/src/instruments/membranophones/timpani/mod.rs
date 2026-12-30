//! Four-kettle orchestral [`Timpani`] implementing [`crate::instruments::Instrument`].

mod hall;
mod kettle;
mod kettle_math;
/// Passive SI physical parameters, kettle geometries, and JSON presets.
pub mod spec;

pub use spec::{
    KettleGeometry, NUM_KETTLES, ORCHESTRAL_KETTLES, TIMPANI_PARAM_COUNT, TIMPANI_PARAM_SPECS,
    TimpaniPhysicalParams,
};

use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PassiveSubsystem, PrimitiveUsageCounters};
use hall::TimpaniHallFdn;
use kettle::CopperKettle;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Four-kettle orchestral concert Timpani built strictly on `amphion-core::{math, phs, room}`.
#[derive(Clone, Debug)]
pub struct Timpani {
    sr: f64,
    params: TimpaniPhysicalParams,
    kettles: Box<[CopperKettle; NUM_KETTLES]>,
    hall: TimpaniHallFdn,
    macros: MacroParams,
    pitch_bend_semi: f64,
    expression: f64,
    lossless_audit: bool,
    last_dissipated_j: f64,
    last_external_work_j: f64,
}

impl Timpani {
    /// Constructs a 4-kettle orchestral timpani set with default nominal SI parameters.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::from_params(TimpaniPhysicalParams::default(), sample_rate_hz)
    }

    /// Constructs a 4-kettle orchestral timpani set from explicit passive SI parameters.
    pub fn from_params(
        params: TimpaniPhysicalParams,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let k0 = CopperKettle::new(ORCHESTRAL_KETTLES[0], 0, &params, sample_rate_hz)?;
        let k1 = CopperKettle::new(ORCHESTRAL_KETTLES[1], 1, &params, sample_rate_hz)?;
        let k2 = CopperKettle::new(ORCHESTRAL_KETTLES[2], 2, &params, sample_rate_hz)?;
        let k3 = CopperKettle::new(ORCHESTRAL_KETTLES[3], 3, &params, sample_rate_hz)?;
        let hall = TimpaniHallFdn::new(&params, sample_rate_hz)?;
        Ok(Self {
            sr: sample_rate_hz,
            params,
            kettles: Box::new([k0, k1, k2, k3]),
            hall,
            macros: MacroParams::default(),
            pitch_bend_semi: 0.0,
            expression: 1.0,
            lossless_audit: false,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
        })
    }

    /// Constructs a 4-kettle timpani from a [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        preset: &PhysicalCalibrationPreset,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let params = TimpaniPhysicalParams::from_preset(preset)?;
        Self::from_params(params, sample_rate_hz)
    }

    /// Constructs a 4-kettle timpani from a calibrated preset JSON file on disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_preset_file(path: &Path, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let params = TimpaniPhysicalParams::load_preset_file(path)?;
        Self::from_params(params, sample_rate_hz)
    }

    /// Borrows the active passive SI parameter set.
    pub fn params(&self) -> &TimpaniPhysicalParams {
        &self.params
    }

    /// Exports current SI parameters as a [`PhysicalCalibrationPreset`].
    pub fn to_preset(&self) -> PhysicalCalibrationPreset {
        self.params.to_preset()
    }

    /// Returns the harmonic overtone frequency ratios `(m,1) / (1,1)` for kettle `idx` (`0..4`).
    pub fn kettle_harmonic_ratios(&self, kettle_idx: usize) -> [f64; 5] {
        let k = &self.kettles[kettle_idx.min(NUM_KETTLES - 1)];
        let f11 = k
            .modes
            .iter()
            .position(|m| m.m == 1 && m.n == 1 && !m.is_sine)
            .map_or(k.base_f11_hz, |idx| k.membrane.freq_hz[idx]);
        let mut out = [1.0_f64; 5];
        for m_ord in 1..=5 {
            if let Some(idx) = k
                .modes
                .iter()
                .position(|m| m.m == m_ord && m.n == 1 && !m.is_sine)
            {
                out[m_ord - 1] = k.membrane.freq_hz[idx] / f11.max(1.0);
            }
        }
        out
    }

    fn select_kettle(note: u8) -> usize {
        if note <= 45 {
            0
        } else if note <= 48 {
            1
        } else if note <= 50 {
            2
        } else {
            3
        }
    }

    fn apply_macro_state(&mut self) -> Result<(), &'static str> {
        let decay_mult = 2.0_f64.powf(0.8 * (0.5 - self.macros.resonator_decay_time));
        let bright_shift = 0.65 * (self.macros.resonator_brightness - 0.5);
        let hard_scale = 2.0_f64.powf(1.5 * (self.macros.exciter_hardness - 0.5));
        let bend_ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        for k in self.kettles.iter_mut() {
            k.update_params_in_place(
                &self.params,
                self.sr,
                decay_mult,
                bright_shift,
                hard_scale,
                bend_ratio,
            )?;
        }
        if self.macros.room_mix <= 1e-6 {
            self.hall.flush_if_active();
        }
        self.hall.update_in_place(&self.params)
    }

    #[inline]
    fn effective_room_mix(&self) -> f64 {
        if self.lossless_audit || self.macros.room_mix <= 1e-6 {
            0.0
        } else {
            let max_mix = TIMPANI_PARAM_SPECS
                .iter()
                .find(|s| s.name == "hall.fdn_mix")
                .map(|s| s.max)
                .unwrap_or(0.38);
            (self.macros.room_mix * (self.params.hall_fdn_mix / max_mix.max(1e-6))).clamp(0.0, 1.0)
        }
    }
}

impl Instrument for Timpani {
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
        self.hall.prepare(sample_rate_hz)?;
        for k in self.kettles.iter_mut() {
            k.set_lossless_audit(self.lossless_audit);
        }
        self.hall.set_lossless_audit(self.lossless_audit);
        Ok(())
    }

    fn reset(&mut self) {
        for k in self.kettles.iter_mut() {
            k.reset();
        }
        self.hall.reset();
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        let eff_vel = (velocity * self.expression).clamp(0.0, 1.0);
        if eff_vel <= 0.0 {
            return;
        }
        let idx = Self::select_kettle(note);
        let bend_ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        self.kettles[idx].strike(note, eff_vel, bend_ratio);
    }

    fn note_off(&mut self, _note: u8) {}

    fn set_pedal(&mut self, _pedal: f64) {}

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            let bend_ratio = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
            for k in self.kettles.iter_mut() {
                let e_before = k.membrane.hamiltonian_energy_j();
                k.membrane.set_pitch_ratio(k.pitch_ratio_note * bend_ratio);
                k.membrane.sync_sav_from_state();
                k.pending_ext_work_j += k.membrane.hamiltonian_energy_j() - e_before;
            }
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
        let dt = 1.0 / self.sr;
        let mut block_diss_j = 0.0_f64;
        let mut block_ext_work_j = 0.0_f64;
        for k in self.kettles.iter_mut() {
            block_ext_work_j += k.pending_ext_work_j;
            k.pending_ext_work_j = 0.0;
        }
        let mix = self.effective_room_mix();
        for i in 0..n {
            let mut dry_l = 0.0_f64;
            let mut dry_r = 0.0_f64;
            for k in self.kettles.iter_mut() {
                let ((kl, kr), kd) = k.step_frame(&self.params, dt, self.lossless_audit);
                block_diss_j += kd;
                dry_l += kl;
                dry_r += kr;
            }
            let ((yl, yr), room_led) = self.hall.step_stereo(dry_l, dry_r, mix);
            if !self.lossless_audit {
                block_diss_j += room_led.dissipated_j;
                block_ext_work_j += room_led.external_work_j;
            }
            out_left[i] = yl as f32;
            out_right[i] = yr as f32;
        }
        self.last_dissipated_j = if self.lossless_audit {
            0.0
        } else {
            block_diss_j
        };
        self.last_external_work_j = if self.lossless_audit {
            0.0
        } else {
            block_ext_work_j
        };
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for k in self.kettles.iter_mut() {
            k.set_lossless_audit(enabled);
        }
        self.hall.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let (mut lin, mut nonlin) = (0.0_f64, 0.0_f64);
        for k in self.kettles.iter() {
            let (kl, kn) = k.energy_parts_j();
            lin += kl;
            nonlin += kn;
        }
        EnergyLedger {
            linear_j: lin,
            nonlinear_j: nonlin,
            wave_j: self.hall.energy_j(),
            dissipated_j: self.last_dissipated_j.max(0.0),
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.hall.usage_counters();
        for k in self.kettles.iter() {
            c.merge(k.usage_counters());
        }
        c
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &TIMPANI_PARAM_SPECS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_to_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = TimpaniPhysicalParams::from_slice(theta)?;
        self.apply_macro_state()?;
        for k in self.kettles.iter_mut() {
            k.rebuild_rayleigh()?;
        }
        Ok(())
    }
}
