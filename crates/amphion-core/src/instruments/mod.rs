//! Declarative instrument recipe interface assembling the 4-primitive narrow waist.
//!
//! Concrete instrument families (keyboard, chordophones, aerophones, membranophones,
//! idiophones) implement [`Instrument`] using [`crate::phs`] primitives with zero
//! audio-thread allocations.

use crate::MacroParams;
use crate::phs::{EnergyLedger, FdnMixerKind, PrimitiveUsageCounters};
use serde::{Deserialize, Serialize};

/// Reusable model-driven Stage-2 passive vibroacoustic BPTT operator bundle.
pub mod body_bptt;
/// Bowed and plucked chordophone family (`BowedCello`, `ConcertViolin`, `ClassicalGuitar`, `Erhu`).
pub mod chordophones;
/// Single authoritative live-SR GPU modal-body and unitary FDN table export.
pub mod gpu_export;
/// Idiophone instrument family (`BronzeGong`, `Marimba`).
pub mod idiophones;
/// Keyboard instrument family (`ConcertPiano`, `Harpsichord`).
pub mod keyboard;
/// Membranophone instrument family (`SnareDrum`, `Timpani`).
pub mod membranophones;
/// Single-authority declarative registry and strict preset trust boundary.
pub mod registry;

pub use body_bptt::{
    PassiveBodyBaseline, PassiveBodyBpttBounds, PassiveBodyBpttGradients, PassiveBodyBpttPreset,
    PassiveBodyOperators,
};
pub use gpu_export::{ModalBodyCouplingSlices, ModalBodyTableExport};
pub use registry::{
    DefaultPresetSpec, InstrumentDescriptor, InstrumentFamily, InstrumentId,
    ParamContractViolation, PresetError, WorkloadClass, apply_preset, parse_and_apply_preset,
    parse_preset_json, validate_physical_param_bounds,
};

/// Strictly bounded passive physical parameter metadata for lightweight timbre calibration.
///
/// Used by Wave-2C `amphion-eval` (`PhysicalCalibrator`: CMA-ES / coordinate / BPTT)
/// to tune an instrument's physics-driven set of interpretable SI/modal/coupling
/// parameters (arbitrary model-driven dimension `D`, no fixed cap) while preserving
/// passivity and zero-sample generalization across arbitrary MIDI scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalParamBound {
    /// Stable ASCII dot-separated physical parameter identifier (e.g., `"body.cavity_q"`).
    pub name: &'static str,
    /// Physical unit string (e.g., `"Hz"`, `"s"`, `"N/m"`, `"ratio"`).
    pub unit: &'static str,
    /// Lower passive physical bound (inclusive).
    pub min: f64,
    /// Upper passive physical bound (inclusive).
    pub max: f64,
    /// Default nominal SI value inside `[min, max]`.
    pub default_value: f64,
    /// Whether optimizer search should sample in log-space (`min > 0`).
    pub log_scale: bool,
}

impl PhysicalParamBound {
    /// Validates that `value` is finite and lies within `[min, max]`.
    #[inline]
    pub fn is_valid(&self, value: f64) -> bool {
        value.is_finite() && value >= self.min && value <= self.max
    }
}

/// Alias for [`PhysicalParamBound`] matching calibration spec terminology.
pub type CalibratableParamSpec = PhysicalParamBound;

/// Optimizer provenance metadata embedded by `calibrate` in `*_calibrated.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationProvenance {
    /// Optimizer algorithm and config summary (e.g., `"cma_es_gen20_pop16_polish2"`).
    pub optimizer: String,
    /// Git commit revision that produced the calibrated preset.
    pub git_rev: String,
    /// Lowercase hex SHA-256 of the calibration target `master.wav`.
    pub dataset_sha256: String,
    /// Objective loss before optimization.
    pub loss_before: f64,
    /// Objective loss after optimization.
    pub loss_after: f64,
    /// Total objective function evaluations executed.
    pub evaluations: usize,
    /// RFC-3339 UTC timestamp string (e.g., `"2026-12-29T13:00:00Z"`).
    pub timestamp_utc: String,
}

/// Compact JSON-serializable calibrated physical preset emitted by `amphion-eval`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalCalibrationPreset {
    /// Instrument identifier matching the recipe name (e.g., `"clarinet"`, `"erhu"`).
    pub instrument: String,
    /// Ordered `(parameter_name, si_value)` pairs strictly inside passive bounds.
    pub params: Vec<(String, f64)>,
    /// Optional automated optimizer provenance (populated by `calibrate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_provenance: Option<CalibrationProvenance>,
}

/// GPU compute acceleration specification advertised by an [`Instrument`] recipe.
///
/// Consumed by `amphion-gpu` (`CubeClBodyCoProcessor`) to compile-time specialize
/// `amphion_modal_body_fdn_kernel` and `amphion_airy_fvk_shell_kernel`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyGpuSpec {
    /// Count of CPU-coupled core body modes (e.g., `560` for ConcertPiano, `0` otherwise).
    pub core_modes: u32,
    /// Count of GPU-accelerated upper/radiating modal oscillators (`256..=4096`).
    pub upper_modes: u32,
    /// Unitary FDN mixer family paired with this body.
    pub mixer_kind: FdnMixerKind,
    /// Whether this instrument also uses the nonlinear Airy-stress FvK GPU shell kernel.
    pub uses_airy_fvk_kernel: bool,
    /// Airy stress mode count when `uses_airy_fvk_kernel` is true (`0` otherwise).
    pub airy_modes: u32,
}

/// Unified physical-instrument contract implemented by every declarative Wave-2 recipe.
pub trait Instrument: Send {
    /// Configures and re-discretizes the instrument for `sample_rate_hz` and `max_block_frames`.
    fn prepare(&mut self, sample_rate_hz: f64, max_block_frames: usize)
    -> Result<(), &'static str>;

    /// Clears all dynamic state without allocating.
    fn reset(&mut self);

    /// Triggers a MIDI note (`0..=127`) with normalized velocity in `[0.0, 1.0]`.
    fn note_on(&mut self, note: u8, velocity: f64);

    /// Triggers a MIDI note on a specific MIDI channel (`0..=15`) for MPE-aware engines.
    fn note_on_channel(&mut self, _channel: u8, note: u8, velocity: f64) {
        self.note_on(note, velocity);
    }

    /// Releases a MIDI note (`0..=127`), respecting pedal state where applicable.
    fn note_off(&mut self, note: u8);

    /// Releases a MIDI note on a specific MIDI channel (`0..=15`) for MPE-aware engines.
    fn note_off_channel(&mut self, _channel: u8, note: u8) {
        self.note_off(note);
    }

    /// Sets continuous sustain/damping pedal position in `[0.0, 1.0]`.
    fn set_pedal(&mut self, pedal: f64);

    /// Sets continuous sostenuto pedal position (CC66) in `[0.0, 1.0]`.
    fn set_sostenuto(&mut self, _value: f64) {}

    /// Sets continuous una corda / soft pedal position (CC67) in `[0.0, 1.0]`.
    fn set_una_corda(&mut self, _value: f64) {}

    /// Sets continuous pitch bend in semitones (supports fretless portamento/vibrato and slides).
    fn set_pitch_bend(&mut self, semitones: f64);

    /// Sets continuous pitch bend in semitones on a specific MIDI channel (`0..=15`) for MPE.
    fn set_channel_pitch_bend(&mut self, _channel: u8, semitones: f64) {
        self.set_pitch_bend(semitones);
    }

    /// Sets continuous MIDI expression / breath / bow-pressure modulation uniformly in `[0.0, 1.0]`.
    ///
    /// # Uniform Contract
    /// - Canonical domain is `[0.0, 1.0]` (`0.0` = minimum expressive drive / softest sustain,
    ///   `1.0` = nominal full concert expression).
    /// - Implementations clamp finite inputs to `[0.0, 1.0]` (never inverting `0.0 -> 1.0` or
    ///   silently accepting unbounded scaling), ignore non-finite inputs, and never allocate.
    fn set_expression(&mut self, value: f64);

    /// Applies sanitized normalized [`MacroParams`] without breaking physical identity or allocating.
    ///
    /// # `room_mix` Contract
    /// - `params.room_mix` (`PARAM_METADATA[10]`, `"body.room_mix"`) controls room-FDN wet
    ///   coupling in `[0.0, 1.0]`: `0.0` enforces strict true-dry zero-FDN decoupling
    ///   (`sin_port == 0`, `(wet_l, wet_r) == (0.0, 0.0)`), `0.5` provides nominal calibrated
    ///   close-mic studio presence (default), and `1.0` provides full concert-room perspective.
    fn set_macros(&mut self, params: &MacroParams);

    /// Renders a stereo audio block strictly without heap allocations.
    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]);

    /// Enables or disables lossless Hamiltonian audit mode across all internal primitives.
    fn set_lossless_audit(&mut self, enabled: bool);

    /// Returns instantaneous multi-domain discrete energy and power-balance telemetry.
    fn energy_ledger(&self) -> EnergyLedger;

    /// Returns Gate G9 narrow-waist primitive execution counters for zero-bypass verification.
    fn primitive_usage(&self) -> PrimitiveUsageCounters;

    /// Returns the optional GPU acceleration layout for this instrument's radiating body.
    fn body_gpu_spec(&self) -> Option<BodyGpuSpec>;

    /// Exports canonical live-SR **PostMixer** [`ModalBodyTableExport`] tables when this
    /// instrument exposes a CubeCL-compatible modal body + unitary FDN stage.
    fn export_gpu_modal_tables(&self) -> Option<ModalBodyTableExport> {
        None
    }

    /// Applies or clears a strictly passive Stage-2 [`PassiveBodyBpttPreset`] on this instrument.
    ///
    /// Passing `None` clears any active Stage-2 BPTT overlay and restores Stage-1 SI operators.
    /// Instruments without a Stage-2 BPTT body stage return `Err` when `Some(_)` is supplied
    /// and `Ok(())` when `None` is supplied.
    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        if preset.is_some() {
            Err("instrument does not support Stage-2 PassiveBodyBpttPreset")
        } else {
            Ok(())
        }
    }

    /// Returns static metadata bounds for this instrument's calibratable passive SI parameters.
    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &[]
    }

    /// Reads current calibratable SI parameters into `out` (`out.len() >= specs.len()`).
    fn get_physical_params(&self, _out: &mut [f64]) {}

    /// Applies bounded passive SI calibration parameters `theta` (`theta.len() == specs.len()`).
    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        if theta.len() != self.physical_param_specs().len() {
            return Err("calibration parameter vector length mismatch");
        }
        Ok(())
    }
}
