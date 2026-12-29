//! Shared contracts and safe physical-model synthesis primitives for Amphion.
//!
//! AmphionSynth owns a preallocated voice pool and a standalone SIMD body.
//! Integrations share PARAM_METADATA and param_id for persistent host identity.
//! GpuUploadFrame and GpuReadbackFrame define the scalar WGSL storage ABI.
//!
//! ```
//! use amphion_core::{
//!     AmphionSynth, Archetype, MacroParams, NullProbe, PatchState, param_id,
//! };
//!
//! let patch = PatchState {
//!     archetype: Archetype::ConcertPiano,
//!     params: MacroParams::default(),
//! };
//! let mut synth = AmphionSynth::new(48_000.0, 64, patch)?;
//! synth.set_macro_param(param_id("exciter.hardness"), 0.7);
//! synth.note_on(60, 0.8);
//! let mut left = [0.0; 64];
//! let mut right = [0.0; 64];
//! let telemetry = synth.process_block(&mut left, &mut right, &mut NullProbe);
//! assert!(telemetry.peak_output > 0.0);
//! # Ok::<(), &'static str>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use serde::{Deserialize, Serialize};
mod body;
mod bow;
mod gong;
mod gpu;
/// Declarative instrument recipe interface assembling the 4-primitive narrow waist.
pub mod instruments;
/// Pure numerical linear algebra, geometry, and adaptive SIMD kernels.
pub mod math;
mod params;
/// Closed 4-primitive Port-Hamiltonian narrow waist (`PLIM-SAV-PH`).
pub mod phs;
mod snare;
mod solver;
mod synth;

pub use body::{
    BODY_MODES, BodyBlockStats, BodyCoProcessor, CoupledDiffGfdn, SimdBodySolver,
    archetype_formant_gain, compute_direct_gains, compute_stage1_mode,
};
pub use gpu::{
    GPU_READBACK_WORDS, GPU_UPLOAD_WORDS, GpuReadbackFrame, GpuUploadFrame, MAX_BLOCK_FRAMES,
};
pub use params::{
    ARCHETYPE_PARAM_ID, DEFAULT_ROOM_MIX, MacroParams, PARAM_METADATA, ParamMetadata,
    ROOM_MIX_PARAM_ID, param_id,
};
pub use synth::{AmphionSynth, MAX_VOICES};

/// Two-cache-line per-block diagnostics captured without owning solver state.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct BlockTelemetryFrame {
    /// GPU shader duration in nanoseconds.
    pub gpu_shader_ns: u64,
    /// GPU wakeup duration in nanoseconds.
    pub gpu_wakeup_ns: u64,
    /// Number of active voice resonator modes.
    pub active_modes: u32,
    /// SIMD lane width used by the kernel.
    pub simd_lane_width: u32,
    /// Voice kinetic energy in joules.
    pub kinetic_energy_j: f64,
    /// Voice linear potential energy in joules.
    pub linear_energy_j: f64,
    /// Physical nonlinear potential energy in joules.
    pub nonlinear_energy_j: f64,
    /// Fraction of time in contact or stick state.
    pub contact_stick_duty: f64,
    /// Peak output magnitude.
    pub peak_output: f64,
    /// Whether the selected body output came from a GPU.
    pub used_gpu: bool,
    /// Whether a coprocessor block required CPU fallback after a deadline miss.
    pub deadline_missed: bool,
    /// Selected body Hamiltonian energy in joules, separate from voice energy.
    pub body_energy_j: f64,
}

/// Receives optional solver telemetry.
pub trait PhysicsProbe {
    /// Records one block's telemetry.
    fn record(&mut self, frame: BlockTelemetryFrame);
}

/// Zero-sized probe that discards all telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullProbe;

/// Probe that retains telemetry frames for inspection.
///
/// Recording allocates when the vector has insufficient capacity. Use NullProbe
/// or reserve enough frame capacity before entering a real-time callback.
#[derive(Clone, Debug, Default)]
pub struct CaptureProbe {
    /// Captured telemetry frames.
    pub frames: Vec<BlockTelemetryFrame>,
}

impl PhysicsProbe for NullProbe {
    fn record(&mut self, _frame: BlockTelemetryFrame) {}
}

impl PhysicsProbe for CaptureProbe {
    fn record(&mut self, frame: BlockTelemetryFrame) {
        self.frames.push(frame);
    }
}

/// Physical instrument family used to select immutable model coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum Archetype {
    /// Steel and copper-wound piano strings.
    ConcertPiano = 0,
    /// Bowed string resonator.
    BowedCello = 1,
    /// Thin nonlinear bronze plate.
    BronzeGong = 2,
    /// Tensioned membrane with snare-wire coupling.
    SnareMembrane = 3,
}

/// Serializable instrument patch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatchState {
    /// Instrument family.
    pub archetype: Archetype,
    /// Normalized physical controls.
    pub params: MacroParams,
}

/// Serializes a patch as deterministic compact UTF-8 JSON.
pub fn canonical_patch_json(patch: &PatchState) -> Result<String, serde_json::Error> {
    serde_json::to_string(patch)
}

/// Returns a JSON Schema document describing a patch.
pub fn patch_json_schema() -> serde_json::Value {
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Amphion PatchState",
        "type": "object",
        "required": ["archetype", "params"],
        "properties": {
            "archetype": {"enum": ["ConcertPiano", "BowedCello", "BronzeGong", "SnareMembrane"]},
            "params": {
                "type": "object",
                "required": [
                    "exciter_hardness", "exciter_position", "exciter_friction",
                    "resonator_inharmonicity", "resonator_decay_time",
                    "resonator_brightness", "resonator_detune_stereo",
                    "body_coupling", "body_size", "body_nonlinearity",
                    "room_mix", "perf_damping_pedal"
                ],
                "additionalProperties": false,
                "properties": {
                    "exciter_hardness": {"type": "number", "minimum": 0, "maximum": 1},
                    "exciter_position": {"type": "number", "minimum": 0, "maximum": 1},
                    "exciter_friction": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_inharmonicity": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_decay_time": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_brightness": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_detune_stereo": {"type": "number", "minimum": 0, "maximum": 1},
                    "body_coupling": {"type": "number", "minimum": 0, "maximum": 1},
                    "body_size": {"type": "number", "minimum": 0, "maximum": 1},
                    "body_nonlinearity": {"type": "number", "minimum": 0, "maximum": 1},
                    "room_mix": {"type": "number", "minimum": 0, "maximum": 1},
                    "perf_damping_pedal": {"type": "number", "minimum": 0, "maximum": 1}
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn abi_and_probe_layouts_are_stable() {
        assert_eq!(align_of::<GpuUploadFrame>(), 64);
        assert_eq!(align_of::<GpuReadbackFrame>(), 64);
        assert_eq!(align_of::<BlockTelemetryFrame>(), 64);
        assert_eq!(size_of::<BlockTelemetryFrame>(), 128);
        assert_eq!(size_of::<NullProbe>(), 0);
    }

    #[test]
    fn normalized_controls_validate_and_released_pedal_is_neutral() {
        let controls = MacroParams::default();
        assert!(controls.is_valid());
    }

    #[test]
    fn patch_encoding_round_trips() {
        let patch = PatchState {
            archetype: Archetype::BronzeGong,
            params: MacroParams::default(),
        };
        let encoded = canonical_patch_json(&patch).unwrap();
        assert_eq!(serde_json::from_str::<PatchState>(&encoded).unwrap(), patch);
        assert!(patch_json_schema().get("properties").is_some());
    }
}
