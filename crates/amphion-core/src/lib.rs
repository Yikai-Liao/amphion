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

#![deny(missing_docs)]

use fearless_simd::{Level, dispatch, f64x2, prelude::*};
use fearless_simd_macros::simd;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

mod body;
mod gpu;
mod params;
mod solver;
mod synth;

pub use body::{BodyBlockStats, BodyCoProcessor, SimdBodySolver};
pub use gpu::{GpuReadbackFrame, GpuUploadFrame, MAX_BLOCK_FRAMES};
pub use params::{ARCHETYPE_PARAM_ID, MacroParams, PARAM_METADATA, ParamMetadata, param_id};
pub use synth::{AmphionSynth, MAX_VOICES};

/// Passive scattering-wave variables for one physical junction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ScatteringPort {
    /// Incident wave amplitude in normalized power coordinates.
    pub a: f64,
    /// Reflected wave amplitude in normalized power coordinates.
    pub b: f64,
}

/// Two-cache-line per-block diagnostics captured without owning solver state.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct BlockTelemetryFrame {
    /// CPU stage duration in cycles, or zero when cycle timing is unavailable.
    pub stage_cycles: u64,
    /// GPU shader duration in nanoseconds.
    pub gpu_shader_ns: u64,
    /// GPU wakeup duration in nanoseconds.
    pub gpu_wakeup_ns: u64,
    /// Number of active voice resonator modes.
    pub active_modes: u32,
    /// SIMD lane width used by the kernel.
    pub simd_lane_width: u32,
    /// Largest nonlinear solve iteration count.
    pub max_nonlinear_iterations: u32,
    /// Reserved field for ABI stability.
    pub reserved: u32,
    /// Largest nonlinear residual.
    pub max_nonlinear_residual: f64,
    /// Voice kinetic energy in joules.
    pub kinetic_energy_j: f64,
    /// Voice linear potential energy in joules.
    pub linear_energy_j: f64,
    /// Physical nonlinear potential energy in joules.
    pub nonlinear_energy_j: f64,
    /// Power-balance residual in joules.
    pub power_balance_residual_j: f64,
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
                    "body_mic_distance", "perf_damping_pedal"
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
                    "body_mic_distance": {"type": "number", "minimum": 0, "maximum": 1},
                    "perf_damping_pedal": {"type": "number", "minimum": 0, "maximum": 1}
                }
            }
        }
    })
}

#[simd]
#[inline(always)]
fn sum_f64_simd<S: Simd>(simd: S, values: &[f64]) -> f64 {
    let mut chunks = values.chunks_exact(2);
    let mut total = 0.0;
    for chunk in &mut chunks {
        let vector = f64x2::from_slice(simd, chunk);
        total += simd.reduce_sum_f64x2(vector);
    }
    for value in chunks.remainder() {
        total += value;
    }
    total
}

fn sum_f64(values: &[f64]) -> f64 {
    dispatch!(Level::new(), simd => sum_f64_simd(simd, values))
}

/// A sample-rate-aware bank of damped modes in preallocated SoA storage.
#[derive(Clone, Debug)]
pub struct ModalSolver {
    sample_rate_hz: f64,
    internal_rate_hz: f64,
    stiffness: Vec<f64>,
    amplitudes: Vec<f64>,
    velocities: Vec<f64>,
    damping: f64,
}

impl ModalSolver {
    /// Creates a solver with modes culled above the supported Nyquist fraction.
    pub fn new(
        sample_rate_hz: f64,
        frequencies_hz: &[f64],
        decay_seconds: f64,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || !decay_seconds.is_finite()
            || decay_seconds <= 0.0
        {
            return Err("sample rate and decay time must be finite and positive");
        }
        let oversampling = (96_000.0 / sample_rate_hz).ceil().max(1.0);
        let internal_rate_hz = sample_rate_hz * oversampling;
        let dt = 1.0 / internal_rate_hz;
        let stiffness: Vec<f64> = frequencies_hz
            .iter()
            .copied()
            .filter(|frequency| {
                frequency.is_finite()
                    && *frequency > 0.0
                    && 2.0 * PI * *frequency < 0.92 * PI * sample_rate_hz
            })
            .map(|frequency_hz| {
                let omega = 2.0 * PI * frequency_hz;
                let warped = (2.0 / dt) * (omega * dt / 2.0).tan();
                warped * warped
            })
            .collect();
        let count = stiffness.len();
        Ok(Self {
            sample_rate_hz,
            internal_rate_hz,
            stiffness,
            amplitudes: vec![0.0; count],
            velocities: vec![0.0; count],
            damping: 6.907_755_278_982_137 / decay_seconds,
        })
    }

    /// Applies an impulse to all retained modes without allocating.
    pub fn excite(&mut self, impulse: f64) {
        for velocity in &mut self.velocities {
            *velocity += impulse;
        }
    }

    /// Advances the modal bank and sums its displacement without allocating.
    pub fn step(&mut self) -> f64 {
        let substeps = (self.internal_rate_hz / self.sample_rate_hz).round() as usize;
        let dt = 1.0 / self.internal_rate_hz;
        for _ in 0..substeps {
            for ((amplitude, velocity), stiffness) in self
                .amplitudes
                .iter_mut()
                .zip(&mut self.velocities)
                .zip(&self.stiffness)
            {
                // Implicit midpoint remains passive near Nyquist. The prewarped
                // stiffness above compensates its bilinear frequency mapping.
                let denominator = 1.0 + self.damping * dt * 0.5 + stiffness * dt * dt * 0.25;
                let next_velocity = ((1.0 - self.damping * dt * 0.5 - stiffness * dt * dt * 0.25)
                    * *velocity
                    - stiffness * dt * *amplitude)
                    / denominator;
                *amplitude += dt * (*velocity + next_velocity) * 0.5;
                *velocity = next_velocity;
            }
        }
        sum_f64(&self.amplitudes)
    }

    /// Returns the configured output sample rate.
    pub fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }
}

/// Computes normalized incident and reflected waves for force and velocity.
pub fn scattering_waves(force: f64, velocity: f64, impedance: f64) -> Option<ScatteringPort> {
    if !force.is_finite() || !velocity.is_finite() || !impedance.is_finite() || impedance <= 0.0 {
        return None;
    }
    let scale = (2.0 * impedance).sqrt();
    Some(ScatteringPort {
        a: (force + impedance * velocity) / scale,
        b: (force - impedance * velocity) / scale,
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
        assert_eq!(controls.pedal_impedance_scale(), 1.0);
    }

    #[test]
    fn modal_solver_is_finite_at_common_rates() {
        for rate in [44_100.0, 47_952.0, 48_000.0, 96_000.0] {
            let mut solver = ModalSolver::new(rate, &[110.0, 220.0, 440.0], 2.0).unwrap();
            solver.excite(1.0);
            for _ in 0..128 {
                assert!(solver.step().is_finite());
            }
        }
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

    #[test]
    fn scattering_waves_reject_non_positive_impedance() {
        assert!(scattering_waves(1.0, 0.0, 0.0).is_none());
        let port = scattering_waves(2.0, 0.5, 4.0).unwrap();
        assert!(port.a.is_finite());
        assert!(port.b.is_finite());
    }
}
