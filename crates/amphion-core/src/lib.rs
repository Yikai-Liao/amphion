//! Shared contracts and safe physical-model synthesis primitives for Amphion.

use fearless_simd::{Level, dispatch, f64x2, prelude::*};
use fearless_simd_macros::simd;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Passive scattering-wave variables for one physical junction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ScatteringPort {
    /// Incident wave amplitude in normalized power coordinates.
    pub a: f64,
    /// Reflected wave amplitude in normalized power coordinates.
    pub b: f64,
}

/// Write-combined data frame sent from the host to an accelerator.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct GpuUploadFrame {
    /// Monotonic frame sequence number.
    pub sequence: u64,
    /// Number of valid modal blocks in the frame.
    pub active_blocks: u32,
    /// Reserved field for stable ABI evolution.
    pub reserved: u32,
    /// Scattering ports provided to the accelerator.
    pub ports: [ScatteringPort; 4],
    /// Modal block stiffness parameters.
    pub modal_stiffness: [f64; 4],
    /// Modal block damping parameters.
    pub modal_damping: [f64; 4],
}

/// Host-cached result frame returned from an accelerator.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct GpuReadbackFrame {
    /// Monotonic frame sequence number matching the upload.
    pub sequence: u64,
    /// Accelerator-computed scattering ports.
    pub ports: [ScatteringPort; 4],
    /// Total Hamiltonian energy in joules.
    pub hamiltonian_energy_j: f64,
    /// Accelerator execution duration in nanoseconds.
    pub shader_duration_ns: u64,
    /// Host wakeup duration in nanoseconds.
    pub wakeup_duration_ns: u64,
    /// Accelerator timestamp in nanoseconds.
    pub timestamp_ns: u64,
}

/// Two-cache-line per-block diagnostics captured without owning solver state.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct BlockTelemetryFrame {
    /// CPU stage duration in cycles.
    pub stage_cycles: u64,
    /// GPU shader duration in nanoseconds.
    pub gpu_shader_ns: u64,
    /// GPU wakeup duration in nanoseconds.
    pub gpu_wakeup_ns: u64,
    /// Number of active modes.
    pub active_modes: u32,
    /// SIMD lane width used by the kernel.
    pub simd_lane_width: u32,
    /// Largest nonlinear solve iteration count.
    pub max_nonlinear_iterations: u32,
    /// Reserved field for ABI stability.
    pub reserved: u32,
    /// Largest nonlinear residual.
    pub max_nonlinear_residual: f64,
    /// Physical kinetic energy in joules.
    pub kinetic_energy_j: f64,
    /// Physical linear potential energy in joules.
    pub linear_energy_j: f64,
    /// Physical nonlinear potential energy in joules.
    pub nonlinear_energy_j: f64,
    /// Power-balance residual in joules.
    pub power_balance_residual_j: f64,
    /// Fraction of time in contact or stick state.
    pub contact_stick_duty: f64,
    /// Peak output magnitude.
    pub peak_output: f64,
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

/// Host-side accelerator interface for physical body processing.
pub trait BodyCoProcessor: Send {
    /// Processes one stereo sample and returns the processed pair.
    fn process(&mut self, input: (f32, f32)) -> (f32, f32);
}

/// Twelve normalized controls for the physical instrument model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MacroParams {
    /// Exciter hardness from soft to hard.
    pub exciter_hardness: f64,
    /// Excitation position along the resonator.
    pub exciter_position: f64,
    /// Exciter friction from smooth to rough.
    pub exciter_friction: f64,
    /// Modal inharmonicity.
    pub resonator_inharmonicity: f64,
    /// Resonator decay-time control.
    pub resonator_decay_time: f64,
    /// Spectral brightness control.
    pub resonator_brightness: f64,
    /// Stereo detuning control.
    pub resonator_detune_stereo: f64,
    /// Coupling to the radiating body.
    pub body_coupling: f64,
    /// Body size control.
    pub body_size: f64,
    /// Nonlinear response control.
    pub body_nonlinearity: f64,
    /// Microphone distance control.
    pub body_mic_distance: f64,
    /// Damper pedal control centered at 0.5.
    pub perf_damping_pedal: f64,
}

impl Default for MacroParams {
    fn default() -> Self {
        Self {
            exciter_hardness: 0.5,
            exciter_position: 0.5,
            exciter_friction: 0.5,
            resonator_inharmonicity: 0.0,
            resonator_decay_time: 0.5,
            resonator_brightness: 0.5,
            resonator_detune_stereo: 0.5,
            body_coupling: 0.5,
            body_size: 0.5,
            body_nonlinearity: 0.0,
            body_mic_distance: 0.5,
            perf_damping_pedal: 0.5,
        }
    }
}

impl MacroParams {
    /// Reports whether every control lies in its normalized domain.
    pub fn is_valid(&self) -> bool {
        self.as_array()
            .into_iter()
            .all(|value| (0.0..=1.0).contains(&value))
    }

    /// Returns controls in their documented serialization order.
    pub fn as_array(&self) -> [f64; 12] {
        [
            self.exciter_hardness,
            self.exciter_position,
            self.exciter_friction,
            self.resonator_inharmonicity,
            self.resonator_decay_time,
            self.resonator_brightness,
            self.resonator_detune_stereo,
            self.body_coupling,
            self.body_size,
            self.body_nonlinearity,
            self.body_mic_distance,
            self.perf_damping_pedal,
        ]
    }

    /// Converts the centered pedal parameter to a strictly positive impedance scale.
    pub fn pedal_impedance_scale(&self) -> f64 {
        2.0_f64.powf((self.perf_damping_pedal - 0.5) * 2.0)
    }
}

/// Physical instrument family used to select immutable model coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Archetype {
    /// Steel and copper-wound piano strings.
    ConcertPiano,
    /// Bowed string resonator.
    BowedCello,
    /// Thin nonlinear bronze plate.
    BronzeGong,
    /// Tensioned membrane with snare-wire coupling.
    SnareMembrane,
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

/// One second-order modal state.
#[derive(Clone, Copy, Debug)]
struct Mode {
    frequency_hz: f64,
    amplitude: f64,
    velocity: f64,
    damping: f64,
}

/// A sample-rate-aware bank of damped modes.
#[derive(Clone, Debug)]
pub struct ModalSolver {
    sample_rate_hz: f64,
    internal_rate_hz: f64,
    modes: Vec<Mode>,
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
        let modes = frequencies_hz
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
                Mode {
                    frequency_hz: warped / (2.0 * PI),
                    amplitude: 0.0,
                    velocity: 0.0,
                    damping: 6.907_755_278_982_137 / decay_seconds,
                }
            })
            .collect();
        Ok(Self {
            sample_rate_hz,
            internal_rate_hz,
            modes,
        })
    }

    /// Applies an impulse to all retained modes.
    pub fn excite(&mut self, impulse: f64) {
        for mode in &mut self.modes {
            mode.velocity += impulse;
        }
    }

    /// Advances the modal bank once and returns its summed displacement.
    pub fn step(&mut self) -> f64 {
        let substeps = (self.internal_rate_hz / self.sample_rate_hz).round() as usize;
        let dt = 1.0 / self.internal_rate_hz;
        for _ in 0..substeps {
            for mode in &mut self.modes {
                let acceleration = -(2.0 * PI * mode.frequency_hz).powi(2) * mode.amplitude
                    - mode.damping * mode.velocity;
                mode.velocity += acceleration * dt;
                mode.amplitude += mode.velocity * dt;
            }
        }
        let amplitudes: Vec<f64> = self.modes.iter().map(|mode| mode.amplitude).collect();
        sum_f64(&amplitudes)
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
    fn normalized_controls_validate_and_pedal_center_is_neutral() {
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
