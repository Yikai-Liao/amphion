//! Universal 9-Gate Physics & Narrow-Waist Acceptance Oracle (`G1..G9`).
//!
//! # Information Hiding & Contract
//! - **Hides**: Step-by-step lossless conservation harnesses, zero-subsampling per-step
//!   dissipative power-balance probes, multi-rate/block-partition invariance harnesses,
//!   clean-room source hygiene scans, CubeCL GPU parity checks, and primitive counter audits.
//! - **Contract**: Operates generically on any `&mut dyn amphion_core::instruments::Instrument`
//!   via [`audit_instrument`], returning a structured, JSON-serializable [`OracleReport`]
//!   with explicit per-gate verdicts (`G1..G9`) and actionable rejection reasons.
//! - **Failure**: Never panics on non-finite, blowing-up, or bypassed instruments; instead
//!   marks the failing gates `passed = false` and populates `rejection_reasons`.

/// Gates G4 (clean-room), G7 (envelope & artifacts), and G8 (reference benchmark).
pub mod acoustic_gates;
/// Gate G5 (cross-backend CPU `f64` vs CubeCL GPU parity).
pub mod gpu_parity;
/// Gates G1, G2, G3, and G6 (passivity, lossless conservation, dissipation, SR/block invariance).
pub mod physics_gates;
/// Gate G9 (Tier-1/2 narrow-waist primitive execution and `EnergyLedger` consistency).
pub mod primitive_gates;

pub use acoustic_gates::{audit_g4_clean_room, scan_crate_clean_room};
pub use gpu_parity::{
    Gate5GpuParityReport, GpuParityInput, audit_airy_fvk_gpu_parity, audit_modal_body_gpu_parity,
};
pub use physics_gates::{
    CANONICAL_SAMPLE_RATES_HZ, audit_g1_passivity, audit_g2_lossless_conservation,
    audit_g3_dissipative_passivity, audit_g6_sample_rate_and_block_invariance,
    audit_modal_body_tables_passivity,
};
pub use primitive_gates::{PrimitiveAuditReport, RequiredPrimitives, audit_g9_primitive_execution};

use crate::io::{AudioBuffer, MidiEvent};
use crate::metrics::{AcousticReport, ArtifactReport, EnvelopeMetrics, EvaluationMode};
use amphion_core::instruments::Instrument;
use serde::{Deserialize, Serialize};

/// Excitation regime governing Gate G3 (passivity vs power-balance) and Gate G7 (envelope).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentRegime {
    /// Struck or plucked passive free decay (Piano, Guitar, Snare, Timpani, Gong, Marimba).
    #[default]
    UnforcedPassive,
    /// Continuously driven bowed or wind instrument (Cello, Clarinet, Flute, Trumpet).
    SelfSustained,
}

/// Clean-room purity metadata audited by Gate G4.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CleanRoomMetadata {
    /// Must be `true`: zero static post-EQ compensation enabled in exported presets.
    pub post_eq_bypass: bool,
    /// Exported recording nuisance vector (must have L2 norm == `0.0`).
    pub exported_nuisance_c: Vec<f64>,
    /// Count of embedded audio sample files discovered (must be `0`).
    pub embedded_audio_samples: usize,
    /// Count of hand-written shader files (`.wgsl`/`.cu`/`.spv`, must be `0`).
    pub hand_written_shader_files: usize,
    /// Whether `#![forbid(unsafe_code)]` is declared on the audited crate.
    pub forbid_unsafe_declared: bool,
}

impl Default for CleanRoomMetadata {
    fn default() -> Self {
        Self {
            post_eq_bypass: true,
            exported_nuisance_c: Vec::new(),
            embedded_audio_samples: 0,
            hand_written_shader_files: 0,
            forbid_unsafe_declared: true,
        }
    }
}

/// Dynamic envelope bounds audited by Gate G7.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeBounds {
    /// Optional upper bound on attack peak time (ms) (e.g., `30.0` ms for concert piano).
    pub max_attack_peak_ms: Option<f64>,
    /// Optional lower bound on attack peak time (ms).
    pub min_attack_peak_ms: Option<f64>,
    /// Optional lower bound on 700 ms sustain drop (dB) (prevents non-decaying runaway).
    pub min_sustain_700ms_drop_db: Option<f64>,
    /// Optional upper bound on 700 ms sustain drop (dB) (prevents collapsed dead sustain).
    pub max_sustain_700ms_drop_db: Option<f64>,
    /// Maximum tolerated fraction of clipped samples (`|x| >= 0.9999`).
    pub max_clipping_fraction: f64,
    /// Whether strict DC (`< -60 dB`) and subsonic (`< -30 dB`) gates are enforced.
    pub enforce_dc_gate: bool,
    /// Whether ultrasonic (`< -30 dB` >= 18 kHz) gate is enforced.
    pub enforce_ultrasonic_gate: bool,
}

impl Default for EnvelopeBounds {
    fn default() -> Self {
        Self {
            max_attack_peak_ms: Some(120.0),
            min_attack_peak_ms: None,
            min_sustain_700ms_drop_db: Some(0.25),
            max_sustain_700ms_drop_db: None,
            max_clipping_fraction: 0.01,
            enforce_dc_gate: true,
            enforce_ultrasonic_gate: true,
        }
    }
}

/// Optional reference acoustic benchmark scored by Gate G8.
#[derive(Clone, Debug)]
pub struct ReferenceBenchmark {
    /// Reference target audio waveform.
    pub target_audio: AudioBuffer,
    /// Aligned MIDI events rendered through the candidate instrument.
    pub events: Vec<MidiEvent>,
    /// Pitched or percussive evaluation mode.
    pub mode: EvaluationMode,
    /// Maximum accepted loudness-matched 24-band ERB active MAE (dB).
    pub max_erb_active_mae_db: f64,
    /// Maximum accepted loudness-matched 10-band octave Welch MAE (dB).
    pub max_octave_10_mae_db: f64,
    /// Optional minimum chroma cosine similarity.
    pub min_chroma_cosine: Option<f64>,
    /// Optional maximum p90 pitch error in cents.
    pub max_pitch_cent_p90: Option<f64>,
    /// Optional minimum MIDI onset recall rate (`0.0..=1.0`).
    pub min_onset_recall: Option<f64>,
}

/// Complete configuration for running the Universal 9-Gate Oracle [`audit_instrument`].
#[derive(Clone, Debug)]
pub struct OracleConfig {
    /// Human-readable label for the audited candidate.
    pub candidate_label: String,
    /// Primary audit sample rate in hertz (default `48_000.0`).
    pub sample_rate_hz: f64,
    /// Standard audio block size (default `128`).
    pub block_size: usize,
    /// MIDI note used for physics and envelope probes (default `60`, C4).
    pub probe_note: u8,
    /// Normalized velocity in `(0, 1]` used for probes (default `0.75`).
    pub probe_velocity: f64,
    /// Normalized expression value used for self-sustained instruments (default `0.7`).
    pub probe_expression: f64,
    /// Passive struck/plucked vs self-sustained regime.
    pub regime: InstrumentRegime,
    /// Pitched vs percussive acoustic mode.
    pub mode: EvaluationMode,
    /// Step count for Gate G2 lossless conservation (default `12_800`).
    pub lossless_steps: usize,
    /// Tolerance for Gate G2 lossless relative drift (default `1e-11`).
    pub lossless_drift_tol: f64,
    /// Step count for Gate G3 per-step dissipative passivity (default `12_800`).
    pub dissipative_steps: usize,
    /// Tolerance for Gate G3 per-step positive energy jump / residual (default `1e-11`).
    pub dissipative_step_tol: f64,
    /// Also verify exact power-balance residual on unforced instruments (default `false`).
    pub enforce_power_balance_residual: bool,
    /// Gate G4 clean-room purity metadata.
    pub clean_room: CleanRoomMetadata,
    /// Optional Gate G5 CubeCL GPU parity input.
    pub gpu_parity: Option<GpuParityInput>,
    /// Maximum allowed sample-rate pitch drift across 44.1..96 kHz in cents (default `15.0`).
    pub max_sr_pitch_drift_cents: f64,
    /// Duration rendered for Gate G7 envelope & artifact audit in seconds (default `1.0`).
    pub envelope_duration_s: f64,
    /// Dynamic envelope & artifact thresholds for Gate G7.
    pub envelope_bounds: EnvelopeBounds,
    /// Optional Gate G8 reference spectral/pitch benchmark.
    pub reference_benchmark: Option<ReferenceBenchmark>,
    /// Gate G9 required narrow-waist primitives.
    pub required_primitives: RequiredPrimitives,
    /// Frame count rendered during Gate G9 primitive audit (default `512`).
    pub primitive_probe_frames: usize,
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            candidate_label: "instrument".into(),
            sample_rate_hz: 48_000.0,
            block_size: 128,
            probe_note: 60,
            probe_velocity: 0.75,
            probe_expression: 0.7,
            regime: InstrumentRegime::UnforcedPassive,
            mode: EvaluationMode::Pitched,
            lossless_steps: 12_800,
            lossless_drift_tol: 1e-11,
            dissipative_steps: 12_800,
            dissipative_step_tol: 1e-11,
            enforce_power_balance_residual: false,
            clean_room: CleanRoomMetadata::default(),
            gpu_parity: None,
            max_sr_pitch_drift_cents: 15.0,
            envelope_duration_s: 1.0,
            envelope_bounds: EnvelopeBounds::default(),
            reference_benchmark: None,
            required_primitives: RequiredPrimitives::default(),
            primitive_probe_frames: 512,
        }
    }
}

/// Verdict for a single oracle gate (`G1..G9`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateResult {
    /// Canonical gate identifier (e.g., `"G2_lossless_conservation"`).
    pub gate: String,
    /// Whether this gate passed all quantitative thresholds.
    pub passed: bool,
    /// Concise metric summary line.
    pub summary: String,
    /// Specific failure reasons (empty if `passed == true`).
    pub reasons: Vec<String>,
}

impl GateResult {
    /// Helper constructor for an immediate gate failure.
    pub fn fail(gate: &str, reasons: Vec<String>) -> Self {
        Self {
            gate: gate.into(),
            passed: false,
            summary: "failed".into(),
            reasons,
        }
    }
}

/// Complete 9-gate acceptance report emitted by [`audit_instrument`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleReport {
    /// Audited candidate identifier.
    pub candidate_label: String,
    /// True iff every gate `G1..G9` passed.
    pub accepted: bool,
    /// Gate G1: parameter passivity & bounds.
    pub g1_passivity: GateResult,
    /// Gate G2: lossless Hamiltonian conservation (`< 1e-11` over 12,800 steps).
    pub g2_lossless: GateResult,
    /// Gate G3: per-step dissipative passivity / power balance (`<= 1e-11`).
    pub g3_dissipative: GateResult,
    /// Gate G4: clean-room purity & zero post-EQ / zero nuisance vector.
    pub g4_clean_room: GateResult,
    /// Gate G5: cross-backend CPU `f64` vs CubeCL GPU parity & GPU spec bounds.
    pub g5_gpu_parity: GateResult,
    /// Gate G6: sample-rate invariance (`44.1/47.952/48/96 kHz`) & block-partition invariance.
    pub g6_invariance: GateResult,
    /// Gate G7: audible dynamic envelope & DC/ultrasonic/clipping artifacts.
    pub g7_envelope: GateResult,
    /// Gate G8: reference spectral/pitch benchmark scorer.
    pub g8_reference: GateResult,
    /// Gate G9: Tier-1/2 narrow-waist primitive execution & `EnergyLedger` audit.
    pub g9_primitives: GateResult,
    /// Optional detailed Gate G5 GPU parity breakdown.
    pub gpu_parity_detail: Option<Gate5GpuParityReport>,
    /// Detailed Gate G7 envelope metrics.
    pub envelope_detail: EnvelopeMetrics,
    /// Detailed Gate G7 artifact metrics.
    pub artifact_detail: ArtifactReport,
    /// Optional detailed Gate G8 full acoustic report.
    pub reference_acoustic_report: Option<AcousticReport>,
    /// Detailed Gate G9 primitive execution telemetry.
    pub primitive_detail: PrimitiveAuditReport,
    /// Flattened list of all rejection reasons across failing gates.
    pub rejection_reasons: Vec<String>,
}

/// Runs the complete Universal 9-Gate Physics & Narrow-Waist Acceptance Oracle (`G1..G9`).
pub fn audit_instrument(inst: &mut dyn Instrument, cfg: &OracleConfig) -> OracleReport {
    let g1 = audit_g1_passivity(inst, cfg);
    let g2 = audit_g2_lossless_conservation(inst, cfg);
    let g3 = audit_g3_dissipative_passivity(inst, cfg);
    let g4 = audit_g4_clean_room(&cfg.clean_room);
    let (g5, gpu_parity_detail) = gpu_parity::audit_g5_for_instrument(inst, cfg);
    let g6 = audit_g6_sample_rate_and_block_invariance(inst, cfg);
    let (g7, envelope_detail, artifact_detail) =
        acoustic_gates::audit_g7_envelope_and_artifacts(inst, cfg);
    let (g8, reference_acoustic_report) = acoustic_gates::audit_g8_reference_benchmark(inst, cfg);
    let (g9, primitive_detail) = audit_g9_primitive_execution(
        inst,
        cfg.sample_rate_hz,
        cfg.probe_note,
        cfg.probe_velocity,
        cfg.probe_expression,
        cfg.primitive_probe_frames,
        cfg.required_primitives,
    );

    let all_gates = [&g1, &g2, &g3, &g4, &g5, &g6, &g7, &g8, &g9];
    let accepted = all_gates.iter().all(|g| g.passed);
    let rejection_reasons: Vec<String> = all_gates
        .iter()
        .filter(|g| !g.passed)
        .flat_map(|g| g.reasons.iter().map(|r| format!("[{}] {r}", g.gate)))
        .collect();

    OracleReport {
        candidate_label: cfg.candidate_label.clone(),
        accepted,
        g1_passivity: g1,
        g2_lossless: g2,
        g3_dissipative: g3,
        g4_clean_room: g4,
        g5_gpu_parity: g5,
        g6_invariance: g6,
        g7_envelope: g7,
        g8_reference: g8,
        g9_primitives: g9,
        gpu_parity_detail,
        envelope_detail,
        artifact_detail,
        reference_acoustic_report,
        primitive_detail,
        rejection_reasons,
    }
}
