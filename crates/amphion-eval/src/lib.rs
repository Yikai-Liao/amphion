//! Universal acoustic metrics, 9-gate physics & narrow-waist acceptance oracle (`G1..G9`),
//! and lightweight physical parameter calibration for Amphion instruments.
//!
//! # Architecture & Design Boundaries
//! - [`io`]: Single pure-Rust authority for WAV audio I/O, SMF MIDI score parsing, and
//!   sample-accurate rendering through any [`amphion_core::instruments::Instrument`].
//! - [`metrics`]: Pure-Rust zero-C-dependency objective acoustic metric suite matching
//!   `benchmarks/eval_acoustics.py` (10-band octave Welch MAE, 24-band ERB MAE, MR-STFT
//!   at 512/1024/4096, onset recall/timing/velocity correlation, chroma & pitch cent error,
//!   spectral centroid & bloom ratio, DC/subsonic/ultrasonic/clipping artifacts).
//! - [`oracle`]: Universal 9-Gate Physics & Narrow-Waist Acceptance Oracle (`G1..G9`)
//!   auditing passivity, lossless Hamiltonian conservation, per-step dissipation/power
//!   balance, clean-room purity, CPU `f64` vs CubeCL GPU parity, sample-rate and
//!   block-partition invariance, dynamic envelope/artifacts, reference scoring, and
//!   Tier-1/2 narrow-waist primitive execution counters.
//! - [`calibrator`]: Lightweight, zero-neural-network physical parameter calibration
//!   ([`calibrator::PhysicalCalibrator`] using multi-core Hansen CMA-ES + coordinate polish
//!   over arbitrary dynamic `&[PhysicalParamBound]`) and reusable exact reverse-mode
//!   modal/FDN BPTT adjoint verification ([`calibrator::bptt_modal`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Lightweight physical calibrator (Hansen CMA-ES, coordinate polish, and modal/FDN BPTT).
pub mod calibrator;
/// Pure-Rust WAV audio I/O, MIDI score parsing, and generic instrument rendering helpers.
pub mod io;
/// Objective acoustic distance, onset, pitch/chroma, timbre bloom, and artifact metrics.
pub mod metrics;
/// Universal 9-Gate Physics & Narrow-Waist Acceptance Oracle (`G1..G9`).
pub mod oracle;

pub use calibrator::{
    AdamOptimizer, BpttFdCheck, BpttFdReport, BpttGradients, CalibrationConfig,
    CalibrationProvenance, CalibrationResult, CalibrationTarget, CmaEs, CmaEsConfig,
    ModalFdnBpttModel, ObjectiveBreakdown, PassiveBodyBaseline, PassiveBodyBpttBounds,
    PassiveBodyBpttGradients, PassiveBodyBpttPreset, PassiveBodyOperators, PhysicalCalibrator,
    Sha256Hasher, SplitMix64, Stage2BodyBpttCalibrator, Stage2BpttConfig, Stage2BpttResult,
    build_calibration_provenance, evaluate_objective_breakdown, hash_calibration_dataset_files,
    mr_stft_envelope_loss_and_grad, resolve_git_rev, sha256_hex,
    utc_timestamp_iso8601_from_unix_secs, utc_timestamp_now_iso8601,
};
pub use io::{
    AudioBuffer, MidiEvent, MidiEventKind, ScoreNote, extract_score_notes, load_wav, midi_to_hz,
    parse_midi_events, parse_midi_events_bytes, parse_midi_notes, render_instrument_events,
    write_wav_f32,
};
pub use metrics::{
    AcousticReport, ArtifactReport, BloomMetrics, CentroidTrajectory, DistanceReport,
    EnvelopeMetrics, Erb24Report, EvaluationMode, LevelReport, LoudnessMatch, MidiOnsetMetrics,
    MrStftReport, MrStftScale, Octave10Report, OnsetReport, PitchFidelityReport,
    ReferenceOnsetMetrics, TimbreEvolutionReport, evaluate_buffers, evaluate_files,
    measure_envelope_5ms_metrics, measure_levels,
};
pub use oracle::{
    CleanRoomMetadata, EnvelopeBounds, Gate5GpuParityReport, GateResult, InstrumentRegime,
    OracleConfig, OracleReport, PrimitiveAuditReport, ReferenceBenchmark, RequiredPrimitives,
    audit_airy_fvk_gpu_parity, audit_instrument, audit_modal_body_gpu_parity,
    audit_modal_body_tables_passivity, scan_crate_clean_room,
};
