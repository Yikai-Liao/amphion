//! Lightweight physical calibration: Hansen CMA-ES, universal multi-core
//! [`PhysicalCalibrator`] with `audit_instrument.py` v2 anti-overfitting perceptual penalties,
//! and reusable Stage-2 passive modal/FDN BPTT calibration + central-FD verification.

/// Maximum aggregate audio duration accepted by calibration (`s`).
pub const MAX_CALIBRATION_AUDIO_SECONDS: f64 = 60.0;

pub mod bptt_modal;
/// Deterministic `SplitMix64` RNG and Hansen `(\mu/\mu_w, \lambda)`-CMA-ES.
pub mod cma_es;
mod objective;
/// Universal lightweight `PhysicalCalibrator` over arbitrary dynamic `&[PhysicalParamBound]`.
pub mod physical_calibrator;
/// Automated optimizer provenance (SHA-256 dataset hashing, git revision, UTC ISO-8601 timestamps).
pub mod provenance;

pub use amphion_core::instruments::{
    CalibrationProvenance, PassiveBodyBaseline, PassiveBodyBpttBounds, PassiveBodyBpttGradients,
    PassiveBodyBpttPreset, PassiveBodyOperators,
};
pub use bptt_modal::{
    AdamOptimizer, BpttFdCheck, BpttFdReport, BpttGradients, ModalFdnBpttModel,
    Stage2BodyBpttCalibrator, Stage2BpttConfig, Stage2BpttResult, mr_stft_envelope_loss_and_grad,
};
pub use cma_es::{CmaEs, CmaEsConfig, SplitMix64};
pub use objective::{ObjectiveBreakdown, evaluate_objective_breakdown};
pub use physical_calibrator::{
    CalibrationConfig, CalibrationResult, CalibrationTarget, PhysicalCalibrator,
};
pub use provenance::{
    Sha256Hasher, build_calibration_provenance, hash_calibration_dataset_files, resolve_git_rev,
    sha256_hex, utc_timestamp_iso8601_from_unix_secs, utc_timestamp_now_iso8601,
};
