//! Lightweight physical calibration: Hansen CMA-ES, universal multi-core
//! [`PhysicalCalibrator`] with `audit_instrument.py` v2 anti-overfitting perceptual penalties,
//! and reusable Stage-2 passive modal/FDN BPTT calibration + central-FD verification.

/// Reusable Stage-2 reverse-mode BPTT adjoint and passive body calibrator for `ModalBank` + `UnitaryFdnBank`.
pub mod bptt_modal;
/// Deterministic `SplitMix64` RNG and Hansen `(\mu/\mu_w, \lambda)`-CMA-ES.
pub mod cma_es;
mod objective;
/// Universal lightweight `PhysicalCalibrator` over arbitrary dynamic `&[PhysicalParamBound]`.
pub mod physical_calibrator;

pub use amphion_core::instruments::{
    PassiveBodyBaseline, PassiveBodyBpttBounds, PassiveBodyBpttGradients, PassiveBodyBpttPreset,
    PassiveBodyOperators,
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
