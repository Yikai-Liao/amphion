//! Lightweight physical calibration: Hansen CMA-ES, universal multi-core
//! [`PhysicalCalibrator`], and reusable Stage-2 modal/FDN BPTT adjoint verification.

/// Reusable Stage-2 reverse-mode BPTT adjoint for coupled `ModalBank` + `UnitaryFdnBank`.
pub mod bptt_modal;
/// Deterministic `SplitMix64` RNG and Hansen `(\mu/\mu_w, \lambda)`-CMA-ES.
pub mod cma_es;
mod objective;
/// Universal lightweight `PhysicalCalibrator` over arbitrary dynamic `&[PhysicalParamBound]`.
pub mod physical_calibrator;

pub use bptt_modal::{AdamOptimizer, BpttFdCheck, BpttFdReport, BpttGradients, ModalFdnBpttModel};
pub use cma_es::{CmaEs, CmaEsConfig, SplitMix64};
pub use physical_calibrator::{
    CalibrationConfig, CalibrationResult, CalibrationTarget, PhysicalCalibrator,
};
