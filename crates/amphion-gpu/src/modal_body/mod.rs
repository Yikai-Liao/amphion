//! Generalized pure-Rust CubeCL modal body + unitary FDN subsystem.

/// Persistent GPU engine wrapper and double-buffered staging ring execution.
pub mod engine;
/// Generalized `<F: Float>` CubeCL multi-instance modal + FDN, reduction, and reset kernels.
pub mod kernel;
/// Configuration, mixer families, and cancellation-free coalesced SoA parameter tables.
pub mod spec;

pub use engine::ModalBodyGpuEngine;
pub use kernel::{
    ACTIVE_INST_INDEX_MASK, ACTIVE_INST_RESET_FLAG, amphion_modal_body_fdn_kernel,
    reduce_workgroups_stereo_kernel, reset_modal_body_state_kernel,
};
pub use spec::{
    FdnMixerKind, MODAL_WORKGROUP_THREADS, ModalBodyConfig, ModalBodyTables,
    apply_unitary_mixer_f64,
};
