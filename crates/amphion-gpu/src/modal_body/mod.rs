//! Generalized pure-Rust CubeCL modal body + unitary FDN subsystem.

/// Persistent GPU engine wrapper and double-buffered staging ring execution.
pub mod engine;
/// Generalized `<F: Float>` CubeCL modal + FDN and stereo reduction kernels.
pub mod kernel;
/// Configuration, mixer families, and cancellation-free coalesced SoA parameter tables.
pub mod spec;

pub use engine::ModalBodyGpuEngine;
pub use kernel::{amphion_modal_body_fdn_kernel, reduce_workgroups_stereo_kernel};
pub use spec::{FdnMixerKind, MODAL_WORKGROUP_THREADS, ModalBodyConfig, ModalBodyTables};
