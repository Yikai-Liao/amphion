//! Register- and shared-memory-fused Airy-stress shallow-shell FvK + mallet MD-SAV subsystem.

/// Persistent GPU engine wrapper and diagnostic readback.
pub mod engine;
mod general;
/// Pure-Rust CubeCL `<F: Float>` register-fused Airy-FvK shallow-shell kernel.
pub mod kernel;
mod math;
/// Configuration, sparse axisymmetric CSR adjoint compiler, and diagnostics.
pub mod spec;

pub use engine::AiryFvkGpuEngine;
pub use kernel::amphion_airy_fvk_shell_kernel;
pub use spec::{
    AIRY_RSAV_FRAME_STRIDE, AIRY_WORKGROUP_THREADS, AiryShellConfig, AiryShellDiagnostics,
    AiryShellTables, CompiledAiryTables, MAX_AIRY_MODES,
};
