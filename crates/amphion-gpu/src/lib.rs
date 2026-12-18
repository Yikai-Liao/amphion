//! Backend-agnostic accelerator seam for Amphion body processing.

use amphion_core::{BodyBlockStats, BodyCoProcessor, MAX_BLOCK_FRAMES, PatchState, SimdBodySolver};

pub use amphion_core::{GpuReadbackFrame, GpuUploadFrame};

/// Placeholder direct solver until the high-level wgpu backend is attached.
pub struct GpuDirectBodySolver {
    cpu: SimdBodySolver,
    max_block_frames: usize,
}

impl GpuDirectBodySolver {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            cpu: SimdBodySolver::default(),
            max_block_frames: MAX_BLOCK_FRAMES,
        })
    }

    pub fn adapter_info(&self) -> () {
        ()
    }
}

impl BodyCoProcessor for GpuDirectBodySolver {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        max_block_frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        self.max_block_frames = max_block_frames;
        self.cpu.prepare(sample_rate_hz, max_block_frames, patch)
    }

    fn reset(&mut self) {
        self.cpu.reset();
    }

    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(bridge_drive.len() <= self.max_block_frames);
        self.cpu.process_block(bridge_drive, out_left, out_right)
    }
}

/// Non-blocking accelerator seam with the CPU solver as its current fallback.
pub struct GpuBodyCoProcessor {
    cpu: GpuDirectBodySolver,
}

impl GpuBodyCoProcessor {
    pub fn new() -> Self {
        Self {
            cpu: GpuDirectBodySolver::new().expect("placeholder solver construction cannot fail"),
        }
    }
}

impl Default for GpuBodyCoProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl BodyCoProcessor for GpuBodyCoProcessor {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        max_block_frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        self.cpu.prepare(sample_rate_hz, max_block_frames, patch)
    }

    fn reset(&mut self) {
        self.cpu.reset();
    }

    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        self.cpu.process_block(bridge_drive, out_left, out_right)
    }
}
