//! Direct wgpu-hal adapter discovery and a non-blocking body processor.

use amphion_core::{Archetype, PatchState, SimdBodySolver};
pub use amphion_core::{
    BodyBlockStats, BodyCoProcessor, GpuReadbackFrame, GpuUploadFrame, MAX_BLOCK_FRAMES,
};
use rtrb::{Consumer, Producer, RingBuffer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

/// Metadata for a Vulkan adapter found through wgpu-hal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanAdapterInfo {
    /// Adapter name reported by the backend.
    pub name: String,
    /// Backend vendor identifier.
    pub vendor: u32,
    /// Backend device identifier.
    pub device: u32,
}

/// Enumerates physical Vulkan adapters through the 31.0.1 HAL.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn enumerate_vulkan_adapters() -> Result<Vec<VulkanAdapterInfo>, String> {
    use wgpu_hal::Instance as _;
    let descriptor = wgpu_hal::InstanceDescriptor {
        name: "Amphion GPU",
        flags: wgpu_types::InstanceFlags::default(),
        memory_budget_thresholds: wgpu_types::MemoryBudgetThresholds::default(),
        backend_options: wgpu_types::BackendOptions::default(),
        telemetry: None,
        display: None,
    };
    // The HAL requires its instance initialization and adapter enumeration to be
    // explicitly marked unsafe because resource validation belongs to its caller.
    let instance = unsafe { wgpu_hal::vulkan::Instance::init(&descriptor) }
        .map_err(|error| error.to_string())?;
    let adapters = unsafe { instance.enumerate_adapters(None) };
    Ok(adapters
        .into_iter()
        .map(|adapter| VulkanAdapterInfo {
            name: adapter.info.name,
            vendor: adapter.info.vendor,
            device: adapter.info.device,
        })
        .collect())
}

/// Reports no Vulkan adapters on platforms without the Vulkan backend.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn enumerate_vulkan_adapters() -> Result<Vec<VulkanAdapterInfo>, String> {
    Ok(Vec::new())
}

#[derive(Clone)]
struct Request {
    drive: [f32; MAX_BLOCK_FRAMES],
    count: usize,
    sample_rate_hz: f64,
    patch: PatchState,
}

/// Non-blocking body processor with preallocated SPSC communication.
///
/// This processor currently leaves GPU execution unavailable and reports
/// deadline misses, allowing AmphionSynth to select its continuously warm SIMD
/// solver. The background worker performs backend discovery and retains no
/// audio-thread resources.
pub struct GpuBodyCoProcessor {
    upload: Producer<Request>,
    readback: Consumer<GpuReadbackFrame>,
    stop: std::sync::Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    max_block_frames: usize,
    sample_rate_hz: f64,
    patch: PatchState,
}

impl GpuBodyCoProcessor {
    /// Creates the worker and fixed-capacity audio communication rings.
    pub fn new() -> Self {
        let (upload, mut worker_upload) = RingBuffer::<Request>::new(3);
        let (mut worker_readback, readback) = RingBuffer::<GpuReadbackFrame>::new(3);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker = thread::Builder::new()
            .name("amphion-gpu".to_owned())
            .spawn(move || {
                let _ = enumerate_vulkan_adapters();
                let mut solver = SimdBodySolver::default();
                let mut left = [0.0_f32; MAX_BLOCK_FRAMES];
                let mut right = [0.0_f32; MAX_BLOCK_FRAMES];
                while !worker_stop.load(Ordering::Acquire) {
                    if let Ok(request) = worker_upload.pop() {
                        let _ = solver.prepare(
                            request.sample_rate_hz,
                            MAX_BLOCK_FRAMES,
                            &request.patch,
                        );
                        let stats = solver.process_block(
                            &request.drive[..request.count],
                            &mut left[..request.count],
                            &mut right[..request.count],
                        );
                        let mut result = GpuReadbackFrame {
                            frame_count: request.count as u32,
                            hamiltonian_energy_j: stats.hamiltonian_energy_j as f32,
                            ..GpuReadbackFrame::default()
                        };
                        result.body_left[..request.count].copy_from_slice(&left[..request.count]);
                        result.body_right[..request.count].copy_from_slice(&right[..request.count]);
                        let _ = worker_readback.push(result);
                    } else {
                        thread::yield_now();
                    }
                }
            })
            .ok();
        Self {
            upload,
            readback,
            stop,
            worker,
            max_block_frames: 0,
            sample_rate_hz: 0.0,
            patch: PatchState {
                archetype: Archetype::ConcertPiano,
                params: Default::default(),
            },
        }
    }
}

impl Default for GpuBodyCoProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GpuBodyCoProcessor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl BodyCoProcessor for GpuBodyCoProcessor {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        max_block_frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || !(1..=MAX_BLOCK_FRAMES).contains(&max_block_frames)
        {
            return Err("unsupported GPU body configuration");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.max_block_frames = max_block_frames;
        self.patch.clone_from(patch);
        Ok(())
    }

    fn reset(&mut self) {}

    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        assert_eq!(bridge_drive.len(), out_left.len());
        assert_eq!(bridge_drive.len(), out_right.len());
        assert!(bridge_drive.len() <= self.max_block_frames);
        if let Ok(result) = self.readback.pop() {
            let count = bridge_drive.len().min(result.frame_count as usize);
            if count == bridge_drive.len() {
                out_left.copy_from_slice(&result.body_left[..count]);
                out_right.copy_from_slice(&result.body_right[..count]);
                return BodyBlockStats {
                    hamiltonian_energy_j: f64::from(result.hamiltonian_energy_j),
                    used_gpu: false,
                    deadline_missed: true,
                    ..BodyBlockStats::default()
                };
            }
        }
        let mut request = Request {
            drive: [0.0; MAX_BLOCK_FRAMES],
            count: bridge_drive.len(),
            sample_rate_hz: self.sample_rate_hz,
            patch: self.patch.clone(),
        };
        request.drive[..bridge_drive.len()].copy_from_slice(bridge_drive);
        let _ = self.upload.push(request);
        BodyBlockStats {
            deadline_missed: true,
            ..BodyBlockStats::default()
        }
    }
}

/// Builds an ABI upload frame with normalized patch controls.
pub fn make_upload_frame(
    sequence: u64,
    sample_rate_hz: f32,
    patch: &PatchState,
    drive: &[f32],
) -> GpuUploadFrame {
    let mut frame = GpuUploadFrame {
        sequence_lo: sequence as u32,
        sequence_hi: (sequence >> 32) as u32,
        frame_count: drive.len().min(MAX_BLOCK_FRAMES) as u32,
        sample_rate_hz,
        archetype_id: patch.archetype as u32,
        ..GpuUploadFrame::default()
    };
    frame.bridge_excitation[..frame.frame_count as usize]
        .copy_from_slice(&drive[..frame.frame_count as usize]);
    let params = &patch.params;
    frame.body_params = [
        params.resonator_decay_time as f32,
        params.resonator_brightness as f32,
        params.resonator_detune_stereo as f32,
        params.body_coupling as f32,
        params.body_size as f32,
        params.body_nonlinearity as f32,
        params.body_mic_distance as f32,
        params.perf_damping_pedal as f32,
    ];
    frame
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_adapter_is_enumerated_on_mechanic() {
        let adapters = enumerate_vulkan_adapters().expect("Vulkan instance initializes");
        if cfg!(target_os = "linux") {
            assert!(!adapters.is_empty(), "mechanic should expose a Vulkan GPU");
            assert!(adapters.iter().any(|adapter| adapter.vendor == 0x8086));
        }
    }

    #[test]
    fn coprocessor_falls_back_without_blocking_when_gpu_frame_is_unavailable() {
        use amphion_core::{AmphionSynth, NullProbe};

        let patch = PatchState {
            archetype: Archetype::ConcertPiano,
            params: Default::default(),
        };
        let mut synth = AmphionSynth::new(48_000.0, 64, patch).unwrap();
        let _previous = synth.set_body_coprocessor(Some(Box::new(GpuBodyCoProcessor::new())));
        synth.note_on(60, 0.8);
        let mut left = [0.0_f32; 64];
        let mut right = [0.0_f32; 64];
        let telemetry = synth.process_block(&mut left, &mut right, &mut NullProbe);
        assert!(!telemetry.used_gpu);
        assert!(telemetry.deadline_missed);
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
    }

    #[test]
    fn upload_frame_preserves_sequence_and_samples() {
        let patch = PatchState {
            archetype: Archetype::ConcertPiano,
            params: Default::default(),
        };
        let frame = make_upload_frame(0x1234_5678_9abc_def0, 48_000.0, &patch, &[0.25, -0.5]);
        assert_eq!(frame.sequence_lo, 0x9abc_def0);
        assert_eq!(frame.sequence_hi, 0x1234_5678);
        assert_eq!(frame.frame_count, 2);
        assert_eq!(&frame.bridge_excitation[..2], &[0.25, -0.5]);
    }
}
