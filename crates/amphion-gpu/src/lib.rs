//! Vulkan body acceleration and a non-blocking real-time coprocessor.

use amphion_core::{Archetype, PatchState, SimdBodySolver};
pub use amphion_core::{
    BodyBlockStats, BodyCoProcessor, GpuReadbackFrame, GpuUploadFrame, MAX_BLOCK_FRAMES,
};
use rtrb::{Consumer, Producer, RingBuffer};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan_compute;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use vulkan_compute::VulkanCompute;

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

/// Enumerates physical Vulkan adapters through wgpu-hal 31.0.1.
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

/// Synchronous direct GPU body execution for offline rendering and parity tests.
pub struct GpuDirectBodySolver {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    backend: VulkanCompute,
    adapter_info: VulkanAdapterInfo,
    sample_rate_hz: f64,
    max_block_frames: usize,
    patch: PatchState,
    sequence: u64,
    reset_requested: bool,
}

impl GpuDirectBodySolver {
    /// Opens a Vulkan compute device and allocates all fixed resources.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub fn new() -> Result<Self, String> {
        let backend = VulkanCompute::new()?;
        let adapter_info = backend.adapter_info().clone();
        Ok(Self {
            backend,
            adapter_info,
            sample_rate_hz: 48_000.0,
            max_block_frames: MAX_BLOCK_FRAMES,
            patch: default_patch(),
            sequence: 0,
            reset_requested: false,
        })
    }

    /// Reports that Vulkan direct execution is unavailable on this target.
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    pub fn new() -> Result<Self, String> {
        Err("Vulkan direct execution is unavailable on this target".to_owned())
    }

    /// Returns metadata for the selected adapter.
    pub fn adapter_info(&self) -> &VulkanAdapterInfo {
        &self.adapter_info
    }

    fn execute(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        let frame = make_upload_frame(
            self.sequence,
            self.sample_rate_hz as f32,
            &self.patch,
            bridge_drive,
        );
        self.sequence = self.sequence.wrapping_add(1);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let mut frame = frame;
            if self.reset_requested {
                frame.active_modes = 0;
                self.reset_requested = false;
            }
            match self.backend.process(frame) {
                Ok(result) if result.status_flags & 1 != 0 => {
                    let count = bridge_drive.len();
                    out_left.copy_from_slice(&result.body_left[..count]);
                    out_right.copy_from_slice(&result.body_right[..count]);
                    return BodyBlockStats {
                        hamiltonian_energy_j: f64::from(result.hamiltonian_energy_j),
                        shader_duration_ns: u64::from(result.shader_duration_ns),
                        wakeup_duration_ns: u64::from(result.wakeup_duration_ns),
                        used_gpu: true,
                        deadline_missed: false,
                    };
                }
                Ok(_) | Err(_) => {}
            }
        }
        out_left.fill(0.0);
        out_right.fill(0.0);
        BodyBlockStats {
            deadline_missed: true,
            ..BodyBlockStats::default()
        }
    }
}

impl BodyCoProcessor for GpuDirectBodySolver {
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

    fn reset(&mut self) {
        self.reset_requested = true;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        self.backend.reset();
    }

    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        assert_eq!(bridge_drive.len(), out_left.len());
        assert_eq!(bridge_drive.len(), out_right.len());
        assert!(bridge_drive.len() <= self.max_block_frames);
        self.execute(bridge_drive, out_left, out_right)
    }
}

#[derive(Clone)]
struct Request {
    sequence: u64,
    drive: [f32; MAX_BLOCK_FRAMES],
    count: usize,
    sample_rate_hz: f64,
    patch: PatchState,
}

/// Non-blocking SPSC GPU processor with a CPU fallback when Vulkan is unavailable.
pub struct GpuBodyCoProcessor {
    upload: Producer<Request>,
    readback: Consumer<GpuReadbackFrame>,
    reset_requested: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    max_block_frames: usize,
    sample_rate_hz: f64,
    patch: PatchState,
    sequence: u64,
}

impl GpuBodyCoProcessor {
    /// Creates a fixed-capacity worker and its communication rings.
    pub fn new() -> Self {
        let (upload, mut worker_upload) = RingBuffer::<Request>::new(4);
        let (mut worker_readback, readback) = RingBuffer::<GpuReadbackFrame>::new(4);
        let reset_requested = Arc::new(AtomicBool::new(false));
        let worker_reset = Arc::clone(&reset_requested);
        let initial_gpu = GpuDirectBodySolver::new().ok();
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker = thread::Builder::new()
            .name("amphion-gpu".to_owned())
            .spawn(move || {
                let mut gpu = initial_gpu;
                let mut cpu = SimdBodySolver::default();
                let mut left = [0.0_f32; MAX_BLOCK_FRAMES];
                let mut right = [0.0_f32; MAX_BLOCK_FRAMES];
                while !worker_stop.load(Ordering::Acquire) {
                    if worker_reset.swap(false, Ordering::AcqRel) {
                        if let Some(solver) = gpu.as_mut() {
                            solver.reset();
                        } else {
                            cpu.reset();
                        }
                    }
                    if let Ok(request) = worker_upload.pop() {
                        let _ = if let Some(solver) = gpu.as_mut() {
                            solver.prepare(request.sample_rate_hz, MAX_BLOCK_FRAMES, &request.patch)
                        } else {
                            cpu.prepare(request.sample_rate_hz, MAX_BLOCK_FRAMES, &request.patch)
                        };
                        let stats = if let Some(solver) = gpu.as_mut() {
                            solver.process_block(
                                &request.drive[..request.count],
                                &mut left[..request.count],
                                &mut right[..request.count],
                            )
                        } else {
                            cpu.process_block(
                                &request.drive[..request.count],
                                &mut left[..request.count],
                                &mut right[..request.count],
                            )
                        };
                        let mut result = GpuReadbackFrame {
                            sequence_lo: request.sequence as u32,
                            sequence_hi: (request.sequence >> 32) as u32,
                            frame_count: request.count as u32,
                            status_flags: u32::from(stats.used_gpu),
                            hamiltonian_energy_j: stats.hamiltonian_energy_j as f32,
                            shader_duration_ns: stats.shader_duration_ns.min(u32::MAX as u64)
                                as u32,
                            wakeup_duration_ns: stats.wakeup_duration_ns.min(u32::MAX as u64)
                                as u32,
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
            reset_requested,
            stop,
            worker,
            max_block_frames: 0,
            sample_rate_hz: 0.0,
            patch: default_patch(),
            sequence: 0,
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

    fn reset(&mut self) {
        self.reset_requested.store(true, Ordering::Release);
    }

    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        assert_eq!(bridge_drive.len(), out_left.len());
        assert_eq!(bridge_drive.len(), out_right.len());
        assert!(bridge_drive.len() <= self.max_block_frames);

        let count = bridge_drive.len();
        if let Ok(result) = self.readback.pop() {
            let matching = result.frame_count == count as u32;
            if matching && result.status_flags & 1 != 0 {
                out_left.copy_from_slice(&result.body_left[..count]);
                out_right.copy_from_slice(&result.body_right[..count]);
                return BodyBlockStats {
                    hamiltonian_energy_j: f64::from(result.hamiltonian_energy_j),
                    shader_duration_ns: u64::from(result.shader_duration_ns),
                    wakeup_duration_ns: u64::from(result.wakeup_duration_ns),
                    used_gpu: true,
                    deadline_missed: false,
                };
            }
        }

        let mut request = Request {
            sequence: self.sequence,
            drive: [0.0; MAX_BLOCK_FRAMES],
            count,
            sample_rate_hz: self.sample_rate_hz,
            patch: self.patch.clone(),
        };
        self.sequence = self.sequence.wrapping_add(1);
        request.drive[..count].copy_from_slice(bridge_drive);
        let _ = self.upload.push(request);
        out_left.fill(0.0);
        out_right.fill(0.0);
        BodyBlockStats {
            deadline_missed: true,
            ..BodyBlockStats::default()
        }
    }
}

fn default_patch() -> PatchState {
    PatchState {
        archetype: Archetype::ConcertPiano,
        params: Default::default(),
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
        active_modes: 256,
        sample_rate_hz,
        archetype_id: patch.archetype as u32,
        ..GpuUploadFrame::default()
    };
    for (output, input) in frame.bridge_excitation.iter_mut().zip(drive) {
        *output = if input.is_finite() { *input } else { 0.0 };
    }
    let params = patch.params.sanitized();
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

        let patch = default_patch();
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
        let frame = make_upload_frame(
            0x1234_5678_9abc_def0,
            48_000.0,
            &default_patch(),
            &[0.25, -0.5],
        );
        assert_eq!(frame.sequence_lo, 0x9abc_def0);
        assert_eq!(frame.sequence_hi, 0x1234_5678);
        assert_eq!(frame.frame_count, 2);
        assert_eq!(frame.active_modes, 256);
        assert_eq!(&frame.bridge_excitation[..2], &[0.25, -0.5]);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn direct_vulkan_compute_executes_on_gpu_and_matches_reference() {
        let mut solver = GpuDirectBodySolver::new().expect("Vulkan GPU is available");
        assert_eq!(solver.adapter_info().vendor, 0x8086);
        let archetypes = [
            Archetype::ConcertPiano,
            Archetype::BowedCello,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ];
        let mut left = [0.0_f32; 128];
        let mut right = [0.0_f32; 128];
        let drive = [0.25_f32; 128];

        for archetype in archetypes {
            let patch = PatchState {
                archetype,
                params: Default::default(),
            };
            solver
                .prepare(48_000.0, 128, &patch)
                .expect("valid configuration");
            let stats = solver.process_block(&drive, &mut left, &mut right);
            assert!(stats.used_gpu);
            assert!(!stats.deadline_missed);
            assert!(stats.shader_duration_ns > 0);
            assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
            assert!(left.iter().chain(&right).any(|sample| sample.abs() > 1e-6));
            let first = left;
            solver.process_block(&drive, &mut left, &mut right);
            assert!(
                left.iter()
                    .zip(first)
                    .any(|(after, before)| (*after - before).abs() > 1e-7)
            );
            solver.reset();
            let reset_stats = solver.process_block(&[0.0; 128], &mut left, &mut right);
            assert!(reset_stats.used_gpu);
            assert!(reset_stats.hamiltonian_energy_j < stats.hamiltonian_energy_j);
            solver.process_block(&[-0.25; 128], &mut left, &mut right);
            assert!(
                left.iter()
                    .zip(first)
                    .any(|(after, before)| (*after - before).abs() > 1e-7)
            );
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn cpu_and_vulkan_body_solvers_match_for_musical_excitation() {
        use amphion_core::BodyCoProcessor;

        let archetypes = [
            Archetype::ConcertPiano,
            Archetype::BowedCello,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ];
        let rates = [48_000.0, 47_952.0];

        for rate in rates {
            for archetype in archetypes {
                let patch = PatchState {
                    archetype,
                    params: Default::default(),
                };
                let mut cpu = SimdBodySolver::default();
                cpu.prepare(rate, 128, &patch)
                    .expect("valid CPU configuration");
                let mut gpu = GpuDirectBodySolver::new().expect("Vulkan GPU is available");
                gpu.prepare(rate, 128, &patch)
                    .expect("valid GPU configuration");

                for block_index in 0..3 {
                    let drive: [f32; 128] = std::array::from_fn(|sample| {
                        let phase = (block_index * 128 + sample) as f32;
                        0.19 * (phase * 0.071).sin() + 0.07 * (phase * 0.113).sin()
                    });
                    let mut cpu_left = [0.0_f32; 128];
                    let mut cpu_right = [0.0_f32; 128];
                    let mut gpu_left = [0.0_f32; 128];
                    let mut gpu_right = [0.0_f32; 128];
                    let cpu_stats = cpu.process_block(&drive, &mut cpu_left, &mut cpu_right);
                    let gpu_stats = gpu.process_block(&drive, &mut gpu_left, &mut gpu_right);

                    assert!(gpu_stats.used_gpu);
                    assert!(!gpu_stats.deadline_missed);
                    let max_left = cpu_left
                        .iter()
                        .zip(gpu_left)
                        .map(|(cpu, gpu)| (*cpu - gpu).abs())
                        .fold(0.0_f32, f32::max);
                    let max_right = cpu_right
                        .iter()
                        .zip(gpu_right)
                        .map(|(cpu, gpu)| (*cpu - gpu).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_left <= 1e-3,
                        "left parity failed at {rate} Hz, {archetype:?}, block {block_index}: {max_left}"
                    );
                    assert!(
                        max_right <= 1e-3,
                        "right parity failed at {rate} Hz, {archetype:?}, block {block_index}: {max_right}"
                    );
                    assert!(
                        (cpu_stats.hamiltonian_energy_j - gpu_stats.hamiltonian_energy_j).abs()
                            <= 1e-3,
                        "energy parity failed at {rate} Hz, {archetype:?}, block {block_index}: CPU {}, GPU {}",
                        cpu_stats.hamiltonian_energy_j,
                        gpu_stats.hamiltonian_energy_j
                    );
                }
            }
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn pipelined_coprocessor_consumes_real_gpu_frames_when_paced() {
        use amphion_core::{AmphionSynth, NullProbe};
        use std::thread::sleep;
        use std::time::Duration;

        let mut synth = AmphionSynth::new(48_000.0, 64, default_patch()).unwrap();
        let _previous = synth.set_body_coprocessor(Some(Box::new(GpuBodyCoProcessor::new())));
        synth.note_on(60, 0.8);
        let mut left = [0.0_f32; 64];
        let mut right = [0.0_f32; 64];
        let mut gpu_blocks = 0;
        for _ in 0..12 {
            let telemetry = synth.process_block(&mut left, &mut right, &mut NullProbe);
            if telemetry.used_gpu && !telemetry.deadline_missed {
                gpu_blocks += 1;
            }
            sleep(Duration::from_millis(3));
        }
        assert!(gpu_blocks > 0);
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn dense_body_parity_covers_control_extremes_reset_impulses_and_tails() {
        let mut gpu = GpuDirectBodySolver::new().expect("Vulkan GPU is available");
        for rate in [48_000.0, 47_952.0] {
            for archetype in [
                Archetype::ConcertPiano,
                Archetype::BowedCello,
                Archetype::BronzeGong,
                Archetype::SnareMembrane,
            ] {
                for value in [0.0, 0.5, 1.0] {
                    let mut patch = default_patch();
                    patch.archetype = archetype;
                    patch.params.resonator_decay_time = value;
                    patch.params.resonator_brightness = value;
                    patch.params.resonator_detune_stereo = value;
                    patch.params.body_coupling = value;
                    patch.params.body_size = value;
                    patch.params.body_nonlinearity = value;
                    patch.params.body_mic_distance = value;
                    let mut cpu = SimdBodySolver::default();
                    cpu.prepare(rate, 256, &patch).unwrap();
                    gpu.prepare(rate, 256, &patch).unwrap();
                    gpu.reset();
                    // Reset must render this impulse, including after a prior
                    // nonzero readback. Silent tail blocks cover state persistence.
                    for (block, count) in [1, 31, 256, 17, 128, 0, 256].into_iter().enumerate() {
                        let mut drive = [0.0; 256];
                        if block == 0 {
                            drive[0] = 0.7;
                        }
                        if block == 2 {
                            for (index, sample) in drive.iter_mut().enumerate() {
                                *sample = 0.3 * (index as f32 * 0.07).sin();
                            }
                            drive[100] = f32::NAN;
                            drive[200] = f32::INFINITY;
                        }
                        let (mut cl, mut cr, mut gl, mut gr) =
                            ([0.0; 256], [0.0; 256], [0.0; 256], [0.0; 256]);
                        let expected =
                            cpu.process_block(&drive[..count], &mut cl[..count], &mut cr[..count]);
                        let actual =
                            gpu.process_block(&drive[..count], &mut gl[..count], &mut gr[..count]);
                        assert!(actual.used_gpu && !actual.deadline_missed);
                        let error = cl[..count]
                            .iter()
                            .chain(&cr[..count])
                            .zip(gl[..count].iter().chain(&gr[..count]))
                            .map(|(cpu, gpu)| (cpu - gpu).abs())
                            .fold(0.0_f32, f32::max);
                        assert!(
                            error < 1.5e-3,
                            "{archetype:?} rate {rate} controls {value} block {block}, error {error}"
                        );
                        assert!(
                            (expected.hamiltonian_energy_j - actual.hamiltonian_energy_j).abs()
                                < 1.5e-3
                        );
                    }
                }
            }
        }
    }
}
