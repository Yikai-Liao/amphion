//! Vulkan/GLES wgpu Stage-1 modal body accelerator and Stage-2 2-group Givens DiffGFDN
//! wired over the canonical GpuUploadFrame (1,152 B) and GpuReadbackFrame (3,136 B) ABI.
#![forbid(unsafe_code)]

use amphion_core::{
    BODY_MODES, BodyBlockStats, BodyCoProcessor, CoupledDiffGfdn, GPU_READBACK_WORDS,
    GPU_UPLOAD_WORDS, MAX_BLOCK_FRAMES, PatchState, compute_direct_gains, compute_stage1_mode,
};
pub use amphion_core::{GpuReadbackFrame, GpuUploadFrame};
use fearless_simd::{Level, dispatch, f32x4, prelude::*};
use fearless_simd_macros::simd;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    time::{Duration, Instant},
};

const STATE_WORDS: usize = BODY_MODES * 2;
const UPLOAD_BYTES: u64 = (GPU_UPLOAD_WORDS * 4) as u64;
const STATE_BYTES: u64 = (STATE_WORDS * 4) as u64;
const READBACK_BYTES: u64 = (GPU_READBACK_WORDS * 4) as u64;

#[derive(Clone, Copy)]
struct State {
    words: [f32; STATE_WORDS],
}

impl Default for State {
    fn default() -> Self {
        Self {
            words: [0.0; STATE_WORDS],
        }
    }
}

#[derive(Clone, Copy)]
struct Stage1Tables {
    cosine: [f32; BODY_MODES],
    sine: [f32; BODY_MODES],
    drive: [f32; BODY_MODES],
    left_q: [f32; BODY_MODES],
    left_p: [f32; BODY_MODES],
    right_q: [f32; BODY_MODES],
    right_p: [f32; BODY_MODES],
    direct_left: f64,
    direct_right: f64,
    nonlinearity: f32,
    sample_rate_hz: f64,
    upload_header: GpuUploadFrame,
}

fn build_tables(
    rate: f64,
    frames: usize,
    patch: &PatchState,
) -> Result<Stage1Tables, &'static str> {
    if !rate.is_finite()
        || rate <= 0.0
        || (rate as f32) <= 0.0
        || !(rate as f32).is_finite()
        || !(1..=MAX_BLOCK_FRAMES).contains(&frames)
    {
        return Err("unsupported rate or block capacity");
    }
    let params = patch.params.sanitized();
    let (direct_left, direct_right) = compute_direct_gains(patch);
    let mut tables = Stage1Tables {
        cosine: [0.0; BODY_MODES],
        sine: [0.0; BODY_MODES],
        drive: [0.0; BODY_MODES],
        left_q: [0.0; BODY_MODES],
        left_p: [0.0; BODY_MODES],
        right_q: [0.0; BODY_MODES],
        right_p: [0.0; BODY_MODES],
        direct_left,
        direct_right,
        nonlinearity: params.body_nonlinearity as f32,
        sample_rate_hz: rate,
        upload_header: GpuUploadFrame {
            sequence_lo: 0,
            sequence_hi: 0,
            frame_count: frames as u32,
            active_modes: BODY_MODES as u32,
            sample_rate_hz: rate as f32,
            archetype_id: patch.archetype as u32,
            port_impedances: [1.0, 1.0, 1.0, 1.0],
            body_params: [
                params.resonator_decay_time as f32,
                params.resonator_brightness as f32,
                params.resonator_detune_stereo as f32,
                params.body_coupling as f32,
                params.body_size as f32,
                params.body_nonlinearity as f32,
                params.body_mic_distance as f32,
                params.perf_damping_pedal as f32,
            ],
            bridge_excitation: [0.0; MAX_BLOCK_FRAMES],
            padding: [0; 14],
        },
    };
    for i in 0..BODY_MODES {
        let (c, s, d, lq, lp, rq, rp) = compute_stage1_mode(i, rate, patch);
        tables.cosine[i] = c as f32;
        tables.sine[i] = s as f32;
        tables.drive[i] = d as f32;
        tables.left_q[i] = lq as f32;
        tables.left_p[i] = lp as f32;
        tables.right_q[i] = rq as f32;
        tables.right_p[i] = rp as f32;
    }
    Ok(tables)
}

#[simd]
fn reference_stage1<S: Simd>(
    simd: S,
    state: &mut State,
    tables: &Stage1Tables,
    upload: &GpuUploadFrame,
    readback: &mut GpuReadbackFrame,
) {
    let frames = (upload.frame_count as usize).min(MAX_BLOCK_FRAMES);
    let port_z = upload.port_impedances[0];
    for frame in 0..frames {
        let raw_in = upload.bridge_excitation[frame];
        let force = raw_in / (1.0 + tables.nonlinearity * raw_in.abs());
        let force_v = simd.splat_f32x4(force);
        let mut acc_l = simd.splat_f32x4(0.0);
        let mut acc_r = simd.splat_f32x4(0.0);
        let mut acc_refl = simd.splat_f32x4(0.0);
        for i in (0..BODY_MODES).step_by(4) {
            let q = f32x4::from_slice(simd, &state.words[i..i + 4]);
            let p0 = f32x4::from_slice(simd, &state.words[BODY_MODES + i..BODY_MODES + i + 4]);
            let drv = f32x4::from_slice(simd, &tables.drive[i..i + 4]);
            let pd = p0 + drv * force_v;
            let cos_v = f32x4::from_slice(simd, &tables.cosine[i..i + 4]);
            let sin_v = f32x4::from_slice(simd, &tables.sine[i..i + 4]);
            let nq = cos_v * q + sin_v * pd;
            let np = cos_v * pd - sin_v * q;
            nq.store_slice(&mut state.words[i..i + 4]);
            np.store_slice(&mut state.words[BODY_MODES + i..BODY_MODES + i + 4]);
            acc_l = acc_l
                + nq * f32x4::from_slice(simd, &tables.left_q[i..i + 4])
                + np * f32x4::from_slice(simd, &tables.left_p[i..i + 4]);
            acc_r = acc_r
                + nq * f32x4::from_slice(simd, &tables.right_q[i..i + 4])
                + np * f32x4::from_slice(simd, &tables.right_p[i..i + 4]);
            acc_refl += np * drv;
        }
        readback.body_left[frame] = simd.reduce_sum_f32x4(acc_l);
        readback.body_right[frame] = simd.reduce_sum_f32x4(acc_r);
        readback.reflected_wave[frame] = simd.reduce_sum_f32x4(acc_refl) * port_z;
    }
    let mut energy = 0.0f32;
    for i in 0..BODY_MODES {
        let q = state.words[i];
        let p = state.words[BODY_MODES + i];
        energy += 0.5 * (q * q + p * p);
    }
    readback.sequence_lo = upload.sequence_lo;
    readback.sequence_hi = upload.sequence_hi;
    readback.frame_count = frames as u32;
    readback.status_flags = 1;
    readback.hamiltonian_energy_j = energy;
}

#[allow(clippy::too_many_arguments)]
fn finalize_stereo(
    tables: &Stage1Tables,
    gfdn: &mut CoupledDiffGfdn,
    upload: &GpuUploadFrame,
    readback: &GpuReadbackFrame,
    left: &mut [f32],
    right: &mut [f32],
    used_gpu: bool,
    deadline_missed: bool,
) -> BodyBlockStats {
    let count = left.len();
    for i in 0..count {
        let raw_in = f64::from(upload.bridge_excitation[i]);
        let force = raw_in / (1.0 + f64::from(tables.nonlinearity) * raw_in.abs());
        let modal_l = f64::from(readback.body_left[i]);
        let modal_r = f64::from(readback.body_right[i]);
        let (wet_l, wet_r) = gfdn.step(force, modal_l, modal_r);
        left[i] = (tables.direct_left * force + modal_l + wet_l) as f32;
        right[i] = (tables.direct_right * force + modal_r + wet_r) as f32;
    }
    BodyBlockStats {
        hamiltonian_energy_j: f64::from(readback.hamiltonian_energy_j),
        shader_duration_ns: u64::from(readback.shader_duration_ns),
        wakeup_duration_ns: u64::from(readback.wakeup_duration_ns),
        used_gpu,
        deadline_missed,
    }
}

/// Synchronous Vulkan/GLES body solver executing Stage 1 on the GPU via
/// GpuUploadFrame/GpuReadbackFrame and Stage 2 via CoupledDiffGfdn.
pub struct GpuDirectBodySolver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    upload_buf: wgpu::Buffer,
    state_buf: wgpu::Buffer,
    output_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    map_tx: SyncSender<Result<(), wgpu::BufferAsyncError>>,
    map_rx: Receiver<Result<(), wgpu::BufferAsyncError>>,
    info: wgpu::AdapterInfo,
    tables: Stage1Tables,
    gfdn: CoupledDiffGfdn,
    sequence: u64,
    capacity: usize,
    reset_pending: bool,
}

impl GpuDirectBodySolver {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .map_err(|e| format!("no adapter: {e}"))?;
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .map_err(|e| e.to_string())?;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let upload_buf = buffer(UPLOAD_BYTES, U::STORAGE | U::COPY_DST);
        let state_buf = buffer(STATE_BYTES, U::STORAGE | U::COPY_DST);
        let output_buf = buffer(READBACK_BYTES, U::STORAGE | U::COPY_SRC);
        let readback_buf = buffer(READBACK_BYTES, U::MAP_READ | U::COPY_DST);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Amphion-Stage1-ModalBody"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fvk_sav.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries: Vec<_> = [&upload_buf, &state_buf, &output_buf]
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let (map_tx, map_rx) = sync_channel(1);
        let default_patch = PatchState {
            archetype: amphion_core::Archetype::ConcertPiano,
            params: Default::default(),
        };
        let tables = build_tables(48_000.0, MAX_BLOCK_FRAMES, &default_patch)
            .map_err(ToString::to_string)?;
        let mut gfdn = CoupledDiffGfdn::default();
        gfdn.prepare(48_000.0, &default_patch);
        Ok(Self {
            device,
            queue,
            pipeline,
            bind,
            upload_buf,
            state_buf,
            output_buf,
            readback_buf,
            map_tx,
            map_rx,
            info,
            tables,
            gfdn,
            sequence: 0,
            capacity: MAX_BLOCK_FRAMES,
            reset_pending: true,
        })
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    fn upload_state(&self, state: &State) {
        self.queue
            .write_buffer(&self.state_buf, 0, bytemuck::cast_slice(&state.words));
    }

    fn dispatch_upload(&mut self, upload: &GpuUploadFrame) -> Result<GpuReadbackFrame, String> {
        if self.reset_pending {
            self.upload_state(&State::default());
            self.reset_pending = false;
        }
        let start = Instant::now();
        let words = upload.to_words();
        self.queue
            .write_buffer(&self.upload_buf, 0, bytemuck::cast_slice(&words));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output_buf, 0, &self.readback_buf, 0, READBACK_BYTES);
        self.queue.submit([encoder.finish()]);
        let tx = self.map_tx.clone();
        self.readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        self.map_rx
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let shader_ns = start.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32;
        let mut raw_words = [0u32; GPU_READBACK_WORDS];
        {
            let mapped = self.readback_buf.slice(..).get_mapped_range();
            raw_words.copy_from_slice(bytemuck::cast_slice(&mapped));
        }
        self.readback_buf.unmap();
        let mut frame = GpuReadbackFrame::from_words(&raw_words);
        frame.shader_duration_ns = shader_ns.max(1);
        let n = (upload.frame_count as usize).min(MAX_BLOCK_FRAMES);
        let finite = frame.status_flags == 1
            && frame.sequence_lo == upload.sequence_lo
            && frame.sequence_hi == upload.sequence_hi
            && frame.hamiltonian_energy_j.is_finite()
            && frame.body_left[..n].iter().all(|v| v.is_finite())
            && frame.body_right[..n].iter().all(|v| v.is_finite())
            && frame.reflected_wave[..n].iter().all(|v| v.is_finite());
        if finite {
            Ok(frame)
        } else {
            Err("invalid or nonfinite GPU readback frame".into())
        }
    }
}

impl BodyCoProcessor for GpuDirectBodySolver {
    fn prepare(
        &mut self,
        rate: f64,
        frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        self.tables = build_tables(rate, frames, patch)?;
        self.gfdn.prepare(rate, patch);
        self.capacity = frames;
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_pending = true;
        self.gfdn.reset();
    }

    fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(input.len() <= self.capacity);
        assert_eq!(input.len(), left.len());
        assert_eq!(input.len(), right.len());
        if input.is_empty() {
            return BodyBlockStats {
                used_gpu: true,
                ..BodyBlockStats::default()
            };
        }
        self.sequence = self.sequence.wrapping_add(1);
        let mut upload = self.tables.upload_header;
        upload.sequence_lo = self.sequence as u32;
        upload.sequence_hi = (self.sequence >> 32) as u32;
        upload.frame_count = input.len() as u32;
        for (to, from) in upload.bridge_excitation.iter_mut().zip(input) {
            *to = if from.is_finite() { *from } else { 0.0 };
        }
        match self.dispatch_upload(&upload) {
            Ok(readback) => finalize_stereo(
                &self.tables,
                &mut self.gfdn,
                &upload,
                &readback,
                left,
                right,
                true,
                false,
            ),
            Err(_) => {
                left.fill(0.0);
                right.fill(0.0);
                BodyBlockStats {
                    used_gpu: false,
                    deadline_missed: true,
                    ..BodyBlockStats::default()
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Job {
    epoch: u64,
    state: State,
    upload: GpuUploadFrame,
}

#[derive(Clone, Copy)]
struct Completion {
    epoch: u64,
    readback: GpuReadbackFrame,
}

struct WorkerSync {
    stop: AtomicBool,
    alive: AtomicBool,
    active_epoch: AtomicU64,
    last_gpu_epoch: AtomicU64,
}

/// Real-time allocation-free GPU body coprocessor with sub-millisecond unpark
/// handoff and lock-free SIMD shadow fallback on deadline miss.
pub struct GpuBodyCoProcessor {
    state: State,
    tables: Stage1Tables,
    gfdn: CoupledDiffGfdn,
    capacity: usize,
    epoch: u64,
    level: Level,
    send: rtrb::Producer<Job>,
    recv: rtrb::Consumer<Completion>,
    sync: Arc<WorkerSync>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Default for GpuBodyCoProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuBodyCoProcessor {
    pub fn new() -> Self {
        let (send, mut jobs) = rtrb::RingBuffer::<Job>::new(2);
        let (mut results, recv) = rtrb::RingBuffer::<Completion>::new(2);
        let sync = Arc::new(WorkerSync {
            stop: AtomicBool::new(false),
            alive: AtomicBool::new(false),
            active_epoch: AtomicU64::new(0),
            last_gpu_epoch: AtomicU64::new(0),
        });
        let worker_sync = sync.clone();
        let (ready_tx, ready_rx) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let Ok(mut gpu) = GpuDirectBodySolver::new() else {
                let _ = ready_tx.send(false);
                return;
            };
            worker_sync.alive.store(true, Ordering::Release);
            let _ = ready_tx.send(true);
            let mut prev_epoch: Option<u64> = None;
            while !worker_sync.stop.load(Ordering::Relaxed) {
                if let Ok(mut job) = jobs.pop() {
                    while let Ok(newer) = jobs.pop() {
                        job = newer;
                    }
                    if job.epoch < worker_sync.active_epoch.load(Ordering::Acquire) {
                        continue;
                    }
                    let synced = prev_epoch == Some(job.epoch.wrapping_sub(1))
                        && worker_sync.last_gpu_epoch.load(Ordering::Acquire)
                            == job.epoch.wrapping_sub(1);
                    if !synced {
                        gpu.upload_state(&job.state);
                    }
                    gpu.reset_pending = false;
                    if let Ok(readback) = gpu.dispatch_upload(&job.upload) {
                        prev_epoch = Some(job.epoch);
                        let _ = results.push(Completion {
                            epoch: job.epoch,
                            readback,
                        });
                    } else {
                        prev_epoch = None;
                    }
                } else {
                    std::thread::park_timeout(Duration::from_millis(2));
                }
            }
            worker_sync.alive.store(false, Ordering::Release);
        });
        let _ = ready_rx.recv_timeout(Duration::from_millis(500));
        let default_patch = PatchState {
            archetype: amphion_core::Archetype::ConcertPiano,
            params: Default::default(),
        };
        Self {
            state: State::default(),
            tables: build_tables(48_000.0, MAX_BLOCK_FRAMES, &default_patch)
                .expect("default GPU Stage-1 tables"),
            gfdn: CoupledDiffGfdn::default(),
            capacity: MAX_BLOCK_FRAMES,
            epoch: 0,
            level: Level::new(),
            send,
            recv,
            sync,
            worker: Some(worker),
        }
    }
}

impl Drop for GpuBodyCoProcessor {
    fn drop(&mut self) {
        self.sync.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

impl BodyCoProcessor for GpuBodyCoProcessor {
    fn prepare(
        &mut self,
        rate: f64,
        frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        self.tables = build_tables(rate, frames, patch)?;
        self.gfdn.prepare(rate, patch);
        self.capacity = frames;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    fn reset(&mut self) {
        self.state = State::default();
        self.gfdn.reset();
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(input.len() <= self.capacity);
        assert_eq!(input.len(), left.len());
        assert_eq!(input.len(), right.len());
        if input.is_empty() {
            return BodyBlockStats::default();
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.sync.active_epoch.store(self.epoch, Ordering::Release);
        while self.recv.pop().is_ok() {}

        let mut upload = self.tables.upload_header;
        upload.sequence_lo = self.epoch as u32;
        upload.sequence_hi = (self.epoch >> 32) as u32;
        upload.frame_count = input.len() as u32;
        for (to, from) in upload.bridge_excitation.iter_mut().zip(input) {
            *to = if from.is_finite() { *from } else { 0.0 };
        }

        let worker_live = self.worker.is_some() && self.sync.alive.load(Ordering::Acquire);
        let admit = input.len() >= 64 && (worker_live || self.worker.is_none());
        let start_state = self.state;
        let submitted = admit
            && self
                .send
                .push(Job {
                    epoch: self.epoch,
                    state: start_state,
                    upload,
                })
                .is_ok();
        if submitted {
            if let Some(w) = &self.worker {
                w.thread().unpark();
            }
        }

        let wait_start = Instant::now();
        let mut cpu_readback = GpuReadbackFrame::default();
        dispatch!(self.level, simd => reference_stage1(simd, &mut self.state, &self.tables, &upload, &mut cpu_readback));

        if submitted && worker_live {
            let block_ns =
                ((input.len() as f64 / self.tables.sample_rate_hz) * 1.0e9).max(0.0) as u64;
            let budget_ns = (block_ns * 85 / 100).min(4_500_000);
            loop {
                if let Ok(done) = self.recv.pop() {
                    if done.epoch == self.epoch {
                        let wakeup_ns =
                            wait_start.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32;
                        let mut rb = done.readback;
                        rb.wakeup_duration_ns = wakeup_ns;
                        self.sync
                            .last_gpu_epoch
                            .store(self.epoch, Ordering::Release);
                        return finalize_stereo(
                            &self.tables,
                            &mut self.gfdn,
                            &upload,
                            &rb,
                            left,
                            right,
                            true,
                            false,
                        );
                    }
                }
                if wait_start.elapsed().as_nanos() as u64 >= budget_ns {
                    break;
                }
                std::hint::spin_loop();
            }
        } else {
            while let Ok(done) = self.recv.pop() {
                if submitted && done.epoch == self.epoch {
                    self.sync
                        .last_gpu_epoch
                        .store(self.epoch, Ordering::Release);
                    return finalize_stereo(
                        &self.tables,
                        &mut self.gfdn,
                        &upload,
                        &done.readback,
                        left,
                        right,
                        true,
                        false,
                    );
                }
            }
        }

        finalize_stereo(
            &self.tables,
            &mut self.gfdn,
            &upload,
            &cpu_readback,
            left,
            right,
            false,
            admit,
        )
    }
}

#[cfg(test)]
mod driven_tests;
#[cfg(test)]
mod tests;
