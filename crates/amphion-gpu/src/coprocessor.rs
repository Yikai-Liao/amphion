//! Unified CubeCL body coprocessor: synchronous offline batch/streaming and
//! lock-free `rtrb` async real-time coprocessing with lazy CPU shadow fallback.
//!
//! # Design & Information Hiding
//! - **Hides**: Dedicated GPU worker thread ownership (zero CubeCL calls on the audio
//!   thread), pre-allocated recycled `rtrb` buffers, epoch filtering, and lazy CPU shadow.
//! - **Contract**: Supports [`CoProcessorMode::SyncOffline`], bounded-wait zero-latency
//!   [`CoProcessorMode::AsyncRealtime`], and 1-block [`CoProcessorMode::PipelinedAsync`].
//! - **Failure**: `new()` returns `Err(String)` on invalid tables; `process_block()` is infallible.

use crate::GpuRuntime;
use crate::cpu_reference::ModalBodyCpuRef;
use crate::modal_body_kernel::{ModalBodyConfig, ModalBodyGpuEngine, ModalBodyTables};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::sync_channel,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Execution mode for [`CubeClBodyCoProcessor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoProcessorMode {
    /// Synchronous GPU dispatch on caller thread (offline CLI & deterministic parity tests).
    SyncOffline,
    /// Dedicated `rtrb` GPU worker with zero-latency bounded wait (`deadline_ns`) and lazy shadow.
    AsyncRealtime {
        /// Hard audio-thread wait budget in nanoseconds before invoking lazy CPU shadow.
        deadline_ns: u64,
    },
    /// Double-buffered 1-block pipelined non-blocking `rtrb` async (eliminates sync fence jitter).
    PipelinedAsync,
}

/// Per-block execution telemetry returned by [`CubeClBodyCoProcessor::process_block`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoProcessorStats {
    /// Whether the stereo output came from the CubeCL GPU engine.
    pub used_gpu: bool,
    /// Whether the audio thread had to fall back to the lazy CPU shadow due to missed deadline.
    pub deadline_missed: bool,
    /// Measured GPU execution duration in nanoseconds (`0` on CPU fallback).
    pub gpu_duration_ns: u64,
    /// Measured audio-thread wait/overhead duration in nanoseconds.
    pub audio_wait_ns: u64,
    /// Cumulative number of lazy CPU shadow invocations since construction.
    pub total_cpu_shadow_runs: u64,
}

struct AsyncJob {
    epoch: u64,
    reset: bool,
    core_q: Box<[f32]>,
    core_v: Box<[f32]>,
    drive: Box<[f32]>,
}

struct AsyncCompletion {
    epoch: u64,
    gpu_duration_ns: u64,
    out_l: Box<[f32]>,
    out_r: Box<[f32]>,
}

struct WorkerControl {
    stop: AtomicBool,
    alive: AtomicBool,
    active_epoch: AtomicU64,
    gpu_dispatches: AtomicU64,
}

struct AsyncWorkerHandle {
    job_tx: rtrb::Producer<AsyncJob>,
    free_job_rx: rtrb::Consumer<AsyncJob>,
    done_rx: rtrb::Consumer<AsyncCompletion>,
    free_done_tx: rtrb::Producer<AsyncCompletion>,
    ctrl: Arc<WorkerControl>,
    handle: Option<JoinHandle<()>>,
    pipeline_primed: bool,
    last_submitted_epoch: u64,
}

impl Drop for AsyncWorkerHandle {
    fn drop(&mut self) {
        self.ctrl.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

/// Unified CubeCL modal-body coprocessor supporting offline sync and zero-alloc async RT.
pub struct CubeClBodyCoProcessor {
    mode: CoProcessorMode,
    config: ModalBodyConfig,
    sync_engine: Option<ModalBodyGpuEngine>,
    async_worker: Option<AsyncWorkerHandle>,
    lazy_shadow: Box<ModalBodyCpuRef>,
    epoch: u64,
    reset_pending: bool,
    shadow_runs: u64,
}

impl CubeClBodyCoProcessor {
    /// Constructs a unified coprocessor in the selected [`CoProcessorMode`].
    ///
    /// In async modes, all job/completion buffers are pre-allocated and recycled via
    /// lock-free `rtrb` free-lists so `process_block()` performs zero heap allocations.
    pub fn new(
        runtime: Option<GpuRuntime>,
        config: ModalBodyConfig,
        tables: ModalBodyTables,
        mode: CoProcessorMode,
    ) -> Result<Self, String> {
        tables.validate(&config).map_err(str::to_string)?;
        let lazy_shadow =
            Box::new(ModalBodyCpuRef::new(config, tables.clone()).map_err(str::to_string)?);

        let (sync_engine, async_worker) = match mode {
            CoProcessorMode::SyncOffline => {
                let rt = runtime
                    .ok_or_else(|| "SyncOffline requires an initialized GpuRuntime".to_string())?;
                (Some(ModalBodyGpuEngine::new(rt, config, &tables)?), None)
            }
            CoProcessorMode::AsyncRealtime { .. } | CoProcessorMode::PipelinedAsync => {
                (None, Some(spawn_async_worker(runtime, config, tables)))
            }
        };

        Ok(Self {
            mode,
            config,
            sync_engine,
            async_worker,
            lazy_shadow,
            epoch: 0,
            reset_pending: false,
            shadow_runs: 0,
        })
    }

    /// Returns true if the GPU backend (sync or async worker) is initialized and ready.
    pub fn gpu_available(&self) -> bool {
        self.sync_engine.is_some()
            || self
                .async_worker
                .as_ref()
                .is_some_and(|w| w.ctrl.alive.load(Ordering::Acquire))
    }

    /// Returns the configured execution mode.
    #[inline]
    pub fn mode(&self) -> CoProcessorMode {
        self.mode
    }

    /// Returns total lazy CPU shadow fallback executions so far.
    #[inline]
    pub fn cpu_shadow_runs(&self) -> u64 {
        self.shadow_runs
    }

    /// Returns total CubeCL GPU dispatches executed by this coprocessor (Gate G9 telemetry).
    pub fn gpu_dispatches(&self) -> u64 {
        if let Some(eng) = &self.sync_engine {
            return eng.gpu_dispatches();
        }
        self.async_worker
            .as_ref()
            .map_or(0, |w| w.ctrl.gpu_dispatches.load(Ordering::Relaxed))
    }

    /// Resets dynamic state without allocating on the audio thread.
    pub fn reset(&mut self) {
        self.lazy_shadow.reset();
        self.reset_pending = true;
        self.epoch = self.epoch.wrapping_add(1);
        if let Some(eng) = &self.sync_engine {
            let _ = eng.reset();
            self.reset_pending = false;
        }
        if let Some(w) = &mut self.async_worker {
            w.ctrl.active_epoch.store(self.epoch, Ordering::Release);
            w.pipeline_primed = false;
            while let Ok(done) = w.done_rx.pop() {
                let _ = w.free_done_tx.push(done);
            }
        }
    }

    /// Processes one block of `config.frames` audio samples.
    ///
    /// Strictly allocation-free in [`CoProcessorMode::AsyncRealtime`] and
    /// [`CoProcessorMode::PipelinedAsync`] (verifiable under `assert_no_alloc`).
    pub fn process_block(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> CoProcessorStats {
        let frames = self.config.frames as usize;
        assert!(drive.len() >= frames * 4 && out_l.len() >= frames && out_r.len() >= frames);
        match self.mode {
            CoProcessorMode::SyncOffline => self.step_sync(core_q, core_v, drive, out_l, out_r),
            CoProcessorMode::AsyncRealtime { deadline_ns } => {
                self.step_async_bounded(deadline_ns, core_q, core_v, drive, out_l, out_r)
            }
            CoProcessorMode::PipelinedAsync => {
                self.step_async_pipelined(core_q, core_v, drive, out_l, out_r)
            }
        }
    }

    fn step_sync(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> CoProcessorStats {
        let frames = self.config.frames as usize;
        if let Some(eng) = &mut self.sync_engine
            && let Ok(gpu_ns) = eng.process_block(core_q, core_v, drive, out_l, out_r)
        {
            return CoProcessorStats {
                used_gpu: true,
                deadline_missed: false,
                gpu_duration_ns: gpu_ns,
                audio_wait_ns: gpu_ns,
                total_cpu_shadow_runs: self.shadow_runs,
            };
        }
        self.shadow_runs += 1;
        self.lazy_shadow
            .process_block(frames, core_q, core_v, drive, out_l, out_r);
        CoProcessorStats {
            used_gpu: false,
            deadline_missed: true,
            gpu_duration_ns: 0,
            audio_wait_ns: 0,
            total_cpu_shadow_runs: self.shadow_runs,
        }
    }

    fn step_async_bounded(
        &mut self,
        deadline_ns: u64,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> CoProcessorStats {
        let (frames, cm) = (self.config.frames as usize, self.config.core_modes as usize);
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;
        let wait_start = Instant::now();

        let submitted = self.try_submit_job(cur_epoch, frames, cm, core_q, core_v, drive);
        if submitted && let Some(w) = &mut self.async_worker {
            loop {
                if let Ok(done) = w.done_rx.pop() {
                    let matched = done.epoch == cur_epoch;
                    let gpu_ns = done.gpu_duration_ns;
                    if matched {
                        out_l[..frames].copy_from_slice(&done.out_l[..frames]);
                        out_r[..frames].copy_from_slice(&done.out_r[..frames]);
                    }
                    let _ = w.free_done_tx.push(done);
                    if matched {
                        return CoProcessorStats {
                            used_gpu: true,
                            deadline_missed: false,
                            gpu_duration_ns: gpu_ns,
                            audio_wait_ns: wait_start.elapsed().as_nanos() as u64,
                            total_cpu_shadow_runs: self.shadow_runs,
                        };
                    }
                }
                if wait_start.elapsed().as_nanos() as u64 >= deadline_ns {
                    break;
                }
                std::hint::spin_loop();
            }
        }

        self.shadow_runs += 1;
        self.lazy_shadow
            .process_block(frames, core_q, core_v, drive, out_l, out_r);
        CoProcessorStats {
            used_gpu: false,
            deadline_missed: submitted,
            gpu_duration_ns: 0,
            audio_wait_ns: wait_start.elapsed().as_nanos() as u64,
            total_cpu_shadow_runs: self.shadow_runs,
        }
    }

    fn step_async_pipelined(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> CoProcessorStats {
        let (frames, cm) = (self.config.frames as usize, self.config.core_modes as usize);
        let t0 = Instant::now();
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;

        let mut got_gpu: Option<u64> = None;
        let mut was_primed = false;
        if let Some(w) = &mut self.async_worker {
            was_primed = w.pipeline_primed;
            let expected = w.last_submitted_epoch;
            while let Ok(done) = w.done_rx.pop() {
                if done.epoch == expected {
                    out_l[..frames].copy_from_slice(&done.out_l[..frames]);
                    out_r[..frames].copy_from_slice(&done.out_r[..frames]);
                    got_gpu = Some(done.gpu_duration_ns);
                }
                let _ = w.free_done_tx.push(done);
                if got_gpu.is_some() {
                    break;
                }
            }
        }

        let submitted = self.try_submit_job(cur_epoch, frames, cm, core_q, core_v, drive);
        if submitted && let Some(w) = &mut self.async_worker {
            w.pipeline_primed = true;
            w.last_submitted_epoch = cur_epoch;
        }

        if let Some(gpu_ns) = got_gpu {
            return CoProcessorStats {
                used_gpu: true,
                deadline_missed: false,
                gpu_duration_ns: gpu_ns,
                audio_wait_ns: t0.elapsed().as_nanos() as u64,
                total_cpu_shadow_runs: self.shadow_runs,
            };
        }
        if !was_primed && submitted {
            out_l[..frames].fill(0.0);
            out_r[..frames].fill(0.0);
            return CoProcessorStats {
                used_gpu: false,
                deadline_missed: false,
                gpu_duration_ns: 0,
                audio_wait_ns: t0.elapsed().as_nanos() as u64,
                total_cpu_shadow_runs: self.shadow_runs,
            };
        }

        self.shadow_runs += 1;
        self.lazy_shadow
            .process_block(frames, core_q, core_v, drive, out_l, out_r);
        CoProcessorStats {
            used_gpu: false,
            deadline_missed: true,
            gpu_duration_ns: 0,
            audio_wait_ns: t0.elapsed().as_nanos() as u64,
            total_cpu_shadow_runs: self.shadow_runs,
        }
    }

    fn try_submit_job(
        &mut self,
        epoch: u64,
        frames: usize,
        core_modes: usize,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
    ) -> bool {
        let Some(w) = &mut self.async_worker else {
            return false;
        };
        if !w.ctrl.alive.load(Ordering::Acquire) {
            return false;
        }
        w.ctrl.active_epoch.store(epoch, Ordering::Release);
        let Ok(mut job) = w.free_job_rx.pop() else {
            return false;
        };
        job.epoch = epoch;
        job.reset = self.reset_pending;
        self.reset_pending = false;
        if core_modes > 0 {
            let need = frames * core_modes;
            job.core_q[..need].copy_from_slice(&core_q[..need]);
            job.core_v[..need].copy_from_slice(&core_v[..need]);
        }
        job.drive[..frames * 4].copy_from_slice(&drive[..frames * 4]);
        let pushed = w.job_tx.push(job).is_ok();
        if pushed && let Some(h) = &w.handle {
            h.thread().unpark();
        }
        pushed
    }
}

fn spawn_async_worker(
    runtime: Option<GpuRuntime>,
    config: ModalBodyConfig,
    tables: ModalBodyTables,
) -> AsyncWorkerHandle {
    let (frames, cm, ring_cap) = (config.frames as usize, config.core_modes as usize, 3usize);
    let (job_tx, mut job_rx) = rtrb::RingBuffer::<AsyncJob>::new(ring_cap);
    let (mut free_job_tx, free_job_rx) = rtrb::RingBuffer::<AsyncJob>::new(ring_cap);
    let (mut done_tx, done_rx) = rtrb::RingBuffer::<AsyncCompletion>::new(ring_cap);
    let (mut free_done_tx, mut free_done_rx) = rtrb::RingBuffer::<AsyncCompletion>::new(ring_cap);

    for _ in 0..ring_cap {
        let _ = free_job_tx.push(AsyncJob {
            epoch: 0,
            reset: false,
            core_q: vec![0.0_f32; frames * cm].into_boxed_slice(),
            core_v: vec![0.0_f32; frames * cm].into_boxed_slice(),
            drive: vec![0.0_f32; frames * 4].into_boxed_slice(),
        });
        let _ = free_done_tx.push(AsyncCompletion {
            epoch: 0,
            gpu_duration_ns: 0,
            out_l: vec![0.0_f32; frames].into_boxed_slice(),
            out_r: vec![0.0_f32; frames].into_boxed_slice(),
        });
    }
    let ctrl = Arc::new(WorkerControl {
        stop: AtomicBool::new(false),
        alive: AtomicBool::new(false),
        active_epoch: AtomicU64::new(0),
        gpu_dispatches: AtomicU64::new(0),
    });
    let worker_ctrl = ctrl.clone();
    let (ready_tx, ready_rx) = sync_channel::<bool>(1);

    let handle = thread::spawn(move || {
        let Ok(rt) = runtime.map_or_else(GpuRuntime::auto_hardware, Ok) else {
            let _ = ready_tx.send(false);
            return;
        };
        let Ok(mut engine) = ModalBodyGpuEngine::new(rt, config, &tables) else {
            let _ = ready_tx.send(false);
            return;
        };
        worker_ctrl.alive.store(true, Ordering::Release);
        let _ = ready_tx.send(true);
        while !worker_ctrl.stop.load(Ordering::Acquire) {
            if let Ok(mut job) = job_rx.pop() {
                while let Ok(newer) = job_rx.pop() {
                    let _ = free_job_tx.push(job);
                    job = newer;
                }
                if job.reset {
                    let _ = engine.reset();
                }
                if let Ok(mut comp) = free_done_rx.pop()
                    && let Ok(gpu_ns) = engine.process_block(
                        &job.core_q,
                        &job.core_v,
                        &job.drive,
                        &mut comp.out_l,
                        &mut comp.out_r,
                    )
                {
                    worker_ctrl.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    comp.epoch = job.epoch;
                    comp.gpu_duration_ns = gpu_ns;
                    let _ = done_tx.push(comp);
                }
                let _ = free_job_tx.push(job);
            } else {
                thread::park_timeout(Duration::from_millis(2));
            }
        }
        worker_ctrl.alive.store(false, Ordering::Release);
    });
    let _ = ready_rx.recv_timeout(Duration::from_millis(1500));
    AsyncWorkerHandle {
        job_tx,
        free_job_rx,
        done_rx,
        free_done_tx,
        ctrl,
        handle: Some(handle),
        pipeline_primed: false,
        last_submitted_epoch: 0,
    }
}
