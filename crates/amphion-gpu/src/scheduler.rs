//! Process-wide single-runtime CubeCL compute scheduler (`SharedGpuScheduler`) batching
//! heterogeneous Amphion GPU workloads across 32+ concurrent DAW plugin tracks.
//!
//! # Design & Information Hiding
//! - **Hides**:
//!   - Process-wide lazy [`GpuRuntime`] ownership (`OnceLock`, single adapter + single
//!     dedicated worker OS thread; never spawns one runtime/thread per DAW track).
//!   - Homogeneous fixed-size slab pools keyed by [`BucketKind`] ([`ModalBucketKey`] for
//!     linear modal+FDN bodies plus a clean [`BucketKind::AiryFvk`] extensibility seam for
//!     post-`gong` multi-instance nonlinear FvK shells). Fixed-size slabs (`8` slots for
//!     64-channel FDN, `32` slots for compact bodies) never reallocate or copy live state,
//!     avoiding GPU memory churn and preserving live audio continuity.
//!   - Off-worker cold slab creation + 1-block shader JIT warmup on the registering caller's
//!     thread so adding a new instrument track mid-session never stalls live tracks on the
//!     worker thread. Empty slabs are evicted on slot drop and `client.memory_cleanup()` frees
//!     unused allocator/uniform pool pages.
//!   - Recently-active-slot coalescing (tracks that have not submitted for 4 waves drop out
//!     of coalescing so bypassed/muted DAW tracks never delay live tracks), strict FIFO
//!     per-slot catch-up (never discards transient hammer impulse jobs), prefix-only PCIe
//!     transfers inside partially full slabs, and **single-fence multi-bucket / multi-slab**
//!     readback via one combined `client.read(handles)` per wave.
//!   - Pre-allocated lock-free SPSC `rtrb` rings per [`GpuSlotHandle`] with recycled packets.
//! - **Contract**:
//!   - Strictly TWO orthogonal execution paths exist in `amphion-gpu`: synchronous offline /
//!     Gate-G5 [`ModalBodyGpuEngine`] and wait-free real-time [`SharedGpuScheduler`] /
//!     [`GpuSlotHandle::exchange_block_pipelined`]. No runtime CPU resonator mirror exists
//!     (`ModalBodyCpuRef` is strictly an offline Gate-G5 parity oracle).
//!   - Hot path (`process()`): [`GpuSlotHandle::exchange_block_pipelined`] and
//!     [`GpuSlotHandle::exchange_block_pipelined_with_core`] are **100% wait-free, lock-free,
//!     allocation-free, and panic-free** (verifiable under `assert_no_alloc`, zero
//!     `spin_loop()`, zero `yield_now()`, zero mutexes).
//!   - On a rare GPU deadline miss, the handle applies a click-free passive exponential
//!     decay-hold (`0.993`/sample) and crossfades smoothly over `32` samples (raised-cosine
//!     convex blend) on the first recovered GPU block.
//!   - Live `room_mix` changes via [`GpuSlotHandle::set_room_mix`] stream smoothly per block
//!     with zero clicks and automatic true-dry FDN flush at `0.0`.
//! - **Failure**: Initialization, slot registration, and `set_room_mix` validate invariants
//!   strictly and return `Err(...)` without silent clamping; hot-path exchange is infallible.

use crate::modal_body::{
    ACTIVE_INST_RESET_FLAG, ModalBodyConfig, ModalBodyGpuEngine, ModalBodyTables,
    spec::{fdn_mixer_from_kernel_id, fdn_mixer_kernel_id},
};
use crate::{GpuAdapterInfo, GpuBackendKind, GpuPrecision, GpuRuntime};
use cubecl::bytes::Bytes;
use cubecl::server::Handle;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    mpsc::{self, Receiver, Sender, SyncSender, sync_channel},
};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

/// Number of recycled packets pre-allocated per SPSC `rtrb` ring (supports FIFO burst catch-up).
const SLOT_RING_CAPACITY: usize = 6;

/// Passive per-sample decay factor applied during a rare GPU deadline miss (~3 ms @ 48 kHz).
const MISS_DECAY_PER_SAMPLE: f32 = 0.993;

/// Raised-cosine passive crossfade length (samples) when recovering from a rare deadline miss.
const MISS_RECOVERY_XFADE_SAMPLES: usize = 32;

/// Number of consecutive waves without submission before a silent/muted track drops out of
/// active-slot coalescing so it never delays active tracks.
const ACTIVE_SLOT_RECENCY_WAVES: u64 = 4;

/// Default maximum coalesce window (ns) waiting for skewed multi-threaded DAW tracks (~250 us).
/// Launches immediately with `0 ns` wait once all recently-active tracks have submitted.
const DEFAULT_COALESCE_WINDOW_NS: u64 = 250_000;

/// Default fixed slab capacity for large 64-channel FDN instruments (e.g., ConcertPiano).
const DEFAULT_SLAB_CAP_LARGE_FDN: usize = 8;

/// Default fixed slab capacity for compact 8/16-channel bodies (e.g., Violin, Cello, Winds).
/// Equalizes per-slab FDN VRAM (~4 MiB) with 8-slot `Fwht64` slabs while running up to 32
/// symphony string/wind tracks in ONE single batched GPU launch.
const DEFAULT_SLAB_CAP_COMPACT: usize = 32;

/// Homogeneous batch key for linear modal-body + unitary FDN slab pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModalBucketKey {
    /// Number of persistent GPU-stepped upper/body modes.
    pub upper_modes: u32,
    /// Optional CPU-coupled core modes (`0` in primary port-only mode).
    pub core_modes: u32,
    /// Kernel discriminant of the orthogonal FDN mixing matrix family (`0..=2`).
    ///
    /// Runtime `GivensDiffGfdn8` coupling angles reside in per-instance `body_params` tables, so
    /// instances with distinct angles still coalesce into ONE homogeneous GPU bucket.
    pub mixer_kind_id: u32,
    /// Coupled FDN channel count (`0`, `8`, `16`, or `64`).
    pub fdn_channels: u32,
    /// Delay-line stride per FDN channel (power-of-two `>= max(fdn_lens)`).
    pub fdn_stride: u32,
    /// Audio frames stepped per dispatch block (e.g., `128`).
    pub max_frames: u32,
    /// Whether the optional 3rd longitudinal bridge drive port (`bw_l`) is active.
    pub has_port3: bool,
    /// Lossless Hamiltonian audit flag.
    pub lossless: bool,
    /// Kernel floating-point precision (`F32` RT default or native `F64`).
    pub precision: GpuPrecision,
}

impl ModalBucketKey {
    /// Builds a homogeneous bucket key from a single-instance [`ModalBodyConfig`] and port flag.
    #[inline]
    pub fn from_config(cfg: &ModalBodyConfig, has_port3: bool) -> Self {
        Self {
            upper_modes: cfg.upper_modes,
            core_modes: cfg.core_modes,
            mixer_kind_id: fdn_mixer_kernel_id(cfg.mixer_kind),
            fdn_channels: cfg.fdn_channels,
            fdn_stride: cfg.fdn_stride,
            max_frames: cfg.frames,
            has_port3,
            lossless: cfg.lossless,
            precision: cfg.precision,
        }
    }

    /// Reconstructs the single-instance [`ModalBodyConfig`] represented by this key.
    #[inline]
    pub const fn single_instance_config(self) -> ModalBodyConfig {
        ModalBodyConfig {
            upper_modes: self.upper_modes,
            core_modes: self.core_modes,
            fdn_channels: self.fdn_channels,
            fdn_stride: self.fdn_stride,
            mixer_kind: fdn_mixer_from_kernel_id(self.mixer_kind_id),
            frames: self.max_frames,
            instances: 1,
            lossless: self.lossless,
            precision: self.precision,
        }
    }
}

/// Homogeneous batch key for future multi-instance nonlinear `AiryFvkGpuEngine` buckets.
///
/// Reserved as a clean extensibility seam so `BronzeGong` multi-instance shell batching wires
/// straight into [`SharedGpuScheduler`] once `airy_fvk/` multi-instance support merges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AiryBucketKey {
    /// Flexural mode count (`256`, `512`, `768`, or `1024`).
    pub n_modes: u32,
    /// Airy in-plane stress mode count (`1..=64`).
    pub n_airy: u32,
    /// Output audio frames per dispatch block (e.g., `128`).
    pub max_frames: u32,
    /// Integer substep oversampling factor (e.g., `2`).
    pub oversample: u32,
    /// Lossless Hamiltonian audit flag.
    pub lossless: bool,
    /// Kernel floating-point precision (`F32` RT default or native `F64`).
    pub precision: GpuPrecision,
}

/// Discriminant of homogeneous GPU compute buckets managed by [`SharedGpuScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BucketKind {
    /// Batched linear modal body + unitary FDN bucket (`amphion_modal_body_fdn_kernel`).
    ModalBody(ModalBucketKey),
    /// Extensibility hook for batched nonlinear Airy-FvK shallow-shell buckets
    /// (post-`gong` multi-instance integration).
    AiryFvk(AiryBucketKey),
}

/// Tuning parameters for [`SharedGpuScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum time (ns) the worker waits after the first track submission in a wave to
    /// coalesce sibling recently-active tracks into ONE batched GPU wave. Launches immediately
    /// with `0 ns` wait once all recently-active slots have submitted. Default: `250_000` ns.
    pub coalesce_window_ns: u64,
    /// Fixed slab capacity override (`0` = default `8` for `fdn_channels >= 64`, `32` otherwise).
    pub slab_capacity_override: usize,
}

impl SchedulerConfig {
    /// Returns the fixed slab capacity allocated for `key`.
    #[inline]
    pub const fn slab_capacity_for(self, key: ModalBucketKey) -> usize {
        if self.slab_capacity_override > 0 {
            self.slab_capacity_override
        } else if key.fdn_channels >= 64 {
            DEFAULT_SLAB_CAP_LARGE_FDN
        } else {
            DEFAULT_SLAB_CAP_COMPACT
        }
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            coalesce_window_ns: DEFAULT_COALESCE_WINDOW_NS,
            slab_capacity_override: 0,
        }
    }
}

/// Per-block audio-thread telemetry returned by [`GpuSlotHandle::exchange_block_pipelined`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotExchangeStats {
    /// True when stereo output came from a completed batched GPU launch.
    pub used_gpu: bool,
    /// True when a primed GPU result was unavailable (or slice underflowed) and passive
    /// decay-hold / silence was applied.
    pub deadline_missed: bool,
    /// Measured GPU wave wall-clock time in nanoseconds (`0` on prime or miss).
    pub gpu_batch_duration_ns: u64,
    /// Total active instances coalesced into the single-fence GPU wave that produced this output.
    pub batch_size: u32,
    /// Audio-thread ring exchange duration in nanoseconds.
    pub audio_overhead_ns: u64,
    /// Cumulative GPU deadline misses on this slot since construction.
    pub deadline_misses: u64,
}

/// Process-wide telemetry snapshot returned by [`SharedGpuScheduler::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Currently registered active slots across all buckets and slabs.
    pub active_slots: usize,
    /// Currently active homogeneous bucket keys.
    pub active_buckets: usize,
    /// Currently resident fixed-size GPU slabs across all buckets.
    pub active_slabs: usize,
    /// Cumulative single-fence GPU waves executed by the dedicated worker thread.
    pub total_gpu_batches: u64,
    /// Cumulative individual slot blocks executed across all GPU waves.
    pub total_slot_blocks: u64,
    /// Largest single-fence coalesced wave size observed.
    pub max_batch_size: u32,
}

struct SlotJob {
    epoch: u64,
    reset: bool,
    room_mix_start: f32,
    room_mix_end: f32,
    core_q: Box<[f32]>,
    core_v: Box<[f32]>,
    drive: Box<[f32]>,
}

struct SlotCompletion {
    epoch: u64,
    gpu_batch_duration_ns: u64,
    batch_size: u32,
    out_l: Box<[f32]>,
    out_r: Box<[f32]>,
}

struct WorkerSlotEndpoints {
    slot_id: u64,
    job_rx: rtrb::Consumer<SlotJob>,
    free_job_tx: rtrb::Producer<SlotJob>,
    done_tx: rtrb::Producer<SlotCompletion>,
    free_done_rx: rtrb::Consumer<SlotCompletion>,
    gpu_dispatches: Arc<AtomicU64>,
    last_active_wave: u64,
}

type NeedSlabPayload = (ModalBodyTables, WorkerSlotEndpoints);
type TryAttachReply = Result<Option<Box<NeedSlabPayload>>, String>;

struct TryAttachModalRequest {
    key: ModalBucketKey,
    tables: ModalBodyTables,
    endpoints: WorkerSlotEndpoints,
    reply: SyncSender<TryAttachReply>,
}

struct AttachPrebuiltSlabRequest {
    key: ModalBucketKey,
    engine: Box<ModalBodyGpuEngine>,
    endpoints: WorkerSlotEndpoints,
    reply: SyncSender<Result<(), String>>,
}

enum ControlCmd {
    TryAttachModal(Box<TryAttachModalRequest>),
    AttachPrebuiltSlab(Box<AttachPrebuiltSlabRequest>),
    UnregisterModal {
        key: ModalBucketKey,
        slot_id: u64,
    },
}

struct SchedulerSharedState {
    stop: AtomicBool,
    alive: AtomicBool,
    worker_parked: AtomicBool,
    ctrl_pending: AtomicBool,
    has_work: AtomicBool,
    next_slot_id: AtomicU64,
    active_slots: AtomicUsize,
    active_buckets: AtomicUsize,
    active_slabs: AtomicUsize,
    total_gpu_batches: AtomicU64,
    total_slot_blocks: AtomicU64,
    max_batch_size: AtomicU32,
}

/// Process-wide single-runtime, single-worker-thread CubeCL compute scheduler.
pub struct SharedGpuScheduler {
    runtime: GpuRuntime,
    cfg: SchedulerConfig,
    adapter_info: GpuAdapterInfo,
    worker_thread_id: ThreadId,
    worker_thread: thread::Thread,
    ctrl_tx: Mutex<Sender<ControlCmd>>,
    state: Arc<SchedulerSharedState>,
    worker_join: Mutex<Option<JoinHandle<()>>>,
}

type BackendSchedulerCache = Mutex<Vec<(GpuBackendKind, String, Arc<SharedGpuScheduler>)>>;

static GLOBAL_SCHEDULER: OnceLock<Result<Arc<SharedGpuScheduler>, String>> = OnceLock::new();
static BACKEND_SCHEDULERS: OnceLock<BackendSchedulerCache> = OnceLock::new();

impl SharedGpuScheduler {
    /// Returns the lazy process-wide [`SharedGpuScheduler`] initialized once on the highest-
    /// priority physical GPU (`CUDA -> Vulkan SPIR-V -> Metal MSL -> WebGPU WGSL fallback`).
    pub fn global() -> Result<Arc<Self>, String> {
        GLOBAL_SCHEDULER
            .get_or_init(|| {
                let runtime = GpuRuntime::auto_hardware()?;
                Self::with_config(runtime, SchedulerConfig::default())
            })
            .clone()
    }

    /// Returns the shared scheduler for `runtime`: reuses [`Self::global`] whenever `runtime`
    /// targets the primary backend/adapter, or reuses a cached per-backend scheduler when a
    /// caller explicitly requests an alternate backend (e.g., `WebGpuFallback` verification).
    pub fn for_runtime_or_global(runtime: Option<GpuRuntime>) -> Result<Arc<Self>, String> {
        let Some(rt) = runtime else {
            return Self::global();
        };
        let backend_kind = rt.adapter_info().backend_kind;
        let fingerprint = rt.adapter_info().fingerprint.clone();
        if let Some(Ok(global)) = GLOBAL_SCHEDULER.get()
            && global.adapter_info.backend_kind == backend_kind
            && global.adapter_info.fingerprint == fingerprint
        {
            return Ok(Arc::clone(global));
        }
        if GLOBAL_SCHEDULER.get().is_none()
            && let Ok(global) = Self::global()
            && global.adapter_info.backend_kind == backend_kind
            && global.adapter_info.fingerprint == fingerprint
        {
            return Ok(global);
        }
        let cache = BACKEND_SCHEDULERS.get_or_init(|| Mutex::new(Vec::new()));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        for (bk, fp, sched) in guard.iter() {
            if *bk == backend_kind && *fp == fingerprint {
                return Ok(Arc::clone(sched));
            }
        }
        let sched = Self::with_config(rt, SchedulerConfig::default())?;
        guard.push((backend_kind, fingerprint, Arc::clone(&sched)));
        Ok(sched)
    }

    /// Constructs a dedicated [`SharedGpuScheduler`] owning `runtime` and one OS worker thread
    /// with default [`SchedulerConfig`].
    pub fn new(runtime: GpuRuntime) -> Result<Arc<Self>, String> {
        Self::with_config(runtime, SchedulerConfig::default())
    }

    /// Constructs a dedicated [`SharedGpuScheduler`] owning `runtime` and one OS worker thread
    /// with explicit [`SchedulerConfig`].
    pub fn with_config(runtime: GpuRuntime, cfg: SchedulerConfig) -> Result<Arc<Self>, String> {
        let adapter_info = runtime.adapter_info().clone();
        let worker_runtime = runtime.clone();
        let (ctrl_tx, ctrl_rx) = mpsc::channel::<ControlCmd>();
        let state = Arc::new(SchedulerSharedState {
            stop: AtomicBool::new(false),
            alive: AtomicBool::new(false),
            worker_parked: AtomicBool::new(false),
            ctrl_pending: AtomicBool::new(false),
            has_work: AtomicBool::new(false),
            next_slot_id: AtomicU64::new(1),
            active_slots: AtomicUsize::new(0),
            active_buckets: AtomicUsize::new(0),
            active_slabs: AtomicUsize::new(0),
            total_gpu_batches: AtomicU64::new(0),
            total_slot_blocks: AtomicU64::new(0),
            max_batch_size: AtomicU32::new(0),
        });
        let worker_state = Arc::clone(&state);
        let (ready_tx, ready_rx) = sync_channel::<ThreadId>(1);

        let handle = thread::Builder::new()
            .name("amphion-gpu-scheduler".into())
            .spawn(move || {
                worker_state.alive.store(true, Ordering::Release);
                let _ = ready_tx.send(thread::current().id());
                run_scheduler_worker(worker_runtime, cfg, ctrl_rx, worker_state);
            })
            .map_err(|e| format!("failed spawning amphion-gpu-scheduler thread: {e}"))?;

        let worker_thread_id = ready_rx
            .recv_timeout(Duration::from_millis(2_000))
            .map_err(|_| "amphion-gpu-scheduler worker failed to start".to_string())?;
        let worker_thread = handle.thread().clone();

        Ok(Arc::new(Self {
            runtime,
            cfg,
            adapter_info,
            worker_thread_id,
            worker_thread,
            ctrl_tx: Mutex::new(ctrl_tx),
            state,
            worker_join: Mutex::new(Some(handle)),
        }))
    }

    /// Returns hardware and backend metadata of the shared [`GpuRuntime`].
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    /// Returns the OS [`ThreadId`] of the single dedicated GPU worker thread.
    #[inline]
    pub fn worker_thread_id(&self) -> ThreadId {
        self.worker_thread_id
    }

    /// Returns true while the dedicated GPU worker thread is alive.
    #[inline]
    pub fn worker_alive(&self) -> bool {
        self.state.alive.load(Ordering::Acquire)
    }

    /// Returns an instantaneous snapshot of scheduler batching telemetry.
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            active_slots: self.state.active_slots.load(Ordering::Relaxed),
            active_buckets: self.state.active_buckets.load(Ordering::Relaxed),
            active_slabs: self.state.active_slabs.load(Ordering::Relaxed),
            total_gpu_batches: self.state.total_gpu_batches.load(Ordering::Relaxed),
            total_slot_blocks: self.state.total_slot_blocks.load(Ordering::Relaxed),
            max_batch_size: self.state.max_batch_size.load(Ordering::Relaxed),
        }
    }

    /// Registers one instrument instance into its homogeneous [`ModalBucketKey`] fixed-size
    /// slab pool on the cold `initialize()` path, returning a wait-free [`GpuSlotHandle`].
    ///
    /// When no free slot exists in resident slabs, slab VRAM allocation and a 1-block shader
    /// JIT warmup execute on **this calling thread** before attaching the ready slab to the
    /// worker thread in O(1), preventing mid-session dropouts on live audio tracks.
    pub fn register_modal_slot(
        self: &Arc<Self>,
        config: ModalBodyConfig,
        tables: ModalBodyTables,
    ) -> Result<GpuSlotHandle, String> {
        if config.instances != 1 {
            return Err(format!(
                "register_modal_slot expects single-instance config (instances == 1), got {}",
                config.instances
            ));
        }
        tables.validate(&config).map_err(str::to_string)?;
        if config.precision == GpuPrecision::F64 && !self.adapter_info.supports_f64 {
            return Err(format!(
                "adapter '{}' ({}) does not support native hardware f64",
                self.adapter_info.name, self.adapter_info.backend
            ));
        }

        let has_port3 = tables.has_port3(config.upper_modes as usize);
        let drive_stride = tables.drive_stride(config.upper_modes as usize);
        let key = ModalBucketKey::from_config(&config, has_port3);
        let frames = config.frames as usize;
        let cm = config.core_modes as usize;

        let (job_tx, job_rx) = rtrb::RingBuffer::<SlotJob>::new(SLOT_RING_CAPACITY);
        let (mut free_job_tx, free_job_rx) = rtrb::RingBuffer::<SlotJob>::new(SLOT_RING_CAPACITY);
        let (done_tx, done_rx) = rtrb::RingBuffer::<SlotCompletion>::new(SLOT_RING_CAPACITY);
        let (mut free_done_tx, free_done_rx) =
            rtrb::RingBuffer::<SlotCompletion>::new(SLOT_RING_CAPACITY);

        for _ in 0..SLOT_RING_CAPACITY {
            let _ = free_job_tx.push(SlotJob {
                epoch: 0,
                reset: false,
                room_mix_start: 1.0,
                room_mix_end: 1.0,
                core_q: vec![0.0_f32; frames * cm].into_boxed_slice(),
                core_v: vec![0.0_f32; frames * cm].into_boxed_slice(),
                drive: vec![0.0_f32; frames * drive_stride].into_boxed_slice(),
            });
            let _ = free_done_tx.push(SlotCompletion {
                epoch: 0,
                gpu_batch_duration_ns: 0,
                batch_size: 0,
                out_l: vec![0.0_f32; frames].into_boxed_slice(),
                out_r: vec![0.0_f32; frames].into_boxed_slice(),
            });
        }

        let slot_id = self.state.next_slot_id.fetch_add(1, Ordering::Relaxed);
        let gpu_dispatches = Arc::new(AtomicU64::new(0));
        let endpoints = WorkerSlotEndpoints {
            slot_id,
            job_rx,
            free_job_tx,
            done_tx,
            free_done_rx,
            gpu_dispatches: Arc::clone(&gpu_dispatches),
            last_active_wave: 0,
        };

        // Phase 1: fast attach to any free slot in an already-resident slab (microseconds).
        let (reply_tx, reply_rx) = sync_channel::<TryAttachReply>(1);
        self.send_control_cmd(ControlCmd::TryAttachModal(Box::new(TryAttachModalRequest {
            key,
            tables,
            endpoints,
            reply: reply_tx,
        })))?;
        let attach_outcome = reply_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| "timed out registering modal slot with SharedGpuScheduler".to_string())??;

        // Phase 2: off-worker cold slab pre-allocation + 1-block JIT warmup if all slabs full.
        if let Some(payload) = attach_outcome {
            let (tables, endpoints) = *payload;
            let slab_cap = self.cfg.slab_capacity_for(key);
            let mut engine = ModalBodyGpuEngine::new_slab(
                self.runtime.clone(),
                key.single_instance_config(),
                slab_cap,
                key.has_port3,
            )?;
            engine.update_instance_tables(0, &tables)?;

            // Warm up shader JIT pipeline off the worker thread with 1 silent zero-drive block;
            // the worker will clear slot 0 via ACTIVE_INST_RESET_FLAG on the first live block.
            let zero_core = vec![0.0_f32; frames * cm];
            let zero_drive = vec![0.0_f32; frames * drive_stride];
            let mut warm_l = vec![0.0_f32; frames];
            let mut warm_r = vec![0.0_f32; frames];
            let _ = engine.process_block(
                &zero_core,
                &zero_core,
                &zero_drive,
                &mut warm_l,
                &mut warm_r,
            )?;

            let (slab_tx, slab_rx) = sync_channel::<Result<(), String>>(1);
            self.send_control_cmd(ControlCmd::AttachPrebuiltSlab(Box::new(
                AttachPrebuiltSlabRequest {
                    key,
                    engine: Box::new(engine),
                    endpoints,
                    reply: slab_tx,
                },
            )))?;
            slab_rx
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| "timed out attaching prebuilt slab to SharedGpuScheduler".to_string())??;
        }

        Ok(GpuSlotHandle {
            scheduler: Arc::clone(self),
            bucket_kind: BucketKind::ModalBody(key),
            slot_id,
            frames,
            core_modes: cm,
            drive_stride,
            job_tx,
            free_job_rx,
            done_rx,
            free_done_tx,
            gpu_dispatches,
            epoch: 0,
            min_valid_epoch: 1,
            last_submitted_epoch: 0,
            expected_rx_epoch: 0,
            pipeline_primed: false,
            reset_pending: false,
            in_miss_recovery: false,
            room_mix: 1.0,
            prev_room_mix: 1.0,
            last_out_l: 0.0,
            last_out_r: 0.0,
            deadline_misses: 0,
        })
    }

    fn send_control_cmd(&self, cmd: ControlCmd) -> Result<(), String> {
        let guard = self.ctrl_tx.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .send(cmd)
            .map_err(|_| "amphion-gpu-scheduler worker channel closed".to_string())?;
        drop(guard);
        self.state.ctrl_pending.store(true, Ordering::SeqCst);
        if self.state.worker_parked.load(Ordering::SeqCst) {
            self.worker_thread.unpark();
        }
        Ok(())
    }

    #[inline]
    fn notify_job_submitted(&self) {
        self.state.has_work.store(true, Ordering::SeqCst);
        if self.state.worker_parked.load(Ordering::SeqCst) {
            self.worker_thread.unpark();
        }
    }
}

impl Drop for SharedGpuScheduler {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        self.worker_thread.unpark();
        if let Ok(mut guard) = self.worker_join.lock()
            && let Some(h) = guard.take()
        {
            let _ = h.join();
        }
    }
}

/// Lock-free, wait-free, allocation-free audio-thread handle to one persistent GPU instance slot
/// inside [`SharedGpuScheduler`].
pub struct GpuSlotHandle {
    scheduler: Arc<SharedGpuScheduler>,
    bucket_kind: BucketKind,
    slot_id: u64,
    frames: usize,
    core_modes: usize,
    drive_stride: usize,
    job_tx: rtrb::Producer<SlotJob>,
    free_job_rx: rtrb::Consumer<SlotJob>,
    done_rx: rtrb::Consumer<SlotCompletion>,
    free_done_tx: rtrb::Producer<SlotCompletion>,
    gpu_dispatches: Arc<AtomicU64>,
    epoch: u64,
    min_valid_epoch: u64,
    last_submitted_epoch: u64,
    expected_rx_epoch: u64,
    pipeline_primed: bool,
    reset_pending: bool,
    in_miss_recovery: bool,
    room_mix: f32,
    prev_room_mix: f32,
    last_out_l: f32,
    last_out_r: f32,
    deadline_misses: u64,
}

impl GpuSlotHandle {
    /// Returns the homogeneous bucket kind owning this slot.
    #[inline]
    pub fn bucket_kind(&self) -> BucketKind {
        self.bucket_kind
    }

    /// Returns the unique scheduler slot identifier.
    #[inline]
    pub fn slot_id(&self) -> u64 {
        self.slot_id
    }

    /// Returns the owning [`SharedGpuScheduler`].
    #[inline]
    pub fn scheduler(&self) -> &Arc<SharedGpuScheduler> {
        &self.scheduler
    }

    /// Returns the fixed block length (in audio frames) configured for this slot.
    #[inline]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Returns per-frame drive stride (`4` for 2-port `[fv, fh, core_l, core_r]`, `5` for 3-port).
    #[inline]
    pub fn drive_stride(&self) -> usize {
        self.drive_stride
    }

    /// Returns the currently configured live FDN room-mix target in `[0.0, 2.0]`.
    #[inline]
    pub fn room_mix(&self) -> f32 {
        self.room_mix
    }

    /// Updates the live passive FDN `room_mix` target in `[0.0, 2.0]` (matching
    /// `ConcertPiano`'s room-mix law so macro values above `0.5` never saturate at `1.0`;
    /// strictly rejects NaNs and out-of-range values). Smoothly ramps across the next
    /// submitted audio block inside the GPU kernel, flushing FDN delay/LP state cleanly
    /// when reaching `0.0`.
    #[inline]
    pub fn set_room_mix(&mut self, mix: f32) -> Result<(), &'static str> {
        if !mix.is_finite() || !(0.0..=2.0).contains(&mix) {
            return Err("room_mix must be finite and within [0.0, 2.0]");
        }
        self.room_mix = mix;
        Ok(())
    }

    /// Returns cumulative GPU deadline misses on this slot.
    #[inline]
    pub fn deadline_misses(&self) -> u64 {
        self.deadline_misses
    }

    /// Returns cumulative batched GPU dispatches executed for this slot (Gate G9 telemetry).
    #[inline]
    pub fn gpu_dispatches(&self) -> u64 {
        self.gpu_dispatches.load(Ordering::Relaxed)
    }

    /// Returns true while the shared GPU worker thread is alive.
    #[inline]
    pub fn worker_alive(&self) -> bool {
        self.scheduler.worker_alive()
    }

    /// Requests an in-kernel per-instance GPU state reset on the next submitted block without
    /// blocking or allocating on the audio thread.
    pub fn reset(&mut self) {
        self.reset_pending = true;
        self.pipeline_primed = false;
        self.in_miss_recovery = false;
        self.prev_room_mix = self.room_mix;
        self.last_out_l = 0.0;
        self.last_out_r = 0.0;
        self.epoch = self.epoch.wrapping_add(1);
        self.min_valid_epoch = self.epoch.wrapping_add(1);
        self.expected_rx_epoch = self.epoch;
        while let Ok(stale) = self.done_rx.pop() {
            let _ = self.free_done_tx.push(stale);
        }
    }

    /// **100% wait-free, lock-free, allocation-free, panic-free** submission of one exact
    /// `frames`-length port-only drive block (`[frames * drive_stride]`) to the shared GPU
    /// scheduler without popping output yet.
    ///
    /// Pairs with [`Self::receive_block_pipelined`] inside fixed-quantum DAW ring-framers so
    /// variable sub-blocks (`1..N` frames, MIDI splits, sample-accurate automation) preserve
    /// exact constant 1-block (`128`-sample) latency with zero double-priming.
    pub fn submit_block_pipelined(&mut self, drive_block: &[f32]) -> bool {
        if self.core_modes > 0 || drive_block.len() < self.frames * self.drive_stride {
            return false;
        }
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;
        let submitted = self.try_submit(cur_epoch, &[], &[], drive_block);
        if submitted {
            self.pipeline_primed = true;
            self.last_submitted_epoch = cur_epoch;
        }
        submitted
    }

    /// Returns true if at least one completed GPU block is queued for lock-free readback.
    #[inline]
    pub fn has_completed_block(&self) -> bool {
        !self.done_rx.is_empty()
    }

    /// **100% wait-free, lock-free, allocation-free, panic-free** readback of the next FIFO
    /// completed GPU block previously submitted via [`Self::submit_block_pipelined`].
    ///
    /// Returns passive exponential decay-hold on a rare deadline miss and applies a 32-sample
    /// raised-cosine passive crossfade on the first recovered GPU block.
    pub fn receive_block_pipelined(
        &mut self,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> SlotExchangeStats {
        let frames = self.frames;
        if out_l.len() < frames || out_r.len() < frames {
            out_l.fill(0.0);
            out_r.fill(0.0);
            self.deadline_misses += 1;
            self.in_miss_recovery = true;
            return SlotExchangeStats {
                used_gpu: false,
                deadline_missed: true,
                gpu_batch_duration_ns: 0,
                batch_size: 0,
                audio_overhead_ns: 0,
                deadline_misses: self.deadline_misses,
            };
        }

        let t0 = Instant::now();
        self.expected_rx_epoch = self.expected_rx_epoch.wrapping_add(1);
        let target = self.expected_rx_epoch;
        let mut best_done: Option<SlotCompletion> = None;

        while let Ok(done) = self.done_rx.pop() {
            if done.epoch < self.min_valid_epoch {
                let _ = self.free_done_tx.push(done);
                continue;
            }
            let exact = done.epoch == target;
            if done.epoch <= target {
                if let Some(prev) = best_done.replace(done) {
                    let _ = self.free_done_tx.push(prev);
                }
            } else {
                // Keep ahead-of-expected completion if target already slipped, advancing lockstep.
                self.expected_rx_epoch = done.epoch;
                if let Some(prev) = best_done.replace(done) {
                    let _ = self.free_done_tx.push(prev);
                }
                break;
            }
            if exact {
                break;
            }
        }

        if let Some(done) = best_done {
            let gpu_ns = done.gpu_batch_duration_ns;
            let batch_size = done.batch_size;
            if self.in_miss_recovery {
                self.apply_recovery_crossfade(
                    &done.out_l[..frames],
                    &done.out_r[..frames],
                    &mut out_l[..frames],
                    &mut out_r[..frames],
                );
                self.in_miss_recovery = false;
            } else {
                out_l[..frames].copy_from_slice(&done.out_l[..frames]);
                out_r[..frames].copy_from_slice(&done.out_r[..frames]);
            }
            self.last_out_l = out_l[frames - 1];
            self.last_out_r = out_r[frames - 1];
            let _ = self.free_done_tx.push(done);
            return SlotExchangeStats {
                used_gpu: true,
                deadline_missed: false,
                gpu_batch_duration_ns: gpu_ns,
                batch_size,
                audio_overhead_ns: t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                deadline_misses: self.deadline_misses,
            };
        }

        self.apply_passive_decay_hold(&mut out_l[..frames], &mut out_r[..frames]);
        self.in_miss_recovery = true;
        self.deadline_misses += 1;
        SlotExchangeStats {
            used_gpu: false,
            deadline_missed: true,
            gpu_batch_duration_ns: 0,
            batch_size: 0,
            audio_overhead_ns: t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            deadline_misses: self.deadline_misses,
        }
    }

    /// **100% wait-free, lock-free, allocation-free, panic-free** 1-block pipelined block
    /// exchange for port-only (`core_modes == 0`) modal bodies (verifiable under `assert_no_alloc`).
    ///
    /// Pops the previous block's completed GPU stereo output (or outputs silence during the
    /// initial 1-block prime, or applies smooth passive decay-hold on a rare miss with a
    /// 32-sample raised-cosine passive crossfade on recovery) and submits `drive_block`
    /// (`[frames * drive_stride]`) for the next batched GPU wave.
    pub fn exchange_block_pipelined(
        &mut self,
        drive_block: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> SlotExchangeStats {
        self.exchange_block_pipelined_with_core(&[], &[], drive_block, out_l, out_r)
    }

    /// **100% wait-free, lock-free, allocation-free, panic-free** 1-block pipelined block
    /// exchange with optional CPU-coupled core mode arrays (`core_q`, `core_v`).
    pub fn exchange_block_pipelined_with_core(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive_block: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> SlotExchangeStats {
        let frames = self.frames;
        let core_need = frames * self.core_modes;
        if drive_block.len() < frames * self.drive_stride
            || out_l.len() < frames
            || out_r.len() < frames
            || (self.core_modes > 0 && (core_q.len() < core_need || core_v.len() < core_need))
        {
            out_l.fill(0.0);
            out_r.fill(0.0);
            self.deadline_misses += 1;
            self.in_miss_recovery = true;
            return SlotExchangeStats {
                used_gpu: false,
                deadline_missed: true,
                gpu_batch_duration_ns: 0,
                batch_size: 0,
                audio_overhead_ns: 0,
                deadline_misses: self.deadline_misses,
            };
        }

        let t0 = Instant::now();
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;

        let was_primed = self.pipeline_primed;
        let expected = self.last_submitted_epoch;
        let mut best_done: Option<SlotCompletion> = None;

        if was_primed {
            while let Ok(done) = self.done_rx.pop() {
                if done.epoch < self.min_valid_epoch {
                    let _ = self.free_done_tx.push(done);
                    continue;
                }
                let exact = done.epoch == expected;
                if done.epoch <= expected {
                    if let Some(prev) = best_done.replace(done) {
                        let _ = self.free_done_tx.push(prev);
                    }
                } else {
                    let _ = self.free_done_tx.push(done);
                }
                if exact {
                    break;
                }
            }
        }

        let submitted = self.try_submit(cur_epoch, core_q, core_v, drive_block);
        if submitted {
            self.pipeline_primed = true;
            self.last_submitted_epoch = cur_epoch;
        }

        if let Some(done) = best_done {
            let gpu_ns = done.gpu_batch_duration_ns;
            let batch_size = done.batch_size;
            if self.in_miss_recovery {
                self.apply_recovery_crossfade(
                    &done.out_l[..frames],
                    &done.out_r[..frames],
                    &mut out_l[..frames],
                    &mut out_r[..frames],
                );
                self.in_miss_recovery = false;
            } else {
                out_l[..frames].copy_from_slice(&done.out_l[..frames]);
                out_r[..frames].copy_from_slice(&done.out_r[..frames]);
            }
            self.last_out_l = out_l[frames - 1];
            self.last_out_r = out_r[frames - 1];
            let _ = self.free_done_tx.push(done);
            return SlotExchangeStats {
                used_gpu: true,
                deadline_missed: false,
                gpu_batch_duration_ns: gpu_ns,
                batch_size,
                audio_overhead_ns: t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                deadline_misses: self.deadline_misses,
            };
        }

        if !was_primed && submitted {
            out_l[..frames].fill(0.0);
            out_r[..frames].fill(0.0);
            self.last_out_l = 0.0;
            self.last_out_r = 0.0;
            return SlotExchangeStats {
                used_gpu: false,
                deadline_missed: false,
                gpu_batch_duration_ns: 0,
                batch_size: 0,
                audio_overhead_ns: t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                deadline_misses: self.deadline_misses,
            };
        }

        self.apply_passive_decay_hold(&mut out_l[..frames], &mut out_r[..frames]);
        self.in_miss_recovery = true;
        self.deadline_misses += 1;
        SlotExchangeStats {
            used_gpu: false,
            deadline_missed: true,
            gpu_batch_duration_ns: 0,
            batch_size: 0,
            audio_overhead_ns: t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            deadline_misses: self.deadline_misses,
        }
    }

    fn try_submit(
        &mut self,
        epoch: u64,
        core_q: &[f32],
        core_v: &[f32],
        drive_block: &[f32],
    ) -> bool {
        if !self.scheduler.worker_alive() {
            return false;
        }
        let Ok(mut job) = self.free_job_rx.pop() else {
            return false;
        };
        job.epoch = epoch;
        job.reset = self.reset_pending;
        self.reset_pending = false;
        job.room_mix_start = self.prev_room_mix;
        job.room_mix_end = self.room_mix;
        self.prev_room_mix = self.room_mix;
        if self.core_modes > 0 {
            let need = self.frames * self.core_modes;
            job.core_q[..need].copy_from_slice(&core_q[..need]);
            job.core_v[..need].copy_from_slice(&core_v[..need]);
        }
        let drv_len = self.frames * self.drive_stride;
        job.drive[..drv_len].copy_from_slice(&drive_block[..drv_len]);
        let pushed = self.job_tx.push(job).is_ok();
        if pushed {
            self.scheduler.notify_job_submitted();
        }
        pushed
    }

    #[inline]
    fn apply_passive_decay_hold(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let (mut yl, mut yr) = (self.last_out_l, self.last_out_r);
        for (sl, sr) in out_l.iter_mut().zip(out_r.iter_mut()) {
            yl *= MISS_DECAY_PER_SAMPLE;
            yr *= MISS_DECAY_PER_SAMPLE;
            *sl = yl;
            *sr = yr;
        }
        self.last_out_l = yl;
        self.last_out_r = yr;
    }

    #[inline]
    fn apply_recovery_crossfade(
        &self,
        gpu_l: &[f32],
        gpu_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let frames = out_l.len();
        let fade_len = MISS_RECOVERY_XFADE_SAMPLES.min(frames);
        let (mut yl, mut yr) = (self.last_out_l, self.last_out_r);
        let inv_denom = 1.0_f32 / ((fade_len + 1) as f32);
        for f in 0..fade_len {
            yl *= MISS_DECAY_PER_SAMPLE;
            yr *= MISS_DECAY_PER_SAMPLE;
            let phase = ((f + 1) as f32) * inv_denom;
            let w = 0.5 - 0.5 * (std::f32::consts::PI * phase).cos();
            out_l[f] = (1.0 - w) * yl + w * gpu_l[f];
            out_r[f] = (1.0 - w) * yr + w * gpu_r[f];
        }
        if fade_len < frames {
            out_l[fade_len..frames].copy_from_slice(&gpu_l[fade_len..frames]);
            out_r[fade_len..frames].copy_from_slice(&gpu_r[fade_len..frames]);
        }
    }
}

impl Drop for GpuSlotHandle {
    fn drop(&mut self) {
        if let BucketKind::ModalBody(key) = self.bucket_kind {
            let _ = self.scheduler.send_control_cmd(ControlCmd::UnregisterModal {
                key,
                slot_id: self.slot_id,
            });
        }
    }
}

/// Fixed-capacity GPU slab owning one [`ModalBodyGpuEngine`] and its resident slot bindings.
struct ModalSlab {
    engine: ModalBodyGpuEngine,
    slots: Vec<Option<WorkerSlotEndpoints>>,
    slot_needs_reset: Vec<bool>,
    active_count: usize,
    scratch_entries: Vec<u32>,
    scratch_ramps: Vec<(f32, f32)>,
    scratch_jobs: Vec<(usize, SlotJob)>,
}

impl ModalSlab {
    fn from_prebuilt(
        engine: ModalBodyGpuEngine,
        mut first_endpoints: WorkerSlotEndpoints,
        wave_seq: u64,
    ) -> Self {
        let cap = engine.config().instances as usize;
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        let mut slot_needs_reset = vec![false; cap];
        first_endpoints.last_active_wave = wave_seq.max(1);
        slots[0] = Some(first_endpoints);
        // First real audio block clears warmup fdn_ptrs + state in-kernel with zero extra launch!
        slot_needs_reset[0] = true;
        Self {
            engine,
            slots,
            slot_needs_reset,
            active_count: 1,
            scratch_entries: Vec::with_capacity(cap),
            scratch_ramps: Vec::with_capacity(cap),
            scratch_jobs: Vec::with_capacity(cap),
        }
    }

    fn try_insert_slot(
        &mut self,
        tables: &ModalBodyTables,
        mut endpoints: WorkerSlotEndpoints,
        wave_seq: u64,
    ) -> Result<Option<WorkerSlotEndpoints>, String> {
        let Some(free_idx) = self.slots.iter().position(Option::is_none) else {
            return Ok(Some(endpoints));
        };
        self.engine.update_instance_tables(free_idx, tables)?;
        endpoints.last_active_wave = wave_seq.max(1);
        self.slots[free_idx] = Some(endpoints);
        self.slot_needs_reset[free_idx] = true;
        self.active_count += 1;
        Ok(None)
    }

    fn remove_slot(&mut self, slot_id: u64) -> bool {
        for (inst_idx, slot_opt) in self.slots.iter_mut().enumerate() {
            if slot_opt.as_ref().is_some_and(|s| s.slot_id == slot_id) {
                *slot_opt = None;
                self.slot_needs_reset[inst_idx] = true;
                self.active_count = self.active_count.saturating_sub(1);
                return true;
            }
        }
        false
    }

    fn count_recently_active_and_ready(&self, wave_seq: u64) -> (usize, usize) {
        let mut recently_active = 0usize;
        let mut ready = 0usize;
        for slot in self.slots.iter().flatten() {
            let has_job = !slot.job_rx.is_empty();
            let has_done_space = !slot.free_done_rx.is_empty();
            let is_ready = has_job && has_done_space;
            let is_recent = slot.last_active_wave > 0
                && wave_seq.saturating_sub(slot.last_active_wave) <= ACTIVE_SLOT_RECENCY_WAVES;
            if is_ready {
                ready += 1;
                recently_active += 1;
            } else if is_recent && has_done_space {
                recently_active += 1;
            }
        }
        (recently_active, ready)
    }

    fn recycle_scratch_jobs(&mut self) {
        for (inst_idx, job) in self.scratch_jobs.drain(..) {
            if job.reset {
                self.slot_needs_reset[inst_idx] = true;
            }
            if let Some(slot) = self.slots[inst_idx].as_mut() {
                let _ = slot.free_job_tx.push(job);
            }
        }
    }

    /// Phase 1+2: collects at most ONE FIFO job per ready slot (preserving transient impulses),
    /// uploads ONLY the active prefix, launches the batched kernel, and returns its readback handle.
    fn prepare_and_launch_wave(&mut self, wave_seq: u64) -> Result<Option<(usize, Handle)>, String> {
        self.scratch_entries.clear();
        self.scratch_ramps.clear();
        self.scratch_jobs.clear();

        let frames = self.engine.config().frames as usize;
        let cm = self.engine.config().core_modes as usize;
        let ds = self.engine.drive_stride();

        for (inst_idx, slot_opt) in self.slots.iter_mut().enumerate() {
            let Some(slot) = slot_opt else {
                continue;
            };
            // Back-pressure check: never pop a job unless completion ring has a recycled packet.
            if slot.free_done_rx.is_empty() {
                continue;
            }
            // Strict FIFO: pop at most ONE job per wave so hammer/impulse blocks are never dropped!
            let Ok(job) = slot.job_rx.pop() else {
                continue;
            };
            slot.last_active_wave = wave_seq;

            let do_reset = job.reset || self.slot_needs_reset[inst_idx];
            self.slot_needs_reset[inst_idx] = false;

            let batch_pos = self.scratch_entries.len();
            let entry = (inst_idx as u32) | if do_reset { ACTIVE_INST_RESET_FLAG } else { 0 };
            self.scratch_entries.push(entry);
            self.scratch_ramps
                .push((job.room_mix_start, job.room_mix_end));

            let staging = self.engine.staging_mut();
            let drv_off = batch_pos * frames * ds;
            staging.host_drive[drv_off..drv_off + frames * ds].copy_from_slice(&job.drive);
            if cm > 0 {
                staging.pack_core_qv_for_slot(batch_pos, &job.core_q, &job.core_v);
            }
            self.scratch_jobs.push((inst_idx, job));
        }

        if self.scratch_entries.is_empty() {
            return Ok(None);
        }

        if let Err(err) = self.engine.set_room_mix_ramps(&self.scratch_ramps) {
            self.recycle_scratch_jobs();
            return Err(err);
        }
        match self
            .engine
            .upload_and_launch_staged_active(&self.scratch_entries)
        {
            Ok((count, handle)) => Ok(Some((count, handle))),
            Err(err) => {
                self.recycle_scratch_jobs();
                Err(err)
            }
        }
    }

    /// Phase 3: unpacks raw readback bytes from the combined `client.read(handles)` wave and
    /// delivers completions to every slot in this slab.
    fn finish_wave(
        &mut self,
        bytes: Option<&Bytes>,
        active_count: usize,
        wave_gpu_ns: u64,
        total_wave_slots: u32,
    ) {
        let unpacked_ok = bytes
            .map(|b| self.engine.unpack_staged_readback(b, active_count).is_ok())
            .unwrap_or(false);
        let frames = self.engine.config().frames as usize;

        for (batch_pos, (inst_idx, job)) in self.scratch_jobs.drain(..).enumerate() {
            if let Some(slot) = self.slots[inst_idx].as_mut() {
                if unpacked_ok {
                    slot.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut comp) = slot.free_done_rx.pop() {
                        self.engine.staging().copy_instance_stereo(
                            batch_pos,
                            frames,
                            &mut comp.out_l,
                            &mut comp.out_r,
                        );
                        comp.epoch = job.epoch;
                        comp.gpu_batch_duration_ns = wave_gpu_ns;
                        comp.batch_size = total_wave_slots;
                        let _ = slot.done_tx.push(comp);
                    }
                }
                let _ = slot.free_job_tx.push(job);
            }
        }
    }
}

fn drain_control_commands(
    runtime: &GpuRuntime,
    ctrl_rx: &Receiver<ControlCmd>,
    buckets: &mut HashMap<ModalBucketKey, Vec<ModalSlab>>,
    state: &SchedulerSharedState,
    wave_seq: u64,
) {
    state.ctrl_pending.store(false, Ordering::SeqCst);
    let mut evicted_any_slab = false;

    while let Ok(cmd) = ctrl_rx.try_recv() {
        match cmd {
            ControlCmd::TryAttachModal(req) => {
                let TryAttachModalRequest {
                    key,
                    tables,
                    endpoints,
                    reply,
                } = *req;
                let mut pending_ep = Some(endpoints);
                let mut attach_err: Option<String> = None;

                if let Some(slabs) = buckets.get_mut(&key) {
                    for slab in slabs.iter_mut() {
                        let Some(ep) = pending_ep.take() else {
                            break;
                        };
                        match slab.try_insert_slot(&tables, ep, wave_seq) {
                            Ok(None) => {
                                state.active_slots.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            Ok(Some(returned_ep)) => {
                                pending_ep = Some(returned_ep);
                            }
                            Err(e) => {
                                attach_err = Some(e);
                                break;
                            }
                        }
                    }
                }

                if let Some(err) = attach_err {
                    let _ = reply.send(Err(err));
                } else if let Some(ep) = pending_ep {
                    // No free slot in resident slabs: return ownership to caller for off-worker
                    // slab creation & JIT warmup!
                    let _ = reply.send(Ok(Some(Box::new((tables, ep)))));
                } else {
                    let _ = reply.send(Ok(None));
                }
            }
            ControlCmd::AttachPrebuiltSlab(req) => {
                let AttachPrebuiltSlabRequest {
                    key,
                    engine,
                    endpoints,
                    reply,
                } = *req;
                let slab = ModalSlab::from_prebuilt(*engine, endpoints, wave_seq);
                buckets.entry(key).or_default().push(slab);
                state.active_slots.fetch_add(1, Ordering::Relaxed);
                update_bucket_slab_counts(buckets, state);
                let _ = reply.send(Ok(()));
            }
            ControlCmd::UnregisterModal { key, slot_id } => {
                let mut remove_bucket = false;
                if let Some(slabs) = buckets.get_mut(&key) {
                    if let Some(pos) = slabs.iter_mut().position(|s| s.remove_slot(slot_id)) {
                        state.active_slots.fetch_sub(1, Ordering::Relaxed);
                        if slabs[pos].active_count == 0 {
                            slabs.swap_remove(pos);
                            evicted_any_slab = true;
                        }
                    }
                    if slabs.is_empty() {
                        remove_bucket = true;
                    }
                }
                if remove_bucket {
                    buckets.remove(&key);
                }
                update_bucket_slab_counts(buckets, state);
            }
        }
    }

    if evicted_any_slab {
        let _ = runtime.client().memory_cleanup();
    }
}

#[inline]
fn update_bucket_slab_counts(
    buckets: &HashMap<ModalBucketKey, Vec<ModalSlab>>,
    state: &SchedulerSharedState,
) {
    let total_slabs: usize = buckets.values().map(Vec::len).sum();
    state.active_buckets.store(buckets.len(), Ordering::Relaxed);
    state.active_slabs.store(total_slabs, Ordering::Relaxed);
}

#[inline]
fn count_work(buckets: &HashMap<ModalBucketKey, Vec<ModalSlab>>, wave_seq: u64) -> (usize, usize) {
    let mut recently_active = 0usize;
    let mut ready = 0usize;
    for slabs in buckets.values() {
        for slab in slabs {
            let (ra, rd) = slab.count_recently_active_and_ready(wave_seq);
            recently_active += ra;
            ready += rd;
        }
    }
    (recently_active, ready)
}

fn run_scheduler_worker(
    runtime: GpuRuntime,
    cfg: SchedulerConfig,
    ctrl_rx: Receiver<ControlCmd>,
    state: Arc<SchedulerSharedState>,
) {
    let mut buckets: HashMap<ModalBucketKey, Vec<ModalSlab>> = HashMap::new();
    let mut wave_seq: u64 = 1;
    let mut read_handles: Vec<Handle> = Vec::with_capacity(16);
    let mut dispatched: Vec<(ModalBucketKey, usize, usize)> = Vec::with_capacity(16);

    while !state.stop.load(Ordering::Acquire) {
        drain_control_commands(&runtime, &ctrl_rx, &mut buckets, &state, wave_seq);

        // Clear has_work BEFORE scanning slots so any concurrent push after this scan sets it
        // back to true and prevents parking across a pending job.
        state.has_work.store(false, Ordering::SeqCst);
        let (mut recently_active, mut ready_slots) = count_work(&buckets, wave_seq);

        if ready_slots == 0 {
            state.worker_parked.store(true, Ordering::SeqCst);
            let (_, recheck_ready) = count_work(&buckets, wave_seq);
            if recheck_ready == 0
                && !state.has_work.load(Ordering::SeqCst)
                && !state.ctrl_pending.load(Ordering::SeqCst)
                && !state.stop.load(Ordering::SeqCst)
            {
                thread::park_timeout(Duration::from_millis(2));
            }
            state.worker_parked.store(false, Ordering::Relaxed);
            continue;
        }

        // Adaptive recently-active coalescing: launches immediately with 0 ns wait once all
        // recently-active tracks have submitted (bypassed/muted tracks are excluded after 4
        // waves). Uses short PAUSE spin (<= 100 us) on the worker thread before yielding so
        // `sched_yield` under OS load does not evict the worker for milliseconds mid-wave.
        if ready_slots < recently_active && cfg.coalesce_window_ns > 0 {
            let t_first = Instant::now();
            let spin_budget_ns = cfg.coalesce_window_ns.min(100_000);
            while ready_slots < recently_active
                && !state.ctrl_pending.load(Ordering::Acquire)
                && !state.stop.load(Ordering::Acquire)
            {
                let elapsed = t_first.elapsed().as_nanos() as u64;
                if elapsed >= cfg.coalesce_window_ns {
                    break;
                }
                if elapsed < spin_budget_ns {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
                (recently_active, ready_slots) = count_work(&buckets, wave_seq);
            }
        }

        wave_seq = wave_seq.wrapping_add(1).max(1);
        read_handles.clear();
        dispatched.clear();

        let t_wave = Instant::now();
        for (&key, slabs) in buckets.iter_mut() {
            for (slab_idx, slab) in slabs.iter_mut().enumerate() {
                if let Ok(Some((count, handle))) = slab.prepare_and_launch_wave(wave_seq) {
                    read_handles.push(handle);
                    dispatched.push((key, slab_idx, count));
                }
            }
        }

        if dispatched.is_empty() {
            continue;
        }

        // ONE single GPU sync fence for ALL active slabs across ALL buckets!
        let handles_to_read = std::mem::take(&mut read_handles);
        let read_result = runtime.client().read(handles_to_read);
        let wave_gpu_ns = t_wave.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        let total_wave_slots: u32 = dispatched.iter().map(|&(_, _, c)| c as u32).sum();

        match read_result {
            Ok(bytes_list) => {
                for ((key, slab_idx, count), bytes) in
                    dispatched.drain(..).zip(bytes_list.iter())
                {
                    if let Some(slabs) = buckets.get_mut(&key)
                        && let Some(slab) = slabs.get_mut(slab_idx)
                    {
                        slab.finish_wave(Some(bytes), count, wave_gpu_ns, total_wave_slots);
                    }
                }
                state.total_gpu_batches.fetch_add(1, Ordering::Relaxed);
                state
                    .total_slot_blocks
                    .fetch_add(u64::from(total_wave_slots), Ordering::Relaxed);
                state
                    .max_batch_size
                    .fetch_max(total_wave_slots, Ordering::Relaxed);
            }
            Err(_) => {
                for (key, slab_idx, count) in dispatched.drain(..) {
                    if let Some(slabs) = buckets.get_mut(&key)
                        && let Some(slab) = slabs.get_mut(slab_idx)
                    {
                        slab.finish_wave(None, count, 0, 0);
                    }
                }
            }
        }
    }

    buckets.clear();
    let _ = runtime.client().memory_cleanup();
    state.alive.store(false, Ordering::Release);
}
