//! Real-time VST3/CLAP execution engine, fixed-128f GPU ring-framer, constant-latency
//! CPU phase-alignment ring, and process-wide off-audio-thread instrument switch daemon.
//!
//! # Information Hiding & Invariants
//! - **Hides**:
//!   - Concrete runtime dispatch between `ConcertPiano` on [`SharedGpuScheduler`]
//!     (`PianoGpuSplit`) and CPU-native [`Instrument`] execution (`CpuNative`), with zero
//!     premature `dyn Gpu*Instrument` trait objects.
//!   - Pre-allocated fixed-quantum (`GPU_BLOCK_FRAMES = 128`) ring-framer adapter decoupling
//!     arbitrary variable DAW block sizes (`1..N`, mid-block MIDI splits, sample-accurate
//!     automation, loop wraps) from CubeCL's compile-time `128`-frame GPU kernel.
//!   - Constant `128`-sample delay ring on `CpuNative` tracks when GPU is active so switching
//!     instruments NEVER changes DAW plugin latency (`RestartFlags::kLatencyChanged` never
//!     fires) and all 32 symphony tracks stay sample-phase-aligned.
//!   - Single process-wide background lifecycle thread (`LifecycleDaemon`) that constructs
//!     instruments, registers GPU slots, and drops retired engines/slots strictly off the
//!     DAW audio thread via lock-free SPSC `rtrb` rings.
//! - **Contract**:
//!   - Every audio-thread method on [`ActiveEngine`] and [`SwitchClient`] is **100% wait-free,
//!     lock-free, allocation-free, and panic-free** (verifiable under `assert_no_alloc`).
//!   - `build_engine` and `LifecycleDaemon` execute strictly off the audio thread.
//! - **Failure**: Cold `build_engine` validates finite positive sample rates and falls back
//!   cleanly to CPU `ConcertPiano` if GPU initialization is disabled or unavailable.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{ConcertPiano, Harpsichord};
use amphion_core::instruments::{Instrument, InstrumentId, WorkloadClass};
use amphion_gpu::{GpuSlotHandle, ModalBodyTables, SharedGpuScheduler};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    mpsc::{self, Receiver, Sender},
};
use std::thread;
use std::time::Duration;

/// Fixed GPU quantum and constant declared DAW latency (samples) when GPU is active.
pub const GPU_BLOCK_FRAMES: usize = 128;

/// Port-only 2-port drive stride (`[fv, fh, core_l, core_r]`, `<= 3 KiB` PCIe / 128f block).
const PIANO_DRIVE_STRIDE: usize = 4;

/// Maximum internal CPU rendering chunk size (stack-free in-place slice processing).
const CPU_CHUNK_FRAMES: usize = 256;

static PIANO_TEMPLATE_48K: OnceLock<ConcertPiano> = OnceLock::new();
static HARPSICHORD_TEMPLATE_48K: OnceLock<Harpsichord> = OnceLock::new();

/// Exact 128-sample zero-alloc stereo ring keeping `CpuSimdNative` tracks phase-aligned with
/// `GpuSplitUpper` tracks under a constant `128`-sample declared VST3 latency.
pub(crate) struct ConstantLatencyRing {
    buf_l: [f32; GPU_BLOCK_FRAMES],
    buf_r: [f32; GPU_BLOCK_FRAMES],
    pos: usize,
}

impl Default for ConstantLatencyRing {
    fn default() -> Self {
        Self {
            buf_l: [0.0; GPU_BLOCK_FRAMES],
            buf_r: [0.0; GPU_BLOCK_FRAMES],
            pos: 0,
        }
    }
}

impl ConstantLatencyRing {
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.pos = 0;
    }

    #[inline]
    pub(crate) fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let frames = left.len().min(right.len());
        for i in 0..frames {
            let dl = self.buf_l[self.pos];
            let dr = self.buf_r[self.pos];
            self.buf_l[self.pos] = left[i];
            self.buf_r[self.pos] = right[i];
            left[i] = dl;
            right[i] = dr;
            self.pos += 1;
            if self.pos >= GPU_BLOCK_FRAMES {
                self.pos = 0;
            }
        }
    }
}

/// Zero-alloc fixed-128f ring-framer adapting arbitrary variable DAW block sizes (`1..N`) onto
/// `GpuSlotHandle::submit_block_pipelined` / `receive_block_pipelined` at exact `128`-sample latency.
pub(crate) struct FixedQuantumGpuFramer {
    drive_in: [f32; GPU_BLOCK_FRAMES * PIANO_DRIVE_STRIDE],
    drive_fill: usize,
    out_l: [f32; GPU_BLOCK_FRAMES],
    out_r: [f32; GPU_BLOCK_FRAMES],
    out_pos: usize,
}

impl Default for FixedQuantumGpuFramer {
    fn default() -> Self {
        Self {
            drive_in: [0.0; GPU_BLOCK_FRAMES * PIANO_DRIVE_STRIDE],
            drive_fill: 0,
            out_l: [0.0; GPU_BLOCK_FRAMES],
            out_r: [0.0; GPU_BLOCK_FRAMES],
            out_pos: 0,
        }
    }
}

impl FixedQuantumGpuFramer {
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.drive_in.fill(0.0);
        self.drive_fill = 0;
        self.out_l.fill(0.0);
        self.out_r.fill(0.0);
        self.out_pos = 0;
    }
}

/// Thin concrete runtime engine enum dispatching GPU-accelerated `ConcertPiano` and
/// CPU-native Layer-3 instruments without premature `dyn Gpu*` trait hierarchies.
pub(crate) enum ActiveEngine {
    /// ConcertPiano with live-SR 3,536-mode upper spruce + 64-ch FWHT FDN running on
    /// [`SharedGpuScheduler`] (`<= 3 KiB` PCIe per 128-frame block, zero CPU upper-body mirror).
    PianoGpuSplit {
        piano: Box<ConcertPiano>,
        slot: Box<GpuSlotHandle>,
        framer: Box<FixedQuantumGpuFramer>,
    },
    /// 100% CPU `fearless_simd` execution (all `CpuSimdNative` instruments, `BronzeGong` until
    /// multi-instance `airy_fvk` merges, or `ConcertPiano` when GPU is disabled/unavailable).
    CpuNative {
        id: InstrumentId,
        inst: Box<dyn Instrument>,
        delay_ring: Option<Box<ConstantLatencyRing>>,
    },
}

/// Per-call audio-thread block accounting returned by [`ActiveEngine::process_slice`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SliceCounters {
    pub gpu_blocks: u64,
    pub cpu_blocks: u64,
    pub deadline_misses: u64,
}

impl ActiveEngine {
    #[inline]
    pub(crate) fn instrument_id(&self) -> InstrumentId {
        match self {
            Self::PianoGpuSplit { .. } => InstrumentId::ConcertPiano,
            Self::CpuNative { id, .. } => *id,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        match self {
            Self::PianoGpuSplit {
                piano,
                slot,
                framer,
            } => {
                piano.reset();
                slot.reset();
                framer.reset();
            }
            Self::CpuNative {
                inst, delay_ring, ..
            } => {
                inst.reset();
                if let Some(ring) = delay_ring.as_mut() {
                    ring.reset();
                }
            }
        }
    }

    #[inline]
    pub(crate) fn note_on(&mut self, note: u8, velocity: f64) {
        match self {
            Self::PianoGpuSplit { piano, .. } => piano.note_on(note, velocity),
            Self::CpuNative { inst, .. } => inst.note_on(note, velocity),
        }
    }

    #[inline]
    pub(crate) fn note_off(&mut self, note: u8) {
        match self {
            Self::PianoGpuSplit { piano, .. } => piano.note_off(note),
            Self::CpuNative { inst, .. } => inst.note_off(note),
        }
    }

    #[inline]
    pub(crate) fn set_pedal(&mut self, pedal: f64) {
        match self {
            Self::PianoGpuSplit { piano, .. } => piano.set_pedal(pedal),
            Self::CpuNative { inst, .. } => inst.set_pedal(pedal),
        }
    }

    #[inline]
    pub(crate) fn set_sostenuto(&mut self, val: f64) {
        if let Self::PianoGpuSplit { piano, .. } = self {
            piano.set_sostenuto(val);
        }
    }

    #[inline]
    pub(crate) fn set_una_corda(&mut self, val: f64) {
        if let Self::PianoGpuSplit { piano, .. } = self {
            piano.set_una_corda(val);
        }
    }

    #[inline]
    pub(crate) fn set_expression(&mut self, value: f64) {
        match self {
            Self::PianoGpuSplit { piano, .. } => piano.set_expression(value),
            Self::CpuNative { inst, .. } => inst.set_expression(value),
        }
    }

    #[inline]
    pub(crate) fn set_pitch_bend(&mut self, semitones: f64) {
        match self {
            Self::PianoGpuSplit { piano, .. } => piano.set_pitch_bend(semitones),
            Self::CpuNative { inst, .. } => inst.set_pitch_bend(semitones),
        }
    }

    #[inline]
    pub(crate) fn set_macros(&mut self, macros: &MacroParams) {
        match self {
            Self::PianoGpuSplit { piano, slot, .. } => {
                piano.set_macros_gpu_split(macros);
                let _ = slot.set_room_mix(piano.gpu_room_mix());
            }
            Self::CpuNative { inst, .. } => {
                inst.set_macros(macros);
            }
        }
    }

    #[inline]
    pub(crate) fn as_instrument_mut(&mut self) -> &mut dyn Instrument {
        match self {
            Self::PianoGpuSplit { piano, .. } => piano.as_mut(),
            Self::CpuNative { inst, .. } => inst.as_mut(),
        }
    }

    /// Strict real-time (`assert_no_alloc`, wait-free, panic-free) stereo slice renderer.
    pub(crate) fn process_slice(&mut self, left: &mut [f32], right: &mut [f32]) -> SliceCounters {
        let frames = left.len().min(right.len());
        if frames == 0 {
            return SliceCounters::default();
        }
        match self {
            Self::PianoGpuSplit {
                piano,
                slot,
                framer,
            } => {
                let mut counters = SliceCounters::default();
                for i in 0..frames {
                    if framer.out_pos >= GPU_BLOCK_FRAMES {
                        let st =
                            slot.receive_block_pipelined(&mut framer.out_l, &mut framer.out_r);
                        if st.used_gpu {
                            counters.gpu_blocks = counters.gpu_blocks.saturating_add(1);
                        } else {
                            counters.cpu_blocks = counters.cpu_blocks.saturating_add(1);
                        }
                        if st.deadline_missed {
                            counters.deadline_misses = counters.deadline_misses.saturating_add(1);
                        }
                        framer.out_pos = 0;
                    }

                    let drv = piano.step_core_frame_port_only_for_gpu();
                    let off = framer.drive_fill * PIANO_DRIVE_STRIDE;
                    framer.drive_in[off..off + PIANO_DRIVE_STRIDE].copy_from_slice(&drv);
                    framer.drive_fill += 1;

                    let y = piano.finalize_gpu_frame(
                        f64::from(framer.out_l[framer.out_pos]),
                        f64::from(framer.out_r[framer.out_pos]),
                    );
                    left[i] = y[0];
                    right[i] = y[1];
                    framer.out_pos += 1;

                    if framer.drive_fill >= GPU_BLOCK_FRAMES {
                        let _ = slot.submit_block_pipelined(&framer.drive_in);
                        framer.drive_fill = 0;
                    }
                }
                counters
            }
            Self::CpuNative {
                inst, delay_ring, ..
            } => {
                let mut offset = 0usize;
                let mut cpu_blocks = 0u64;
                while offset < frames {
                    let end = (offset + CPU_CHUNK_FRAMES).min(frames);
                    inst.process_block(&mut left[offset..end], &mut right[offset..end]);
                    cpu_blocks = cpu_blocks.saturating_add(1);
                    offset = end;
                }
                if let Some(ring) = delay_ring.as_mut() {
                    ring.process_in_place(&mut left[..frames], &mut right[..frames]);
                }
                SliceCounters {
                    gpu_blocks: 0,
                    cpu_blocks,
                    deadline_misses: 0,
                }
            }
        }
    }
}

/// Checks whether the process-wide [`SharedGpuScheduler`] is available on this host.
pub(crate) fn probe_gpu_scheduler_available() -> bool {
    SharedGpuScheduler::global().is_ok()
}

/// Cold-path (off-audio-thread) builder constructing a ready-to-play [`ActiveEngine`] for `id`.
pub(crate) fn build_engine(
    id: InstrumentId,
    sample_rate_hz: f64,
    gpu_enabled: bool,
    constant_latency_128: bool,
    initial_macros: &MacroParams,
) -> Result<ActiveEngine, String> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err("sample rate must be finite and positive".into());
    }

    if id == InstrumentId::ConcertPiano {
        let mut piano = Box::new(build_concert_piano_fast(sample_rate_hz)?);
        piano.set_macros(initial_macros);
        if gpu_enabled
            && id.descriptor().workload_class == WorkloadClass::GpuSplitUpper
            && let Ok(sched) = SharedGpuScheduler::global()
            && let Some(export) = piano.export_gpu_modal_tables()
        {
            let (cfg, tables) =
                ModalBodyTables::from_export(&export, GPU_BLOCK_FRAMES as u32, false)
                    .map_err(str::to_string)?;
            let mut slot = sched.register_modal_slot(cfg, tables)?;
            let _ = slot.set_room_mix(piano.gpu_room_mix());
            return Ok(ActiveEngine::PianoGpuSplit {
                piano,
                slot: Box::new(slot),
                framer: Box::new(FixedQuantumGpuFramer::default()),
            });
        }
        return Ok(ActiveEngine::CpuNative {
            id,
            inst: piano,
            delay_ring: constant_latency_128.then(|| Box::new(ConstantLatencyRing::default())),
        });
    }

    let mut inst: Box<dyn Instrument> = if id == InstrumentId::Harpsichord {
        Box::new(build_harpsichord_fast(sample_rate_hz)?)
    } else {
        id.create(sample_rate_hz).map_err(str::to_string)?
    };
    inst.set_macros(initial_macros);

    Ok(ActiveEngine::CpuNative {
        id,
        inst,
        delay_ring: constant_latency_128.then(|| Box::new(ConstantLatencyRing::default())),
    })
}

fn build_concert_piano_fast(sample_rate_hz: f64) -> Result<ConcertPiano, String> {
    let base = PIANO_TEMPLATE_48K.get_or_init(|| {
        ConcertPiano::new(48_000.0).expect("embedded Yamaha C5 canonical preset must build")
    });
    let mut piano = base.clone_fresh();
    if (sample_rate_hz - 48_000.0).abs() > 1e-6 {
        piano
            .prepare(sample_rate_hz, GPU_BLOCK_FRAMES)
            .map_err(str::to_string)?;
    }
    Ok(piano)
}

fn build_harpsichord_fast(sample_rate_hz: f64) -> Result<Harpsichord, String> {
    let base = HARPSICHORD_TEMPLATE_48K
        .get_or_init(|| Harpsichord::new(48_000.0).expect("Harpsichord SI defaults must build"));
    let mut hc = base.clone_fresh();
    if (sample_rate_hz - 48_000.0).abs() > 1e-6 {
        hc.prepare(sample_rate_hz, GPU_BLOCK_FRAMES)
            .map_err(str::to_string)?;
    }
    Ok(hc)
}

// ============================================================================
// Process-Wide Off-Audio-Thread Instrument Switch Builder + Reaper Daemon
// ============================================================================

#[inline]
pub(crate) fn instrument_id_to_u8(id: InstrumentId) -> u8 {
    InstrumentId::all()
        .iter()
        .position(|&cand| cand == id)
        .unwrap_or(0) as u8
}

#[inline]
pub(crate) fn u8_to_instrument_id(raw: u8) -> InstrumentId {
    InstrumentId::all()
        .get(raw as usize)
        .copied()
        .unwrap_or(InstrumentId::ConcertPiano)
}

struct SwitchSignal {
    requested_instrument: AtomicU8,
    sample_rate_bits: AtomicU64,
    gpu_enabled: AtomicBool,
    constant_latency_128: AtomicBool,
    request_gen: AtomicU64,
    handled_gen: AtomicU64,
    retire_pending: AtomicBool,
    closed: AtomicBool,
}

struct WorkerClientEndpoint {
    signal: Arc<SwitchSignal>,
    ready_tx: rtrb::Producer<ActiveEngine>,
    retire_rx: rtrb::Consumer<ActiveEngine>,
    last_built_gen: u64,
}

struct LifecycleDaemon {
    register_tx: Mutex<Sender<WorkerClientEndpoint>>,
    has_work: Arc<AtomicBool>,
    parked: Arc<AtomicBool>,
    worker_thread: thread::Thread,
}

static LIFECYCLE_DAEMON: OnceLock<Arc<LifecycleDaemon>> = OnceLock::new();

impl LifecycleDaemon {
    fn global() -> &'static Arc<Self> {
        LIFECYCLE_DAEMON.get_or_init(|| {
            let (register_tx, register_rx) = mpsc::channel::<WorkerClientEndpoint>();
            let has_work = Arc::new(AtomicBool::new(false));
            let parked = Arc::new(AtomicBool::new(false));
            let w_work = Arc::clone(&has_work);
            let w_parked = Arc::clone(&parked);
            let handle = thread::Builder::new()
                .name("amphion-vst3-lifecycle".into())
                .spawn(move || run_lifecycle_worker(register_rx, w_work, w_parked))
                .expect("spawn amphion-vst3-lifecycle thread");
            Arc::new(Self {
                register_tx: Mutex::new(register_tx),
                has_work,
                parked,
                worker_thread: handle.thread().clone(),
            })
        })
    }

    /// Strictly RT-safe (lock-free, alloc-free, wait-free) worker wakeup.
    #[inline]
    fn wake(&self) {
        self.has_work.store(true, Ordering::SeqCst);
        if self.parked.load(Ordering::SeqCst) {
            self.worker_thread.unpark();
        }
    }
}

fn run_lifecycle_worker(
    register_rx: Receiver<WorkerClientEndpoint>,
    has_work: Arc<AtomicBool>,
    parked: Arc<AtomicBool>,
) {
    let mut clients: Vec<WorkerClientEndpoint> = Vec::with_capacity(32);
    let default_macros = MacroParams::default();

    loop {
        has_work.store(false, Ordering::SeqCst);
        let mut did_work = false;

        while let Ok(ep) = register_rx.try_recv() {
            clients.push(ep);
            did_work = true;
        }

        for client in &mut clients {
            // 1. Always reap retired engines/GPU slots off the audio thread first.
            if client.signal.retire_pending.swap(false, Ordering::AcqRel)
                || !client.retire_rx.is_empty()
            {
                while let Ok(old_engine) = client.retire_rx.pop() {
                    drop(old_engine);
                    did_work = true;
                }
            }

            if client.signal.closed.load(Ordering::Acquire) {
                continue;
            }

            // 2. Build requested instrument switch off the audio thread.
            let req_gen = client.signal.request_gen.load(Ordering::Acquire);
            if req_gen != client.last_built_gen && !client.ready_tx.is_full() {
                let id =
                    u8_to_instrument_id(client.signal.requested_instrument.load(Ordering::Acquire));
                let sr = f64::from_bits(client.signal.sample_rate_bits.load(Ordering::Acquire));
                let gpu_enabled = client.signal.gpu_enabled.load(Ordering::Acquire);
                let const_lat = client.signal.constant_latency_128.load(Ordering::Acquire);
                if let Ok(engine) = build_engine(id, sr, gpu_enabled, const_lat, &default_macros) {
                    let _ = client.ready_tx.push(engine);
                }
                client.last_built_gen = req_gen;
                client.signal.handled_gen.store(req_gen, Ordering::Release);
                did_work = true;
            }
        }

        clients.retain(|c| !c.signal.closed.load(Ordering::Acquire) || !c.retire_rx.is_empty());

        if !did_work {
            parked.store(true, Ordering::SeqCst);
            let pending_any = clients.iter().any(|c| {
                !c.retire_rx.is_empty()
                    || (!c.signal.closed.load(Ordering::Acquire)
                        && c.signal.request_gen.load(Ordering::Acquire) != c.last_built_gen)
            });
            if !pending_any && !has_work.load(Ordering::SeqCst) {
                thread::park_timeout(Duration::from_millis(5));
            }
            parked.store(false, Ordering::Relaxed);
        }
    }
}

/// Lock-free, wait-free, allocation-free audio-thread client talking to [`LifecycleDaemon`].
pub(crate) struct SwitchClient {
    daemon: Arc<LifecycleDaemon>,
    signal: Arc<SwitchSignal>,
    ready_rx: rtrb::Consumer<ActiveEngine>,
    retire_tx: rtrb::Producer<ActiveEngine>,
}

impl SwitchClient {
    /// Registers a new plugin slot with the process-wide background lifecycle daemon (cold path).
    pub(crate) fn new(
        initial_id: InstrumentId,
        sample_rate_hz: f64,
        gpu_enabled: bool,
        constant_latency_128: bool,
    ) -> Self {
        let daemon = Arc::clone(LifecycleDaemon::global());
        let (ready_tx, ready_rx) = rtrb::RingBuffer::<ActiveEngine>::new(2);
        let (retire_tx, retire_rx) = rtrb::RingBuffer::<ActiveEngine>::new(4);
        let signal = Arc::new(SwitchSignal {
            requested_instrument: AtomicU8::new(instrument_id_to_u8(initial_id)),
            sample_rate_bits: AtomicU64::new(sample_rate_hz.to_bits()),
            gpu_enabled: AtomicBool::new(gpu_enabled),
            constant_latency_128: AtomicBool::new(constant_latency_128),
            request_gen: AtomicU64::new(0),
            handled_gen: AtomicU64::new(0),
            retire_pending: AtomicBool::new(false),
            closed: AtomicBool::new(false),
        });
        let ep = WorkerClientEndpoint {
            signal: Arc::clone(&signal),
            ready_tx,
            retire_rx,
            last_built_gen: 0,
        };
        if let Ok(guard) = daemon.register_tx.lock() {
            let _ = guard.send(ep);
        }
        daemon.wake();
        Self {
            daemon,
            signal,
            ready_rx,
            retire_tx,
        }
    }

    /// Requests an off-audio-thread instrument switch (100% wait-free, zero-alloc, lock-free).
    #[inline]
    pub(crate) fn request_switch(&self, id: InstrumentId) {
        self.signal
            .requested_instrument
            .store(instrument_id_to_u8(id), Ordering::Release);
        self.signal.request_gen.fetch_add(1, Ordering::AcqRel);
        self.daemon.wake();
    }

    /// Returns true while a requested background switch is still building or queued for swap.
    #[inline]
    pub(crate) fn is_switch_pending(&self) -> bool {
        self.signal.request_gen.load(Ordering::Acquire)
            != self.signal.handled_gen.load(Ordering::Acquire)
            || !self.ready_rx.is_empty()
    }

    /// Wait-free swap of any completed background [`ActiveEngine`], sending the replaced engine
    /// to the background reaper thread so the audio thread NEVER invokes `Drop` on an engine.
    #[inline]
    pub(crate) fn poll_swap(
        &mut self,
        current: &mut Option<ActiveEngine>,
        latest_macros: &MacroParams,
    ) -> bool {
        if self.ready_rx.is_empty() || self.retire_tx.is_full() {
            return false;
        }
        let Ok(mut next) = self.ready_rx.pop() else {
            return false;
        };
        next.set_macros(latest_macros);
        let old = current.replace(next);
        if let Some(old_engine) = old {
            let _ = self.retire_tx.push(old_engine);
            self.signal.retire_pending.store(true, Ordering::Release);
            self.daemon.wake();
        }
        true
    }
}

impl Drop for SwitchClient {
    fn drop(&mut self) {
        self.signal.closed.store(true, Ordering::Release);
        self.daemon.wake();
    }
}
