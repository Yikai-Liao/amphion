//! Real-time VST3/CLAP execution engine, fixed-128f GPU ring-framer, constant-latency
//! CPU phase-alignment ring, calibrated default-preset loading, and process-wide
//! off-audio-thread instrument switch daemon.
//!
//! # Information Hiding & Invariants
//! - **Hides**:
//!   - Single authoritative `ConcertPiano` control path (`ActiveEngine::Piano`) with optional
//!     [`SharedGpuScheduler`] upper-body offload (zero CC66/67 or control divergence between
//!     GPU and headless CPU modes).
//!   - Pre-allocated fixed-quantum (`GPU_BLOCK_FRAMES = 128`) ring-framer adapter decoupling
//!     arbitrary variable DAW block sizes (`1..N`, mid-block MIDI splits, sample-accurate
//!     automation, loop wraps) from CubeCL's compile-time `128`-frame GPU kernel.
//!   - Constant `128`-sample delay ring on CPU tracks when GPU is active so switching
//!     instruments NEVER changes DAW plugin latency (`RestartFlags::kLatencyChanged` never
//!     fires) and all symphony tracks stay sample-phase-aligned.
//!   - Single process-wide background lifecycle thread (`LifecycleDaemon`) that constructs
//!     calibrated instruments, registers GPU slots, and drops retired engines/slots strictly
//!     off the DAW audio thread via lock-free SPSC `rtrb` rings — with zero panics and
//!     atomic error propagation so failed builds never silently desync UI vs audio.
//! - **Contract**:
//!   - Every audio-thread method on [`ActiveEngine`] and [`SwitchClient`] is **100% wait-free,
//!     lock-free, allocation-free, and panic-free** (verifiable under `assert_no_alloc`).
//!   - `build_engine` and `LifecycleDaemon` execute strictly off the audio thread.
//! - **Failure**: Cold `build_engine` validates finite positive sample rates, loads each
//!   instrument's calibrated default Stage-1 (and Stage-2 BPTT) preset strictly, propagates
//!   all errors as `Result`, and falls back cleanly to CPU `ConcertPiano` only when GPU is
//!   disabled or no hardware adapter is available.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{ConcertPiano, Harpsichord};
use amphion_core::instruments::{
    DefaultPresetSpec, Instrument, InstrumentId, PassiveBodyBpttPreset, WorkloadClass,
    parse_and_apply_preset,
};
use amphion_gpu::{GpuSlotHandle, ModalBodyTables, SharedGpuScheduler};
use std::path::Path;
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

const SWITCH_ERR_NONE: u8 = 0;
const SWITCH_ERR_INVALID_ID: u8 = 1;
const SWITCH_ERR_BUILD_FAILED: u8 = 2;
const SWITCH_ERR_QUEUE_FULL: u8 = 3;

static PIANO_TEMPLATE_48K: OnceLock<Result<ConcertPiano, &'static str>> = OnceLock::new();
static HARPSICHORD_TEMPLATE_48K: OnceLock<Result<Harpsichord, &'static str>> = OnceLock::new();

/// Exact 128-sample zero-alloc stereo ring keeping CPU tracks phase-aligned with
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

/// Optional GPU upper-body offload backend attached to `ActiveEngine::Piano`.
pub(crate) struct PianoGpuBackend {
    slot: Box<GpuSlotHandle>,
    framer: Box<FixedQuantumGpuFramer>,
}

/// Thin concrete runtime engine enum unifying `ConcertPiano` controls across GPU and headless
/// CPU modes alongside CPU-native Layer-3 instruments.
pub(crate) enum ActiveEngine {
    /// ConcertPiano sharing ONE control path (`note_on`, `note_off`, CC64/66/67, bend, expr)
    /// regardless of whether its 3,536-mode upper body runs on [`SharedGpuScheduler`] (`gpu: Some`)
    /// or CPU (`gpu: None`, used only when GPU is disabled or unavailable).
    Piano {
        piano: Box<ConcertPiano>,
        gpu: Option<PianoGpuBackend>,
        delay_ring: Option<Box<ConstantLatencyRing>>,
    },
    /// 100% CPU `fearless_simd` execution for all other registered Layer-3 instruments.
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
            Self::Piano { .. } => InstrumentId::ConcertPiano,
            Self::CpuNative { id, .. } => *id,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        match self {
            Self::Piano {
                piano,
                gpu,
                delay_ring,
            } => {
                piano.reset();
                if let Some(g) = gpu.as_mut() {
                    g.slot.reset();
                    g.framer.reset();
                }
                if let Some(ring) = delay_ring.as_mut() {
                    ring.reset();
                }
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
    pub(crate) fn note_on_channel(&mut self, channel: u8, note: u8, velocity: f64) {
        match self {
            Self::Piano { piano, .. } => piano.note_on_channel(channel, note, velocity),
            Self::CpuNative { inst, .. } => inst.note_on_channel(channel, note, velocity),
        }
    }

    #[inline]
    pub(crate) fn note_off_channel(&mut self, channel: u8, note: u8) {
        match self {
            Self::Piano { piano, .. } => piano.note_off_channel(channel, note),
            Self::CpuNative { inst, .. } => inst.note_off_channel(channel, note),
        }
    }

    #[inline]
    pub(crate) fn set_pedal(&mut self, pedal: f64) {
        match self {
            Self::Piano { piano, .. } => piano.set_pedal(pedal),
            Self::CpuNative { inst, .. } => inst.set_pedal(pedal),
        }
    }

    #[inline]
    pub(crate) fn set_sostenuto(&mut self, val: f64) {
        match self {
            Self::Piano { piano, .. } => piano.set_sostenuto(val),
            Self::CpuNative { inst, .. } => inst.set_sostenuto(val),
        }
    }

    #[inline]
    pub(crate) fn set_una_corda(&mut self, val: f64) {
        match self {
            Self::Piano { piano, .. } => piano.set_una_corda(val),
            Self::CpuNative { inst, .. } => inst.set_una_corda(val),
        }
    }

    #[inline]
    pub(crate) fn set_expression(&mut self, value: f64) {
        match self {
            Self::Piano { piano, .. } => piano.set_expression(value),
            Self::CpuNative { inst, .. } => inst.set_expression(value),
        }
    }

    #[inline]
    pub(crate) fn set_channel_pitch_bend(&mut self, channel: u8, semitones: f64) {
        match self {
            Self::Piano { piano, .. } => piano.set_channel_pitch_bend(channel, semitones),
            Self::CpuNative { inst, .. } => inst.set_channel_pitch_bend(channel, semitones),
        }
    }

    #[inline]
    pub(crate) fn set_macros(&mut self, macros: &MacroParams) -> Result<(), &'static str> {
        match self {
            Self::Piano {
                piano,
                gpu: Some(g),
                ..
            } => {
                piano.set_macros_gpu_split(macros);
                g.slot.set_room_mix(piano.gpu_room_mix())
            }
            Self::Piano {
                piano, gpu: None, ..
            } => {
                piano.set_macros(macros);
                Ok(())
            }
            Self::CpuNative { inst, .. } => {
                inst.set_macros(macros);
                Ok(())
            }
        }
    }

    #[inline]
    pub(crate) fn as_instrument_mut(&mut self) -> &mut dyn Instrument {
        match self {
            Self::Piano { piano, .. } => piano.as_mut(),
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
            Self::Piano {
                piano,
                gpu: Some(g),
                ..
            } => {
                let mut counters = SliceCounters::default();
                for i in 0..frames {
                    if g.framer.out_pos >= GPU_BLOCK_FRAMES {
                        let st = g
                            .slot
                            .receive_block_pipelined(&mut g.framer.out_l, &mut g.framer.out_r);
                        if st.used_gpu {
                            counters.gpu_blocks = counters.gpu_blocks.saturating_add(1);
                        } else {
                            counters.cpu_blocks = counters.cpu_blocks.saturating_add(1);
                        }
                        if st.deadline_missed {
                            counters.deadline_misses = counters.deadline_misses.saturating_add(1);
                        }
                        g.framer.out_pos = 0;
                    }

                    let drv = piano.step_core_frame_port_only_for_gpu();
                    let off = g.framer.drive_fill * PIANO_DRIVE_STRIDE;
                    g.framer.drive_in[off..off + PIANO_DRIVE_STRIDE].copy_from_slice(&drv);
                    g.framer.drive_fill += 1;

                    let y = piano.finalize_gpu_frame(
                        f64::from(g.framer.out_l[g.framer.out_pos]),
                        f64::from(g.framer.out_r[g.framer.out_pos]),
                    );
                    left[i] = y[0];
                    right[i] = y[1];
                    g.framer.out_pos += 1;

                    if g.framer.drive_fill >= GPU_BLOCK_FRAMES {
                        if !g.slot.submit_block_pipelined(&g.framer.drive_in) {
                            counters.deadline_misses = counters.deadline_misses.saturating_add(1);
                        }
                        g.framer.drive_fill = 0;
                    }
                }
                counters
            }
            Self::Piano {
                piano,
                gpu: None,
                delay_ring,
            } => render_cpu_native_chunks(piano.as_mut(), delay_ring.as_mut(), left, right, frames),
            Self::CpuNative {
                inst, delay_ring, ..
            } => render_cpu_native_chunks(inst.as_mut(), delay_ring.as_mut(), left, right, frames),
        }
    }
}

#[inline]
fn render_cpu_native_chunks(
    inst: &mut dyn Instrument,
    delay_ring: Option<&mut Box<ConstantLatencyRing>>,
    left: &mut [f32],
    right: &mut [f32],
    frames: usize,
) -> SliceCounters {
    let mut offset = 0usize;
    let mut cpu_blocks = 0u64;
    while offset < frames {
        let end = (offset + CPU_CHUNK_FRAMES).min(frames);
        inst.process_block(&mut left[offset..end], &mut right[offset..end]);
        cpu_blocks = cpu_blocks.saturating_add(1);
        offset = end;
    }
    if let Some(ring) = delay_ring {
        ring.process_in_place(&mut left[..frames], &mut right[..frames]);
    }
    SliceCounters {
        gpu_blocks: 0,
        cpu_blocks,
        deadline_misses: 0,
    }
}

/// Checks whether the process-wide [`SharedGpuScheduler`] is available on this host.
pub(crate) fn probe_gpu_scheduler_available() -> bool {
    SharedGpuScheduler::global().is_ok()
}

fn embedded_preset_json(relpath: &str) -> Option<&'static str> {
    match relpath {
        "data/presets/violin_calibrated.json" => {
            Some(include_str!("../../../data/presets/violin_calibrated.json"))
        }
        "data/presets/violin_bptt.json" => {
            Some(include_str!("../../../data/presets/violin_bptt.json"))
        }
        "data/presets/cello_calibrated.json" => {
            Some(include_str!("../../../data/presets/cello_calibrated.json"))
        }
        "data/presets/cello_bptt.json" => {
            Some(include_str!("../../../data/presets/cello_bptt.json"))
        }
        "data/presets/guitar_calibrated.json" => {
            Some(include_str!("../../../data/presets/guitar_calibrated.json"))
        }
        "data/presets/guitar_bptt.json" => {
            Some(include_str!("../../../data/presets/guitar_bptt.json"))
        }
        "data/presets/guzheng_calibrated.json" => {
            Some(include_str!("../../../data/presets/guzheng_calibrated.json"))
        }
        "data/presets/pipa_calibrated.json" => {
            Some(include_str!("../../../data/presets/pipa_calibrated.json"))
        }
        "data/presets/snare_calibrated.json" => {
            Some(include_str!("../../../data/presets/snare_calibrated.json"))
        }
        "data/presets/timpani_calibrated.json" => {
            Some(include_str!("../../../data/presets/timpani_calibrated.json"))
        }
        "data/presets/marimba_calibrated.json" => {
            Some(include_str!("../../../data/presets/marimba_calibrated.json"))
        }
        "data/presets/gong_calibrated.json" => {
            Some(include_str!("../../../data/presets/gong_calibrated.json"))
        }
        _ => None,
    }
}

fn resolve_preset_json(relpath: &str) -> Result<String, String> {
    if let Some(root) = std::env::var_os("AMPHION_REPO_ROOT").filter(|v| !v.is_empty()) {
        let candidate = Path::new(&root).join(relpath);
        if candidate.is_file() {
            return std::fs::read_to_string(&candidate)
                .map_err(|e| format!("failed reading '{}': {e}", candidate.display()));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            let candidate = ancestor.join(relpath);
            if candidate.is_file() {
                return std::fs::read_to_string(&candidate)
                    .map_err(|e| format!("failed reading '{}': {e}", candidate.display()));
            }
        }
    }
    let workspace_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relpath);
    if workspace_candidate.is_file() {
        return std::fs::read_to_string(&workspace_candidate)
            .map_err(|e| format!("failed reading '{}': {e}", workspace_candidate.display()));
    }
    embedded_preset_json(relpath)
        .map(str::to_string)
        .ok_or_else(|| format!("missing calibrated preset asset '{relpath}'"))
}

fn apply_default_presets(id: InstrumentId, inst: &mut dyn Instrument) -> Result<(), String> {
    if id == InstrumentId::Erhu {
        // Collaborator-frozen asset: data/presets/erhu_calibrated.json currently ships
        // skin.sigma0_s_inv = 135.0 (outside erhu/params.rs [15.0, 120.0]); skip until WY updates it.
        return Ok(());
    }
    let desc = id.descriptor();
    match desc.default_preset {
        DefaultPresetSpec::None | DefaultPresetSpec::CanonicalPiano(_) => {}
        DefaultPresetSpec::Physical(relpath) => {
            let json = resolve_preset_json(relpath)?;
            parse_and_apply_preset(id, inst, &json)
                .map_err(|e| format!("default preset '{relpath}' for {}: {e}", id.slug()))?;
        }
    }
    if let Some(bptt_rel) = desc.default_bptt_relpath {
        let json = resolve_preset_json(bptt_rel)?;
        let bp: PassiveBodyBpttPreset = serde_json::from_str(&json)
            .map_err(|e| format!("invalid default BPTT preset '{bptt_rel}': {e}"))?;
        inst.apply_body_bptt_preset(Some(&bp))
            .map_err(|e| format!("default BPTT preset '{bptt_rel}' for {}: {e}", id.slug()))?;
    }
    Ok(())
}

/// Cold-path (off-audio-thread) builder constructing a calibrated ready-to-play [`ActiveEngine`].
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
        apply_default_presets(id, piano.as_mut())?;
        if gpu_enabled
            && id.descriptor().workload_class == WorkloadClass::GpuSplitUpper
            && let Ok(sched) = SharedGpuScheduler::global()
        {
            piano.set_macros_gpu_split(initial_macros);
            if let Some(export) = piano.export_gpu_modal_tables() {
                let (cfg, tables) =
                    ModalBodyTables::from_export(&export, GPU_BLOCK_FRAMES as u32, false)
                        .map_err(str::to_string)?;
                let mut slot = sched.register_modal_slot(cfg, tables)?;
                slot.set_room_mix(piano.gpu_room_mix())
                    .map_err(str::to_string)?;
                return Ok(ActiveEngine::Piano {
                    piano,
                    gpu: Some(PianoGpuBackend {
                        slot: Box::new(slot),
                        framer: Box::new(FixedQuantumGpuFramer::default()),
                    }),
                    delay_ring: None,
                });
            }
        }
        piano.set_macros(initial_macros);
        return Ok(ActiveEngine::Piano {
            piano,
            gpu: None,
            delay_ring: constant_latency_128.then(|| Box::new(ConstantLatencyRing::default())),
        });
    }

    let mut inst: Box<dyn Instrument> = if id == InstrumentId::Harpsichord {
        Box::new(build_harpsichord_fast(sample_rate_hz)?)
    } else {
        id.create(sample_rate_hz).map_err(str::to_string)?
    };
    apply_default_presets(id, inst.as_mut())?;
    inst.set_macros(initial_macros);

    Ok(ActiveEngine::CpuNative {
        id,
        inst,
        delay_ring: constant_latency_128.then(|| Box::new(ConstantLatencyRing::default())),
    })
}

fn build_concert_piano_fast(sample_rate_hz: f64) -> Result<ConcertPiano, String> {
    let base = PIANO_TEMPLATE_48K
        .get_or_init(|| ConcertPiano::new(48_000.0))
        .as_ref()
        .map_err(|e| format!("failed to build ConcertPiano 48 kHz template: {e}"))?;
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
        .get_or_init(|| Harpsichord::new(48_000.0))
        .as_ref()
        .map_err(|e| format!("failed to build Harpsichord 48 kHz template: {e}"))?;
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
    const {
        assert!(InstrumentId::all().len() <= u8::MAX as usize);
    }
    InstrumentId::all()
        .iter()
        .position(|&cand| cand == id)
        .map_or(u8::MAX, |idx| idx as u8)
}

#[inline]
pub(crate) fn u8_to_instrument_id(raw: u8) -> Option<InstrumentId> {
    InstrumentId::all().get(raw as usize).copied()
}

const fn switch_error_message(code: u8) -> Option<&'static str> {
    match code {
        SWITCH_ERR_NONE => None,
        SWITCH_ERR_INVALID_ID => Some("instrument switch failed: invalid instrument id"),
        SWITCH_ERR_BUILD_FAILED => Some("instrument switch failed: engine build error"),
        SWITCH_ERR_QUEUE_FULL => Some("instrument switch failed: ready queue full"),
        _ => Some("instrument switch failed: unknown worker error"),
    }
}

struct SwitchSignal {
    requested_instrument: AtomicU8,
    sample_rate_bits: AtomicU64,
    gpu_enabled: AtomicBool,
    constant_latency_128: AtomicBool,
    request_gen: AtomicU64,
    handled_gen: AtomicU64,
    last_error_code: AtomicU8,
    error_gen: AtomicU64,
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

static LIFECYCLE_DAEMON: OnceLock<Result<Arc<LifecycleDaemon>, String>> = OnceLock::new();

impl LifecycleDaemon {
    fn global() -> Result<&'static Arc<Self>, String> {
        LIFECYCLE_DAEMON
            .get_or_init(|| {
                let (register_tx, register_rx) = mpsc::channel::<WorkerClientEndpoint>();
                let has_work = Arc::new(AtomicBool::new(false));
                let parked = Arc::new(AtomicBool::new(false));
                let w_work = Arc::clone(&has_work);
                let w_parked = Arc::clone(&parked);
                let handle = thread::Builder::new()
                    .name("amphion-vst3-lifecycle".into())
                    .spawn(move || run_lifecycle_worker(register_rx, w_work, w_parked))
                    .map_err(|e| format!("failed spawning amphion-vst3-lifecycle thread: {e}"))?;
                Ok(Arc::new(Self {
                    register_tx: Mutex::new(register_tx),
                    has_work,
                    parked,
                    worker_thread: handle.thread().clone(),
                }))
            })
            .as_ref()
            .map_err(Clone::clone)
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

fn record_worker_error(signal: &SwitchSignal, code: u8) {
    signal.last_error_code.store(code, Ordering::Release);
    signal.error_gen.fetch_add(1, Ordering::AcqRel);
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

            // 2. Build requested instrument switch off the audio thread with explicit error state.
            let req_gen = client.signal.request_gen.load(Ordering::Acquire);
            if req_gen != client.last_built_gen && !client.ready_tx.is_full() {
                let raw_id = client.signal.requested_instrument.load(Ordering::Acquire);
                match u8_to_instrument_id(raw_id) {
                    None => {
                        record_worker_error(&client.signal, SWITCH_ERR_INVALID_ID);
                    }
                    Some(id) => {
                        let sr =
                            f64::from_bits(client.signal.sample_rate_bits.load(Ordering::Acquire));
                        let gpu_enabled = client.signal.gpu_enabled.load(Ordering::Acquire);
                        let const_lat = client.signal.constant_latency_128.load(Ordering::Acquire);
                        match build_engine(id, sr, gpu_enabled, const_lat, &default_macros) {
                            Ok(engine) => {
                                if client.ready_tx.push(engine).is_ok() {
                                    client
                                        .signal
                                        .last_error_code
                                        .store(SWITCH_ERR_NONE, Ordering::Release);
                                } else {
                                    record_worker_error(&client.signal, SWITCH_ERR_QUEUE_FULL);
                                }
                            }
                            Err(_) => {
                                record_worker_error(&client.signal, SWITCH_ERR_BUILD_FAILED);
                            }
                        }
                    }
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
    seen_error_gen: u64,
}

impl SwitchClient {
    /// Registers a new plugin slot with the process-wide background lifecycle daemon (cold path).
    pub(crate) fn new(
        initial_id: InstrumentId,
        sample_rate_hz: f64,
        gpu_enabled: bool,
        constant_latency_128: bool,
    ) -> Result<Self, String> {
        let daemon = Arc::clone(LifecycleDaemon::global()?);
        let (ready_tx, ready_rx) = rtrb::RingBuffer::<ActiveEngine>::new(2);
        let (retire_tx, retire_rx) = rtrb::RingBuffer::<ActiveEngine>::new(4);
        let signal = Arc::new(SwitchSignal {
            requested_instrument: AtomicU8::new(instrument_id_to_u8(initial_id)),
            sample_rate_bits: AtomicU64::new(sample_rate_hz.to_bits()),
            gpu_enabled: AtomicBool::new(gpu_enabled),
            constant_latency_128: AtomicBool::new(constant_latency_128),
            request_gen: AtomicU64::new(0),
            handled_gen: AtomicU64::new(0),
            last_error_code: AtomicU8::new(SWITCH_ERR_NONE),
            error_gen: AtomicU64::new(0),
            retire_pending: AtomicBool::new(false),
            closed: AtomicBool::new(false),
        });
        let ep = WorkerClientEndpoint {
            signal: Arc::clone(&signal),
            ready_tx,
            retire_rx,
            last_built_gen: 0,
        };
        let guard = daemon
            .register_tx
            .lock()
            .map_err(|_| "amphion-vst3-lifecycle mutex poisoned".to_string())?;
        guard
            .send(ep)
            .map_err(|_| "amphion-vst3-lifecycle channel closed".to_string())?;
        drop(guard);
        daemon.wake();
        Ok(Self {
            daemon,
            signal,
            ready_rx,
            retire_tx,
            seen_error_gen: 0,
        })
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

    /// Returns a newly recorded background switch failure message (wait-free, zero-alloc).
    #[inline]
    pub(crate) fn take_switch_error(&mut self) -> Option<&'static str> {
        let err_gen = self.signal.error_gen.load(Ordering::Acquire);
        if err_gen == self.seen_error_gen {
            return None;
        }
        self.seen_error_gen = err_gen;
        switch_error_message(self.signal.last_error_code.load(Ordering::Acquire))
    }

    /// Wait-free swap of any completed background [`ActiveEngine`], sending the replaced engine
    /// to the background reaper thread so the audio thread NEVER invokes `Drop` on an engine.
    #[inline]
    pub(crate) fn poll_swap(
        &mut self,
        current: &mut Option<ActiveEngine>,
        latest_macros: &MacroParams,
    ) -> Result<bool, &'static str> {
        if self.ready_rx.is_empty() {
            return Ok(false);
        }
        // Reserve the retire ring slot before popping `next` or replacing `current`,
        // statically guaranteeing zero audio-thread `Drop` with no rollback branch.
        let Ok(retire_slot) = self.retire_tx.write_chunk_uninit(1) else {
            return Ok(false);
        };
        let Ok(mut next) = self.ready_rx.pop() else {
            return Ok(false);
        };
        if let Err(err) = next.set_macros(latest_macros) {
            retire_slot.fill_from_iter(core::iter::once(next));
            self.signal.retire_pending.store(true, Ordering::Release);
            self.daemon.wake();
            return Err(err);
        }
        if let Some(old_engine) = current.replace(next) {
            retire_slot.fill_from_iter(core::iter::once(old_engine));
            self.signal.retire_pending.store(true, Ordering::Release);
            self.daemon.wake();
        }
        Ok(true)
    }
}

impl Drop for SwitchClient {
    fn drop(&mut self) {
        self.signal.closed.store(true, Ordering::Release);
        self.daemon.wake();
    }
}
