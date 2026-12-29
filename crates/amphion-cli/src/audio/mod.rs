//! Instrument instantiation over [`InstrumentId`] + [`ModalBodyGpuEngine`] /
//! [`SharedGpuScheduler`] and scalar-only BS.1770-4 loudness normalization.

use crate::Result;
use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::ConcertPiano;
use amphion_core::instruments::{Instrument, InstrumentId, parse_and_apply_preset};
use amphion_gpu::{
    GpuRuntime, GpuSlotHandle, ModalBodyGpuEngine, ModalBodyTables, SharedGpuScheduler,
};
use ebur128_stream::{AnalyzerBuilder, Channel, Mode};
use std::thread;
use std::time::Duration;

/// Fixed 128-frame GPU block quantum matching `amphion-vst3` and `SharedGpuScheduler`.
pub const CLI_GPU_BLOCK_FRAMES: usize = 128;

pub struct Levels {
    pub integrated_lufs: Option<f64>,
    pub true_peak: f64,
    pub dc_mean: [f64; 2],
}

pub fn measure(left: &[f32], right: &[f32], rate: u32) -> Result<Levels> {
    let mut analyzer = AnalyzerBuilder::new()
        .sample_rate(rate)
        .channels(&[Channel::Left, Channel::Right])
        .modes(Mode::Integrated | Mode::TruePeak)
        .build()?;
    analyzer.push_planar(&[left, right])?;
    let report = analyzer.finalize();
    Ok(Levels {
        integrated_lufs: report.integrated_lufs(),
        true_peak: report
            .true_peak_dbtp()
            .map_or(0.0, |db| 10.0_f64.powf(db / 20.0)),
        dc_mean: [left, right].map(|samples| {
            samples.iter().map(|s| f64::from(*s)).sum::<f64>() / samples.len().max(1) as f64
        }),
    })
}

pub fn condition(left: &mut [f32], right: &mut [f32], rate: u32, target: f64) -> Result<Levels> {
    let levels = measure(left, right, rate)?;
    let peak_gain = 10.0_f64.powf(-1.0 / 20.0) / levels.true_peak.max(1e-9);
    let gain = levels
        .integrated_lufs
        .map_or(1.0, |lufs| 10.0_f64.powf((target - lufs) / 20.0))
        .min(peak_gain);
    for sample in left.iter_mut().chain(right.iter_mut()) {
        *sample = (f64::from(*sample) * gain) as f32;
    }
    measure(left, right, rate)
}

/// Boxed state for GPU-accelerated Piano variants so [`CliInstrument`] stays compact.
pub struct PianoGpuSyncState {
    pub piano: ConcertPiano,
    pub gpu: ModalBodyGpuEngine,
    pub drive: [f32; CLI_GPU_BLOCK_FRAMES * 4],
    pub out_l: [f32; CLI_GPU_BLOCK_FRAMES],
    pub out_r: [f32; CLI_GPU_BLOCK_FRAMES],
}

/// Boxed state for async-scheduled GPU Piano variant.
pub struct PianoGpuAsyncState {
    pub piano: ConcertPiano,
    pub slot: GpuSlotHandle,
    pub drive: [f32; CLI_GPU_BLOCK_FRAMES * 4],
    pub out_l: [f32; CLI_GPU_BLOCK_FRAMES],
    pub out_r: [f32; CLI_GPU_BLOCK_FRAMES],
}

/// Thin concrete CLI execution wrapper over registered Layer-3 instruments and CubeCL GPU.
pub enum CliInstrument {
    /// ConcertPiano upper body accelerated synchronously via [`ModalBodyGpuEngine`] (0 latency).
    PianoGpuSync(Box<PianoGpuSyncState>),
    /// ConcertPiano upper body scheduled asynchronously via [`SharedGpuScheduler`].
    PianoGpuAsync(Box<PianoGpuAsyncState>),
    /// CPU `fearless_simd` Layer-3 instrument execution.
    CpuNative {
        inst: Box<dyn Instrument>,
        buf_l: Box<[f32; CLI_GPU_BLOCK_FRAMES]>,
        buf_r: Box<[f32; CLI_GPU_BLOCK_FRAMES]>,
    },
}

#[derive(Default)]
pub struct BlockMetrics {
    pub gpu_blocks: u64,
    pub deadline_misses: u64,
    pub gpu_shader_ns: u64,
    pub shader_timed_blocks: u64,
}

impl CliInstrument {
    pub fn note_on(&mut self, note: u8, velocity: f64) {
        match self {
            Self::PianoGpuSync(s) => s.piano.note_on(note, velocity),
            Self::PianoGpuAsync(s) => s.piano.note_on(note, velocity),
            Self::CpuNative { inst, .. } => inst.note_on(note, velocity),
        }
    }

    pub fn note_off(&mut self, note: u8) {
        match self {
            Self::PianoGpuSync(s) => s.piano.note_off(note),
            Self::PianoGpuAsync(s) => s.piano.note_off(note),
            Self::CpuNative { inst, .. } => inst.note_off(note),
        }
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        let norm = f64::from(value.min(127)) / 127.0;
        match cc {
            11 => match self {
                Self::PianoGpuSync(s) => s.piano.set_expression(norm),
                Self::PianoGpuAsync(s) => s.piano.set_expression(norm),
                Self::CpuNative { inst, .. } => inst.set_expression(norm),
            },
            64 => match self {
                Self::PianoGpuSync(s) => s.piano.set_pedal(norm),
                Self::PianoGpuAsync(s) => s.piano.set_pedal(norm),
                Self::CpuNative { inst, .. } => inst.set_pedal(norm),
            },
            66 => match self {
                Self::PianoGpuSync(s) => s.piano.set_sostenuto(norm),
                Self::PianoGpuAsync(s) => s.piano.set_sostenuto(norm),
                Self::CpuNative { .. } => {}
            },
            67 => match self {
                Self::PianoGpuSync(s) => s.piano.set_una_corda(norm),
                Self::PianoGpuAsync(s) => s.piano.set_una_corda(norm),
                Self::CpuNative { .. } => {}
            },
            120 => match self {
                Self::PianoGpuSync(s) => {
                    s.piano.reset();
                    let _ = s.gpu.reset();
                }
                Self::PianoGpuAsync(s) => {
                    s.piano.reset();
                    s.slot.reset();
                }
                Self::CpuNative { inst, .. } => inst.reset(),
            },
            123 => {
                for n in 0..=127_u8 {
                    self.note_off(n);
                }
            }
            _ => {}
        }
    }

    pub fn set_pitch_bend(&mut self, semitones: f64) {
        match self {
            Self::PianoGpuSync(s) => s.piano.set_pitch_bend(semitones),
            Self::PianoGpuAsync(s) => s.piano.set_pitch_bend(semitones),
            Self::CpuNative { inst, .. } => inst.set_pitch_bend(semitones),
        }
    }

    pub fn total_hamiltonian_energy_j(&self) -> f64 {
        match self {
            Self::PianoGpuSync(s) => s.piano.energy_ledger().total_j(),
            Self::PianoGpuAsync(s) => s.piano.energy_ledger().total_j(),
            Self::CpuNative { inst, .. } => inst.energy_ledger().total_j(),
        }
    }

    pub fn primitive_steps(&self) -> u64 {
        match self {
            Self::PianoGpuSync(s) => s.piano.primitive_usage().total_steps(),
            Self::PianoGpuAsync(s) => s.piano.primitive_usage().total_steps(),
            Self::CpuNative { inst, .. } => inst.primitive_usage().total_steps(),
        }
    }

    /// Accumulates one sample of core excitation on GPU-split Piano or renders via CPU.
    /// For GPU-split Piano, `step_gpu_core_frame` fills `drive[slot_frame]` so sample-accurate
    /// MIDI events fire at exact offsets within each 128-frame block.
    pub fn step_gpu_core_frame(&mut self, frame_in_block: usize) {
        let off = frame_in_block * 4;
        match self {
            Self::PianoGpuSync(s) => {
                let d = s.piano.step_core_frame_port_only_for_gpu();
                s.drive[off..off + 4].copy_from_slice(&d);
            }
            Self::PianoGpuAsync(s) => {
                let d = s.piano.step_core_frame_port_only_for_gpu();
                s.drive[off..off + 4].copy_from_slice(&d);
            }
            Self::CpuNative { .. } => {}
        }
    }

    /// Dispatches one accumulated 128-frame GPU block (zero-padding any trailing frames `< 128`)
    /// and mixes `valid_frames` into `(mix_left, mix_right)`.
    pub fn flush_gpu_block(
        &mut self,
        valid_frames: usize,
        mix_left: &mut [f32],
        mix_right: &mut [f32],
    ) -> Result<BlockMetrics> {
        let valid = valid_frames.min(CLI_GPU_BLOCK_FRAMES);
        match self {
            Self::PianoGpuSync(s) => {
                if valid < CLI_GPU_BLOCK_FRAMES {
                    s.drive[valid * 4..].fill(0.0);
                }
                let ns = s
                    .gpu
                    .process_block(&[], &[], &s.drive, &mut s.out_l, &mut s.out_r)?;
                for f in 0..valid {
                    let y = s
                        .piano
                        .finalize_gpu_frame(f64::from(s.out_l[f]), f64::from(s.out_r[f]));
                    mix_left[f] += y[0];
                    mix_right[f] += y[1];
                }
                Ok(BlockMetrics {
                    gpu_blocks: 1,
                    deadline_misses: 0,
                    gpu_shader_ns: ns,
                    shader_timed_blocks: u64::from(ns > 0),
                })
            }
            Self::PianoGpuAsync(s) => {
                if valid < CLI_GPU_BLOCK_FRAMES {
                    s.drive[valid * 4..].fill(0.0);
                }
                let _ = s.slot.submit_block_pipelined(&s.drive);
                // Offline CLI waits cleanly for the async scheduler wave before popping once so
                // rendered WAV matches sync GPU & CPU bit-accurately with zero spurious misses.
                for _ in 0..400 {
                    if s.slot.has_completed_block() {
                        break;
                    }
                    thread::sleep(Duration::from_micros(250));
                }
                let st = s.slot.receive_block_pipelined(&mut s.out_l, &mut s.out_r);
                let metrics = BlockMetrics {
                    gpu_blocks: u64::from(st.used_gpu),
                    deadline_misses: u64::from(st.deadline_missed),
                    gpu_shader_ns: st.gpu_batch_duration_ns,
                    shader_timed_blocks: u64::from(st.gpu_batch_duration_ns > 0),
                };
                for f in 0..valid {
                    let y = s
                        .piano
                        .finalize_gpu_frame(f64::from(s.out_l[f]), f64::from(s.out_r[f]));
                    mix_left[f] += y[0];
                    mix_right[f] += y[1];
                }
                Ok(metrics)
            }
            Self::CpuNative { .. } => Ok(BlockMetrics::default()),
        }
    }

    pub fn is_gpu_split(&self) -> bool {
        matches!(self, Self::PianoGpuSync(_) | Self::PianoGpuAsync(_))
    }

    pub fn render_cpu_span(&mut self, mix_left: &mut [f32], mix_right: &mut [f32]) {
        if let Self::CpuNative { inst, buf_l, buf_r } = self {
            let total = mix_left.len().min(mix_right.len());
            let mut off = 0usize;
            while off < total {
                let n = (total - off).min(CLI_GPU_BLOCK_FRAMES);
                inst.process_block(&mut buf_l[..n], &mut buf_r[..n]);
                for i in 0..n {
                    mix_left[off + i] += buf_l[i];
                    mix_right[off + i] += buf_r[i];
                }
                off += n;
            }
        }
    }
}

pub fn build_instruments(
    rate: u32,
    instrument_id: InstrumentId,
    macros: MacroParams,
    preset_json: Option<&str>,
    ensemble: bool,
    backend: &str,
) -> Result<Vec<CliInstrument>> {
    let ids = if ensemble {
        vec![
            InstrumentId::ConcertPiano,
            InstrumentId::BowedCello,
            InstrumentId::BronzeGong,
            InstrumentId::SnareDrum,
        ]
    } else {
        vec![instrument_id]
    };

    let sr = f64::from(rate);
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        if id == InstrumentId::ConcertPiano && backend != "simd" {
            let mut piano = ConcertPiano::new(sr).map_err(str::to_string)?;
            piano.set_macros(&macros);
            if let Some(export) = piano.export_gpu_modal_tables() {
                let (cfg, tables) =
                    ModalBodyTables::from_export(&export, CLI_GPU_BLOCK_FRAMES as u32, false)
                        .map_err(str::to_string)?;
                let gpu_mix = piano.gpu_room_mix();
                match backend {
                    "auto" => {
                        if let Ok(rt) = GpuRuntime::auto_hardware()
                            && let Ok(mut gpu) = ModalBodyGpuEngine::new(rt, cfg, &tables)
                        {
                            gpu.set_room_mix_ramps(&[(gpu_mix, gpu_mix)])?;
                            out.push(CliInstrument::PianoGpuSync(Box::new(PianoGpuSyncState {
                                piano,
                                gpu,
                                drive: [0.0; CLI_GPU_BLOCK_FRAMES * 4],
                                out_l: [0.0; CLI_GPU_BLOCK_FRAMES],
                                out_r: [0.0; CLI_GPU_BLOCK_FRAMES],
                            })));
                            continue;
                        }
                    }
                    "gpu" => {
                        let rt = GpuRuntime::auto_hardware()?;
                        let mut gpu = ModalBodyGpuEngine::new(rt, cfg, &tables)?;
                        gpu.set_room_mix_ramps(&[(gpu_mix, gpu_mix)])?;
                        out.push(CliInstrument::PianoGpuSync(Box::new(PianoGpuSyncState {
                            piano,
                            gpu,
                            drive: [0.0; CLI_GPU_BLOCK_FRAMES * 4],
                            out_l: [0.0; CLI_GPU_BLOCK_FRAMES],
                            out_r: [0.0; CLI_GPU_BLOCK_FRAMES],
                        })));
                        continue;
                    }
                    "gpu-async" => {
                        let sched = SharedGpuScheduler::global()?;
                        let mut slot = sched.register_modal_slot(cfg, tables)?;
                        slot.set_room_mix(gpu_mix).map_err(str::to_string)?;
                        out.push(CliInstrument::PianoGpuAsync(Box::new(PianoGpuAsyncState {
                            piano,
                            slot,
                            drive: [0.0; CLI_GPU_BLOCK_FRAMES * 4],
                            out_l: [0.0; CLI_GPU_BLOCK_FRAMES],
                            out_r: [0.0; CLI_GPU_BLOCK_FRAMES],
                        })));
                        continue;
                    }
                    _ => {}
                }
            }
            out.push(CliInstrument::CpuNative {
                inst: Box::new(piano),
                buf_l: Box::new([0.0; CLI_GPU_BLOCK_FRAMES]),
                buf_r: Box::new([0.0; CLI_GPU_BLOCK_FRAMES]),
            });
            continue;
        }

        let mut inst = id.create(sr).map_err(str::to_string)?;
        if !ensemble
            && let Some(json) = preset_json
        {
            parse_and_apply_preset(id, inst.as_mut(), json)?;
        }
        inst.set_macros(&macros);
        out.push(CliInstrument::CpuNative {
            inst,
            buf_l: Box::new([0.0; CLI_GPU_BLOCK_FRAMES]),
            buf_r: Box::new([0.0; CLI_GPU_BLOCK_FRAMES]),
        });
    }
    Ok(out)
}
