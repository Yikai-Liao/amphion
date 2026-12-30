//! Instrument instantiation over [`InstrumentId`] + [`ModalBodyGpuEngine`] /
//! [`SharedGpuScheduler`], calibrated default-preset loading, and scalar-only BS.1770-4
//! loudness normalization.

use crate::Result;
use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{CanonicalDiscreteSpec, ConcertPiano};
use amphion_core::instruments::{
    DefaultPresetSpec, Instrument, InstrumentId, PassiveBodyBpttPreset, parse_and_apply_preset,
};
use amphion_gpu::{
    GpuRuntime, GpuSlotHandle, ModalBodyGpuEngine, ModalBodyTables, SharedGpuScheduler,
};
use ebur128_stream::{AnalyzerBuilder, Channel, Mode};
use std::path::Path;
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

/// Boxed GPU buffers for synchronous `ModalBodyGpuEngine` Piano execution.
pub struct PianoGpuSyncBuffers {
    pub gpu: ModalBodyGpuEngine,
    pub drive: [f32; CLI_GPU_BLOCK_FRAMES * 4],
    pub out_l: [f32; CLI_GPU_BLOCK_FRAMES],
    pub out_r: [f32; CLI_GPU_BLOCK_FRAMES],
}

/// Boxed GPU buffers for async-scheduled `SharedGpuScheduler` Piano execution.
pub struct PianoGpuAsyncBuffers {
    pub slot: GpuSlotHandle,
    pub drive: [f32; CLI_GPU_BLOCK_FRAMES * 4],
    pub out_l: [f32; CLI_GPU_BLOCK_FRAMES],
    pub out_r: [f32; CLI_GPU_BLOCK_FRAMES],
}

/// Backend selected for `CliInstrument::Piano` (controls always route identically).
pub enum PianoBackend {
    /// CPU `fearless_simd` execution (`--backend simd` or no hardware GPU under `auto`).
    Cpu {
        buf_l: Box<[f32; CLI_GPU_BLOCK_FRAMES]>,
        buf_r: Box<[f32; CLI_GPU_BLOCK_FRAMES]>,
    },
    /// Synchronous `ModalBodyGpuEngine` upper-body execution (0 latency).
    GpuSync(Box<PianoGpuSyncBuffers>),
    /// Asynchronous `SharedGpuScheduler` upper-body execution.
    GpuAsync(Box<PianoGpuAsyncBuffers>),
}

/// Thin concrete CLI execution wrapper unifying `ConcertPiano` controls across CPU and GPU
/// backends alongside CPU-native Layer-3 instruments.
pub enum CliInstrument {
    /// Single authoritative `ConcertPiano` control path across `Cpu`, `GpuSync`, and `GpuAsync`.
    Piano {
        piano: Box<ConcertPiano>,
        backend: PianoBackend,
    },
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
    pub fn note_on_channel(&mut self, channel: u8, note: u8, velocity: f64) {
        match self {
            Self::Piano { piano, .. } => piano.note_on_channel(channel, note, velocity),
            Self::CpuNative { inst, .. } => inst.note_on_channel(channel, note, velocity),
        }
    }

    pub fn note_off_channel(&mut self, channel: u8, note: u8) {
        match self {
            Self::Piano { piano, .. } => piano.note_off_channel(channel, note),
            Self::CpuNative { inst, .. } => inst.note_off_channel(channel, note),
        }
    }

    pub fn control_change(&mut self, channel: u8, cc: u8, value: u8) -> Result<()> {
        let norm = f64::from(value.min(127)) / 127.0;
        match cc {
            2 | 11 => match self {
                Self::Piano { piano, .. } => piano.set_expression(norm),
                Self::CpuNative { inst, .. } => inst.set_expression(norm),
            },
            64 => match self {
                Self::Piano { piano, .. } => piano.set_pedal(norm),
                Self::CpuNative { inst, .. } => inst.set_pedal(norm),
            },
            66 => match self {
                Self::Piano { piano, .. } => piano.set_sostenuto(norm),
                Self::CpuNative { inst, .. } => inst.set_sostenuto(norm),
            },
            67 => match self {
                Self::Piano { piano, .. } => piano.set_una_corda(norm),
                Self::CpuNative { inst, .. } => inst.set_una_corda(norm),
            },
            120 => match self {
                Self::Piano { piano, backend } => {
                    piano.reset();
                    match backend {
                        PianoBackend::Cpu { .. } => {}
                        PianoBackend::GpuSync(s) => s.gpu.reset()?,
                        PianoBackend::GpuAsync(s) => s.slot.reset(),
                    }
                }
                Self::CpuNative { inst, .. } => inst.reset(),
            },
            123 => {
                for n in 0..=127_u8 {
                    self.note_off_channel(channel, n);
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn set_channel_pitch_bend(&mut self, channel: u8, semitones: f64) {
        match self {
            Self::Piano { piano, .. } => piano.set_channel_pitch_bend(channel, semitones),
            Self::CpuNative { inst, .. } => inst.set_channel_pitch_bend(channel, semitones),
        }
    }

    pub fn total_hamiltonian_energy_j(&self) -> f64 {
        match self {
            Self::Piano { piano, .. } => piano.energy_ledger().total_j(),
            Self::CpuNative { inst, .. } => inst.energy_ledger().total_j(),
        }
    }

    pub fn primitive_steps(&self) -> u64 {
        match self {
            Self::Piano { piano, .. } => piano.primitive_usage().total_steps(),
            Self::CpuNative { inst, .. } => inst.primitive_usage().total_steps(),
        }
    }

    /// Accumulates one sample of core excitation on GPU-split Piano.
    pub fn step_gpu_core_frame(&mut self, frame_in_block: usize) {
        let off = frame_in_block * 4;
        if let Self::Piano { piano, backend } = self {
            match backend {
                PianoBackend::GpuSync(s) => {
                    let d = piano.step_core_frame_port_only_for_gpu();
                    s.drive[off..off + 4].copy_from_slice(&d);
                }
                PianoBackend::GpuAsync(s) => {
                    let d = piano.step_core_frame_port_only_for_gpu();
                    s.drive[off..off + 4].copy_from_slice(&d);
                }
                PianoBackend::Cpu { .. } => {}
            }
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
        let Self::Piano { piano, backend } = self else {
            return Ok(BlockMetrics::default());
        };
        match backend {
            PianoBackend::GpuSync(s) => {
                if valid < CLI_GPU_BLOCK_FRAMES {
                    s.drive[valid * 4..].fill(0.0);
                }
                let ns = s
                    .gpu
                    .process_block(&[], &[], &s.drive, &mut s.out_l, &mut s.out_r)?;
                for f in 0..valid {
                    let y = piano.finalize_gpu_frame(f64::from(s.out_l[f]), f64::from(s.out_r[f]));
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
            PianoBackend::GpuAsync(s) => {
                if valid < CLI_GPU_BLOCK_FRAMES {
                    s.drive[valid * 4..].fill(0.0);
                }
                let submitted = s.slot.submit_block_pipelined(&s.drive);
                if !submitted {
                    return Ok(BlockMetrics {
                        gpu_blocks: 0,
                        deadline_misses: 1,
                        gpu_shader_ns: 0,
                        shader_timed_blocks: 0,
                    });
                }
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
                    let y = piano.finalize_gpu_frame(f64::from(s.out_l[f]), f64::from(s.out_r[f]));
                    mix_left[f] += y[0];
                    mix_right[f] += y[1];
                }
                Ok(metrics)
            }
            PianoBackend::Cpu { .. } => Ok(BlockMetrics::default()),
        }
    }

    pub fn is_gpu_split(&self) -> bool {
        matches!(
            self,
            Self::Piano {
                backend: PianoBackend::GpuSync(_) | PianoBackend::GpuAsync(_),
                ..
            }
        )
    }

    pub fn render_cpu_span(&mut self, mix_left: &mut [f32], mix_right: &mut [f32]) {
        let (inst, buf_l, buf_r): (&mut dyn Instrument, &mut [f32; CLI_GPU_BLOCK_FRAMES], &mut [f32; CLI_GPU_BLOCK_FRAMES]) =
            match self {
                Self::Piano {
                    piano,
                    backend: PianoBackend::Cpu { buf_l, buf_r },
                } => (piano.as_mut(), buf_l.as_mut(), buf_r.as_mut()),
                Self::CpuNative { inst, buf_l, buf_r } => {
                    (inst.as_mut(), buf_l.as_mut(), buf_r.as_mut())
                }
                _ => return,
            };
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

fn embedded_preset_json(relpath: &str) -> Option<&'static str> {
    match relpath {
        "data/presets/violin_calibrated.json" => {
            Some(include_str!("../../../../data/presets/violin_calibrated.json"))
        }
        "data/presets/violin_bptt.json" => {
            Some(include_str!("../../../../data/presets/violin_bptt.json"))
        }
        "data/presets/cello_calibrated.json" => {
            Some(include_str!("../../../../data/presets/cello_calibrated.json"))
        }
        "data/presets/cello_bptt.json" => {
            Some(include_str!("../../../../data/presets/cello_bptt.json"))
        }
        "data/presets/guitar_calibrated.json" => {
            Some(include_str!("../../../../data/presets/guitar_calibrated.json"))
        }
        "data/presets/guitar_bptt.json" => {
            Some(include_str!("../../../../data/presets/guitar_bptt.json"))
        }
        "data/presets/guzheng_calibrated.json" => {
            Some(include_str!("../../../../data/presets/guzheng_calibrated.json"))
        }
        "data/presets/pipa_calibrated.json" => {
            Some(include_str!("../../../../data/presets/pipa_calibrated.json"))
        }
        "data/presets/snare_calibrated.json" => {
            Some(include_str!("../../../../data/presets/snare_calibrated.json"))
        }
        "data/presets/timpani_calibrated.json" => {
            Some(include_str!("../../../../data/presets/timpani_calibrated.json"))
        }
        "data/presets/marimba_calibrated.json" => {
            Some(include_str!("../../../../data/presets/marimba_calibrated.json"))
        }
        "data/presets/gong_calibrated.json" => {
            Some(include_str!("../../../../data/presets/gong_calibrated.json"))
        }
        _ => None,
    }
}

fn resolve_preset_json(relpath: &str) -> Result<String> {
    if let Some(root) = std::env::var_os("AMPHION_REPO_ROOT").filter(|v| !v.is_empty()) {
        let candidate = Path::new(&root).join(relpath);
        if candidate.is_file() {
            return Ok(std::fs::read_to_string(&candidate)?);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            let candidate = ancestor.join(relpath);
            if candidate.is_file() {
                return Ok(std::fs::read_to_string(&candidate)?);
            }
        }
    }
    let workspace_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relpath);
    if workspace_candidate.is_file() {
        return Ok(std::fs::read_to_string(&workspace_candidate)?);
    }
    embedded_preset_json(relpath)
        .map(str::to_string)
        .ok_or_else(|| format!("missing calibrated preset asset '{relpath}'").into())
}

fn apply_default_presets(id: InstrumentId, inst: &mut dyn Instrument) -> Result<()> {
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
            parse_and_apply_preset(id, inst, &json)?;
        }
    }
    if let Some(bptt_rel) = desc.default_bptt_relpath {
        let json = resolve_preset_json(bptt_rel)?;
        let bp: PassiveBodyBpttPreset = serde_json::from_str(&json)?;
        inst.apply_body_bptt_preset(Some(&bp))
            .map_err(str::to_string)?;
    }
    Ok(())
}

fn build_concert_piano(
    sr: f64,
    preset_json: Option<&str>,
    use_default_preset: bool,
) -> Result<ConcertPiano> {
    if let Some(json) = preset_json {
        let val: serde_json::Value = serde_json::from_str(json)?;
        let is_canonical = val
            .as_object()
            .is_some_and(|obj| obj.contains_key("schema_version"));
        if is_canonical {
            let spec = CanonicalDiscreteSpec::from_json_str(json).map_err(str::to_string)?;
            return ConcertPiano::from_canonical_spec(sr, spec)
                .map_err(|e| format!("failed to build ConcertPiano canonical preset: {e}").into());
        }
        let mut piano = ConcertPiano::new(sr).map_err(str::to_string)?;
        parse_and_apply_preset(InstrumentId::ConcertPiano, &mut piano, json)?;
        return Ok(piano);
    }
    let mut piano = ConcertPiano::new(sr).map_err(str::to_string)?;
    if use_default_preset {
        apply_default_presets(InstrumentId::ConcertPiano, &mut piano)?;
    }
    Ok(piano)
}

pub fn build_instruments(
    rate: u32,
    instrument_id: InstrumentId,
    macros: MacroParams,
    preset_json: Option<&str>,
    use_default_preset: bool,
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
        let explicit_preset = if ensemble { None } else { preset_json };
        if id == InstrumentId::ConcertPiano {
            let mut piano = Box::new(build_concert_piano(sr, explicit_preset, use_default_preset)?);
            if backend != "simd" {
                piano.set_macros_gpu_split(&macros);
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
                                out.push(CliInstrument::Piano {
                                    piano,
                                    backend: PianoBackend::GpuSync(Box::new(PianoGpuSyncBuffers {
                                        gpu,
                                        drive: [0.0; CLI_GPU_BLOCK_FRAMES * 4],
                                        out_l: [0.0; CLI_GPU_BLOCK_FRAMES],
                                        out_r: [0.0; CLI_GPU_BLOCK_FRAMES],
                                    })),
                                });
                                continue;
                            }
                        }
                        "gpu" => {
                            let rt = GpuRuntime::auto_hardware()?;
                            let mut gpu = ModalBodyGpuEngine::new(rt, cfg, &tables)?;
                            gpu.set_room_mix_ramps(&[(gpu_mix, gpu_mix)])?;
                            out.push(CliInstrument::Piano {
                                piano,
                                backend: PianoBackend::GpuSync(Box::new(PianoGpuSyncBuffers {
                                    gpu,
                                    drive: [0.0; CLI_GPU_BLOCK_FRAMES * 4],
                                    out_l: [0.0; CLI_GPU_BLOCK_FRAMES],
                                    out_r: [0.0; CLI_GPU_BLOCK_FRAMES],
                                })),
                            });
                            continue;
                        }
                        "gpu-async" => {
                            let sched = SharedGpuScheduler::global()?;
                            let mut slot = sched.register_modal_slot(cfg, tables)?;
                            slot.set_room_mix(gpu_mix).map_err(str::to_string)?;
                            out.push(CliInstrument::Piano {
                                piano,
                                backend: PianoBackend::GpuAsync(Box::new(PianoGpuAsyncBuffers {
                                    slot,
                                    drive: [0.0; CLI_GPU_BLOCK_FRAMES * 4],
                                    out_l: [0.0; CLI_GPU_BLOCK_FRAMES],
                                    out_r: [0.0; CLI_GPU_BLOCK_FRAMES],
                                })),
                            });
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            piano.set_macros(&macros);
            out.push(CliInstrument::Piano {
                piano,
                backend: PianoBackend::Cpu {
                    buf_l: Box::new([0.0; CLI_GPU_BLOCK_FRAMES]),
                    buf_r: Box::new([0.0; CLI_GPU_BLOCK_FRAMES]),
                },
            });
            continue;
        }

        let mut inst = id.create(sr).map_err(str::to_string)?;
        if let Some(json) = explicit_preset {
            parse_and_apply_preset(id, inst.as_mut(), json)?;
        } else if use_default_preset {
            apply_default_presets(id, inst.as_mut())?;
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
