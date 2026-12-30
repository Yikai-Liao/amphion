//! Unified Stage-1 SI (CMA-ES with v2 anti-overfitting perceptual penalties) +
//! Stage-2 model-driven passive vibroacoustic BPTT (`PassiveBodyBpttPreset`) CLI.
//!
//! Respects host workstation resource safety by defaulting worker parallelism to
//! `clamp(RAYON_NUM_THREADS or available_parallelism() - 1, 1, 3)` unless
//! explicitly overridden via `--threads`.
//!
//! Examples:
//!   cargo run --release -p amphion-eval --example calibrate -- \
//!       violin --generations 12 --bptt-steps 40 --verify-fd --threads 2
//!   cargo run --release -p amphion-eval --example calibrate -- \
//!       snare --stage1-only --generations 20 --out /tmp/snare_s1.json

#![forbid(unsafe_code)]

use amphion_core::instruments::chordophones::{
    BowedCello, ChordophoneGpuBodyTables, ClassicalGuitar, ConcertViolin, Erhu, Guzheng, Pipa,
};
use amphion_core::instruments::chordophones::bowed::BowedCorpus;
use amphion_core::instruments::chordophones::guitar::GuitarBody;
use amphion_core::instruments::chordophones::plucked::PluckedResonator;
use amphion_core::instruments::{
    DefaultPresetSpec, Instrument, InstrumentId, PhysicalCalibrationPreset, apply_preset,
};
use amphion_core::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, UnitaryFdnBank,
};
use amphion_eval::calibrator::bptt_modal::Stage2BpttWindow;
use amphion_eval::{
    AudioBuffer, CalibrationConfig, CalibrationTarget, MidiEvent, MidiEventKind, ModalFdnBpttModel,
    PassiveBodyBaseline, PassiveBodyBpttBounds, PassiveBodyBpttPreset, PhysicalCalibrator,
    Stage2BodyBpttCalibrator, Stage2BpttConfig, build_calibration_provenance,
    evaluate_objective_breakdown, load_wav, parse_midi_events, render_instrument_events,
};
use amphion_core::instruments::membranophones::{MembranophoneBpttBundle, SnareDrum};
use std::env;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct TargetSpec {
    name: &'static str,
    id: InstrumentId,
    bench_dir: &'static str,
    default_bptt_knots: usize,
    default_bptt_parity_knots: usize,
    body_f_min_hz: f64,
    body_f_max_hz: f64,
}

const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        name: "violin",
        id: InstrumentId::ConcertViolin,
        bench_dir: "benchmarks/chordophones/violin",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 180.0,
        body_f_max_hz: 14_000.0,
    },
    TargetSpec {
        name: "cello",
        id: InstrumentId::BowedCello,
        bench_dir: "benchmarks/chordophones/bowed_cello",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 60.0,
        body_f_max_hz: 14_500.0,
    },
    TargetSpec {
        name: "erhu",
        id: InstrumentId::Erhu,
        bench_dir: "benchmarks/chordophones/erhu",
        default_bptt_knots: 16,
        default_bptt_parity_knots: 8,
        body_f_min_hz: 240.0,
        body_f_max_hz: 12_000.0,
    },
    TargetSpec {
        name: "guitar",
        id: InstrumentId::ClassicalGuitar,
        bench_dir: "benchmarks/chordophones/classical_guitar",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 80.0,
        body_f_max_hz: 12_000.0,
    },
    TargetSpec {
        name: "guzheng",
        id: InstrumentId::Guzheng,
        bench_dir: "benchmarks/chordophones/guzheng/pieces/01_shanglou_pluck",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 80.0,
        body_f_max_hz: 13_000.0,
    },
    TargetSpec {
        name: "pipa",
        id: InstrumentId::Pipa,
        bench_dir: "benchmarks/chordophones/pipa/pieces/01_dalangtaosha_pluck",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 300.0,
        body_f_max_hz: 14_000.0,
    },
    TargetSpec {
        name: "snare",
        id: InstrumentId::SnareDrum,
        bench_dir: "benchmarks/membranophones/snare_drum",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 8,
        body_f_min_hz: 120.0,
        body_f_max_hz: 14_000.0,
    },
    TargetSpec {
        name: "timpani",
        id: InstrumentId::Timpani,
        bench_dir: "benchmarks/membranophones/timpani",
        default_bptt_knots: 16,
        default_bptt_parity_knots: 6,
        body_f_min_hz: 55.0,
        body_f_max_hz: 6_000.0,
    },
    TargetSpec {
        name: "marimba",
        id: InstrumentId::Marimba,
        bench_dir: "benchmarks/idiophones/marimba",
        default_bptt_knots: 16,
        default_bptt_parity_knots: 6,
        body_f_min_hz: 65.0,
        body_f_max_hz: 10_000.0,
    },
    TargetSpec {
        name: "gong",
        id: InstrumentId::BronzeGong,
        bench_dir: "benchmarks/idiophones/bronze_gong",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 10,
        body_f_min_hz: 45.0,
        body_f_max_hz: 14_000.0,
    },
];

struct CliArgs {
    target_name: String,
    run_stage1: bool,
    run_stage2: bool,
    generations: usize,
    population: usize,
    polish_rounds: usize,
    initial_sigma: Option<f64>,
    bptt_steps: usize,
    bptt_lr: f64,
    bptt_knots: Option<usize>,
    bptt_parity_knots: Option<usize>,
    bptt_modes: usize,
    bptt_seconds: f64,
    bptt_start: f64,
    bptt_l2: f64,
    verify_fd: bool,
    max_seconds: f64,
    calib_sr: u32,
    threads: usize,
    seed: u64,
    use_defaults: bool,
    repo_root: Option<PathBuf>,
    bench_dir_override: Option<PathBuf>,
    init_preset: Option<PathBuf>,
    out_stage1: Option<PathBuf>,
    out_stage2: Option<PathBuf>,
}

fn resolve_repo_root(cli_override: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = cli_override {
        return Ok(p.to_path_buf());
    }
    if let Some(v) = env::var_os("AMPHION_REPO_ROOT").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(v));
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "cannot locate workspace root".to_string())
}

fn default_safe_threads() -> usize {
    if let Some(n) = env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n.clamp(1, 3);
    }
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).max(1))
        .unwrap_or(2)
        .clamp(1, 3)
}

fn usage() -> &'static str {
    "Usage: calibrate <instrument> [--repo-root PATH] [--bench-dir PATH] [--stage1-only|--stage2-only|--both] \
     [--generations N] [--population N] [--polish N] [--sigma F] [--bptt-steps N] [--bptt-lr F] \
     [--bptt-knots N] [--bptt-parity-knots N] [--bptt-modes N] [--bptt-seconds F] \
     [--bptt-start F] [--bptt-l2 F] \
     [--verify-fd] [--max-seconds F] [--calib-sr HZ] [--threads N] [--seed N] [--defaults] \
     [--init-preset PATH] [--out PATH] [--out-bptt PATH]"
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", usage());
        return Ok(None);
    }
    if args.is_empty() {
        return Err(usage().into());
    }

    let mut target_name = None;
    let mut run_stage1 = true;
    let mut run_stage2 = true;
    let mut generations = 24_usize;
    let mut population = 0_usize;
    let mut polish_rounds = 2_usize;
    let mut initial_sigma: Option<f64> = None;
    let mut bptt_steps = 60_usize;
    let mut bptt_lr = 0.025_f64;
    let mut bptt_knots = None;
    let mut bptt_parity_knots = None;
    let mut bptt_modes = 128_usize;
    let mut bptt_seconds = 1.5_f64;
    let mut bptt_start = -1.0_f64;
    let mut bptt_l2 = 5e-4_f64;
    let mut verify_fd = false;
    let mut max_seconds = 0.0_f64;
    let mut calib_sr = 0_u32;
    let mut threads = default_safe_threads();
    let mut seed = 2026_1225_u64;
    let mut use_defaults = false;
    let mut repo_root = None;
    let mut bench_dir_override = None;
    let mut init_preset = None;
    let mut out_stage1 = None;
    let mut out_stage2 = None;

    let mut i = 0_usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "--stage1-only" => {
                run_stage1 = true;
                run_stage2 = false;
            }
            "--stage2-only" => {
                run_stage1 = false;
                run_stage2 = true;
            }
            "--both" => {
                run_stage1 = true;
                run_stage2 = true;
            }
            "--generations" => {
                generations = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --generations: {e}"))?;
            }
            "--population" => {
                population = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --population: {e}"))?;
            }
            "--polish" => {
                polish_rounds = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --polish: {e}"))?;
            }
            "--sigma" => {
                initial_sigma = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|e| format!("invalid --sigma: {e}"))?,
                );
            }
            "--bptt-steps" => {
                bptt_steps = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --bptt-steps: {e}"))?;
            }
            "--bptt-lr" => {
                bptt_lr = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --bptt-lr: {e}"))?;
            }
            "--bptt-knots" => {
                bptt_knots = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|e| format!("invalid --bptt-knots: {e}"))?,
                );
            }
            "--bptt-parity-knots" => {
                bptt_parity_knots = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|e| format!("invalid --bptt-parity-knots: {e}"))?,
                );
            }
            "--bptt-modes" => {
                bptt_modes = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --bptt-modes: {e}"))?;
            }
            "--bptt-seconds" => {
                bptt_seconds = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --bptt-seconds: {e}"))?;
            }
            "--bptt-start" => {
                bptt_start = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --bptt-start: {e}"))?;
            }
            "--bptt-l2" => {
                bptt_l2 = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --bptt-l2: {e}"))?;
            }
            "--verify-fd" => verify_fd = true,
            "--max-seconds" => {
                max_seconds = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --max-seconds: {e}"))?;
                if !max_seconds.is_finite() || max_seconds < 0.0 {
                    return Err("--max-seconds must be finite and >= 0".into());
                }
            }
            "--calib-sr" => {
                calib_sr = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --calib-sr: {e}"))?;
                if calib_sr != 0 && calib_sr < 16_000 {
                    return Err("--calib-sr must be 0 (native) or >= 16000".into());
                }
            }
            "--threads" => {
                threads = next_val(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads: {e}"))?
                    .max(1);
            }
            "--seed" => {
                seed = next_val(&mut i, a)?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--defaults" => use_defaults = true,
            "--repo-root" => repo_root = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--bench-dir" => bench_dir_override = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--init-preset" => init_preset = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--out" => out_stage1 = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--out-bptt" => out_stage2 = Some(PathBuf::from(next_val(&mut i, a)?)),
            other if !other.starts_with("--") && target_name.is_none() => {
                target_name = Some(other.to_string());
            }
            other => return Err(format!("unrecognized argument '{other}'")),
        }
        i += 1;
    }

    let target_name = target_name.ok_or_else(|| "missing <instrument> target name".to_string())?;
    Ok(Some(CliArgs {
        target_name,
        run_stage1,
        run_stage2,
        generations,
        population,
        polish_rounds,
        initial_sigma,
        bptt_steps,
        bptt_lr,
        bptt_knots,
        bptt_parity_knots,
        bptt_modes,
        bptt_seconds,
        bptt_start,
        bptt_l2,
        verify_fd,
        max_seconds,
        calib_sr,
        threads,
        seed,
        use_defaults,
        repo_root,
        bench_dir_override,
        init_preset,
        out_stage1,
        out_stage2,
    }))
}

fn apply_preset_strict(
    spec: &TargetSpec,
    inst: &mut dyn Instrument,
    preset: &PhysicalCalibrationPreset,
) -> Result<(), String> {
    let slug = spec.id.slug();
    if preset.instrument != slug && preset.instrument != spec.name {
        return Err(format!(
            "preset instrument mismatch: expected '{slug}' (or '{}'), found '{}'",
            spec.name, preset.instrument
        ));
    }
    let normalized = if preset.instrument == slug {
        preset.clone()
    } else {
        PhysicalCalibrationPreset {
            instrument: slug.to_string(),
            params: preset.params.clone(),
            calibration_provenance: preset.calibration_provenance.clone(),
        }
    };
    apply_preset(spec.id, inst, &normalized).map_err(|e| e.to_string())
}

fn build_instrument(
    spec: &TargetSpec,
    sr: f64,
    warm_preset: Option<&PhysicalCalibrationPreset>,
) -> Result<Box<dyn Instrument>, String> {
    let mut inst = spec.id.create(sr)?;
    if let Some(p) = warm_preset {
        apply_preset_strict(spec, inst.as_mut(), p)?;
    }
    Ok(inst)
}

fn build_model_from_bowed_corpus(
    corpus: &BowedCorpus,
    baseline: &PassiveBodyBaseline,
    sr_f: f64,
) -> Result<ModalFdnBpttModel, String> {
    let nm = baseline.n_modes();
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: baseline.freq_hz.clone(),
            sigma_s_inv: baseline.sigma_s_inv.clone(),
            inv_mass: vec![1.0; nm],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_f,
    )?;
    let src_fdn = corpus.fdn();
    let fc = src_fdn.channels;
    let mut delays = Vec::with_capacity(fc);
    let mut rt60s = Vec::with_capacity(fc);
    for ch in 0..fc {
        let d_s = (src_fdn.lens[ch].max(2) as f64) / sr_f;
        let g = baseline.fdn_gain[ch].clamp(1e-4, 0.999_95);
        let rt60 = (-6.907_755_278_982_137 * d_s / g.ln()).clamp(0.02, 20.0);
        delays.push(d_s);
        rt60s.push(rt60);
    }
    let mut fdn =
        UnitaryFdnBank::new(src_fdn.mixer, &delays, &rt60s, 0.0, sr_f, sr_f.max(96_000.0))?;
    for ch in 0..fc {
        fdn.set_port_angle(ch, baseline.fdn_phi[ch]);
        fdn.gain[ch] = baseline.fdn_gain[ch];
        fdn.rad_l[ch] = baseline.fdn_rad_l[ch];
        fdn.rad_r[ch] = baseline.fdn_rad_r[ch];
    }
    let modal_rad = baseline.modal_rad_mono();
    let coupled_modes = corpus.fdn_modes.to_vec();
    ModalFdnBpttModel::new(
        bank,
        nm,
        sr_f,
        baseline.bw_v.clone(),
        baseline.bw_h.clone(),
        modal_rad,
        Some(fdn),
        coupled_modes,
    )
    .and_then(|m| m.with_longitudinal_admittance(corpus.bridge_long_admittance().to_vec()))
    .map_err(str::to_string)
}

fn build_modal_fdn_model(
    src_fdn: &UnitaryFdnBank,
    fdn_modes: &[usize],
    baseline: &PassiveBodyBaseline,
    sr_f: f64,
) -> Result<ModalFdnBpttModel, String> {
    let nm = baseline.n_modes();
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: baseline.freq_hz.clone(),
            sigma_s_inv: baseline.sigma_s_inv.clone(),
            inv_mass: vec![1.0; nm],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_f,
    )?;
    let fc = src_fdn.channels;
    let mut delays = Vec::with_capacity(fc);
    let mut rt60s = Vec::with_capacity(fc);
    for ch in 0..fc {
        let d_s = (src_fdn.lens[ch].max(2) as f64) / sr_f;
        let g = baseline.fdn_gain[ch].clamp(1e-4, 0.999_95);
        let rt60 = (-6.907_755_278_982_137 * d_s / g.ln()).clamp(0.02, 20.0);
        delays.push(d_s);
        rt60s.push(rt60);
    }
    let mut fdn =
        UnitaryFdnBank::new(src_fdn.mixer, &delays, &rt60s, 0.0, sr_f, sr_f.max(96_000.0))?;
    for ch in 0..fc {
        fdn.set_port_angle(ch, baseline.fdn_phi[ch]);
        fdn.gain[ch] = baseline.fdn_gain[ch];
        fdn.rad_l[ch] = baseline.fdn_rad_l[ch];
        fdn.rad_r[ch] = baseline.fdn_rad_r[ch];
    }
    let modal_rad = baseline.modal_rad_mono();
    ModalFdnBpttModel::new(
        bank,
        nm,
        sr_f,
        baseline.bw_v.clone(),
        baseline.bw_h.clone(),
        modal_rad,
        Some(fdn),
        fdn_modes.to_vec(),
    )
    .map_err(str::to_string)
}

fn build_model_from_guitar_body(
    body: &GuitarBody,
    baseline: &PassiveBodyBaseline,
    sr_f: f64,
) -> Result<ModalFdnBpttModel, String> {
    build_modal_fdn_model(body.fdn(), &body.fdn_modes, baseline, sr_f)
}

fn build_model_from_plucked_resonator(
    body: &PluckedResonator,
    baseline: &PassiveBodyBaseline,
    sr_f: f64,
) -> Result<ModalFdnBpttModel, String> {
    build_modal_fdn_model(body.fdn(), &body.fdn_modes, baseline, sr_f)
}

fn dispatch_midi_event(inst: &mut dyn Instrument, ev: MidiEvent) {
    match ev.kind {
        MidiEventKind::NoteOn { note, velocity } => {
            inst.note_on(note, f64::from(velocity) / 127.0);
        }
        MidiEventKind::NoteOff { note } => inst.note_off(note),
        MidiEventKind::Pedal { value } => inst.set_pedal(value),
        MidiEventKind::Expression { value } => inst.set_expression(value),
        MidiEventKind::PitchBend { semitones } => inst.set_pitch_bend(semitones),
        MidiEventKind::AllNotesOff => {
            for note in 0..128_u8 {
                inst.note_off(note);
            }
        }
    }
}

struct BowedBridgeCapture {
    model: ModalFdnBpttModel,
    baseline: PassiveBodyBaseline,
    base_bw_l: Vec<f64>,
    drive_v: Vec<f64>,
    drive_h: Vec<f64>,
    drive_l: Vec<f64>,
    aux_rad: Vec<f64>,
}

fn capture_bowed_bridge_drive(
    spec: &TargetSpec,
    sr: u32,
    events: &[MidiEvent],
    total_frames: usize,
    preset: Option<&PhysicalCalibrationPreset>,
) -> Result<Option<BowedBridgeCapture>, String> {
    let sr_f = f64::from(sr);
    let mut drive_v = vec![0.0_f64; total_frames];
    let mut drive_h = vec![0.0_f64; total_frames];
    let mut drive_l = vec![0.0_f64; total_frames];
    let mut aux_rad = vec![0.0_f64; total_frames];
    match spec.id {
        InstrumentId::ConcertViolin => {
            let mut v = ConcertViolin::new(sr_f)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut v, p)?;
            }
            v.prepare(sr_f, 128)?;
            v.reset();
            let baseline = v.body_bptt_baseline()?;
            let base_bw_l = v.corpus().bridge_long_admittance().to_vec();
            let model = build_model_from_bowed_corpus(v.corpus(), &baseline, sr_f)?;
            let mut ev_idx = 0_usize;
            for f in 0..total_frames {
                while ev_idx < events.len()
                    && ((events[ev_idx].seconds * sr_f).round() as usize) <= f
                {
                    dispatch_midi_event(&mut v, events[ev_idx]);
                    ev_idx += 1;
                }
                let (_, (dv, dh, dl)) = v.step_frame_with_bridge_drive_3ch();
                drive_v[f] = dv;
                drive_h[f] = dh;
                drive_l[f] = dl;
                aux_rad[f] = v.last_cavity_rad();
            }
            Ok(Some(BowedBridgeCapture {
                model,
                baseline,
                base_bw_l,
                drive_v,
                drive_h,
                drive_l,
                aux_rad,
            }))
        }
        InstrumentId::BowedCello => {
            let mut c = BowedCello::new(sr_f)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut c, p)?;
            }
            c.prepare(sr_f, 128)?;
            c.reset();
            let baseline = c.body_bptt_baseline()?;
            let base_bw_l = c.corpus().bridge_long_admittance().to_vec();
            let model = build_model_from_bowed_corpus(c.corpus(), &baseline, sr_f)?;
            let mut ev_idx = 0_usize;
            for f in 0..total_frames {
                while ev_idx < events.len()
                    && ((events[ev_idx].seconds * sr_f).round() as usize) <= f
                {
                    dispatch_midi_event(&mut c, events[ev_idx]);
                    ev_idx += 1;
                }
                let (_, (dv, dh, dl)) = c.step_frame_with_bridge_drive_3ch();
                drive_v[f] = dv;
                drive_h[f] = dh;
                drive_l[f] = dl;
                aux_rad[f] = c.last_cavity_rad();
            }
            Ok(Some(BowedBridgeCapture {
                model,
                baseline,
                base_bw_l,
                drive_v,
                drive_h,
                drive_l,
                aux_rad,
            }))
        }
        InstrumentId::ClassicalGuitar => {
            let mut g = ClassicalGuitar::new(sr_f)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut g, p)?;
            }
            g.prepare(sr_f, 128)?;
            g.reset();
            let baseline = g.body_bptt_baseline()?;
            let model = build_model_from_guitar_body(g.body(), &baseline, sr_f)?;
            let mut ev_idx = 0_usize;
            for f in 0..total_frames {
                while ev_idx < events.len()
                    && ((events[ev_idx].seconds * sr_f).round() as usize) <= f
                {
                    dispatch_midi_event(&mut g, events[ev_idx]);
                    ev_idx += 1;
                }
                let (_, (dv, dh)) = g.step_frame_with_bridge_drive();
                drive_v[f] = dv;
                drive_h[f] = dh;
            }
            Ok(Some(BowedBridgeCapture {
                model,
                baseline,
                base_bw_l: Vec::new(),
                drive_v,
                drive_h,
                drive_l: Vec::new(),
                aux_rad: Vec::new(),
            }))
        }
        InstrumentId::Guzheng => {
            let mut gz = Guzheng::new(sr_f)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut gz, p)?;
            }
            gz.prepare(sr_f, 128)?;
            gz.reset();
            let baseline = gz.body_bptt_baseline()?;
            let model = build_model_from_plucked_resonator(gz.body(), &baseline, sr_f)?;
            let mut ev_idx = 0_usize;
            for f in 0..total_frames {
                while ev_idx < events.len()
                    && ((events[ev_idx].seconds * sr_f).round() as usize) <= f
                {
                    dispatch_midi_event(&mut gz, events[ev_idx]);
                    ev_idx += 1;
                }
                let (_, (dv, dh)) = gz.step_frame_with_bridge_drive();
                drive_v[f] = dv;
                drive_h[f] = dh;
                aux_rad[f] = gz.last_cavity_rad();
            }
            Ok(Some(BowedBridgeCapture {
                model,
                baseline,
                base_bw_l: Vec::new(),
                drive_v,
                drive_h,
                drive_l: Vec::new(),
                aux_rad,
            }))
        }
        InstrumentId::Pipa => {
            let mut pp = Pipa::new(sr_f)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut pp, p)?;
            }
            pp.prepare(sr_f, 128)?;
            pp.reset();
            let baseline = pp.body_bptt_baseline()?;
            let model = build_model_from_plucked_resonator(pp.body(), &baseline, sr_f)?;
            let mut ev_idx = 0_usize;
            for f in 0..total_frames {
                while ev_idx < events.len()
                    && ((events[ev_idx].seconds * sr_f).round() as usize) <= f
                {
                    dispatch_midi_event(&mut pp, events[ev_idx]);
                    ev_idx += 1;
                }
                let (_, (dv, dh)) = pp.step_frame_with_bridge_drive();
                drive_v[f] = dv;
                drive_h[f] = dh;
            }
            Ok(Some(BowedBridgeCapture {
                model,
                baseline,
                base_bw_l: Vec::new(),
                drive_v,
                drive_h,
                drive_l: Vec::new(),
                aux_rad: Vec::new(),
            }))
        }
        _ => Ok(None),
    }
}

fn extract_chordophone_gpu_tables(
    spec: &TargetSpec,
    sr: f64,
    preset: Option<&PhysicalCalibrationPreset>,
) -> Result<Option<ChordophoneGpuBodyTables>, String> {
    let apply = |inst: &mut dyn Instrument| -> Result<(), String> {
        if let Some(p) = preset {
            apply_preset_strict(spec, inst, p)?;
        }
        Ok(())
    };
    match spec.id {
        InstrumentId::ConcertViolin => {
            let mut v = ConcertViolin::new(sr)?;
            apply(&mut v)?;
            Ok(Some(v.gpu_body_tables()))
        }
        InstrumentId::BowedCello => {
            let mut c = BowedCello::new(sr)?;
            apply(&mut c)?;
            Ok(Some(c.gpu_body_tables()))
        }
        InstrumentId::Erhu => {
            let mut e = Erhu::new(sr)?;
            apply(&mut e)?;
            Ok(Some(e.gpu_body_tables()))
        }
        InstrumentId::ClassicalGuitar => {
            let mut g = ClassicalGuitar::new(sr)?;
            apply(&mut g)?;
            Ok(Some(g.gpu_body_tables()))
        }
        _ => Ok(None),
    }
}

fn record_snare_excitation_and_bundle(
    spec: &TargetSpec,
    sr: u32,
    preset: Option<&PhysicalCalibrationPreset>,
    events: &[MidiEvent],
    total_frames: usize,
) -> Result<(Vec<f64>, Vec<f64>, MembranophoneBpttBundle), String> {
    let sr_f = f64::from(sr);
    let mut snare = SnareDrum::new(sr_f)?;
    if let Some(p) = preset {
        apply_preset_strict(spec, &mut snare, p)?;
    }
    snare.prepare(sr_f, 128).map_err(str::to_string)?;
    snare.reset();
    let bundle = snare.bptt_body_bundle();

    let blk = 128_usize;
    let mut tmp_l = vec![0.0_f32; blk];
    let mut tmp_r = vec![0.0_f32; blk];
    let mut drive_v = vec![0.0_f64; total_frames];
    let mut drive_h = vec![0.0_f64; total_frames];
    let mut ev_idx = 0_usize;
    let mut offset = 0_usize;

    while offset < total_frames {
        while ev_idx < events.len() && ((events[ev_idx].seconds * sr_f).round() as usize) <= offset
        {
            dispatch_midi_event(&mut snare, events[ev_idx]);
            ev_idx += 1;
        }
        let next_ev = events
            .get(ev_idx)
            .map_or(total_frames, |e| (e.seconds * sr_f).round() as usize);
        let end = (offset + blk)
            .min(total_frames)
            .min(next_ev.max(offset + 1));
        let n = end - offset;
        snare.process_block_with_excitation_tap(
            &mut tmp_l[..n],
            &mut tmp_r[..n],
            &mut drive_v[offset..end],
            &mut drive_h[offset..end],
        );
        offset = end;
    }
    // Convert physical force (N) to discrete impulse velocity step (N * s = kg*m/s) for ModalFdnBpttModel.
    let dt = 1.0 / sr_f;
    for v in &mut drive_v {
        *v *= dt;
    }
    Ok((drive_v, drive_h, bundle))
}

fn build_generic_modal_body(
    spec: &TargetSpec,
    n_modes: usize,
    sr: f64,
) -> Result<(ModalFdnBpttModel, PassiveBodyBaseline), String> {
    let nm = n_modes.max(32);
    let mut freqs = Vec::with_capacity(nm);
    let mut sigmas = Vec::with_capacity(nm);
    let mut bw_v = Vec::with_capacity(nm);
    let mut bw_h = Vec::with_capacity(nm);
    let mut rad_l = Vec::with_capacity(nm);
    let mut rad_r = Vec::with_capacity(nm);
    for m in 0..nm {
        let u = m as f64 / (nm - 1) as f64;
        let f = spec.body_f_min_hz * (spec.body_f_max_hz / spec.body_f_min_hz).powf(u);
        freqs.push(f);
        sigmas.push((6.0 + 0.015 * f).clamp(4.0, 2_500.0));
        let sgn = if m % 2 == 0 { 1.0 } else { -1.0 };
        bw_v.push(0.20 * sgn / (nm as f64).sqrt());
        bw_h.push(0.08 * (-sgn) / (nm as f64).sqrt());
        rad_l.push(0.35 * sgn / (nm as f64).sqrt());
        rad_r.push(0.35 * sgn / (nm as f64).sqrt());
    }
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; nm],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )?;
    let delays: Vec<f64> = (0..16).map(|c| (211 + 29 * c) as f64 / 48_000.0).collect();
    let mut fdn =
        UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &[0.45; 16], 0.0, sr, sr.max(96_000.0))?;
    for ch in 0..16 {
        fdn.set_port_angle(ch, 0.045);
    }
    let baseline = PassiveBodyBaseline::from_modal_and_fdn(
        &bank,
        nm,
        &bw_v,
        &bw_h,
        &rad_l,
        &rad_r,
        Some(&fdn),
    )?;
    let modal_rad = baseline.modal_rad_mono();
    let coupled: Vec<usize> = (0..16).map(|c| (c * nm) / 16).collect();
    let model = ModalFdnBpttModel::new(bank, nm, sr, bw_v, bw_h, modal_rad, Some(fdn), coupled)?;
    Ok((model, baseline))
}

fn find_active_window_start(signal: &[f64], win_len: usize) -> usize {
    if signal.len() <= win_len || win_len == 0 {
        return 0;
    }
    let step = (win_len / 4).max(1);
    let mut best_start = 0_usize;
    let mut best_e = -1.0_f64;
    let mut pos = 0_usize;
    while pos + win_len <= signal.len() {
        let e: f64 = signal[pos..pos + win_len].iter().map(|v| v * v).sum();
        if e > best_e {
            best_e = e;
            best_start = pos;
        }
        pos += step;
    }
    best_start
}

fn slice_audio(audio: &AudioBuffer, max_frames: usize) -> AudioBuffer {
    let n = audio.len().min(max_frames.max(1));
    AudioBuffer {
        sample_rate_hz: audio.sample_rate_hz,
        channels_original: audio.channels_original,
        left: audio.left[..n].to_vec(),
        right: audio.right[..n].to_vec(),
        mono: audio.mono[..n].to_vec(),
    }
}

fn resample_audio_buffer(src: &AudioBuffer, dst_sr: u32) -> AudioBuffer {
    let src_sr = src.sample_rate_hz;
    if dst_sr == 0 || dst_sr == src_sr || src.is_empty() {
        return src.clone();
    }
    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let dst_len = ((src.len() as f64) / ratio).round().max(1.0) as usize;
    let scale = ratio.max(1.0);
    let fc = 0.42 / scale;
    let half_taps = (16.0 * scale).ceil() as isize;
    let half_f = half_taps as f64;
    let src_len = src.len() as isize;
    let mut left = Vec::with_capacity(dst_len);
    let mut right = Vec::with_capacity(dst_len);
    let mut mono = Vec::with_capacity(dst_len);
    for i in 0..dst_len {
        let center = (i as f64) * ratio;
        let base = center.round() as isize;
        let k_lo = (base - half_taps).max(0);
        let k_hi = (base + half_taps).min(src_len - 1);
        let (mut acc_l, mut acc_r, mut w_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        for k in k_lo..=k_hi {
            let x = (k as f64) - center;
            if x.abs() >= half_f {
                continue;
            }
            let arg = 2.0 * fc * x;
            let sinc = if arg.abs() < 1e-12 {
                1.0
            } else {
                let px = PI * arg;
                px.sin() / px
            };
            let u = 0.5 * (1.0 + x / half_f);
            let win = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
            let w = sinc * win;
            let idx = k as usize;
            acc_l += w * src.left[idx];
            acc_r += w * src.right[idx];
            w_sum += w;
        }
        let inv = if w_sum.abs() > 1e-12 { 1.0 / w_sum } else { 0.0 };
        let l = acc_l * inv;
        let r = acc_r * inv;
        left.push(l);
        right.push(r);
        mono.push(0.5 * (l + r));
    }
    AudioBuffer {
        sample_rate_hz: dst_sr,
        channels_original: src.channels_original,
        left,
        right,
        mono,
    }
}

fn eval_native_loss(
    spec: &TargetSpec,
    sr: u32,
    preset: Option<&PhysicalCalibrationPreset>,
    master: &AudioBuffer,
    events: &[MidiEvent],
    cfg: &CalibrationConfig,
) -> Result<f64, String> {
    let mut inst = build_instrument(spec, f64::from(sr), preset)?;
    let rendered = render_instrument_events(inst.as_mut(), events, sr, master.len(), cfg.block_size)?;
    Ok(evaluate_objective_breakdown(master, events, &rendered.mono, cfg).total_loss)
}

fn run(cli: CliArgs) -> Result<(), String> {
    let spec = TARGETS
        .iter()
        .find(|t| t.name == cli.target_name)
        .ok_or_else(|| format!("unknown instrument target '{}'", cli.target_name))?;
    let repo_root = resolve_repo_root(cli.repo_root.as_deref())?;

    let bench_dir = match cli.bench_dir_override {
        Some(ref p) if p.is_absolute() => p.clone(),
        Some(ref p) => repo_root.join(p),
        None => repo_root.join(spec.bench_dir),
    };
    let master_wav_path = bench_dir.join("master.wav");
    let score_mid_path = bench_dir.join("score.mid");
    let master_full = load_wav(&master_wav_path)?;
    let events_full = parse_midi_events(&score_mid_path)?;
    let sr = master_full.sample_rate_hz;
    let sr_f = f64::from(sr);
    if cli.calib_sr != 0 && (cli.calib_sr < 16_000 || cli.calib_sr >= sr) {
        return Err(format!(
            "--calib-sr ({}) must be 0 (native) or in [16000, {})",
            cli.calib_sr, sr
        ));
    }

    let max_frames = if cli.max_seconds > 0.0 {
        ((cli.max_seconds * sr_f).round() as usize)
            .max(1)
            .min(master_full.len())
    } else {
        master_full.len()
    };
    let master = slice_audio(&master_full, max_frames);
    let max_t = master.duration_s();
    let events: Vec<_> = events_full
        .into_iter()
        .filter(|e| {
            if cli.max_seconds > 0.0 {
                e.seconds < max_t
            } else {
                e.seconds <= max_t
            }
        })
        .collect();

    let mut active_preset: Option<PhysicalCalibrationPreset> = if cli.use_defaults {
        None
    } else {
        let default_preset_path = match spec.id.descriptor().default_preset {
            DefaultPresetSpec::Physical(rel) => Some(repo_root.join(rel)),
            DefaultPresetSpec::None => None,
            other => {
                return Err(format!(
                    "instrument '{}' has non-physical default preset spec {other:?}; pass --init-preset or --defaults",
                    spec.id.slug()
                ));
            }
        };
        let path = cli.init_preset.clone().or(default_preset_path);
        if let Some(path) = path.filter(|p| p.exists()) {
            let txt = fs::read_to_string(&path)
                .map_err(|e| format!("failed reading preset {}: {e}", path.display()))?;
            Some(
                serde_json::from_str(&txt)
                    .map_err(|e| format!("failed parsing preset {}: {e}", path.display()))?,
            )
        } else {
            None
        }
    };

    // Validate initial instrument + warm preset up front (never panic inside worker threads).
    if let Err(err) = build_instrument(spec, sr_f, active_preset.as_ref()) {
        if cli.init_preset.is_none() && active_preset.is_some() {
            eprintln!(
                "[Stage-1 SI | {}] warning: default preset invalid ({err}); falling back to SI defaults (pass --init-preset to fail strictly)",
                spec.name
            );
            active_preset = None;
            build_instrument(spec, sr_f, None)?;
        } else {
            return Err(format!("invalid initial preset for '{}': {err}", spec.name));
        }
    }

    let mut s1_cfg = CalibrationConfig {
        generations: cli.generations,
        population_size: cli.population,
        polish_rounds: cli.polish_rounds,
        max_threads: cli.threads,
        seed: cli.seed,
        ..CalibrationConfig::default()
    };
    if let Some(sig) = cli.initial_sigma {
        s1_cfg.initial_sigma = sig.clamp(0.02, 0.50);
    }

    if cli.run_stage1 {
        let native_target = CalibrationTarget::from_audio_and_events(master.clone(), events.clone());
        let mut res = if cli.calib_sr > 0 {
            let coarse_sr = cli.calib_sr;
            let coarse_sr_f = f64::from(coarse_sr);
            build_instrument(spec, coarse_sr_f, active_preset.as_ref())?;
            let native_init_loss =
                eval_native_loss(spec, sr, active_preset.as_ref(), &master, &events, &s1_cfg)?;

            let t_coarse = Instant::now();
            let coarse_master = resample_audio_buffer(&master, coarse_sr);
            let coarse_target =
                CalibrationTarget::from_audio_and_events(coarse_master, events.clone());
            let coarse_cfg = CalibrationConfig {
                polish_rounds: 0,
                ..s1_cfg.clone()
            };
            let warm_coarse = active_preset.clone();
            println!(
                "[Stage-1 Coarse | {}] dur={:.2}s @ {}Hz (from {}Hz) | gen={} pop={} threads={}",
                spec.name,
                master.duration_s(),
                coarse_sr,
                sr,
                coarse_cfg.generations,
                coarse_cfg.population_size,
                coarse_cfg.max_threads
            );
            let coarse_res = PhysicalCalibrator::new(coarse_cfg).calibrate_boxed(
                spec.id.slug(),
                move || build_instrument(spec, coarse_sr_f, warm_coarse.as_ref()).expect("build instrument"),
                &coarse_target,
            )?;
            let coarse_s = t_coarse.elapsed().as_secs_f64();
            println!(
                "[Stage-1 Coarse | {}] done in {:.2}s | coarse loss {:.4} -> {:.4} ({} evals)",
                spec.name,
                coarse_s,
                coarse_res.initial_loss,
                coarse_res.final_loss,
                coarse_res.evaluations,
            );

            let t_polish = Instant::now();
            let native_coarse_loss =
                eval_native_loss(spec, sr, Some(&coarse_res.preset), &master, &events, &s1_cfg)?;
            let warm_native = if native_coarse_loss <= native_init_loss {
                Some(coarse_res.preset)
            } else {
                eprintln!(
                    "[Stage-1 Native | {}] coarse candidate regressed at {}Hz ({:.4} > {:.4}); polishing initial preset",
                    spec.name, sr, native_coarse_loss, native_init_loss
                );
                active_preset.clone()
            };
            let polish_cfg = CalibrationConfig {
                generations: 0,
                ..s1_cfg.clone()
            };
            println!(
                "[Stage-1 Polish | {}] native {}Hz | polish={} threads={}",
                spec.name, sr, polish_cfg.polish_rounds, polish_cfg.max_threads
            );
            let mut native_res = PhysicalCalibrator::new(polish_cfg).calibrate_boxed(
                spec.id.slug(),
                move || build_instrument(spec, sr_f, warm_native.as_ref()).expect("build instrument"),
                &native_target,
            )?;
            let polish_s = t_polish.elapsed().as_secs_f64();
            native_res.initial_loss = native_init_loss;
            native_res.evaluations += coarse_res.evaluations + 2;
            native_res.wall_time_s = coarse_s + polish_s;
            println!(
                "[Stage-1 Timing | {}] coarse={:.2}s ({}Hz) + native_polish={:.2}s ({}Hz) = {:.2}s",
                spec.name, coarse_s, coarse_sr, polish_s, sr, native_res.wall_time_s
            );
            native_res
        } else {
            let cal = PhysicalCalibrator::new(s1_cfg.clone());
            let warm = active_preset.clone();
            println!(
                "[Stage-1 SI | {}] dur={:.2}s @ {}Hz | gen={} pop={} polish={} threads={}",
                spec.name,
                master.duration_s(),
                sr,
                s1_cfg.generations,
                s1_cfg.population_size,
                s1_cfg.polish_rounds,
                s1_cfg.max_threads
            );
            cal.calibrate_boxed(
                spec.id.slug(),
                move || build_instrument(spec, sr_f, warm.as_ref()).expect("build instrument"),
                &native_target,
            )?
        };
        let optimizer_desc = if cli.calib_sr > 0 {
            format!(
                "calibrate:cma_es(gen={},pop={},polish={},sigma={:.3},seed={},max_s={:.2},calib_sr={})",
                s1_cfg.generations,
                s1_cfg.population_size,
                s1_cfg.polish_rounds,
                s1_cfg.initial_sigma,
                s1_cfg.seed,
                cli.max_seconds,
                cli.calib_sr
            )
        } else {
            format!(
                "calibrate:cma_es(gen={},pop={},polish={},sigma={:.3},seed={},max_s={:.2})",
                s1_cfg.generations,
                s1_cfg.population_size,
                s1_cfg.polish_rounds,
                s1_cfg.initial_sigma,
                s1_cfg.seed,
                cli.max_seconds
            )
        };
        let prov = build_calibration_provenance(
            optimizer_desc,
            &repo_root,
            &master_wav_path,
            &score_mid_path,
            res.initial_loss,
            res.final_loss,
            res.evaluations,
        )?;
        println!(
            "[Stage-1 SI | {}] D={} params | loss {:.4} -> {:.4} ({} evals, {:.2}s) | git={} sha256={}.. utc={}",
            spec.name,
            res.preset.params.len(),
            res.initial_loss,
            res.final_loss,
            res.evaluations,
            res.wall_time_s,
            prov.git_rev,
            &prov.dataset_sha256[..12.min(prov.dataset_sha256.len())],
            prov.timestamp_utc,
        );
        res.preset.calibration_provenance = Some(prov);
        if let Some(ref out_path) = cli.out_stage1 {
            res.save_preset_json(out_path)?;
            println!("[Stage-1 SI | {}] saved {}", spec.name, out_path.display());
        }
        active_preset = Some(res.preset);
    }

    // Evaluate full v3 perceptual objective breakdown (including 0..60 ms attack & f/f0 overtone loss).
    let mut inst = build_instrument(spec, sr_f, active_preset.as_ref())?;
    let rendered = render_instrument_events(inst.as_mut(), &events, sr, master.len(), 128)?;
    let brk = evaluate_objective_breakdown(&master, &events, &rendered.mono, &s1_cfg);
    println!(
        "[v3 Breakdown | {}] total={:.3} | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2} tex={:.2} att={:.2} ovt={:.2}",
        spec.name,
        brk.total_loss,
        brk.erb_mae_db,
        brk.octave10_mae_db,
        brk.stft_mae_db,
        brk.envelope_mae_db,
        brk.worst_1s_stft_penalty,
        brk.narrowband_comb_penalty,
        brk.dynamics_corr_penalty,
        brk.register_balance_penalty,
        brk.texture_hnr_penalty,
        brk.attack_transient_mae_db,
        brk.overtone_chime_mae_db,
    );

    if cli.run_stage2 {
        let bptt_frames = ((cli.bptt_seconds.max(0.10) * sr_f).round() as usize)
            .min(master.len())
            .min(rendered.len());

        let (
            model,
            baseline,
            base_bw_l,
            body_source,
            full_drive_v,
            full_drive_h,
            full_drive_l,
            full_aux_rad,
            drive_label,
        ) = if let Some(cap) = capture_bowed_bridge_drive(
            spec,
            sr,
            &events,
            master.len(),
            active_preset.as_ref(),
        )? {
            let (src_label, drv_label) = match spec.id {
                InstrumentId::Guzheng => ("live_plucked_resonator_128m", "real_bridge_vh+a0"),
                InstrumentId::Pipa => ("live_plucked_resonator_128m", "real_bridge_vh_sealed"),
                InstrumentId::ClassicalGuitar => ("live_guitar_body_128m", "real_bridge_vh"),
                _ => ("live_bowed_corpus_128m", "real_bridge_3ch_vh_long_rosin+a0"),
            };
            (
                cap.model,
                cap.baseline,
                Some(cap.base_bw_l),
                src_label,
                cap.drive_v,
                cap.drive_h,
                cap.drive_l,
                cap.aux_rad,
                drv_label,
            )
        } else if spec.name == "snare" {
            let (tap_v, tap_h, bundle) = record_snare_excitation_and_bundle(
                spec,
                sr,
                active_preset.as_ref(),
                &events,
                master.len(),
            )?;
            let (m, b) = ModalFdnBpttModel::from_membranophone_bptt_bundle(&bundle, sr_f)?;
            (
                m,
                b,
                None,
                "snare_membranophone_bptt_bundle",
                tap_v,
                tap_h,
                Vec::new(),
                Vec::new(),
                "genuine_stick_and_wire_tap",
            )
        } else if let Some(tbl) =
            extract_chordophone_gpu_tables(spec, sr_f, active_preset.as_ref())?
        {
            let (m, b) =
                ModalFdnBpttModel::from_chordophone_gpu_tables(&tbl, sr_f, cli.bptt_modes)?;
            let dh: Vec<f64> = rendered
                .left
                .iter()
                .zip(&rendered.right)
                .map(|(&l, &r)| 0.5 * (l - r))
                .collect();
            (
                m,
                b,
                None,
                "chordophone_gpu_tables",
                rendered.mono.clone(),
                dh,
                Vec::new(),
                Vec::new(),
                "proxy_rendered_mid_side",
            )
        } else {
            let (m, b) = build_generic_modal_body(spec, cli.bptt_modes, sr_f)?;
            let dh: Vec<f64> = rendered
                .left
                .iter()
                .zip(&rendered.right)
                .map(|(&l, &r)| 0.5 * (l - r))
                .collect();
            (
                m,
                b,
                None,
                "generic_modal_surrogate",
                rendered.mono.clone(),
                dh,
                Vec::new(),
                Vec::new(),
                "proxy_rendered_mid_side",
            )
        };

        let n_knots = cli.bptt_knots.unwrap_or(spec.default_bptt_knots).max(1);
        let n_parity = cli
            .bptt_parity_knots
            .unwrap_or(spec.default_bptt_parity_knots);
        let bounds = if matches!(spec.name, "violin" | "guitar" | "cello" | "guzheng" | "pipa") {
            // Anchor lower sigma and upper FDN gain bounds strictly outside the SI baseline
            // so identity initialization has zero saturated/dead-gradient modes or FDN channels.
            let min_base_sig = baseline
                .sigma_s_inv
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let max_base_gain = baseline
                .fdn_gain
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let (f_max_hz, sig_floor, max_adm_log, max_rad_log, fdn_phi_max, max_fdn_rad_log) =
                match spec.name {
                    "guitar" => (
                        10_000.0,
                        (0.65 * min_base_sig).clamp(4.0, 20.0),
                        0.08,
                        0.25,
                        0.70,
                        0.25,
                    ),
                    "guzheng" => (
                        13_000.0,
                        (0.65 * min_base_sig).clamp(4.0, 20.0),
                        0.45,
                        0.90,
                        0.24,
                        0.60,
                    ),
                    "pipa" => (
                        14_000.0,
                        (0.65 * min_base_sig).clamp(4.0, 20.0),
                        0.45,
                        0.90,
                        0.24,
                        0.60,
                    ),
                    "cello" => (
                        14_500.0,
                        (0.85 * min_base_sig).clamp(24.0, 38.0),
                        0.025,
                        0.24,
                        0.030,
                        0.25,
                    ),
                    _ => (
                        15_000.0,
                        (0.85 * min_base_sig).clamp(15.0, 34.0),
                        0.06,
                        0.28,
                        0.056,
                        0.25,
                    ),
                };
            PassiveBodyBpttBounds {
                f_min_hz: spec.body_f_min_hz,
                f_max_hz,
                // Keep closed-loop string Schur bridge mobility stable (`max_admittance_log`)
                // while allowing every mode across the body band and close-mic FDN channel
                // unsaturated gradients.
                sigma_min_s_inv: sig_floor,
                max_admittance_log: max_adm_log,
                max_rad_log,
                fdn_phi_min_rad: 1e-4,
                fdn_phi_max_rad: fdn_phi_max,
                fdn_gain_min: 0.05,
                fdn_gain_max: (max_base_gain + 0.05).clamp(0.88, 0.97),
                max_fdn_rad_log,
                ..PassiveBodyBpttBounds::default()
            }
        } else {
            PassiveBodyBpttBounds {
                f_min_hz: spec.body_f_min_hz,
                f_max_hz: spec.body_f_max_hz,
                ..PassiveBodyBpttBounds::default()
            }
        };
        let init_bptt =
            PassiveBodyBpttPreset::identity(spec.name, &baseline, n_knots, n_parity, bounds)?;

        let bptt_cfg = Stage2BpttConfig {
            steps: cli.bptt_steps,
            learning_rate: cli.bptt_lr,
            l2_reg: cli.bptt_l2,
            fft_sizes: if matches!(spec.name, "violin" | "cello") {
                vec![256, 512, 1024, 2048]
            } else {
                Stage2BpttConfig::default().fft_sizes
            },
            ..Stage2BpttConfig::default()
        };
        let mut s2 = Stage2BodyBpttCalibrator::new(model, baseline, bptt_cfg)?;
        if let Some(bw_l) = base_bw_l.filter(|v| !v.is_empty()) {
            s2 = s2.with_longitudinal_baseline(bw_l)?;
        }

        // Select multi-register training windows automatically on long bowed phrases (`>= 12 s`)
        // when `--bptt-start` is not pinned, spanning opening fast détaché, middle sustained
        // legato, and late high register so BPTT never overfits one register and starves another.
        let win_starts: Vec<usize> = if cli.bptt_start >= 0.0 {
            vec![
                ((cli.bptt_start * sr_f).round() as usize)
                    .min(master.len().saturating_sub(bptt_frames)),
            ]
        } else if matches!(spec.name, "violin" | "cello")
            && master.len() >= bptt_frames * 4
            && master.duration_s() >= 12.0
        {
            let total = master.len();
            let thirds = [
                (0_usize, (total * 20) / 100),
                ((total * 22) / 100, (total * 45) / 100),
                ((total * 66) / 100, (total * 92) / 100),
            ];
            thirds
                .iter()
                .filter_map(|&(a, b)| {
                    if b.saturating_sub(a) >= bptt_frames {
                        let rel = find_active_window_start(&full_drive_v[a..b], bptt_frames);
                        Some((a + rel).min(total.saturating_sub(bptt_frames)))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            vec![find_active_window_start(&full_drive_v, bptt_frames)]
        };

        let windows: Vec<Stage2BpttWindow<'_>> = win_starts
            .iter()
            .map(|&ws| {
                let we = ws + bptt_frames;
                Stage2BpttWindow {
                    drive_v: &full_drive_v[ws..we],
                    drive_h: &full_drive_h[ws..we],
                    drive_l: if full_drive_l.len() >= we {
                        &full_drive_l[ws..we]
                    } else {
                        &[]
                    },
                    aux_rad: if full_aux_rad.len() >= we {
                        &full_aux_rad[ws..we]
                    } else {
                        &[]
                    },
                    target: &master.mono[ws..we],
                }
            })
            .collect();

        if cli.verify_fd {
            let fd_frames = bptt_frames.min(1024);
            let w0 = windows[0];
            let fd_start = find_active_window_start(w0.drive_v, fd_frames);
            let fd_end = fd_start + fd_frames;
            let fd_rms = (w0.drive_v[fd_start..fd_end]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                / fd_frames.max(1) as f64)
                .sqrt();
            let fd_win = Stage2BpttWindow {
                drive_v: &w0.drive_v[fd_start..fd_end],
                drive_h: &w0.drive_h[fd_start..fd_end],
                drive_l: if w0.drive_l.len() >= fd_end {
                    &w0.drive_l[fd_start..fd_end]
                } else {
                    &[]
                },
                aux_rad: if w0.aux_rad.len() >= fd_end {
                    &w0.aux_rad[fd_start..fd_end]
                } else {
                    &[]
                },
                target: &w0.target[fd_start..fd_end],
            };
            let fd_rep =
                s2.verify_preset_central_fd_windows(&init_bptt, &[fd_win], 5e-5, 5e-5)?;
            println!(
                "[Stage-2 FD | {}] passed={} max_rel_err={:.3e} ({} groups, win=[{}..{}], drive_rms={:.3e})",
                spec.name,
                fd_rep.passed,
                fd_rep.max_rel_err,
                fd_rep.checks.len(),
                fd_start,
                fd_end,
                fd_rms,
            );
            if !fd_rep.passed {
                for c in &fd_rep.checks {
                    eprintln!(
                        "  [FD] {}[{}]: an={:.6e} fd={:.6e} rel={:.3e}",
                        c.group, c.index, c.analytical, c.central_fd, c.rel_err
                    );
                }
                return Err(format!(
                    "Stage-2 BPTT central-FD check failed: max_rel_err={:.3e}",
                    fd_rep.max_rel_err
                ));
            }
        }

        let win_desc: Vec<String> = win_starts
            .iter()
            .map(|&ws| {
                format!(
                    "[{:.2}..{:.2}s]",
                    ws as f64 / sr_f,
                    (ws + bptt_frames) as f64 / sr_f
                )
            })
            .collect();
        println!(
            "[Stage-2 BPTT | {}] src={} modes={} | D={} passive ops (knots={}, parity={}, fdn={}) | wins={} steps={} lr={} l2={:.1e} (drive={})",
            spec.name,
            body_source,
            s2.model.n_modes,
            init_bptt.param_count(),
            n_knots,
            n_parity,
            init_bptt.fdn_phi_logits.len(),
            win_desc.join("+"),
            cli.bptt_steps,
            cli.bptt_lr,
            cli.bptt_l2,
            drive_label,
        );
        let s2_res = s2.optimize_windows(&init_bptt, &windows)?;
        println!(
            "[Stage-2 BPTT | {}] surrogate loss {:.5} -> {:.5} ({:.2}s)",
            spec.name, s2_res.initial_loss, s2_res.final_loss, s2_res.wall_time_s
        );
        if spec.name == "violin" {
            let mut v_post = ConcertViolin::new(sr_f)?;
            if let Some(ref p) = active_preset {
                apply_preset_strict(spec, &mut v_post, p)?;
            }
            v_post.apply_body_bptt_preset(&s2_res.preset)?;
            let rendered_s2 = render_instrument_events(&mut v_post, &events, sr, master.len(), 128)?;
            let brk_s2 = evaluate_objective_breakdown(&master, &events, &rendered_s2.mono, &s1_cfg);
            println!(
                "[v2 Breakdown + Stage-2 BPTT | {}] total={:.3} (delta={:+.3}) | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2} tex={:.2}",
                spec.name,
                brk_s2.total_loss,
                brk_s2.total_loss - brk.total_loss,
                brk_s2.erb_mae_db,
                brk_s2.octave10_mae_db,
                brk_s2.stft_mae_db,
                brk_s2.envelope_mae_db,
                brk_s2.worst_1s_stft_penalty,
                brk_s2.narrowband_comb_penalty,
                brk_s2.dynamics_corr_penalty,
                brk_s2.register_balance_penalty,
                brk_s2.texture_hnr_penalty,
            );
        } else if spec.name == "cello" {
            let mut c_post = BowedCello::new(sr_f)?;
            if let Some(ref p) = active_preset {
                apply_preset_strict(spec, &mut c_post, p)?;
            }
            c_post.apply_body_bptt_preset(&s2_res.preset)?;
            let rendered_s2 = render_instrument_events(&mut c_post, &events, sr, master.len(), 128)?;
            let brk_s2 = evaluate_objective_breakdown(&master, &events, &rendered_s2.mono, &s1_cfg);
            println!(
                "[v2 Breakdown + Stage-2 BPTT | {}] total={:.3} (delta={:+.3}) | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2} tex={:.2}",
                spec.name,
                brk_s2.total_loss,
                brk_s2.total_loss - brk.total_loss,
                brk_s2.erb_mae_db,
                brk_s2.octave10_mae_db,
                brk_s2.stft_mae_db,
                brk_s2.envelope_mae_db,
                brk_s2.worst_1s_stft_penalty,
                brk_s2.narrowband_comb_penalty,
                brk_s2.dynamics_corr_penalty,
                brk_s2.register_balance_penalty,
                brk_s2.texture_hnr_penalty,
            );
        } else if spec.name == "snare" {
            let mut s_full = SnareDrum::new(sr_f)?;
            if let Some(ref p) = active_preset {
                apply_preset_strict(spec, &mut s_full, p)?;
            }
            s_full
                .apply_bptt_preset(Some(s2_res.preset.clone()))
                .map_err(str::to_string)?;
            let rendered_bptt =
                render_instrument_events(&mut s_full, &events, sr, master.len(), 128)?;
            let brk_bptt =
                evaluate_objective_breakdown(&master, &events, &rendered_bptt.mono, &s1_cfg);
            println!(
                "[v2 Breakdown + Stage-2 BPTT | {}] total={:.3} (delta={:+.3}) | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2}",
                spec.name,
                brk_bptt.total_loss,
                brk_bptt.total_loss - brk.total_loss,
                brk_bptt.erb_mae_db,
                brk_bptt.octave10_mae_db,
                brk_bptt.stft_mae_db,
                brk_bptt.envelope_mae_db,
                brk_bptt.worst_1s_stft_penalty,
                brk_bptt.narrowband_comb_penalty,
                brk_bptt.dynamics_corr_penalty,
                brk_bptt.register_balance_penalty,
            );
        } else if spec.name == "guitar" {
            let mut g_post = ClassicalGuitar::new(sr_f)?;
            if let Some(ref p) = active_preset {
                apply_preset_strict(spec, &mut g_post, p)?;
            }
            g_post.apply_body_bptt_preset(&s2_res.preset)?;
            let rendered_s2 = render_instrument_events(&mut g_post, &events, sr, master.len(), 128)?;
            let brk_s2 = evaluate_objective_breakdown(&master, &events, &rendered_s2.mono, &s1_cfg);
            println!(
                "[v2 Breakdown + Stage-2 BPTT | {}] total={:.3} (delta={:+.3}) | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2}",
                spec.name,
                brk_s2.total_loss,
                brk_s2.total_loss - brk.total_loss,
                brk_s2.erb_mae_db,
                brk_s2.octave10_mae_db,
                brk_s2.stft_mae_db,
                brk_s2.envelope_mae_db,
                brk_s2.worst_1s_stft_penalty,
                brk_s2.narrowband_comb_penalty,
                brk_s2.dynamics_corr_penalty,
                brk_s2.register_balance_penalty,
            );
        } else if spec.name == "guzheng" {
            let mut gz_post = Guzheng::new(sr_f)?;
            if let Some(ref p) = active_preset {
                apply_preset_strict(spec, &mut gz_post, p)?;
            }
            gz_post.apply_body_bptt_preset(&s2_res.preset)?;
            let rendered_s2 = render_instrument_events(&mut gz_post, &events, sr, master.len(), 128)?;
            let brk_s2 = evaluate_objective_breakdown(&master, &events, &rendered_s2.mono, &s1_cfg);
            println!(
                "[v3 Breakdown + Stage-2 BPTT | {}] total={:.3} (delta={:+.3}) | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2} tex={:.2} att={:.2} ovt={:.2}",
                spec.name,
                brk_s2.total_loss,
                brk_s2.total_loss - brk.total_loss,
                brk_s2.erb_mae_db,
                brk_s2.octave10_mae_db,
                brk_s2.stft_mae_db,
                brk_s2.envelope_mae_db,
                brk_s2.worst_1s_stft_penalty,
                brk_s2.narrowband_comb_penalty,
                brk_s2.dynamics_corr_penalty,
                brk_s2.register_balance_penalty,
                brk_s2.texture_hnr_penalty,
                brk_s2.attack_transient_mae_db,
                brk_s2.overtone_chime_mae_db,
            );
        } else if spec.name == "pipa" {
            let mut pp_post = Pipa::new(sr_f)?;
            if let Some(ref p) = active_preset {
                apply_preset_strict(spec, &mut pp_post, p)?;
            }
            pp_post.apply_body_bptt_preset(&s2_res.preset)?;
            let rendered_s2 = render_instrument_events(&mut pp_post, &events, sr, master.len(), 128)?;
            let brk_s2 = evaluate_objective_breakdown(&master, &events, &rendered_s2.mono, &s1_cfg);
            println!(
                "[v3 Breakdown + Stage-2 BPTT | {}] total={:.3} (delta={:+.3}) | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2} tex={:.2} att={:.2} ovt={:.2}",
                spec.name,
                brk_s2.total_loss,
                brk_s2.total_loss - brk.total_loss,
                brk_s2.erb_mae_db,
                brk_s2.octave10_mae_db,
                brk_s2.stft_mae_db,
                brk_s2.envelope_mae_db,
                brk_s2.worst_1s_stft_penalty,
                brk_s2.narrowband_comb_penalty,
                brk_s2.dynamics_corr_penalty,
                brk_s2.register_balance_penalty,
                brk_s2.texture_hnr_penalty,
                brk_s2.attack_transient_mae_db,
                brk_s2.overtone_chime_mae_db,
            );
        }
        if let Some(ref out_bptt) = cli.out_stage2 {
            let json = serde_json::to_string_pretty(&s2_res.preset)
                .map_err(|e| format!("serialize Stage-2 preset: {e}"))?;
            fs::write(out_bptt, json)
                .map_err(|e| format!("write {}: {e}", out_bptt.display()))?;
            println!("[Stage-2 BPTT | {}] saved {}", spec.name, out_bptt.display());
        }
    }

    Ok(())
}

fn main() {
    match parse_args().and_then(|opt| opt.map_or(Ok(()), run)) {
        Ok(()) => {}
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}
