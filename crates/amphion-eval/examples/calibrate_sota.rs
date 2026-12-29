//! Unified Stage-1 SI (CMA-ES with v2 anti-overfitting perceptual penalties) +
//! Stage-2 model-driven passive vibroacoustic BPTT (`PassiveBodyBpttPreset`) CLI.
//!
//! Respects host workstation resource safety by defaulting worker parallelism to
//! `clamp(RAYON_NUM_THREADS or available_parallelism() - 1, 1, 3)` unless
//! explicitly overridden via `--threads`.
//!
//! Examples:
//!   cargo run --release -p amphion-eval --example calibrate_sota -- \
//!       violin --generations 12 --bptt-steps 40 --verify-fd --threads 2
//!   cargo run --release -p amphion-eval --example calibrate_sota -- \
//!       snare --stage1-only --generations 20 --out /tmp/snare_s1.json

#![forbid(unsafe_code)]

use amphion_core::instruments::chordophones::{
    BowedCello, ChordophoneGpuBodyTables, ClassicalGuitar, ConcertViolin, Erhu,
};
use amphion_core::instruments::chordophones::bowed::BowedCorpus;
use amphion_core::instruments::chordophones::guitar::GuitarBody;
use amphion_core::instruments::idiophones::{BronzeGong, Marimba, apply_calibration_preset};
use amphion_core::instruments::{CalibrationProvenance, Instrument, PhysicalCalibrationPreset};
use amphion_core::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, UnitaryFdnBank,
};
use amphion_eval::calibrator::bptt_modal::Stage2BpttWindow;
use amphion_eval::{
    AudioBuffer, CalibrationConfig, CalibrationTarget, MidiEvent, MidiEventKind, ModalFdnBpttModel,
    PassiveBodyBaseline, PassiveBodyBpttBounds, PassiveBodyBpttPreset, PhysicalCalibrator,
    Stage2BodyBpttCalibrator, Stage2BpttConfig, evaluate_objective_breakdown, load_wav,
    parse_midi_events, render_instrument_events,
};
use amphion_core::instruments::membranophones::{MembranophoneBpttBundle, SnareDrum, Timpani};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

struct TargetSpec {
    name: &'static str,
    bench_dir: &'static str,
    preset_path: &'static str,
    default_bptt_knots: usize,
    default_bptt_parity_knots: usize,
    body_f_min_hz: f64,
    body_f_max_hz: f64,
}

const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        name: "violin",
        bench_dir: "benchmarks/chordophones/violin",
        preset_path: "data/presets/violin_calibrated.json",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 180.0,
        body_f_max_hz: 14_000.0,
    },
    TargetSpec {
        name: "cello",
        bench_dir: "benchmarks/chordophones/bowed_cello",
        preset_path: "data/presets/cello_calibrated.json",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 60.0,
        body_f_max_hz: 14_500.0,
    },
    TargetSpec {
        name: "erhu",
        bench_dir: "benchmarks/chordophones/erhu",
        preset_path: "data/presets/erhu_calibrated.json",
        default_bptt_knots: 16,
        default_bptt_parity_knots: 8,
        body_f_min_hz: 240.0,
        body_f_max_hz: 12_000.0,
    },
    TargetSpec {
        name: "guitar",
        bench_dir: "benchmarks/chordophones/classical_guitar",
        preset_path: "data/presets/guitar_calibrated.json",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 12,
        body_f_min_hz: 80.0,
        body_f_max_hz: 12_000.0,
    },
    TargetSpec {
        name: "snare",
        bench_dir: "benchmarks/membranophones/snare_drum",
        preset_path: "data/presets/snare_calibrated.json",
        default_bptt_knots: 24,
        default_bptt_parity_knots: 8,
        body_f_min_hz: 120.0,
        body_f_max_hz: 14_000.0,
    },
    TargetSpec {
        name: "timpani",
        bench_dir: "benchmarks/membranophones/timpani",
        preset_path: "data/presets/timpani_calibrated.json",
        default_bptt_knots: 16,
        default_bptt_parity_knots: 6,
        body_f_min_hz: 55.0,
        body_f_max_hz: 6_000.0,
    },
    TargetSpec {
        name: "marimba",
        bench_dir: "benchmarks/idiophones/marimba",
        preset_path: "data/presets/marimba_calibrated.json",
        default_bptt_knots: 16,
        default_bptt_parity_knots: 6,
        body_f_min_hz: 65.0,
        body_f_max_hz: 10_000.0,
    },
    TargetSpec {
        name: "gong",
        bench_dir: "benchmarks/idiophones/bronze_gong",
        preset_path: "data/presets/gong_calibrated.json",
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
    threads: usize,
    seed: u64,
    use_defaults: bool,
    repo_root: Option<PathBuf>,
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
    "Usage: calibrate_sota <instrument> [--repo-root PATH] [--stage1-only|--stage2-only|--both] \
     [--generations N] [--population N] [--polish N] [--sigma F] [--bptt-steps N] [--bptt-lr F] \
     [--bptt-knots N] [--bptt-parity-knots N] [--bptt-modes N] [--bptt-seconds F] \
     [--bptt-start F] [--bptt-l2 F] \
     [--verify-fd] [--max-seconds F] [--threads N] [--seed N] [--defaults] \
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
    let mut threads = default_safe_threads();
    let mut seed = 2026_1225_u64;
    let mut use_defaults = false;
    let mut repo_root = None;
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
        threads,
        seed,
        use_defaults,
        repo_root,
        init_preset,
        out_stage1,
        out_stage2,
    }))
}

fn build_instrument(
    name: &str,
    sr: f64,
    warm_preset: Option<&PhysicalCalibrationPreset>,
) -> Result<Box<dyn Instrument>, String> {
    let mut inst: Box<dyn Instrument> = match name {
        "violin" => Box::new(ConcertViolin::new(sr)?),
        "cello" => Box::new(BowedCello::new(sr)?),
        "erhu" => Box::new(Erhu::new(sr)?),
        "guitar" => Box::new(ClassicalGuitar::new(sr)?),
        "snare" => Box::new(SnareDrum::new(sr)?),
        "timpani" => Box::new(Timpani::new(sr)?),
        "marimba" => Box::new(Marimba::new(sr)?),
        "gong" => Box::new(BronzeGong::new(sr)?),
        other => return Err(format!("unknown instrument '{other}'")),
    };
    if let Some(p) = warm_preset {
        apply_calibration_preset(inst.as_mut(), p)?;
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

fn build_model_from_guitar_body(
    body: &GuitarBody,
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
    let src_fdn = body.fdn();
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
    let coupled_modes = body.fdn_modes.to_vec();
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
    .map_err(str::to_string)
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
    name: &str,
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
    match name {
        "violin" => {
            let mut v = ConcertViolin::new(sr_f)?;
            if let Some(p) = preset {
                apply_calibration_preset(&mut v, p)?;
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
        "cello" => {
            let mut c = BowedCello::new(sr_f)?;
            if let Some(p) = preset {
                apply_calibration_preset(&mut c, p)?;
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
        "guitar" => {
            let mut g = ClassicalGuitar::new(sr_f)?;
            if let Some(p) = preset {
                apply_calibration_preset(&mut g, p)?;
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
        _ => Ok(None),
    }
}

fn extract_chordophone_gpu_tables(
    name: &str,
    sr: f64,
    preset: Option<&PhysicalCalibrationPreset>,
) -> Result<Option<ChordophoneGpuBodyTables>, String> {
    let apply = |inst: &mut dyn Instrument| -> Result<(), String> {
        if let Some(p) = preset {
            apply_calibration_preset(inst, p)?;
        }
        Ok(())
    };
    match name {
        "violin" => {
            let mut v = ConcertViolin::new(sr)?;
            apply(&mut v)?;
            Ok(Some(v.gpu_body_tables()))
        }
        "cello" => {
            let mut c = BowedCello::new(sr)?;
            apply(&mut c)?;
            Ok(Some(c.gpu_body_tables()))
        }
        "erhu" => {
            let mut e = Erhu::new(sr)?;
            apply(&mut e)?;
            Ok(Some(e.gpu_body_tables()))
        }
        "guitar" => {
            let mut g = ClassicalGuitar::new(sr)?;
            apply(&mut g)?;
            Ok(Some(g.gpu_body_tables()))
        }
        _ => Ok(None),
    }
}

fn record_snare_excitation_and_bundle(
    sr: u32,
    preset: Option<&PhysicalCalibrationPreset>,
    events: &[MidiEvent],
    total_frames: usize,
) -> Result<(Vec<f64>, Vec<f64>, MembranophoneBpttBundle), String> {
    let sr_f = f64::from(sr);
    let mut snare = SnareDrum::new(sr_f)?;
    if let Some(p) = preset {
        apply_calibration_preset(&mut snare, p)?;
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

fn current_git_rev(repo_root: &Path) -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .current_dir(repo_root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn current_utc_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    // Howard Hinnant's civil_from_days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (cross-platform, zero external deps).
fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let data = fs::read(path)
        .map_err(|e| format!("failed to read '{}' for sha256: {e}", path.display()))?;
    Ok(sha256_bytes_hex(&data))
}

fn sha256_bytes_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1,
        0x923f_82a4, 0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
        0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786,
        0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147,
        0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
        0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a,
        0x5b9c_ca4f, 0x682e_6ff3, 0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
        0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    let mut data = input.to_vec();
    let bit_len = (data.len() as u64) * 8;
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    for chunk in data.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn run(cli: CliArgs) -> Result<(), String> {
    let spec = TARGETS
        .iter()
        .find(|t| t.name == cli.target_name)
        .ok_or_else(|| format!("unknown instrument target '{}'", cli.target_name))?;
    let repo_root = resolve_repo_root(cli.repo_root.as_deref())?;

    let bench_dir = repo_root.join(spec.bench_dir);
    let master_full = load_wav(&bench_dir.join("master.wav"))?;
    let events_full = parse_midi_events(&bench_dir.join("score.mid"))?;
    let sr = master_full.sample_rate_hz;
    let sr_f = f64::from(sr);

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
        let path = cli
            .init_preset
            .clone()
            .unwrap_or_else(|| repo_root.join(spec.preset_path));
        if path.exists() {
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
    if let Err(err) = build_instrument(spec.name, sr_f, active_preset.as_ref()) {
        if cli.init_preset.is_none() && active_preset.is_some() {
            eprintln!(
                "[Stage-1 SI | {}] warning: default preset invalid ({err}); falling back to SI defaults (pass --init-preset to fail strictly)",
                spec.name
            );
            active_preset = None;
            build_instrument(spec.name, sr_f, None)?;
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
        let target = CalibrationTarget::from_audio_and_events(master.clone(), events.clone());
        let cal = PhysicalCalibrator::new(s1_cfg.clone());
        let name = spec.name;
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
        let mut res = cal.calibrate_boxed(
            spec.name,
            move || build_instrument(name, sr_f, warm.as_ref()).expect("build instrument"),
            &target,
        )?;
        res.preset.calibration_provenance = Some(CalibrationProvenance {
            optimizer: format!(
                "cma_es_gen{}_pop{}_polish{}",
                s1_cfg.generations, s1_cfg.population_size, s1_cfg.polish_rounds
            ),
            git_rev: current_git_rev(&repo_root),
            dataset_sha256: sha256_file_hex(&bench_dir.join("master.wav"))?,
            loss_before: res.initial_loss,
            loss_after: res.final_loss,
            evaluations: res.evaluations,
            timestamp_utc: current_utc_rfc3339(),
        });
        println!(
            "[Stage-1 SI | {}] D={} params | loss {:.4} -> {:.4} ({} evals, {:.2}s)",
            spec.name,
            res.preset.params.len(),
            res.initial_loss,
            res.final_loss,
            res.evaluations,
            res.wall_time_s
        );
        if let Some(ref out_path) = cli.out_stage1 {
            res.save_preset_json(out_path)?;
            println!("[Stage-1 SI | {}] saved {}", spec.name, out_path.display());
        }
        active_preset = Some(res.preset);
    }

    // Evaluate full v2 perceptual objective breakdown after Stage-1.
    let mut inst = build_instrument(spec.name, sr_f, active_preset.as_ref())?;
    let rendered = render_instrument_events(inst.as_mut(), &events, sr, master.len(), 128)?;
    let brk = evaluate_objective_breakdown(&master, &events, &rendered.mono, &s1_cfg);
    println!(
        "[v2 Breakdown | {}] total={:.3} | erb={:.2} oct10={:.2} stft={:.2} env={:.2} | w1s={:.2} comb={:.2} dyn={:.2} reg={:.2} tex={:.2}",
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
            spec.name,
            sr,
            &events,
            master.len(),
            active_preset.as_ref(),
        )? {
            (
                cap.model,
                cap.baseline,
                Some(cap.base_bw_l),
                "live_bowed_corpus_128m",
                cap.drive_v,
                cap.drive_h,
                cap.drive_l,
                cap.aux_rad,
                "real_bridge_3ch_vh_long_rosin+a0",
            )
        } else if spec.name == "snare" {
            let (tap_v, tap_h, bundle) = record_snare_excitation_and_bundle(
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
            extract_chordophone_gpu_tables(spec.name, sr_f, active_preset.as_ref())?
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
        let bounds = if matches!(spec.name, "violin" | "guitar" | "cello") {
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
            let (f_max_hz, sig_floor, max_adm_log, max_rad_log, fdn_phi_max) = match spec.name {
                "guitar" => (
                    10_000.0,
                    (0.65 * min_base_sig).clamp(4.0, 20.0),
                    0.08,
                    0.25,
                    0.70,
                ),
                "cello" => (
                    14_500.0,
                    (0.85 * min_base_sig).clamp(24.0, 38.0),
                    0.025,
                    0.24,
                    0.030,
                ),
                _ => (
                    15_000.0,
                    (0.85 * min_base_sig).clamp(15.0, 34.0),
                    0.06,
                    0.28,
                    0.056,
                ),
            };
            PassiveBodyBpttBounds {
                f_min_hz: spec.body_f_min_hz,
                f_max_hz,
                // Keep closed-loop bowed-string Schur bridge mobility stable (`max_admittance_log`)
                // while allowing every mode across the corpus band (including rosin air) and
                // close-mic FDN channel unsaturated gradients.
                sigma_min_s_inv: sig_floor,
                max_admittance_log: max_adm_log,
                max_rad_log,
                fdn_phi_min_rad: 1e-4,
                fdn_phi_max_rad: fdn_phi_max,
                fdn_gain_min: 0.05,
                fdn_gain_max: (max_base_gain + 0.05).clamp(0.88, 0.97),
                max_fdn_rad_log: 0.25,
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
                apply_calibration_preset(&mut v_post, p)?;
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
                apply_calibration_preset(&mut c_post, p)?;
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
                apply_calibration_preset(&mut s_full, p)?;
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
                apply_calibration_preset(&mut g_post, p)?;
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
