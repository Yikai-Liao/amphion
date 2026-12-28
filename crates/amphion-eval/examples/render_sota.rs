//! Renders any calibrated Amphion SOTA instrument against its benchmark MIDI score
//! and loudness-matches the stereo output (scalar BS.1770-4 gain, `true_peak <= -0.6 dBTP`)
//! to `master.wav`.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{BowedCello, ClassicalGuitar, ConcertViolin, Erhu};
use amphion_core::instruments::idiophones::{BronzeGong, Marimba, apply_calibration_preset};
use amphion_core::instruments::membranophones::{SnareDrum, Timpani};
use amphion_core::instruments::{Instrument, PhysicalCalibrationPreset};
use amphion_eval::{
    load_wav, measure_levels, parse_midi_events, render_instrument_events, write_wav_f32,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

struct TargetSpec {
    name: &'static str,
    bench_dir: &'static str,
    out_wav: &'static str,
    preset_path: &'static str,
    bptt_preset_path: Option<&'static str>,
}

const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        name: "violin",
        bench_dir: "benchmarks/chordophones/violin",
        out_wav: "renders/amphion_violin_sota.wav",
        preset_path: "data/presets/violin_calibrated.json",
        bptt_preset_path: None,
    },
    TargetSpec {
        name: "cello",
        bench_dir: "benchmarks/chordophones/bowed_cello",
        out_wav: "renders/amphion_cello_sota.wav",
        preset_path: "data/presets/cello_calibrated.json",
        bptt_preset_path: None,
    },
    TargetSpec {
        name: "erhu",
        bench_dir: "benchmarks/chordophones/erhu",
        out_wav: "renders/amphion_erhu_sota.wav",
        preset_path: "data/presets/erhu_calibrated.json",
        bptt_preset_path: None,
    },
    TargetSpec {
        name: "guitar",
        bench_dir: "benchmarks/chordophones/classical_guitar",
        out_wav: "renders/amphion_guitar_sota.wav",
        preset_path: "data/presets/guitar_calibrated.json",
        bptt_preset_path: None,
    },
    TargetSpec {
        name: "snare",
        bench_dir: "benchmarks/membranophones/snare_drum",
        out_wav: "renders/amphion_snare_sota.wav",
        preset_path: "data/presets/snare_calibrated.json",
        bptt_preset_path: Some("data/presets/snare_bptt.json"),
    },
    TargetSpec {
        name: "timpani",
        bench_dir: "benchmarks/membranophones/timpani",
        out_wav: "renders/amphion_timpani_sota.wav",
        preset_path: "data/presets/timpani_calibrated.json",
        bptt_preset_path: None,
    },
    TargetSpec {
        name: "marimba",
        bench_dir: "benchmarks/idiophones/marimba",
        out_wav: "renders/amphion_marimba_sota.wav",
        preset_path: "data/presets/marimba_calibrated.json",
        bptt_preset_path: None,
    },
    TargetSpec {
        name: "gong",
        bench_dir: "benchmarks/idiophones/bronze_gong",
        out_wav: "renders/amphion_gong_sota.wav",
        preset_path: "data/presets/gong_calibrated.json",
        bptt_preset_path: None,
    },
];

fn build_instrument(
    spec: &TargetSpec,
    repo_root: &Path,
    sr: f64,
    skip_preset: bool,
    skip_bptt: bool,
) -> Result<Box<dyn Instrument>, String> {
    let apply_si = |inst: &mut dyn Instrument| -> Result<(), String> {
        if !skip_preset {
            let preset_txt = fs::read_to_string(repo_root.join(spec.preset_path))
                .map_err(|e| format!("read preset {}: {e}", spec.preset_path))?;
            let preset: PhysicalCalibrationPreset = serde_json::from_str(&preset_txt)
                .map_err(|e| format!("parse preset {}: {e}", spec.preset_path))?;
            apply_calibration_preset(inst, &preset)?;
        }
        Ok(())
    };
    match spec.name {
        "violin" => {
            let mut inst = ConcertViolin::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        "cello" => {
            let mut inst = BowedCello::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        "erhu" => {
            let mut inst = Erhu::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        "guitar" => {
            let mut inst = ClassicalGuitar::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        "snare" => {
            let mut inst = SnareDrum::new(sr)?;
            apply_si(&mut inst)?;
            if !skip_preset
                && !skip_bptt
                && let Some(bptt_rel) = spec.bptt_preset_path
            {
                let bptt_path = repo_root.join(bptt_rel);
                if bptt_path.exists() {
                    inst.load_bptt_preset_file(&bptt_path)
                        .map_err(|e| format!("load BPTT preset {}: {e}", bptt_path.display()))?;
                }
            }
            Ok(Box::new(inst))
        }
        "timpani" => {
            let mut inst = Timpani::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        "marimba" => {
            let mut inst = Marimba::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        "gong" => {
            let mut inst = BronzeGong::new(sr)?;
            apply_si(&mut inst)?;
            Ok(Box::new(inst))
        }
        other => Err(format!("unknown instrument '{other}'")),
    }
}

fn render_one(
    spec: &TargetSpec,
    repo_root: &Path,
    skip_preset: bool,
    skip_bptt: bool,
    pure_dry: bool,
) -> Result<(), String> {
    let bench = repo_root.join(spec.bench_dir);
    let master = load_wav(&bench.join("master.wav"))?;
    let events = parse_midi_events(&bench.join("score.mid"))?;
    let sr = master.sample_rate_hz;
    let frames = master.len();

    let mut inst = build_instrument(spec, repo_root, f64::from(sr), skip_preset, skip_bptt)?;
    if pure_dry {
        let macros = MacroParams {
            body_mic_distance: 0.0,
            ..MacroParams::default()
        };
        inst.set_macros(&macros);
    }

    let raw = render_instrument_events(inst.as_mut(), &events, sr, frames, 128)?;
    if env::var("AMPHION_DEBUG").is_ok() {
        let led = inst.energy_ledger();
        eprintln!(
            "[debug {}] end ledger: linear={:.3e} nl={:.3e} wave={:.3e}",
            spec.name, led.linear_j, led.nonlinear_j, led.wave_j
        );
    }
    let ref_lvl = measure_levels(&master);
    let raw_lvl = measure_levels(&raw);

    let gain_db = match (raw_lvl.integrated_lufs, ref_lvl.integrated_lufs) {
        (Some(cl), Some(rl)) => rl - cl,
        _ => ref_lvl.rms_dbfs - raw_lvl.rms_dbfs,
    };
    let max_peak_gain_db = -0.60 - raw_lvl.true_peak_dbtp;
    let applied_db = gain_db.min(max_peak_gain_db);
    let scaled = raw.scaled(10.0_f64.powf(applied_db / 20.0));
    let out_lvl = measure_levels(&scaled);

    let out_rel = if pure_dry {
        spec.out_wav.replace(".wav", "_dry.wav")
    } else {
        spec.out_wav.to_string()
    };
    let out_path = bench.join(out_rel);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let left: Vec<f32> = scaled.left.iter().map(|&v| v as f32).collect();
    let right: Vec<f32> = scaled.right.iter().map(|&v| v as f32).collect();
    write_wav_f32(&out_path, &left, &right, sr)?;

    println!(
        "[{}] wrote {} ({:.2}s @ {}Hz) | raw={:.2} LUFS (tp={:.2}) -> out={:.2} LUFS (ref={:.2}, tp={:.2} dBTP, gain={:+.2} dB)",
        spec.name,
        out_path.display(),
        scaled.duration_s(),
        sr,
        raw_lvl.integrated_lufs.unwrap_or(raw_lvl.rms_dbfs),
        raw_lvl.true_peak_dbtp,
        out_lvl.integrated_lufs.unwrap_or(out_lvl.rms_dbfs),
        ref_lvl.integrated_lufs.unwrap_or(ref_lvl.rms_dbfs),
        out_lvl.true_peak_dbtp,
        applied_db,
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let skip_preset = args.iter().any(|a| a == "--defaults");
    let skip_bptt = args.iter().any(|a| a == "--no-bptt");
    let pure_dry = args.iter().any(|a| a == "--dry");
    let names: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with("--"))
        .map(String::as_str)
        .collect();
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();

    let selected: Vec<&TargetSpec> = if names.is_empty() {
        TARGETS.iter().collect()
    } else {
        names
            .iter()
            .map(|n| {
                TARGETS
                    .iter()
                    .find(|t| t.name == *n)
                    .unwrap_or_else(|| panic!("unknown target '{n}'"))
            })
            .collect()
    };

    for spec in selected {
        if let Err(err) = render_one(spec, &repo_root, skip_preset, skip_bptt, pure_dry) {
            eprintln!("error rendering {}: {err}", spec.name);
            std::process::exit(1);
        }
    }
}
