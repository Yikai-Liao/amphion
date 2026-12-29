//! Renders any calibrated Amphion SOTA instrument against its benchmark MIDI score
//! and loudness-matches the stereo output (scalar BS.1770-4 gain, `true_peak <= -0.6 dBTP`)
//! to `master.wav`.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{BowedCello, ClassicalGuitar, ConcertViolin, Erhu};
use amphion_core::instruments::idiophones::{BronzeGong, Marimba, apply_calibration_preset};
use amphion_core::instruments::membranophones::{SnareDrum, Timpani};
use amphion_core::instruments::{Instrument, PassiveBodyBpttPreset, PhysicalCalibrationPreset};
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
        bptt_preset_path: Some("data/presets/violin_bptt.json"),
    },
    TargetSpec {
        name: "cello",
        bench_dir: "benchmarks/chordophones/bowed_cello",
        out_wav: "renders/amphion_cello_sota.wav",
        preset_path: "data/presets/cello_calibrated.json",
        bptt_preset_path: Some("data/presets/cello_bptt.json"),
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
        bptt_preset_path: Some("data/presets/guitar_bptt.json"),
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
    name: &str,
    sr: f64,
    preset: Option<&PhysicalCalibrationPreset>,
    bptt: Option<&PassiveBodyBpttPreset>,
) -> Result<Box<dyn Instrument>, String> {
    let mut inst: Box<dyn Instrument> = match name {
        "violin" => {
            let mut v = if let Some(p) = preset {
                ConcertViolin::from_presets(sr, p, bptt)?
            } else {
                let mut v = ConcertViolin::new(sr)?;
                if let Some(bp) = bptt {
                    v.apply_body_bptt_preset(bp)?;
                }
                v
            };
            let _ = &mut v;
            return Ok(Box::new(v));
        }
        "cello" => {
            let c = if let Some(p) = preset {
                BowedCello::from_presets(sr, p, bptt)?
            } else {
                let mut c = BowedCello::new(sr)?;
                if let Some(bp) = bptt {
                    c.apply_body_bptt_preset(bp)?;
                }
                c
            };
            return Ok(Box::new(c));
        }
        "erhu" => Box::new(Erhu::new(sr)?),
        "guitar" => {
            let g = if let Some(p) = preset {
                ClassicalGuitar::from_presets(sr, p, bptt)?
            } else {
                let mut g = ClassicalGuitar::new(sr)?;
                if let Some(bp) = bptt {
                    g.apply_body_bptt_preset(bp)?;
                }
                g
            };
            return Ok(Box::new(g));
        }
        "snare" => {
            let mut s = SnareDrum::new(sr)?;
            if let Some(p) = preset {
                apply_calibration_preset(&mut s, p)?;
            }
            if let Some(bp) = bptt {
                s.apply_bptt_preset(Some(bp.clone()))
                    .map_err(str::to_string)?;
            }
            return Ok(Box::new(s));
        }
        "timpani" => Box::new(Timpani::new(sr)?),
        "marimba" => Box::new(Marimba::new(sr)?),
        "gong" => Box::new(BronzeGong::new(sr)?),
        other => return Err(format!("unknown instrument '{other}'")),
    };
    if let Some(p) = preset {
        apply_calibration_preset(inst.as_mut(), p)?;
    }
    Ok(inst)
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

fn usage() -> &'static str {
    "Usage: render_sota [instrument ...] [--repo-root PATH] [--defaults] [--no-bptt] [--dry] [--out PATH]"
}

fn render_one(
    spec: &TargetSpec,
    repo_root: &Path,
    skip_preset: bool,
    skip_bptt: bool,
    dry_only: bool,
    out_override: Option<&Path>,
) -> Result<(), String> {
    let bench = repo_root.join(spec.bench_dir);
    let master = load_wav(&bench.join("master.wav"))?;
    let events = parse_midi_events(&bench.join("score.mid"))?;
    let sr = master.sample_rate_hz;
    let frames = master.len();

    let si_preset = if !skip_preset {
        let preset_path = repo_root.join(spec.preset_path);
        let preset_txt = fs::read_to_string(&preset_path)
            .map_err(|e| format!("read preset {}: {e}", preset_path.display()))?;
        Some(
            serde_json::from_str::<PhysicalCalibrationPreset>(&preset_txt)
                .map_err(|e| format!("parse preset {}: {e}", preset_path.display()))?,
        )
    } else {
        None
    };
    let bptt_preset = if !skip_preset && !skip_bptt {
        if let Some(rel) = spec.bptt_preset_path {
            let path = repo_root.join(rel);
            if path.exists() {
                let txt = fs::read_to_string(&path)
                    .map_err(|e| format!("read bptt preset {}: {e}", path.display()))?;
                Some(
                    serde_json::from_str::<PassiveBodyBpttPreset>(&txt)
                        .map_err(|e| format!("parse bptt preset {}: {e}", path.display()))?,
                )
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let mut inst = build_instrument(
        spec.name,
        f64::from(sr),
        si_preset.as_ref(),
        bptt_preset.as_ref(),
    )?;
    if dry_only {
        inst.set_macros(&MacroParams {
            room_mix: 0.0,
            ..MacroParams::default()
        });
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

    let out_path = out_override.map(PathBuf::from).unwrap_or_else(|| {
        let out_rel = if dry_only {
            spec.out_wav.replace(".wav", "_dry.wav")
        } else {
            spec.out_wav.to_string()
        };
        bench.join(out_rel)
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let left: Vec<f32> = scaled.left.iter().map(|&v| v as f32).collect();
    let right: Vec<f32> = scaled.right.iter().map(|&v| v as f32).collect();
    write_wav_f32(&out_path, &left, &right, sr)?;

    println!(
        "[{}] wrote {} ({:.2}s @ {}Hz, bptt={}, dry={}) | raw={:.2} LUFS (tp={:.2}) -> out={:.2} LUFS (ref={:.2}, tp={:.2} dBTP, gain={:+.2} dB)",
        spec.name,
        out_path.display(),
        scaled.duration_s(),
        sr,
        bptt_preset.is_some(),
        dry_only,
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
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", usage());
        return;
    }
    let mut skip_preset = false;
    let mut skip_bptt = false;
    let mut dry_only = false;
    let mut repo_root_override: Option<PathBuf> = None;
    let mut out_override: Option<PathBuf> = None;
    let mut names: Vec<String> = Vec::new();
    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--defaults" => skip_preset = true,
            "--no-bptt" => skip_bptt = true,
            "--dry" => dry_only = true,
            "--repo-root" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--repo-root requires a directory path");
                    std::process::exit(1);
                };
                repo_root_override = Some(PathBuf::from(val));
            }
            "--out" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out requires a file path");
                    std::process::exit(1);
                };
                out_override = Some(PathBuf::from(val));
            }
            other if !other.starts_with("--") => names.push(other.to_string()),
            other => {
                eprintln!("unknown flag '{other}'");
                std::process::exit(1);
            }
        }
        i += 1;
    }
    let repo_root = match resolve_repo_root(repo_root_override.as_deref()) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error resolving repo root: {err}");
            std::process::exit(1);
        }
    };

    let selected: Vec<&TargetSpec> = if names.is_empty() {
        TARGETS.iter().collect()
    } else {
        names
            .iter()
            .map(|n| {
                TARGETS
                    .iter()
                    .find(|t| t.name == n.as_str())
                    .unwrap_or_else(|| panic!("unknown target '{n}'"))
            })
            .collect()
    };

    for spec in selected {
        if let Err(err) = render_one(
            spec,
            &repo_root,
            skip_preset,
            skip_bptt,
            dry_only,
            out_override.as_deref(),
        ) {
            eprintln!("error rendering {}: {err}", spec.name);
            std::process::exit(1);
        }
    }
}
