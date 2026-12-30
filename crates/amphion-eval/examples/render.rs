//! Renders any calibrated Amphion instrument against its benchmark MIDI score
//! and loudness-matches the stereo output (scalar BS.1770-4 gain, `true_peak <= -0.6 dBTP`)
//! to `master.wav`.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{
    BowedCello, ClassicalGuitar, ConcertViolin, Guzheng, Pipa,
};
use amphion_core::instruments::membranophones::SnareDrum;
use amphion_core::instruments::{
    DefaultPresetSpec, Instrument, InstrumentId, PassiveBodyBpttPreset, PhysicalCalibrationPreset,
    apply_preset,
};
use amphion_eval::{
    load_wav, measure_levels, parse_midi_events, render_instrument_events, write_wav_f32,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

struct TargetSpec {
    name: &'static str,
    id: InstrumentId,
    bench_dir: &'static str,
    out_wav: &'static str,
}

const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        name: "violin",
        id: InstrumentId::ConcertViolin,
        bench_dir: "benchmarks/chordophones/violin",
        out_wav: "renders/amphion_violin_sota.wav",
    },
    TargetSpec {
        name: "cello",
        id: InstrumentId::BowedCello,
        bench_dir: "benchmarks/chordophones/bowed_cello",
        out_wav: "renders/amphion_cello_sota.wav",
    },
    TargetSpec {
        name: "erhu",
        id: InstrumentId::Erhu,
        bench_dir: "benchmarks/chordophones/erhu",
        out_wav: "renders/amphion_erhu_sota.wav",
    },
    TargetSpec {
        name: "guitar",
        id: InstrumentId::ClassicalGuitar,
        bench_dir: "benchmarks/chordophones/classical_guitar",
        out_wav: "renders/amphion_guitar_sota.wav",
    },
    TargetSpec {
        name: "guzheng",
        id: InstrumentId::Guzheng,
        bench_dir: "benchmarks/chordophones/guzheng/pieces/01_shanglou_pluck",
        out_wav: "renders/amphion_guzheng_sota.wav",
    },
    TargetSpec {
        name: "pipa",
        id: InstrumentId::Pipa,
        bench_dir: "benchmarks/chordophones/pipa/pieces/01_dalangtaosha_pluck",
        out_wav: "renders/amphion_pipa_sota.wav",
    },
    TargetSpec {
        name: "snare",
        id: InstrumentId::SnareDrum,
        bench_dir: "benchmarks/membranophones/snare_drum",
        out_wav: "renders/amphion_snare_sota.wav",
    },
    TargetSpec {
        name: "timpani",
        id: InstrumentId::Timpani,
        bench_dir: "benchmarks/membranophones/timpani",
        out_wav: "renders/amphion_timpani_sota.wav",
    },
    TargetSpec {
        name: "marimba",
        id: InstrumentId::Marimba,
        bench_dir: "benchmarks/idiophones/marimba",
        out_wav: "renders/amphion_marimba_sota.wav",
    },
    TargetSpec {
        name: "gong",
        id: InstrumentId::BronzeGong,
        bench_dir: "benchmarks/idiophones/bronze_gong",
        out_wav: "renders/amphion_gong_sota.wav",
    },
];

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
    preset: Option<&PhysicalCalibrationPreset>,
    bptt: Option<&PassiveBodyBpttPreset>,
) -> Result<Box<dyn Instrument>, String> {
    let mut inst: Box<dyn Instrument> = match spec.id {
        InstrumentId::ConcertViolin => {
            let mut v = ConcertViolin::new(sr)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut v, p)?;
            }
            if let Some(bp) = bptt {
                v.apply_body_bptt_preset(bp)?;
            }
            return Ok(Box::new(v));
        }
        InstrumentId::BowedCello => {
            let mut c = BowedCello::new(sr)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut c, p)?;
            }
            if let Some(bp) = bptt {
                c.apply_body_bptt_preset(bp)?;
            }
            return Ok(Box::new(c));
        }
        InstrumentId::ClassicalGuitar => {
            let mut g = ClassicalGuitar::new(sr)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut g, p)?;
            }
            if let Some(bp) = bptt {
                g.apply_body_bptt_preset(bp)?;
            }
            return Ok(Box::new(g));
        }
        InstrumentId::Guzheng => {
            let mut gz = Guzheng::new(sr)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut gz, p)?;
            }
            if let Some(bp) = bptt {
                gz.apply_body_bptt_preset(bp)?;
            }
            return Ok(Box::new(gz));
        }
        InstrumentId::Pipa => {
            let mut pp = Pipa::new(sr)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut pp, p)?;
            }
            if let Some(bp) = bptt {
                pp.apply_body_bptt_preset(bp)?;
            }
            return Ok(Box::new(pp));
        }
        InstrumentId::SnareDrum => {
            let mut s = SnareDrum::new(sr)?;
            if let Some(p) = preset {
                apply_preset_strict(spec, &mut s, p)?;
            }
            if let Some(bp) = bptt {
                s.apply_bptt_preset(Some(bp.clone()))
                    .map_err(str::to_string)?;
            }
            return Ok(Box::new(s));
        }
        id => id.create(sr)?,
    };
    if let Some(p) = preset {
        apply_preset_strict(spec, inst.as_mut(), p)?;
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
    "Usage: render [instrument ...] [--repo-root PATH] [--bench-dir PATH] [--preset PATH] [--defaults] [--no-bptt] [--dry] [--out PATH]"
}

struct RenderOpts<'a> {
    repo_root: &'a Path,
    bench_dir_override: Option<&'a Path>,
    preset_override: Option<&'a Path>,
    skip_preset: bool,
    skip_bptt: bool,
    dry_only: bool,
    out_override: Option<&'a Path>,
}

fn render_one(spec: &TargetSpec, opts: &RenderOpts<'_>) -> Result<(), String> {
    let bench = match opts.bench_dir_override {
        Some(p) if p.is_absolute() => p.to_path_buf(),
        Some(p) => opts.repo_root.join(p),
        None => opts.repo_root.join(spec.bench_dir),
    };
    let master = load_wav(&bench.join("master.wav"))?;
    let events = parse_midi_events(&bench.join("score.mid"))?;
    let sr = master.sample_rate_hz;
    let frames = master.len();

    let si_preset = if !opts.skip_preset {
        let preset_path = match opts.preset_override {
            Some(p) if p.is_absolute() => p.to_path_buf(),
            Some(p) => opts.repo_root.join(p),
            None => match spec.id.descriptor().default_preset {
                DefaultPresetSpec::Physical(rel) => opts.repo_root.join(rel),
                other => {
                    return Err(format!(
                        "instrument '{}' has non-physical default preset spec {other:?}; pass --preset or --defaults",
                        spec.id.slug()
                    ));
                }
            },
        };
        let preset_txt = fs::read_to_string(&preset_path)
            .map_err(|e| format!("read preset {}: {e}", preset_path.display()))?;
        Some(
            serde_json::from_str::<PhysicalCalibrationPreset>(&preset_txt)
                .map_err(|e| format!("parse preset {}: {e}", preset_path.display()))?,
        )
    } else {
        None
    };
    let bptt_rel = spec
        .id
        .descriptor()
        .default_bptt_relpath
        .map(str::to_string)
        .or_else(|| {
            matches!(
                spec.id,
                InstrumentId::BowedCello
                    | InstrumentId::ClassicalGuitar
                    | InstrumentId::Guzheng
                    | InstrumentId::Pipa
                    | InstrumentId::SnareDrum
            )
            .then(|| format!("data/presets/{}_bptt.json", spec.name))
        });
    let bptt_preset = if !opts.skip_preset && !opts.skip_bptt {
        if let Some(rel) = bptt_rel {
            let path = opts.repo_root.join(rel);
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
        spec,
        f64::from(sr),
        si_preset.as_ref(),
        bptt_preset.as_ref(),
    )?;
    if opts.dry_only {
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
    let mut applied_db = gain_db.min(max_peak_gain_db);
    let mut scaled = raw.scaled(10.0_f64.powf(applied_db / 20.0));
    let mut out_lvl = measure_levels(&scaled);
    if applied_db < max_peak_gain_db
        && let (Some(ol), Some(rl)) = (out_lvl.integrated_lufs, ref_lvl.integrated_lufs)
        && (ol - rl).abs() > 0.10
    {
        let delta_db = (rl - ol).min(-0.60 - out_lvl.true_peak_dbtp);
        if delta_db.is_finite() && delta_db.abs() > 1e-6 {
            applied_db += delta_db;
            scaled = raw.scaled(10.0_f64.powf(applied_db / 20.0));
            out_lvl = measure_levels(&scaled);
        }
    }

    let out_path = opts.out_override.map(PathBuf::from).unwrap_or_else(|| {
        let out_rel = if opts.dry_only {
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
        opts.dry_only,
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
    let mut bench_dir_override: Option<PathBuf> = None;
    let mut preset_override: Option<PathBuf> = None;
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
            "--bench-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--bench-dir requires a directory path");
                    std::process::exit(1);
                };
                bench_dir_override = Some(PathBuf::from(val));
            }
            "--preset" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--preset requires a file path");
                    std::process::exit(1);
                };
                preset_override = Some(PathBuf::from(val));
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
    if skip_preset && preset_override.is_some() {
        eprintln!("--defaults and --preset cannot be combined");
        std::process::exit(1);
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
    if selected.len() != 1
        && (bench_dir_override.is_some() || preset_override.is_some() || out_override.is_some())
    {
        eprintln!("--bench-dir, --preset, and --out require exactly one instrument target");
        std::process::exit(1);
    }

    let opts = RenderOpts {
        repo_root: &repo_root,
        bench_dir_override: bench_dir_override.as_deref(),
        preset_override: preset_override.as_deref(),
        skip_preset,
        skip_bptt,
        dry_only,
        out_override: out_override.as_deref(),
    };
    for spec in selected {
        if let Err(err) = render_one(spec, &opts) {
            eprintln!("error rendering {}: {err}", spec.name);
            std::process::exit(1);
        }
    }
}
