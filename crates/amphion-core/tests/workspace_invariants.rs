//! Mechanical workspace invariants replacing prose rules in `AGENTS.md`,
//! naming conventions, clean-room boundaries, WASM32/WebGPU portability,
//! and benchmark provenance hygiene.

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::Erhu;
use amphion_core::instruments::{Instrument, InstrumentId, WorkloadClass};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
}

fn collect_files(root: &Path, skip_dirs: &[&str], out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if !skip_dirs.contains(&name) {
                collect_files(&path, skip_dirs, out);
            }
        } else {
            out.push(path);
        }
    }
}

fn strip_line_comments(line: &str) -> &str {
    line.split("//").next().unwrap_or("")
}

#[test]
fn workspace_enforces_five_stratified_crates_rust_2024_and_forbid_unsafe() {
    let root = workspace_root();
    let root_toml = fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");

    let expected_members = [
        "crates/amphion-core",
        "crates/amphion-gpu",
        "crates/amphion-eval",
        "crates/amphion-vst3",
        "crates/amphion-cli",
    ];
    let mut parsed_members = Vec::new();
    let mut in_members = false;
    for line in root_toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("members") && trimmed.contains('[') {
            in_members = true;
            continue;
        }
        if in_members {
            if trimmed.starts_with(']') {
                break;
            }
            if let Some(quoted) = trimmed.strip_prefix('"')
                && let Some(end) = quoted.find('"')
            {
                parsed_members.push(quoted[..end].to_string());
            }
        }
    }
    let expected_set: BTreeSet<&str> = expected_members.into_iter().collect();
    let actual_set: BTreeSet<&str> = parsed_members.iter().map(String::as_str).collect();
    assert_eq!(
        actual_set, expected_set,
        "workspace must stay strictly to the 5 stratified crates"
    );
    assert!(
        root_toml.contains("edition = \"2024\""),
        "workspace must target Rust edition 2024"
    );
    assert!(
        root_toml.contains("[workspace.lints.rust]")
            && root_toml.contains("unsafe_code = \"forbid\""),
        "root Cargo.toml must enforce [workspace.lints.rust] unsafe_code = \"forbid\""
    );

    // Every crate directory under crates/ must belong to the 5-crate workspace and inherit lints.
    let mut crate_dirs = BTreeSet::new();
    for entry in fs::read_dir(root.join("crates")).expect("read crates/") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            let rel = format!(
                "crates/{}",
                path.file_name().and_then(|n| n.to_str()).unwrap()
            );
            crate_dirs.insert(rel);
        }
    }
    assert_eq!(
        crate_dirs
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        expected_set,
        "unexpected standalone crate directory under crates/"
    );

    for member in expected_members {
        let crate_toml = fs::read_to_string(root.join(member).join("Cargo.toml"))
            .expect("read crate Cargo.toml");
        assert!(
            crate_toml.contains("[lints]") && crate_toml.contains("workspace = true"),
            "{member}/Cargo.toml must inherit [lints] workspace = true"
        );
        let root_rs = if root.join(member).join("src/lib.rs").is_file() {
            root.join(member).join("src/lib.rs")
        } else {
            root.join(member).join("src/main.rs")
        };
        let src = fs::read_to_string(&root_rs).expect("read crate root rs");
        assert!(
            src.contains("#![forbid(unsafe_code)]"),
            "{} must declare #![forbid(unsafe_code)]",
            root_rs.display()
        );
    }
}

#[test]
fn crates_clean_room_zero_shaders_embedded_audio_or_archetype_in_phs() {
    let root = workspace_root();
    let mut files = Vec::new();
    collect_files(&root.join("crates"), &["target"], &mut files);

    let banned_exts = ["wgsl", "cu", "spv", "wav", "mp3", "flac", "ogg"];
    for path in &files {
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let lower = ext.to_ascii_lowercase();
            assert!(
                !banned_exts.contains(&lower.as_str()),
                "clean-room violation: forbidden file {} under crates/",
                path.display()
            );
        }
    }

    // Zero include_bytes! in crate sources (no embedded audio or binary blobs).
    for path in &files {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let rel = path.strip_prefix(root).unwrap().to_string_lossy();
        if !rel.contains("/src/") {
            continue;
        }
        let txt = fs::read_to_string(path).expect("read rs");
        for (idx, line) in txt.lines().enumerate() {
            let code = strip_line_comments(line);
            assert!(
                !code.contains("include_bytes!"),
                "{rel}:{} uses include_bytes! inside crates/*/src/",
                idx + 1
            );
            if rel.starts_with("crates/amphion-core/src/phs/") {
                assert!(
                    !code.contains("Archetype"),
                    "{rel}:{} references Archetype inside phs/ narrow waist",
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn wasm32_portability_gates_std_fs_and_decouples_pure_gpu_engines_from_threads() {
    let root = workspace_root();

    // 1. Every `std::fs` import or call in amphion-core/src must sit under `#[cfg(not(target_arch = "wasm32"))]`.
    let mut core_src = Vec::new();
    collect_files(&root.join("crates/amphion-core/src"), &[], &mut core_src);
    for path in core_src {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read core rs");
        let lines: Vec<&str> = txt.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let code = strip_line_comments(line);
            if code.contains("std::fs") {
                let window_start = i.saturating_sub(8);
                let has_wasm_gate = lines[window_start..=i]
                    .iter()
                    .any(|l| l.contains("not(target_arch = \"wasm32\")"));
                assert!(
                    has_wasm_gate,
                    "{}:{} uses std::fs without #[cfg(not(target_arch = \"wasm32\"))]",
                    path.strip_prefix(root).unwrap().display(),
                    i + 1
                );
            }
        }
    }

    // 2. Pure GPU engine/kernel modules must stay decoupled from OS std::thread schedulers.
    let pure_gpu_dirs = [
        "crates/amphion-gpu/src/modal_body",
        "crates/amphion-gpu/src/airy_fvk",
    ];
    let mut gpu_files = Vec::new();
    for d in pure_gpu_dirs {
        collect_files(&root.join(d), &[], &mut gpu_files);
    }
    gpu_files.push(root.join("crates/amphion-gpu/src/staging.rs"));
    gpu_files.push(root.join("crates/amphion-gpu/src/cpu_reference.rs"));
    for path in gpu_files {
        if !path.is_file() {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read gpu rs");
        for (idx, line) in txt.lines().enumerate() {
            let code = strip_line_comments(line);
            assert!(
                !code.contains("std::thread"),
                "{}:{} couples pure GPU module to std::thread",
                path.strip_prefix(root).unwrap().display(),
                idx + 1
            );
        }
    }

    // 3. CubeCL kernels stay generic <F: Float> with zero CUDA-only PTX/intrinsics.
    for kernel in [
        "crates/amphion-gpu/src/modal_body/kernel.rs",
        "crates/amphion-gpu/src/airy_fvk/kernel.rs",
    ] {
        let txt = fs::read_to_string(root.join(kernel)).expect("read kernel");
        assert!(
            txt.contains("#[cube(launch)]") && txt.contains("<F: Float>"),
            "{kernel} must define generic <F: Float> #[cube(launch)] kernels"
        );
        assert!(
            !txt.contains("cuda::") && !txt.contains("ptx"),
            "{kernel} must remain WebGPU/WGSL portable without CUDA-only assumptions"
        );
    }
}

#[test]
fn naming_hygiene_bans_dumping_ground_modules_and_backdoor_smell_apis() {
    let root = workspace_root();
    let mut files = Vec::new();
    collect_files(&root.join("crates"), &["target"], &mut files);

    let banned_filenames = [
        "utils.rs",
        "helpers.rs",
        "misc.rs",
        "manager.rs",
        "common.rs",
    ];
    let banned_code_tokens = [
        "fn sanitize_",
        "_lenient(",
        "_legacy(",
        "_compat(",
        "_fallback(",
        "_shadow(",
        "_v2(",
        "fn new_smooth(",
        "fn from_slug_or_alias(",
        "enum PresetPolicy",
        "enum FdnRadiationOrder",
        "enum CoProcessorMode",
        "lazy_shadow",
        "\"body.mic_distance\"",
        "\"body_mic_distance\"",
        "pub body_mic_distance:",
    ];

    for path in files {
        let rel = path.strip_prefix(root).unwrap().to_string_lossy();
        if !rel.contains("/src/") {
            continue;
        }
        if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
            assert!(
                !banned_filenames.contains(&fname),
                "banned dumping-ground module name: {rel}"
            );
        }
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read rs");
        for (idx, line) in txt.lines().enumerate() {
            let code = strip_line_comments(line);
            for tok in banned_code_tokens {
                assert!(
                    !code.contains(tok),
                    "banned API smell token '{tok}' at {rel}:{}",
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn physical_param_specs_enforce_format_units_and_ban_toy_hack_names() {
    let always_banned = ["_eq", "_magic", "_hack"];
    let ratcheted_non_si_tokens = [
        "_efficiency",
        "_gain",
        "_scale",
        "_mult",
        "_boost",
        "_weight",
        "_mix",
        "_exp",
        "_slope",
        "_floor",
        "_bias",
        "_taper",
        "_gamma",
        "_curve",
        "_power",
    ];
    // Frozen grandfathered legacy debt across the 10 existing instruments (56 exact pairs).
    // SHRINK-ONLY: remove entries as physical substructures replace them; NEVER add new entries.
    const GRANDFATHERED_NON_SI: &[(&str, &str)] = &[
        // concert_piano (1)
        ("concert_piano", "stage1.room_fdn_wet_mix"),
        // harpsichord (6)
        ("harpsichord", "choir4.level_scale"),
        ("harpsichord", "string.damping_scale"),
        ("harpsichord", "string.hf_loss_scale"),
        ("harpsichord", "string.sav_scale"),
        ("harpsichord", "bridge.coupling_scale"),
        ("harpsichord", "room.fdn_wet_mix"),
        // concert_violin (7)
        ("concert_violin", "string.damping_scale"),
        ("concert_violin", "string.hf_loss_scale"),
        ("concert_violin", "string.sav_alpha_scale"),
        ("concert_violin", "corpus.bridge_hill_gain"),
        ("concert_violin", "corpus.upper_sheen_gain"),
        ("concert_violin", "corpus.damping_scale"),
        ("concert_violin", "cavity.rad_mix"),
        // bowed_cello (7)
        ("bowed_cello", "string.damping_scale"),
        ("bowed_cello", "string.hf_loss_scale"),
        ("bowed_cello", "string.sav_alpha_scale"),
        ("bowed_cello", "corpus.bridge_hill_gain"),
        ("bowed_cello", "corpus.upper_sheen_gain"),
        ("bowed_cello", "corpus.damping_scale"),
        ("bowed_cello", "cavity.rad_mix"),
        // erhu (4)
        ("erhu", "radiation.dipole_weight"),
        ("erhu", "radiation.window_weight"),
        ("erhu", "room.fdn_mix"),
        ("erhu", "bow.vel_scale"),
        // classical_guitar (5)
        ("classical_guitar", "string.damping_scale"),
        ("classical_guitar", "string.hf_loss_scale"),
        ("classical_guitar", "string.sav_alpha_scale"),
        ("classical_guitar", "body.damping_scale"),
        ("classical_guitar", "cavity.rad_mix"),
        // snare_drum (7)
        ("snare_drum", "batter.sigma_freq_exp"),
        ("snare_drum", "batter.mono_damp_mult"),
        ("snare_drum", "batter.berger_scale"),
        ("snare_drum", "shell.wall_rad_gain"),
        ("snare_drum", "cavity.coupling_scale"),
        ("snare_drum", "snare.coil_rad_gain"),
        ("snare_drum", "hall.fdn_mix"),
        // timpani (7)
        ("timpani", "membrane.air_mass_exp"),
        ("timpani", "membrane.sigma_freq_exp"),
        ("timpani", "membrane.mono_damp_mult"),
        ("timpani", "membrane.berger_scale"),
        ("timpani", "kettle.cavity_stiff_scale"),
        ("timpani", "radiation.cavity_mix"),
        ("timpani", "hall.fdn_mix"),
        // marimba (6)
        ("marimba", "bar.f2_rad_efficiency"),
        ("marimba", "bar.f3_rad_efficiency"),
        ("marimba", "mallet.yarn_exponent_p"),
        ("marimba", "mallet.core_exponent_p"),
        ("marimba", "tube.mouth_rad_efficiency"),
        ("marimba", "room.fdn_wet_gain"),
        // bronze_gong (6)
        ("bronze_gong", "shell.damp_exponent"),
        ("bronze_gong", "airy.gamma_scale"),
        ("bronze_gong", "airy.freq_exponent"),
        ("bronze_gong", "airy.shell_curv_scale"),
        ("bronze_gong", "mallet.velocity_curve"),
        ("bronze_gong", "rad.rolloff_exp"),
    ];

    let mut seen_debt = BTreeSet::new();
    for &id in InstrumentId::all() {
        let inst = id.create(48_000.0).expect("create instrument");
        for spec in inst.physical_param_specs() {
            assert!(
                spec.name.contains('.')
                    && spec.name.bytes().all(|b| b.is_ascii_lowercase()
                        || b.is_ascii_digit()
                        || b == b'_'
                        || b == b'.'),
                "{}: param '{}' must be ASCII snake_case '<subsystem>.<quantity>'",
                id.slug(),
                spec.name
            );
            assert!(
                !spec.unit.trim().is_empty(),
                "{}: param '{}' must declare a non-empty physical unit",
                id.slug(),
                spec.name
            );
            for bad in always_banned {
                assert!(
                    !spec.name.contains(bad),
                    "{}: param '{}' uses banned hack token '{bad}'",
                    id.slug(),
                    spec.name
                );
            }
            if let Some(tok) = ratcheted_non_si_tokens
                .iter()
                .find(|&&t| spec.name.contains(t))
            {
                let pair = (id.slug(), spec.name);
                assert!(
                    GRANDFATHERED_NON_SI.contains(&pair),
                    "{}: NEW non-SI parameter '{}' (banned token '{tok}') is forbidden; model physical SI quantity instead",
                    id.slug(),
                    spec.name
                );
                seen_debt.insert(pair);
            }
        }
    }
    assert_eq!(
        seen_debt.len(),
        GRANDFATHERED_NON_SI.len(),
        "remove retired entries from GRANDFATHERED_NON_SI"
    );
}

#[test]
fn instruments_forbid_sibling_concrete_cross_imports() {
    let root = workspace_root();
    let inst_root = root.join("crates/amphion-core/src/instruments");
    let concrete_instruments: &[(&str, &str)] = &[
        ("keyboard", "piano"),
        ("keyboard", "harpsichord"),
        ("chordophones", "violin"),
        ("chordophones", "cello"),
        ("chordophones", "erhu"),
        ("chordophones", "guitar"),
        ("chordophones", "guzheng"),
        ("chordophones", "pipa"),
        ("membranophones", "snare"),
        ("membranophones", "timpani"),
        ("idiophones", "marimba"),
        ("idiophones", "gong"),
    ];

    let mut files = Vec::new();
    collect_files(&inst_root, &[], &mut files);
    for path in files {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let rel = path
            .strip_prefix(&inst_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        // Registry, GPU exporter, and family re-export `mod.rs` files legitimately wire concrete types.
        if matches!(
            rel.as_str(),
            "mod.rs"
                | "registry.rs"
                | "gpu_export.rs"
                | "keyboard/mod.rs"
                | "chordophones/mod.rs"
                | "membranophones/mod.rs"
                | "idiophones/mod.rs"
        ) {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read instrument rs");
        for (idx, line) in txt.lines().enumerate() {
            let code = strip_line_comments(line).trim();
            if !code.starts_with("use ") && !code.starts_with("pub use ") {
                continue;
            }
            for &(fam, name) in concrete_instruments {
                let own_prefix = format!("{fam}/{name}/");
                if rel.starts_with(&own_prefix) {
                    continue;
                }
                let contains_module_path = |hay: &str, pat: &str| {
                    hay.match_indices(pat).any(|(start, _)| {
                        let rest = &hay[start + pat.len()..];
                        !rest
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
                    })
                };
                let abs_pat = format!("instruments::{fam}::{name}");
                let rel_pat = format!("super::{name}");
                let rel2_pat = format!("super::super::{name}");
                let hit = contains_module_path(code, &abs_pat)
                    || (rel.starts_with(&format!("{fam}/"))
                        && (contains_module_path(code, &rel_pat)
                            || contains_module_path(code, &rel2_pat)));
                assert!(
                    !hit,
                    "forbidden sibling concrete instrument cross-import ({fam}::{name}) at instruments/{rel}:{}: `{code}`",
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn energy_ledger_never_back_solves_external_work_and_true_dry_decouples_fdn() {
    let root = workspace_root();

    // 1. Static guard against algebraic back-solving `external_work_j = delta_e + dissipated_j`.
    let mut inst_files = Vec::new();
    collect_files(
        &root.join("crates/amphion-core/src/instruments"),
        &[],
        &mut inst_files,
    );
    for path in inst_files {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read instrument rs");
        for (idx, line) in txt.lines().enumerate() {
            let code = strip_line_comments(line);
            if code.contains("external_work_j") && code.contains('=') {
                let suspicious = code.contains("dissipated_j")
                    && (code.contains("delta_e")
                        || code.contains("total_j")
                        || code.contains("prev_e"));
                assert!(
                    !suspicious,
                    "possible EnergyLedger external_work_j back-solving at {}:{}",
                    path.strip_prefix(root).unwrap().display(),
                    idx + 1
                );
            }
        }
    }

    // 2. Runtime check across all registered instruments: `room_mix == 0.0` produces finite
    //    non-negative EnergyLedger and strictly zero FDN wave energy (except Erhu whose physical
    //    internal soundbox bore legitimately contributes waveguide energy to `wave_j`).
    let dry = MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    };
    let mut left = [0.0_f32; 128];
    let mut right = [0.0_f32; 128];

    for &id in InstrumentId::all() {
        let mut inst = id.create(48_000.0).expect("create instrument");
        inst.set_macros(&dry);
        let note = match id {
            InstrumentId::SnareDrum => 38,
            InstrumentId::BronzeGong => 45,
            InstrumentId::BowedCello | InstrumentId::ClassicalGuitar | InstrumentId::Timpani => 48,
            _ => 60,
        };
        inst.note_on(note, 0.8);
        for _ in 0..4 {
            inst.process_block(&mut left, &mut right);
            let led = inst.energy_ledger();
            assert!(
                led.total_j().is_finite()
                    && led.linear_j >= 0.0
                    && led.nonlinear_j >= 0.0
                    && led.wave_j >= 0.0
                    && led.dissipated_j >= 0.0,
                "{}: invalid EnergyLedger at room_mix == 0.0: {led:?}",
                id.slug()
            );
            if id != InstrumentId::Erhu {
                assert!(
                    led.wave_j <= 1e-15,
                    "{}: room_mix == 0.0 leaked wave_j = {} into FDN",
                    id.slug(),
                    led.wave_j
                );
            }
        }
        // Single-fastest-backend invariant: CpuSimdNative must never advertise a GPU modal mirror.
        if id.descriptor().workload_class == WorkloadClass::CpuSimdNative {
            assert!(
                inst.body_gpu_spec().is_none(),
                "{}: CpuSimdNative must return body_gpu_spec() == None",
                id.slug()
            );
            assert!(
                inst.export_gpu_modal_tables().is_none(),
                "{}: CpuSimdNative must not export duplicate GPU modal tables",
                id.slug()
            );
        }
    }

    // 3. Wet (0.65) -> Dry (0.0) transition must flush FDN wave_j <= 1e-15 on every instrument
    //    (and Erhu's dedicated room_fdn_energy_j() <= 1e-15 while internal cavity_tube stays in wave_j).
    let wet = MacroParams {
        room_mix: 0.65,
        ..MacroParams::default()
    };
    for &id in InstrumentId::all() {
        let mut inst = id.create(48_000.0).expect("create instrument");
        inst.set_macros(&wet);
        let note = match id {
            InstrumentId::SnareDrum => 38,
            InstrumentId::BronzeGong => 45,
            InstrumentId::BowedCello | InstrumentId::ClassicalGuitar | InstrumentId::Timpani => 48,
            _ => 60,
        };
        inst.note_on(note, 0.8);
        for _ in 0..8 {
            inst.process_block(&mut left, &mut right);
        }
        let wet_wave_j = inst.energy_ledger().wave_j;
        assert!(
            wet_wave_j > 0.0 && wet_wave_j.is_finite(),
            "{}: expected non-zero finite wave_j in wet mode (0.65), got {wet_wave_j}",
            id.slug()
        );
        inst.set_macros(&dry);
        for _ in 0..4 {
            inst.process_block(&mut left, &mut right);
            let led = inst.energy_ledger();
            assert!(
                led.total_j().is_finite() && led.wave_j >= 0.0,
                "{}: invalid EnergyLedger after wet->dry flush: {led:?}",
                id.slug()
            );
            if id != InstrumentId::Erhu {
                assert!(
                    led.wave_j <= 1e-15,
                    "{}: wet (0.65) -> dry (0.0) failed to flush FDN wave_j = {}",
                    id.slug(),
                    led.wave_j
                );
            }
        }
    }

    // Verify Erhu specifically flushes room_fdn energy <= 1e-15 and decouples output on wet -> dry.
    let mut erhu = Erhu::new(48_000.0).expect("create erhu");
    erhu.set_macros(&wet);
    erhu.note_on(60, 0.8);
    for _ in 0..8 {
        erhu.process_block(&mut left, &mut right);
    }
    assert!(
        erhu.room_fdn_energy_j() > 0.0 && erhu.room_fdn_energy_j().is_finite(),
        "erhu: expected non-zero room_fdn_energy_j in wet mode"
    );
    erhu.set_macros(&dry);
    for _ in 0..4 {
        erhu.process_block(&mut left, &mut right);
        assert!(
            erhu.room_fdn_energy_j() <= 1e-15,
            "erhu: wet (0.65) -> dry (0.0) failed to flush room_fdn_energy_j = {}",
            erhu.room_fdn_energy_j()
        );
    }
}

#[test]
fn gitignore_and_benchmark_metadata_provenance_contracts_hold() {
    let root = workspace_root();
    let gitignore = fs::read_to_string(root.join(".gitignore")).expect("read .gitignore");
    for required_pattern in [
        "*.wav",
        "*.mp3",
        "*.flac",
        "benchmarks/**/audit/*.png",
        "benchmarks/_upstream/",
        "benchmarks/.venv/",
    ] {
        assert!(
            gitignore.lines().any(|l| l.trim() == required_pattern),
            ".gitignore missing required hygiene rule '{required_pattern}'"
        );
    }

    // Validate all checked-in benchmark metadata.json provenance records.
    let mut meta_files = Vec::new();
    collect_files(
        &root.join("benchmarks"),
        &["_upstream", ".venv", "audit", "renders", "metrics"],
        &mut meta_files,
    );
    meta_files.retain(|p| p.file_name().and_then(|n| n.to_str()) == Some("metadata.json"));
    assert!(
        !meta_files.is_empty(),
        "expected benchmark metadata.json files under benchmarks/"
    );

    for meta_path in meta_files {
        let rel = meta_path.strip_prefix(root).unwrap().display().to_string();
        let raw = fs::read_to_string(&meta_path).expect("read metadata.json");
        let val: serde_json::Value =
            serde_json::from_str(&raw).unwrap_or_else(|e| panic!("invalid JSON in {rel}: {e}"));
        let obj = val.as_object().expect("metadata.json root must be object");
        assert!(
            obj.get("instrument")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty()),
            "{rel} missing non-empty 'instrument'"
        );
        let has_source = ["master_source", "dataset", "url", "source_url", "doi"]
            .iter()
            .any(|k| obj.contains_key(*k));
        assert!(has_source, "{rel} missing master source provenance field");
    }
}

#[test]
fn agents_md_references_physical_modeling_invariants_doc() {
    let root = workspace_root();
    let doc_path = root.join("docs/architecture/physical_modeling_invariants.md");
    assert!(
        doc_path.is_file(),
        "missing docs/architecture/physical_modeling_invariants.md"
    );
    let doc = fs::read_to_string(&doc_path).expect("read physical_modeling_invariants.md");
    for required in [
        "Six Ironclad Physical-Modeling Laws",
        "Cross-Repo Capability Parity Matrix",
        "VST3/CLAP Multi-Mic Multi-Out Architecture Standard",
        "Shrinking Legacy Debt Register",
    ] {
        assert!(
            doc.contains(required),
            "physical_modeling_invariants.md missing required section '{required}'"
        );
    }

    let agents = fs::read_to_string(root.join("AGENTS.md")).expect("read AGENTS.md");
    assert!(
        agents.contains("docs/architecture/physical_modeling_invariants.md"),
        "AGENTS.md must reference docs/architecture/physical_modeling_invariants.md"
    );
    assert!(
        agents.contains("signal_hygiene") && agents.contains("audit_instrument.py"),
        "AGENTS.md must reference signal_hygiene and audit_instrument.py v4 hygiene gates"
    );
}

#[test]
fn rayleigh_nearfield_filter_usage_is_strictly_shrink_only() {
    let root = workspace_root();
    // Shrinking debt: must reach 0 in PR B (migrate to shared 3D retarded `phs::radiation`).
    let allowlist: BTreeSet<&str> = [
        "crates/amphion-core/src/instruments/chordophones/plucked/mod.rs",
        "crates/amphion-core/src/instruments/chordophones/plucked/body.rs",
        "crates/amphion-core/src/instruments/chordophones/plucked/engine.rs",
        "crates/amphion-core/src/instruments/chordophones/guitar/mod.rs",
        "crates/amphion-core/src/instruments/chordophones/guitar/body.rs",
    ]
    .into_iter()
    .collect();

    let mut files = Vec::new();
    collect_files(&root.join("crates/amphion-core/src"), &[], &mut files);
    let mut actual_files = BTreeSet::new();
    for path in files {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read core rs");
        if txt
            .lines()
            .any(|l| strip_line_comments(l).contains("RayleighNearfieldFilter"))
        {
            let rel = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            actual_files.insert(rel);
        }
    }

    let unexpected: Vec<&str> = actual_files
        .iter()
        .map(String::as_str)
        .filter(|rel| !allowlist.contains(rel))
        .collect();
    assert!(
        unexpected.is_empty(),
        "NEW RayleighNearfieldFilter usage forbidden (use shared 3D retarded phs::radiation): {unexpected:?}"
    );
}

#[test]
fn anti_backdoor_bans_dissipated_backsolve_duplicate_solvers_and_core_sanitize() {
    let root = workspace_root();
    let mut core_files = Vec::new();
    collect_files(&root.join("crates/amphion-core/src"), &[], &mut core_files);
    for path in core_files {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let is_erhu_frozen = rel.starts_with("crates/amphion-core/src/instruments/chordophones/erhu/");
        let txt = fs::read_to_string(&path).expect("read core rs");
        let lines: Vec<&str> = txt.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let code = strip_line_comments(line);
            // 1. Ban algebraic dissipated_j back-solving `(e_before - e_after)` outside frozen erhu/.
            if !is_erhu_frozen && rel.starts_with("crates/amphion-core/src/instruments/") {
                let win_start = idx.saturating_sub(4);
                let context = lines[win_start..=idx]
                    .iter()
                    .map(|l| strip_line_comments(l))
                    .collect::<Vec<_>>()
                    .join(" ");
                let is_backsolve = context.contains("dissipated")
                    && context.contains("e_before")
                    && context.contains("e_after")
                    && code.contains("e_before - e_after");
                assert!(
                    !is_backsolve,
                    "algebraic dissipated_j back-solving forbidden at {rel}:{}",
                    idx + 1
                );
            }
            // 2. Ban duplicate `fn bessel_j(` outside math/geometry.rs (erhu/ frozen allowlist).
            if code.contains("fn bessel_j(")
                && rel != "crates/amphion-core/src/math/geometry.rs"
                && !is_erhu_frozen
            {
                panic!("duplicate fn bessel_j outside math::geometry at {rel}:{}", idx + 1);
            }
            // 3. Ban duplicate `fn solve_3x3(` outside phs/junction.rs (erhu/ frozen allowlist).
            if code.contains("fn solve_3x3(")
                && rel != "crates/amphion-core/src/phs/junction.rs"
                && !is_erhu_frozen
            {
                panic!("duplicate fn solve_3x3 outside phs::junction at {rel}:{}", idx + 1);
            }
            // 4. Ban `.sanitize(` backdoor usage inside instruments/ (use strict validation).
            if rel.starts_with("crates/amphion-core/src/instruments/")
                && code.contains(".sanitize(")
            {
                panic!(
                    "PhysicalParamBound::sanitize backdoor forbidden inside amphion-core instruments at {rel}:{}",
                    idx + 1
                );
            }
        }
    }
}

fn parse_rad_hf_max_literal(code: &str) -> Option<f64> {
    for key in ["cont_rad_hf_max:", "rad_hf_max:"] {
        if let Some(pos) = code.find(key) {
            let rest = code[pos + key.len()..].trim();
            let token: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '_')
                .filter(|c| *c != '_')
                .collect();
            if let Ok(val) = token.parse::<f64>() {
                return Some(val);
            }
        }
    }
    None
}

#[test]
fn golden_angle_continuum_and_excessive_rad_hf_are_shrink_only() {
    let root = workspace_root();
    // Shrinking debt: must reach 0 in PR B (constant-density orthotropic eigenmodes).
    let golden_allowlist: BTreeSet<&str> = [
        "crates/amphion-core/src/instruments/chordophones/bowed/corpus.rs",
        "crates/amphion-core/src/instruments/chordophones/plucked/body.rs",
    ]
    .into_iter()
    .collect();
    // Shrinking debt: must reach 0 once PR A Track 3 lowers rad_hf_max <= 3.0.
    let rad_hf_allowlist: BTreeSet<&str> = [
        "crates/amphion-core/src/instruments/chordophones/guitar/body.rs",
        "crates/amphion-core/src/instruments/chordophones/guzheng/mod.rs",
        "crates/amphion-core/src/instruments/chordophones/pipa/mod.rs",
    ]
    .into_iter()
    .collect();

    let mut files = Vec::new();
    collect_files(&root.join("crates/amphion-core/src"), &[], &mut files);
    let mut actual_golden = BTreeSet::new();
    let mut actual_rad_hf = BTreeSet::new();
    for path in files {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let txt = fs::read_to_string(&path).expect("read core rs");
        let rel = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        for line in txt.lines() {
            let code = strip_line_comments(line);
            if code.contains("2.399_963") && code.contains(".sin()") {
                actual_golden.insert(rel.clone());
            }
            if let Some(val) = parse_rad_hf_max_literal(code)
                && val > 3.0
            {
                actual_rad_hf.insert(rel.clone());
            }
        }
    }

    let unexpected_golden: Vec<&str> = actual_golden
        .iter()
        .map(String::as_str)
        .filter(|rel| !golden_allowlist.contains(rel))
        .collect();
    assert!(
        unexpected_golden.is_empty(),
        "NEW golden-angle pseudo-random continuum forbidden: {unexpected_golden:?}"
    );
    let unexpected_rad_hf: Vec<&str> = actual_rad_hf
        .iter()
        .map(String::as_str)
        .filter(|rel| !rad_hf_allowlist.contains(rel))
        .collect();
    assert!(
        unexpected_rad_hf.is_empty(),
        "NEW rad_hf_max > 3.0 continuum HF inversion forbidden: {unexpected_rad_hf:?}"
    );
}

#[test]
fn preset_calibration_sample_rate_48k_floor_is_shrink_only() {
    let root = workspace_root();
    // Shrinking debt: must reach 0 in PR B (recalibrate all presets natively at >= 48000 Hz).
    let allowlist: BTreeSet<&str> = [
        "data/presets/guzheng_calibrated.json",
        "data/presets/pipa_calibrated.json",
    ]
    .into_iter()
    .collect();

    let mut presets = Vec::new();
    collect_files(&root.join("data/presets"), &[], &mut presets);
    presets.retain(|p| p.extension().and_then(|e| e.to_str()) == Some("json"));

    let mut sub_48k = BTreeSet::new();
    for path in presets {
        let rel = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let raw = fs::read_to_string(&path).expect("read preset json");
        for marker in ["calib_sr=", "\"calib_sr\":"] {
            let mut search = raw.as_str();
            while let Some(pos) = search.find(marker) {
                let tail = search[pos + marker.len()..].trim_start();
                let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(sr) = digits.parse::<u32>()
                    && sr < 48_000
                {
                    sub_48k.insert(rel.clone());
                }
                search = tail;
            }
        }
    }

    let unexpected: Vec<&str> = sub_48k
        .iter()
        .map(String::as_str)
        .filter(|rel| !allowlist.contains(rel))
        .collect();
    assert!(
        unexpected.is_empty(),
        "NEW preset calibrated below 48000 Hz is forbidden: {unexpected:?}"
    );
}
