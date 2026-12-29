//! Mechanical workspace invariants replacing prose rules in `AGENTS.md`,
//! naming conventions, clean-room boundaries, WASM32/WebGPU portability,
//! and benchmark provenance hygiene.

use amphion_core::MacroParams;
use amphion_core::instruments::{InstrumentId, WorkloadClass};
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
    let banned_substrings = [
        "expression_gamma",
        "_power",
        "_boost",
        "_eq",
        "_magic",
        "_hack",
    ];
    // Pre-existing serialized preset key grandfathered strictly as debt of size 1;
    // zero new `*_curve` parameters may be introduced.
    let grandfathered_curve_keys = ["mallet.velocity_curve"];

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
            for bad in banned_substrings {
                assert!(
                    !spec.name.contains(bad),
                    "{}: param '{}' uses banned toy/hack token '{bad}'",
                    id.slug(),
                    spec.name
                );
            }
            if spec.name.contains("_curve") {
                assert!(
                    grandfathered_curve_keys.contains(&spec.name),
                    "{}: new '_curve' parameter '{}' is forbidden; use SI physical parameters",
                    id.slug(),
                    spec.name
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
                inst.export_gpu_modal_tables().is_none(),
                "{}: CpuSimdNative must not export duplicate GPU modal tables",
                id.slug()
            );
        }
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
