//! Workspace architectural contract tests covering P0.2, P0.3, and P0.4:
//! - Single-authority [`InstrumentId`] registry & strict [`apply_preset`] trust boundary
//! - Explicit `PARAM_METADATA[12]` `"body.room_mix"` macro & frozen FNV-1a host ABI
//! - Single authoritative live-SR PostMixer [`ModalBodyTableExport`] (Piano live SR with
//!   0-cent prewarping, odd-prime FDN coprimality, `sqrt(48k/sr)` Givens scaling, dynamic
//!   `required_fdn_stride`, 3-port longitudinal rosin drive, scalar `fdn_lp_alpha`, ExactZoh rejection)

#![forbid(unsafe_code)]

use amphion_core::instruments::chordophones::ConcertViolin;
use amphion_core::instruments::keyboard::{
    CanonicalDiscreteSpec, ConcertPiano, FDN_CHANNELS, SB_MODES, SR_HOST, UPPER_GPU_MODES,
    build_full_4096_tables, load_yamaha_c5_canonical_spec,
};
use amphion_core::instruments::{
    DefaultPresetSpec, Instrument, InstrumentFamily, InstrumentId, ModalBodyCouplingSlices,
    ModalBodyTableExport, PhysicalCalibrationPreset, PresetError, WorkloadClass, apply_preset,
    parse_and_apply_preset, parse_preset_json, validate_physical_param_bounds,
};
use amphion_core::phs::cavity_fdn::apply_unitary_mixer;
use amphion_core::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, UnitaryFdnBank,
};
use amphion_core::{
    DEFAULT_ROOM_MIX, INSTRUMENT_PARAM_ID, MacroParams, PARAM_METADATA, ROOM_MIX_PARAM_ID,
    macro_params_json_schema, param_id,
};
use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::Path;

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

// ============================================================================
// P0.2: Single-Authority Registry & Strict Preset Trust Boundary
// ============================================================================

#[test]
fn registry_descriptors_are_unique_bijective_and_paths_exist() {
    let all = InstrumentId::all();
    assert_eq!(all.len(), 12);

    let root = workspace_root();
    let mut slugs = BTreeSet::new();
    let mut display_names = BTreeSet::new();

    for &id in all {
        let desc = id.descriptor();
        assert_eq!(desc.id, id);
        assert!(!desc.slug.is_empty() && desc.slug.is_ascii());
        assert!(slugs.insert(desc.slug), "duplicate slug {}", desc.slug);
        assert!(!desc.display_name.is_empty());
        assert!(
            display_names.insert(desc.display_name),
            "duplicate display name {}",
            desc.display_name
        );
        assert_eq!(InstrumentId::from_slug(desc.slug), Some(id));
        assert!((desc.default_room_mix - DEFAULT_ROOM_MIX).abs() <= 1e-12);

        if let Some(rel) = desc.default_preset.relpath() {
            assert!(
                root.join(rel).is_file(),
                "{}: missing default preset path {rel}",
                desc.slug
            );
        }
        if let Some(rel) = desc.default_bptt_relpath {
            assert!(
                root.join(rel).is_file(),
                "{}: missing default BPTT preset path {rel}",
                desc.slug
            );
        }
    }

    // Strict canonical slug grammar only (zero legacy short-alias backdoors in amphion-core).
    for non_canonical in ["unknown_instrument", "violin", "cello", "guitar", "snare", "gong", "piano"] {
        assert_eq!(InstrumentId::from_slug(non_canonical), None);
    }

    // Typed DefaultPresetSpec separates Piano CanonicalDiscreteSpec, Harpsichord pure SI defaults,
    // and PhysicalCalibrationPreset assets.
    assert!(matches!(
        InstrumentId::ConcertPiano.descriptor().default_preset,
        DefaultPresetSpec::CanonicalPiano(_)
    ));
    assert_eq!(
        InstrumentId::Harpsichord.descriptor().default_preset,
        DefaultPresetSpec::None
    );
    for &id in all
        .iter()
        .filter(|&&id| id != InstrumentId::ConcertPiano && id != InstrumentId::Harpsichord)
    {
        assert!(
            matches!(id.descriptor().default_preset, DefaultPresetSpec::Physical(_)),
            "{} must declare DefaultPresetSpec::Physical",
            id.slug()
        );
    }

    // Single-fastest-backend workload partition verification (sole authority = descriptor).
    assert_eq!(
        InstrumentId::ConcertPiano.descriptor().workload_class,
        WorkloadClass::GpuSplitUpper
    );
    assert_eq!(
        InstrumentId::BronzeGong.descriptor().workload_class,
        WorkloadClass::GpuAutonomousShell
    );
    for id in [
        InstrumentId::Harpsichord,
        InstrumentId::ConcertViolin,
        InstrumentId::BowedCello,
        InstrumentId::Erhu,
        InstrumentId::ClassicalGuitar,
        InstrumentId::Guzheng,
        InstrumentId::Pipa,
        InstrumentId::SnareDrum,
        InstrumentId::Timpani,
        InstrumentId::Marimba,
    ] {
        assert_eq!(
            id.descriptor().workload_class,
            WorkloadClass::CpuSimdNative,
            "{} must stay CpuSimdNative",
            id.slug()
        );
    }

    assert_eq!(
        InstrumentId::ConcertPiano.descriptor().family,
        InstrumentFamily::Keyboard
    );
    assert_eq!(
        InstrumentId::Harpsichord.descriptor().family,
        InstrumentFamily::Keyboard
    );
    assert_eq!(
        InstrumentId::ConcertViolin.descriptor().family,
        InstrumentFamily::Chordophone
    );
    assert_eq!(
        InstrumentId::SnareDrum.descriptor().family,
        InstrumentFamily::Membranophone
    );
    assert_eq!(
        InstrumentId::BronzeGong.descriptor().family,
        InstrumentFamily::Idiophone
    );
}

#[test]
fn registry_create_validates_sr_bounds_and_spec_defaults() {
    for bad_sr in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
        assert!(InstrumentId::ConcertViolin.create(bad_sr).is_err());
    }

    // Erhu is isolated solely due to active collaborator freeze on `erhu/` and `erhu_calibrated.json`.
    // ConcertPiano's typed `DefaultPresetSpec::CanonicalPiano` constructor embeds the calibrated
    // 166-dim Stage-1/Stage-2 vector, whose spec `default_value = 0.0` means "zero calibration delta".
    let frozen_collaborator_exempt = [InstrumentId::Erhu, InstrumentId::ConcertPiano];

    for &id in InstrumentId::all() {
        let mut inst = id
            .create(48_000.0)
            .unwrap_or_else(|e| panic!("failed to create {}: {e}", id.slug()));
        validate_physical_param_bounds(inst.as_ref())
            .unwrap_or_else(|v| panic!("{} param contract violations: {v:?}", id.slug()));
        assert!(inst.apply_body_bptt_preset(None).is_ok());

        let specs = inst.physical_param_specs().to_vec();
        let mut live = vec![f64::NAN; specs.len()];
        inst.get_physical_params(&mut live);

        if !frozen_collaborator_exempt.contains(&id) {
            for (spec, &val) in specs.iter().zip(&live) {
                assert!(
                    (val - spec.default_value).abs() <= 1e-9,
                    "{} default drift on {}: live={val} vs spec={}",
                    id.slug(),
                    spec.name,
                    spec.default_value
                );
            }
        }

        // Applying every spec.default_value must succeed and leave zero drift across all 9 instruments.
        let defaults: Vec<f64> = specs.iter().map(|s| s.default_value).collect();
        inst.apply_physical_params(&defaults)
            .unwrap_or_else(|e| panic!("applying spec defaults failed for {}: {e}", id.slug()));
        validate_physical_param_bounds(inst.as_ref())
            .unwrap_or_else(|v| panic!("{} post-defaults violations: {v:?}", id.slug()));
        inst.get_physical_params(&mut live);
        for (spec, &val) in specs.iter().zip(&live) {
            assert!(
                (val - spec.default_value).abs() <= 1e-9,
                "{} post-defaults drift on {}: live={val} vs spec={}",
                id.slug(),
                spec.name,
                spec.default_value
            );
        }
    }
}

#[test]
fn apply_preset_strictly_rejects_mismatched_and_invalid_inputs_atomically() {
    // 1. Cross-instrument protection: Violin and Cello share 100% identical parameter names,
    //    so a Violin preset MUST be rejected when targeted at BowedCello!
    let mut cello = InstrumentId::BowedCello.create(48_000.0).unwrap();
    let cello_specs = cello.physical_param_specs().to_vec();
    let mut cello_initial = vec![0.0_f64; cello_specs.len()];
    cello.get_physical_params(&mut cello_initial);
    let violin_preset = PhysicalCalibrationPreset {
        instrument: InstrumentId::ConcertViolin.slug().into(),
        params: vec![(
            cello_specs[0].name.into(),
            0.5 * (cello_specs[0].min + cello_specs[0].max),
        )],
        calibration_provenance: None,
    };
    assert_eq!(
        apply_preset(InstrumentId::BowedCello, cello.as_mut(), &violin_preset),
        Err(PresetError::InstrumentMismatch {
            expected: "bowed_cello",
            actual: "concert_violin".into(),
        })
    );
    let mut cello_after = vec![0.0_f64; cello_specs.len()];
    cello.get_physical_params(&mut cello_after);
    assert_eq!(cello_after, cello_initial);

    let mut inst = InstrumentId::ConcertViolin.create(48_000.0).unwrap();
    let specs = inst.physical_param_specs().to_vec();
    assert!(specs.len() >= 2);
    let mut initial = vec![0.0_f64; specs.len()];
    inst.get_physical_params(&mut initial);

    let key0 = specs[0].name.to_string();
    let key1 = specs[1].name.to_string();
    let mid0 = 0.5 * (specs[0].min + specs[0].max);
    let mid1 = 0.5 * (specs[1].min + specs[1].max);

    // 2. Unknown key rejected atomically (even when preceded by a valid key).
    let unknown = PhysicalCalibrationPreset {
        instrument: "concert_violin".into(),
        params: vec![(key0.clone(), mid0), ("nonexistent.param".into(), 1.0)],
        calibration_provenance: None,
    };
    assert_eq!(
        apply_preset(InstrumentId::ConcertViolin, inst.as_mut(), &unknown),
        Err(PresetError::UnknownParameter {
            name: "nonexistent.param".into()
        })
    );
    let mut after = vec![0.0_f64; specs.len()];
    inst.get_physical_params(&mut after);
    assert_eq!(after, initial, "failed apply_preset must not mutate state");

    // 3. Duplicate key rejected atomically.
    let dup = PhysicalCalibrationPreset {
        instrument: "concert_violin".into(),
        params: vec![(key0.clone(), mid0), (key0.clone(), specs[0].default_value)],
        calibration_provenance: None,
    };
    assert_eq!(
        apply_preset(InstrumentId::ConcertViolin, inst.as_mut(), &dup),
        Err(PresetError::DuplicateParameter { name: key0.clone() })
    );
    inst.get_physical_params(&mut after);
    assert_eq!(after, initial);

    // 4. Non-finite values (NaN, +inf, -inf) rejected atomically.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let non_finite = PhysicalCalibrationPreset {
            instrument: "concert_violin".into(),
            params: vec![(key0.clone(), mid0), (key1.clone(), bad)],
            calibration_provenance: None,
        };
        let err = apply_preset(InstrumentId::ConcertViolin, inst.as_mut(), &non_finite).unwrap_err();
        assert!(
            matches!(err, PresetError::NonFiniteValue { ref name, .. } if name == &key1),
            "expected NonFiniteValue for {bad}, got {err:?}"
        );
        inst.get_physical_params(&mut after);
        assert_eq!(after, initial);
    }

    // 5. Out-of-bounds (below min and above max) rejected atomically.
    for oob in [specs[1].min - 1e-3, specs[1].max + 1e-3] {
        let bad_bounds = PhysicalCalibrationPreset {
            instrument: "concert_violin".into(),
            params: vec![(key0.clone(), mid0), (key1.clone(), oob)],
            calibration_provenance: None,
        };
        assert_eq!(
            apply_preset(InstrumentId::ConcertViolin, inst.as_mut(), &bad_bounds),
            Err(PresetError::OutOfBounds {
                name: key1.clone(),
                value: oob,
                min: specs[1].min,
                max: specs[1].max,
            })
        );
        inst.get_physical_params(&mut after);
        assert_eq!(after, initial);
    }

    // 6. Valid preset applies cleanly (both struct and wasm32-clean JSON string entry points).
    let valid = PhysicalCalibrationPreset {
        instrument: "concert_violin".into(),
        params: vec![(key0.clone(), mid0), (key1.clone(), mid1)],
        calibration_provenance: None,
    };
    apply_preset(InstrumentId::ConcertViolin, inst.as_mut(), &valid).unwrap();
    inst.get_physical_params(&mut after);
    assert!((after[0] - mid0).abs() <= 1e-12);
    assert!((after[1] - mid1).abs() <= 1e-12);

    assert!(matches!(
        parse_preset_json("{not valid json"),
        Err(PresetError::InvalidJson(_))
    ));
    let valid_json = serde_json::to_string(&PhysicalCalibrationPreset {
        instrument: "concert_violin".into(),
        params: vec![(key0.clone(), specs[0].default_value)],
        calibration_provenance: None,
    })
    .unwrap();
    parse_and_apply_preset(InstrumentId::ConcertViolin, inst.as_mut(), &valid_json).unwrap();
    inst.get_physical_params(&mut after);
    assert!((after[0] - specs[0].default_value).abs() <= 1e-12);
}

#[test]
fn checked_in_healthy_calibration_presets_pass_strict_apply_preset() {
    let root = workspace_root();

    // ConcertPiano CanonicalDiscreteSpec validates cleanly through its typed spec variant.
    let DefaultPresetSpec::CanonicalPiano(piano_rel) =
        InstrumentId::ConcertPiano.descriptor().default_preset
    else {
        panic!("ConcertPiano must declare DefaultPresetSpec::CanonicalPiano");
    };
    let piano_txt = std::fs::read_to_string(root.join(piano_rel)).unwrap();
    let piano_spec = CanonicalDiscreteSpec::from_json_str(&piano_txt).unwrap();
    assert!(piano_spec.post_eq_bypass);

    // All unfrozen Stage-1 presets MUST pass strict apply_preset verbatim (zero slug rewriting!).
    // `Erhu` (`data/presets/erhu_calibrated.json`) stays isolated solely due to collaborator freeze.
    for id in [
        InstrumentId::ConcertViolin,
        InstrumentId::BowedCello,
        InstrumentId::ClassicalGuitar,
        InstrumentId::Guzheng,
        InstrumentId::Pipa,
        InstrumentId::SnareDrum,
        InstrumentId::Timpani,
        InstrumentId::Marimba,
        InstrumentId::BronzeGong,
    ] {
        let DefaultPresetSpec::Physical(rel) = id.descriptor().default_preset else {
            panic!("{} must declare DefaultPresetSpec::Physical", id.slug());
        };
        let txt = std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let preset: PhysicalCalibrationPreset = serde_json::from_str(&txt)
            .unwrap_or_else(|e| panic!("failed to parse {rel}: {e}"));
        let mut inst = id.create(48_000.0).unwrap();
        apply_preset(id, inst.as_mut(), &preset)
            .unwrap_or_else(|e| panic!("strict apply_preset failed for {rel}: {e}"));
        validate_physical_param_bounds(inst.as_ref())
            .unwrap_or_else(|v| panic!("post-preset violations for {rel}: {v:?}"));

        // Checked-in Stage-2 BPTT overlays must apply cleanly through `dyn Instrument`.
        if let Some(bptt_rel) = id.descriptor().default_bptt_relpath {
            let bptt_txt = std::fs::read_to_string(root.join(bptt_rel))
                .unwrap_or_else(|e| panic!("failed to read {bptt_rel}: {e}"));
            let bptt: amphion_core::instruments::PassiveBodyBpttPreset =
                serde_json::from_str(&bptt_txt)
                    .unwrap_or_else(|e| panic!("failed to parse {bptt_rel}: {e}"));
            assert_eq!(bptt.instrument, id.slug(), "{bptt_rel} slug mismatch");
            inst.apply_body_bptt_preset(Some(&bptt))
                .unwrap_or_else(|e| panic!("dyn apply_body_bptt_preset failed for {bptt_rel}: {e}"));
            inst.apply_body_bptt_preset(None)
                .unwrap_or_else(|e| panic!("dyn clear BPTT failed for {}: {e}", id.slug()));
        }
    }

    // `#[serde(deny_unknown_fields)]` rejects unknown JSON fields at the trust boundary.
    assert!(serde_json::from_str::<PhysicalCalibrationPreset>(
        r#"{"instrument":"timpani","params":[],"unexpected_field":1}"#
    )
    .is_err());
    assert!(serde_json::from_str::<MacroParams>(
        r#"{"exciter_hardness":0.5,"exciter_position":0.5,"exciter_friction":0.5,"resonator_inharmonicity":0.5,"resonator_decay_time":0.5,"resonator_brightness":0.5,"resonator_detune_stereo":0.5,"body_coupling":0.5,"body_size":0.5,"body_nonlinearity":0.5,"room_mix":0.5,"perf_damping_pedal":0.0,"bogus":1.0}"#
    )
    .is_err());
    assert!(serde_json::from_str::<amphion_core::instruments::PassiveBodyBpttPreset>(
        r#"{"instrument":"concert_violin","bounds":{"f_min_hz":100,"f_max_hz":10000,"rbf_width":0,"sigma_min_s_inv":1,"sigma_max_s_inv":100,"max_admittance_log":0.1,"max_rad_log":0.1,"fdn_phi_min_rad":0.001,"fdn_phi_max_rad":0.1,"fdn_gain_min":0.1,"fdn_gain_max":0.9,"max_fdn_rad_log":0.1},"damp_knots":[0],"admittance_knots":[0],"rad_gain_knots":[0],"rad_parity_knots":[],"fdn_phi_logits":[],"fdn_gain_logits":[],"fdn_rad_log":[],"bogus":1}"#
    )
    .is_err());
}

// ============================================================================
// P0.3: Single 12-Param `body.room_mix` Macro Surface (Zero Legacy Mic-Distance Knob)
// ============================================================================

#[test]
fn room_mix_replaces_mic_distance_at_index_10_with_clean_12_param_surface() {
    assert_eq!(PARAM_METADATA.len(), 12);

    let expected_12 = [
        ("exciter.hardness", 0x777f_4959_u32),
        ("exciter.position", 0x0596_9164),
        ("exciter.friction", 0xc9b0_bf29),
        ("resonator.inharmonicity", 0xb142_4d0e),
        ("resonator.decay_time", 0xc91f_be8c),
        ("resonator.brightness", 0xe67f_0749),
        ("resonator.detune_stereo", 0x493f_8bd0),
        ("body.coupling", 0x61bb_8b9a),
        ("body.size", 0x9f41_2790),
        ("body.nonlinearity", 0x1c6d_bec7),
        ("body.room_mix", 0xdf0b_2ba3),
        ("perf.damping_pedal", 0xe4e4_d97d),
    ];
    for (idx, (slug, expected_id)) in expected_12.into_iter().enumerate() {
        assert_eq!(PARAM_METADATA[idx].slug, slug);
        assert_eq!(PARAM_METADATA[idx].param_id(), expected_id);
    }

    // No dead `body.mic_distance` entry remains in PARAM_METADATA.
    assert!(!PARAM_METADATA.iter().any(|m| m.slug == "body.mic_distance"));

    let rm = PARAM_METADATA[10];
    assert_eq!(rm.slug, "body.room_mix");
    assert_eq!(rm.group, "Body");
    assert_eq!(rm.default_value, DEFAULT_ROOM_MIX);
    assert_eq!(rm.default_value, 0.5);
    assert_eq!(rm.param_id(), ROOM_MIX_PARAM_ID);
    assert_eq!(ROOM_MIX_PARAM_ID, param_id("body.room_mix"));

    let mut ids: Vec<u32> = PARAM_METADATA.iter().map(|m| m.param_id()).collect();
    ids.push(INSTRUMENT_PARAM_ID);
    let total = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), total);

    let defaults = MacroParams::default();
    assert_eq!(defaults.room_mix, 0.5);
    assert_eq!(defaults.as_array()[10], 0.5);
    assert!(defaults.is_valid());

    let bad = MacroParams {
        room_mix: f64::NAN,
        ..defaults
    };
    assert!(!bad.is_valid());
    assert_eq!(bad.sanitized().room_mix, DEFAULT_ROOM_MIX);
    assert_eq!(
        (MacroParams {
            room_mix: -0.5,
            ..defaults
        })
        .sanitized()
        .room_mix,
        0.0
    );
    assert_eq!(
        (MacroParams {
            room_mix: 2.5,
            ..defaults
        })
        .sanitized()
        .room_mix,
        1.0
    );

    // JSON serialization uses canonical `"room_mix"` matching `macro_params_json_schema()`.
    let json = serde_json::to_string(&defaults).unwrap();
    assert!(json.contains("\"room_mix\":0.5"));
    assert!(!json.contains("body_mic_distance"));
    let roundtrip: MacroParams = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, defaults);

    let schema = macro_params_json_schema();
    assert!(schema["properties"]["params"]["properties"]["room_mix"].is_object());
    assert!(schema["properties"]["params"]["properties"]["body_mic_distance"].is_null());
}

#[test]
fn concert_piano_exports_live_sr_gpu_modal_tables_and_cpu_native_returns_none() {
    let mut piano = ConcertPiano::new(SR_HOST).unwrap();
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        piano.prepare(sr, 128).unwrap();
        let export = piano
            .export_gpu_modal_tables()
            .expect("ConcertPiano must export live-SR ModalBodyTableExport");
        export.validate().unwrap();
        assert_eq!(export.sample_rate_hz, sr);
        assert_eq!(export.upper_modes, UPPER_GPU_MODES);
        assert_eq!(export.core_modes, 0);
        assert_eq!(export.fdn_channels, FDN_CHANNELS);
        assert_eq!(export.fdn_mixer, FdnMixerKind::Fwht64);
        assert_eq!(export.fdn_lp_alpha, 1.0_f32);
        if sr >= 96_000.0 {
            assert_eq!(export.required_fdn_stride(), 8192);
        } else {
            assert_eq!(export.required_fdn_stride(), 4096);
        }
    }

    // All CpuSimdNative instruments have no GPU modal table export shadow or body_gpu_spec.
    for &id in InstrumentId::all() {
        if id.descriptor().workload_class == WorkloadClass::CpuSimdNative {
            let inst = id.create(SR_HOST).unwrap();
            assert!(
                inst.export_gpu_modal_tables().is_none(),
                "{} is CpuSimdNative and must not export GPU tables",
                id.slug()
            );
            assert!(
                inst.body_gpu_spec().is_none(),
                "{} is CpuSimdNative and must return body_gpu_spec() == None",
                id.slug()
            );
        }
    }
}

// ============================================================================
// P0.4: Single Authoritative Live-SR PostMixer ModalBodyTableExport
// ============================================================================

#[test]
fn piano_modal_export_matches_48k_canonical_cures_live_sr_freeze_and_preserves_coprimality() {
    let canonical = load_yamaha_c5_canonical_spec().unwrap();
    let ops = &canonical.ops_f64;
    let (_, legacy_48k) = build_full_4096_tables(ops);

    // 1. At 48 kHz with room_mix = 1.0: bit-compatible with legacy `build_full_4096_tables`.
    let exp_48k =
        ModalBodyTableExport::from_piano_vibro_operators(ops, SR_HOST, 1.0, true).unwrap();
    exp_48k.validate().unwrap();
    assert_eq!(exp_48k.sample_rate_hz, SR_HOST);
    assert_eq!(exp_48k.upper_modes, UPPER_GPU_MODES);
    assert_eq!(exp_48k.core_modes, SB_MODES);
    assert_eq!(exp_48k.n_drive_ports, 2);
    assert_eq!(exp_48k.fdn_channels, FDN_CHANNELS);
    assert_eq!(exp_48k.fdn_mixer, FdnMixerKind::Fwht64);
    assert_eq!(exp_48k.fdn_lp_alpha, 1.0_f32);
    assert_eq!(exp_48k.required_fdn_stride(), 4096);
    assert_eq!(exp_48k.fdn_lens, legacy_48k.fdn_lens);
    assert_eq!(exp_48k.core_rad_f32, legacy_48k.core_rad);
    for (a, b) in exp_48k
        .upper_params_f32
        .iter()
        .zip(&legacy_48k.upper_params)
    {
        assert!((a - b).abs() < 1e-5, "48k upper mismatch: {a} vs {b}");
    }
    for (a, b) in exp_48k.fdn_params_f32.iter().zip(&legacy_48k.fdn_params) {
        assert!((a - b).abs() < 1e-5, "48k fdn mismatch: {a} vs {b}");
    }

    // 2. Port-only mode (`include_core_rad = false`).
    let port_only =
        ModalBodyTableExport::from_piano_vibro_operators(ops, SR_HOST, 1.0, false).unwrap();
    assert_eq!(port_only.core_modes, 0);
    assert!(port_only.core_rad_f32.is_empty());

    // 3. Live SR at 44.1 kHz & 96 kHz: 0-cent pitch invariance, pairwise coprime odd primes,
    //    dynamic required_fdn_stride, RT60 invariance, and sqrt(48k/sr) Givens angle scaling!
    let exp_96k =
        ModalBodyTableExport::from_piano_vibro_operators(ops, 96_000.0, 1.0, false).unwrap();
    let exp_44k =
        ModalBodyTableExport::from_piano_vibro_operators(ops, 44_100.0, 1.0, false).unwrap();
    exp_96k.validate().unwrap();
    exp_44k.validate().unwrap();

    // At 96 kHz, max delay (~5723) exceeds 4096 so required_fdn_stride scales to 8192!
    assert_eq!(exp_96k.required_fdn_stride(), 8192);
    assert!(exp_96k.fdn_lens.iter().all(|&l| l <= exp_96k.required_fdn_stride()));

    // All 64 delays at 96 kHz & 44.1 kHz must be distinct odd primes (pairwise coprime, gcd == 1).
    for (label, exp) in [("96k", &exp_96k), ("44.1k", &exp_44k)] {
        let uniq: BTreeSet<u32> = exp.fdn_lens.iter().copied().collect();
        assert_eq!(uniq.len(), FDN_CHANNELS, "{label} FDN lengths not distinct");
        for i in 0..FDN_CHANNELS {
            assert_eq!(exp.fdn_lens[i] % 2, 1, "{label} ch {i} delay is even");
            for j in (i + 1)..FDN_CHANNELS {
                assert_eq!(
                    gcd_u32(exp.fdn_lens[i], exp.fdn_lens[j]),
                    1,
                    "{label} delays {i},{j} share factor"
                );
            }
        }
    }

    // Continuous RT60 preservation & sqrt(48k/sr) Givens energy-drain invariance at 96 kHz.
    for c in 0..FDN_CHANNELS {
        let tau48 = f64::from(exp_48k.fdn_lens[c]) / SR_HOST;
        let tau96 = f64::from(exp_96k.fdn_lens[c]) / 96_000.0;
        let rt48 = -6.907_755_278_982_137 * tau48 / f64::from(exp_48k.fdn_params_f32[c * 5 + 2]).ln();
        let rt96 = -6.907_755_278_982_137 * tau96 / f64::from(exp_96k.fdn_params_f32[c * 5 + 2]).ln();
        assert!((rt96 - rt48).abs() / rt48 < 1e-4, "ch {c}: rt96={rt96} vs rt48={rt48}");

        let phi48 = f64::from(exp_48k.fdn_params_f32[c * 5 + 1])
            .atan2(f64::from(exp_48k.fdn_params_f32[c * 5]));
        let phi96 = f64::from(exp_96k.fdn_params_f32[c * 5 + 1])
            .atan2(f64::from(exp_96k.fdn_params_f32[c * 5]));
        let expected_phi96 = phi48 * (SR_HOST / 96_000.0).sqrt();
        assert!(
            (phi96 - expected_phi96).abs() < 1e-5,
            "ch {c}: phi96={phi96} vs expected={expected_phi96}"
        );
    }

    // 0.00-cent SR pitch invariance across low, mid, and high (~8 kHz+) upper modes!
    let discrete_freq_hz = |exp: &ModalBodyTableExport, m: usize| -> f64 {
        let cs = f64::from(exp.upper_params_f32[m * 7]);
        let sn = f64::from(exp.upper_params_f32[m * 7 + 1]);
        let a = sn / (1.0 + cs);
        (exp.sample_rate_hz / PI) * a.atan()
    };
    for m in [0_usize, 32, 63, 1000, 2500] {
        let f48 = discrete_freq_hz(&exp_48k, m);
        let f96 = discrete_freq_hz(&exp_96k, m);
        let f44 = discrete_freq_hz(&exp_44k, m);
        let cents_96 = 1200.0 * (f96 / f48).log2().abs();
        let cents_44 = 1200.0 * (f44 / f48).log2().abs();
        assert!(cents_96 < 0.05, "mode {m}: 96k drift {cents_96} cents");
        assert!(cents_44 < 0.05, "mode {m}: 44.1k drift {cents_44} cents");
    }

    // Continuous decay and drive-impulse scaling at 96 kHz.
    let dc_48 = f64::from(exp_48k.upper_params_f32[2]);
    let dc_96 = f64::from(exp_96k.upper_params_f32[2]);
    assert!((dc_96 - dc_48.sqrt()).abs() < 1e-5);
    let bwv_48 = f64::from(exp_48k.upper_params_f32[3]);
    let bwv_96 = f64::from(exp_96k.upper_params_f32[3]);
    assert!((bwv_96 - 0.5 * bwv_48).abs() < 1e-6);

    // Continuous room_mix scaling (0.0 = strict dry, 0.35 = smooth partial angle & rad).
    let dry = ModalBodyTableExport::from_piano_vibro_operators(ops, SR_HOST, 0.0, false).unwrap();
    let mid = ModalBodyTableExport::from_piano_vibro_operators(ops, SR_HOST, 0.35, false).unwrap();
    for c in 0..FDN_CHANNELS {
        let b = c * 5;
        assert_eq!(dry.fdn_params_f32[b], 1.0);
        assert_eq!(dry.fdn_params_f32[b + 1], 0.0);
        assert_eq!(dry.fdn_params_f32[b + 3], 0.0);
        assert_eq!(dry.fdn_params_f32[b + 4], 0.0);
        let phi_full = f64::from(exp_48k.fdn_params_f32[b + 1])
            .atan2(f64::from(exp_48k.fdn_params_f32[b]));
        let phi_mid =
            f64::from(mid.fdn_params_f32[b + 1]).atan2(f64::from(mid.fdn_params_f32[b]));
        assert!((phi_mid - 0.35 * phi_full).abs() < 1e-5);
    }
    for bad_mix in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(ModalBodyTableExport::from_piano_vibro_operators(ops, SR_HOST, bad_mix, false).is_err());
    }
}

#[test]
fn bowed_three_port_export_preserves_longitudinal_isometry_lp_alpha_and_post_mixer() {
    let sr = 48_000.0;
    let violin = ConcertViolin::new(sr).unwrap();
    let corpus = violin.corpus();
    let coupling = ModalBodyCouplingSlices {
        bridge_v: &corpus.bridge_v_acc.phi,
        bridge_h: &corpus.bridge_h_acc.phi,
        bridge_l: Some(&corpus.bridge_l_acc.phi),
        rad_l: &corpus.rad_l,
        rad_r: &corpus.rad_r,
    };

    let export = ModalBodyTableExport::from_modal_and_fdn(
        &corpus.shell_bank,
        coupling,
        corpus.fdn(),
        &corpus.fdn_modes,
        512,
        sr,
        0.35,
    )
    .unwrap();
    export.validate().unwrap();

    assert_eq!(export.upper_modes, 512);
    assert_eq!(export.n_drive_ports, 3);
    assert_eq!(export.upper_bw_l_f32.len(), 512);
    assert_eq!(export.fdn_channels, 16);
    assert_eq!(export.fdn_mixer, FdnMixerKind::Fwht16);
    assert_eq!(export.required_fdn_stride(), 2048);

    // Scalar `fdn_lp_alpha` matches live UnitaryFdnBank and `fgain` is un-folded.
    let fdn = corpus.fdn();
    assert!((f64::from(export.fdn_lp_alpha) - fdn.lp_alpha).abs() < 1e-6);
    for ch in 0..16 {
        assert!((f64::from(export.fdn_params_f32[ch * 5 + 2]) - fdn.gain[ch]).abs() < 1e-6);
    }

    // Exact energy-isometric sums of squares across all 3 drive ports!
    let nyq = 0.44 * sr;
    let active = |k: usize| {
        let f = corpus.shell_bank.freq_hz[k] * corpus.shell_bank.pitch_ratio;
        corpus.shell_bank.omega_prewarped[k] > 0.0 && f > 0.0 && f < nyq
    };
    let n_src = corpus.rad_l.len();
    let ref_bv2: f64 = (0..n_src)
        .filter(|&k| active(k))
        .map(|k| corpus.bridge_v_acc.phi[k].powi(2))
        .sum();
    let ref_bh2: f64 = (0..n_src)
        .filter(|&k| active(k))
        .map(|k| corpus.bridge_h_acc.phi[k].powi(2))
        .sum();
    let ref_bl2: f64 = (0..n_src)
        .filter(|&k| active(k))
        .map(|k| corpus.bridge_l_acc.phi[k].powi(2))
        .sum();
    let got_bv2: f64 = (0..512)
        .map(|m| f64::from(export.upper_params_f32[m * 7 + 3]).powi(2))
        .sum();
    let got_bh2: f64 = (0..512)
        .map(|m| f64::from(export.upper_params_f32[m * 7 + 4]).powi(2))
        .sum();
    let got_bl2: f64 = export
        .upper_bw_l_f32
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum();
    assert!(ref_bl2 > 0.0);
    assert!((got_bv2 - ref_bv2).abs() / ref_bv2 < 1e-4);
    assert!((got_bh2 - ref_bh2).abs() / ref_bh2 < 1e-4);
    assert!((got_bl2 - ref_bl2).abs() / ref_bl2 < 1e-4);

    // Strict true-dry `room_mix == 0.0` zeroes all FDN coupling angles & radiation taps.
    let dry = ModalBodyTableExport::from_modal_and_fdn(
        &corpus.shell_bank,
        coupling,
        corpus.fdn(),
        &corpus.fdn_modes,
        512,
        sr,
        0.0,
    )
    .unwrap();
    for ch in 0..16 {
        let base = ch * 5;
        assert_eq!(dry.fdn_params_f32[base], 1.0);
        assert_eq!(dry.fdn_params_f32[base + 1], 0.0);
        assert_eq!(dry.fdn_params_f32[base + 3], 0.0);
        assert_eq!(dry.fdn_params_f32[base + 4], 0.0);
    }

    // Legacy ChordophoneGpuBodyTables adapter: converts PreMixer -> PostMixer AND bypasses
    // scalar fdn_lp_alpha = 1.0 so pre-folded fgain is never double-attenuated by |H_lp|^2!
    let legacy_tbl = violin.gpu_body_tables();
    let adapted = ModalBodyTableExport::from_chordophone_tables(
        &legacy_tbl,
        sr,
        ModalDiscretization::PrewarpedCayley,
    )
    .unwrap();
    assert_eq!(adapted.n_drive_ports, 2);
    assert_eq!(adapted.fdn_lp_alpha, 1.0_f32);
    let x: Vec<f64> = (0..16).map(|c| ((c as f64 + 0.5) * 1.31).sin()).collect();
    let mut ux = x.clone();
    apply_unitary_mixer(FdnMixerKind::Fwht16, &mut ux);
    let pre_l: f64 = (0..16)
        .map(|c| f64::from(legacy_tbl.fdn_params_f32[c * 5 + 3]) * x[c])
        .sum();
    let post_l: f64 = (0..16)
        .map(|c| f64::from(adapted.fdn_params_f32[c * 5 + 3]) * ux[c])
        .sum();
    assert!((pre_l - post_l).abs() < 1e-4, "adapted PostMixer L mismatch: {pre_l} vs {post_l}");

    let upgraded = adapted.with_longitudinal_drive(&export.upper_bw_l_f32).unwrap();
    assert_eq!(upgraded.n_drive_ports, 3);
    assert_eq!(upgraded.upper_bw_l_f32.len(), 512);
}

#[test]
fn post_mixer_isometry_holds_for_all_unitary_mixers_and_exact_zoh_is_rejected() {
    let sr = 48_000.0;
    let mixers = [
        FdnMixerKind::Fwht64,
        FdnMixerKind::Fwht16,
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 0.8,
            couple_sin: 0.6,
        },
    ];

    for mixer in mixers {
        let ch = mixer.channels();
        let n_modes = ch.max(32);
        let freqs: Vec<f64> = (0..n_modes).map(|k| 180.0 + 110.0 * k as f64).collect();
        let sigmas: Vec<f64> = (0..n_modes).map(|k| 5.0 + 0.3 * k as f64).collect();
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs.clone(),
                sigma_s_inv: sigmas.clone(),
                inv_mass: vec![1.0; n_modes],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let delays: Vec<f64> = (0..ch).map(|c| (173 + 17 * c) as f64 / sr).collect();
        let mut fdn =
            UnitaryFdnBank::new(mixer, &delays, &vec![0.5; ch], 3_800.0, sr, 96_000.0).unwrap();
        for c in 0..ch {
            fdn.set_port_angle(c, 0.05);
            fdn.rad_l[c] = ((c as f64 + 1.0) * 0.73).sin();
            fdn.rad_r[c] = ((c as f64 + 1.0) * 1.19).cos();
        }
        let fdn_modes: Vec<usize> = (0..ch).collect();
        let coupling = ModalBodyCouplingSlices {
            bridge_v: &vec![0.25; n_modes],
            bridge_h: &vec![0.10; n_modes],
            bridge_l: None,
            rad_l: &vec![0.30; n_modes],
            rad_r: &vec![0.28; n_modes],
        };

        let post = ModalBodyTableExport::from_modal_and_fdn(
            &bank,
            coupling,
            &fdn,
            &fdn_modes,
            n_modes,
            sr,
            1.0,
        )
        .unwrap();

        // Verify exact inner-product isometry: r_pre^T x == r_post^T (U x) for all 3 mixers.
        let x: Vec<f64> = (0..ch).map(|c| ((c as f64 + 0.5) * 1.618).sin()).collect();
        let mut ux = x.clone();
        apply_unitary_mixer(mixer, &mut ux);
        let pre_l: f64 = (0..ch).map(|c| fdn.rad_l[c] * x[c]).sum();
        let post_l: f64 = (0..ch)
            .map(|c| f64::from(post.fdn_params_f32[c * 5 + 3]) * ux[c])
            .sum();
        let pre_r: f64 = (0..ch).map(|c| fdn.rad_r[c] * x[c]).sum();
        let post_r: f64 = (0..ch)
            .map(|c| f64::from(post.fdn_params_f32[c * 5 + 4]) * ux[c])
            .sum();
        assert!((pre_l - post_l).abs() < 1e-5, "{mixer:?} L: {pre_l} vs {post_l}");
        assert!((pre_r - post_r).abs() < 1e-5, "{mixer:?} R: {pre_r} vs {post_r}");

        // ExactZoh banks must be explicitly rejected (never approximated by symmetric Cayley).
        let zoh_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; n_modes],
                discretization: ModalDiscretization::ExactZoh,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        assert!(
            ModalBodyTableExport::from_modal_and_fdn(
                &zoh_bank,
                coupling,
                &fdn,
                &fdn_modes,
                n_modes,
                sr,
                1.0,
            )
            .is_err()
        );
    }
}

#[test]
fn modal_body_table_export_validation_rejects_corrupted_tables() {
    let violin = ConcertViolin::new(48_000.0).unwrap();
    let legacy = violin.gpu_body_tables();
    assert!(
        ModalBodyTableExport::from_chordophone_tables(
            &legacy,
            48_000.0,
            ModalDiscretization::ExactZoh
        )
        .is_err()
    );
    let valid = ModalBodyTableExport::from_chordophone_tables(
        &legacy,
        48_000.0,
        ModalDiscretization::PrewarpedCayley,
    )
    .unwrap();
    valid.validate().unwrap();

    let mut bad_ports = valid.clone();
    bad_ports.n_drive_ports = 4;
    assert!(bad_ports.validate().is_err());

    let mut bad_decay = valid.clone();
    bad_decay.upper_params_f32[2] = 1.05;
    assert!(bad_decay.validate().is_err());

    let mut bad_fdn_gain = valid.clone();
    bad_fdn_gain.fdn_params_f32[2] = 1.05;
    assert!(bad_fdn_gain.validate().is_err());

    let mut bad_lp = valid.clone();
    bad_lp.fdn_lp_alpha = 0.0;
    assert!(bad_lp.validate().is_err());

    let mut bad_zoh = valid.clone();
    bad_zoh.discretization = ModalDiscretization::ExactZoh;
    assert!(bad_zoh.validate().is_err());

    let mut bad_nan = valid;
    bad_nan.upper_params_f32[3] = f32::NAN;
    assert!(bad_nan.validate().is_err());
}
