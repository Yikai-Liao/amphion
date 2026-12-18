//! Public ABI and persistent parameter identity regression tests.

use amphion_core::{
    ARCHETYPE_PARAM_ID, Archetype, BlockTelemetryFrame, GpuReadbackFrame, GpuUploadFrame,
    MAX_BLOCK_FRAMES, MacroParams, PARAM_METADATA, PatchState, canonical_patch_json, param_id,
};
use std::mem::{align_of, offset_of, size_of};

#[test]
fn gpu_frames_have_exact_wgsl_scalar_offsets_and_explicit_padding() {
    assert_eq!(MAX_BLOCK_FRAMES, 256);
    assert_eq!(align_of::<GpuUploadFrame>(), 64);
    assert_eq!(size_of::<GpuUploadFrame>(), 1152);
    assert_eq!(offset_of!(GpuUploadFrame, sequence_lo), 0);
    assert_eq!(offset_of!(GpuUploadFrame, sequence_hi), 4);
    assert_eq!(offset_of!(GpuUploadFrame, frame_count), 8);
    assert_eq!(offset_of!(GpuUploadFrame, active_modes), 12);
    assert_eq!(offset_of!(GpuUploadFrame, sample_rate_hz), 16);
    assert_eq!(offset_of!(GpuUploadFrame, archetype_id), 20);
    assert_eq!(offset_of!(GpuUploadFrame, port_impedances), 24);
    assert_eq!(offset_of!(GpuUploadFrame, body_params), 40);
    assert_eq!(offset_of!(GpuUploadFrame, bridge_excitation), 72);
    assert_eq!(offset_of!(GpuUploadFrame, padding), 1096);
    assert_eq!(align_of::<GpuReadbackFrame>(), 64);
    assert_eq!(size_of::<GpuReadbackFrame>(), 3136);
    assert_eq!(offset_of!(GpuReadbackFrame, sequence_lo), 0);
    assert_eq!(offset_of!(GpuReadbackFrame, sequence_hi), 4);
    assert_eq!(offset_of!(GpuReadbackFrame, frame_count), 8);
    assert_eq!(offset_of!(GpuReadbackFrame, status_flags), 12);
    assert_eq!(offset_of!(GpuReadbackFrame, hamiltonian_energy_j), 16);
    assert_eq!(offset_of!(GpuReadbackFrame, shader_duration_ns), 20);
    assert_eq!(offset_of!(GpuReadbackFrame, wakeup_duration_ns), 24);
    assert_eq!(offset_of!(GpuReadbackFrame, reflected_wave), 28);
    assert_eq!(offset_of!(GpuReadbackFrame, body_left), 1052);
    assert_eq!(offset_of!(GpuReadbackFrame, body_right), 2076);
    assert_eq!(offset_of!(GpuReadbackFrame, padding), 3100);
    assert_eq!(size_of::<BlockTelemetryFrame>(), 128);

    fn copy_debug<T: Copy + Clone + std::fmt::Debug>() {}
    copy_debug::<GpuUploadFrame>();
    copy_debug::<GpuReadbackFrame>();
    assert_eq!(GpuUploadFrame::default().padding, [0; 14]);
    assert_eq!(GpuReadbackFrame::default().padding, [0; 9]);
    assert_eq!(Archetype::ConcertPiano as u32, 0);
    assert_eq!(Archetype::BowedCello as u32, 1);
    assert_eq!(Archetype::BronzeGong as u32, 2);
    assert_eq!(Archetype::SnareMembrane as u32, 3);
}

#[test]
fn defaults_and_sanitization_match_the_parameter_metadata() {
    let defaults = MacroParams::default();
    assert_eq!(&defaults.as_array()[..11], &[0.5; 11]);
    assert_eq!(defaults.perf_damping_pedal, 0.0);
    assert_eq!(defaults.pedal_impedance_scale(), 1.0);
    assert_eq!(defaults.sanitized(), defaults);
    for (value, metadata) in defaults.as_array().into_iter().zip(PARAM_METADATA) {
        assert_eq!(value, metadata.default_value);
        assert!(metadata.slug.is_ascii());
        assert!(!metadata.title.is_empty());
        assert!(!metadata.unit.is_empty());
        assert!(!metadata.group.is_empty());
        assert!(!metadata.jacobian_hint.is_empty());
    }

    let invalid = MacroParams {
        exciter_hardness: f64::NAN,
        exciter_position: f64::INFINITY,
        exciter_friction: f64::NEG_INFINITY,
        resonator_inharmonicity: -100.0,
        resonator_decay_time: 100.0,
        perf_damping_pedal: f64::NAN,
        ..defaults
    };
    assert!(!invalid.is_valid());
    let sanitized = invalid.sanitized();
    assert!(sanitized.is_valid());
    assert_eq!(sanitized.exciter_hardness, 0.5);
    assert_eq!(sanitized.exciter_position, 1.0);
    assert_eq!(sanitized.exciter_friction, 0.0);
    assert_eq!(sanitized.resonator_inharmonicity, 0.0);
    assert_eq!(sanitized.resonator_decay_time, 1.0);
    assert_eq!(sanitized.perf_damping_pedal, 0.0);
    assert_eq!(sanitized.sanitized(), sanitized);
}

#[test]
fn fnv1a_matches_reference_vectors_and_host_ids_are_frozen() {
    const EMPTY: u32 = param_id("");
    const HELLO: u32 = param_id("hello");
    assert_eq!(EMPTY, 0x811c_9dc5);
    assert_eq!(HELLO, 0x4f9f_2cab);
    // Literals freeze both the slug spelling and its host-visible hash.
    let expected = [
        0x777f_4959,
        0x0596_9164,
        0xc9b0_bf29,
        0xb142_4d0e,
        0xc91f_be8c,
        0xe67f_0749,
        0x493f_8bd0,
        0x61bb_8b9a,
        0x9f41_2790,
        0x1c6d_bec7,
        0x3241_a896,
        0xe4e4_d97d,
    ];
    for (metadata, expected) in PARAM_METADATA.iter().zip(expected) {
        assert_eq!(metadata.param_id(), expected, "{}", metadata.slug);
    }
    let mut ids = PARAM_METADATA.map(|metadata| metadata.param_id()).to_vec();
    ids.push(ARCHETYPE_PARAM_ID);
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), count);
    assert_eq!(ARCHETYPE_PARAM_ID, 0x2daf_b56d);
}

#[test]
fn patch_serialization_retains_existing_field_names() {
    let patch = PatchState {
        archetype: Archetype::ConcertPiano,
        params: MacroParams::default(),
    };
    let json = canonical_patch_json(&patch).unwrap();
    assert_eq!(serde_json::from_str::<PatchState>(&json).unwrap(), patch);
    assert!(json.contains("\"perf_damping_pedal\":0.0"));
    assert!(json.contains("\"resonator_inharmonicity\":0.5"));
}
