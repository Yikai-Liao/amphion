//! Public host parameter ABI and persistent FNV-1a parameter identity regression tests.

#![forbid(unsafe_code)]

use amphion_core::instruments::InstrumentId;
use amphion_core::{
    DEFAULT_ROOM_MIX, INSTRUMENT_PARAM_ID, MacroParams, PARAM_METADATA, ROOM_MIX_PARAM_ID,
    macro_params_json_schema, param_id,
};

#[test]
fn defaults_and_sanitization_match_the_parameter_metadata() {
    let defaults = MacroParams::default();
    assert_eq!(&defaults.as_array()[..11], &[0.5; 11]);
    assert_eq!(defaults.room_mix, DEFAULT_ROOM_MIX);
    assert_eq!(defaults.perf_damping_pedal, 0.0);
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
        room_mix: f64::NAN,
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
    assert_eq!(sanitized.room_mix, DEFAULT_ROOM_MIX);
    assert_eq!(sanitized.perf_damping_pedal, 0.0);
    assert_eq!(sanitized.sanitized(), sanitized);

    let mut mutated = defaults;
    for (idx, meta) in PARAM_METADATA.iter().enumerate() {
        assert!(mutated.set_by_id(meta.param_id(), 0.75));
        assert_eq!(mutated.as_array()[idx], 0.75);
    }
    assert!(!mutated.set_by_id(0, 0.25));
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
        0xdf0b_2ba3,
        0xe4e4_d97d,
    ];
    for (metadata, expected) in PARAM_METADATA.iter().zip(expected) {
        assert_eq!(metadata.param_id(), expected, "{}", metadata.slug);
    }
    assert_eq!(ROOM_MIX_PARAM_ID, 0xdf0b_2ba3);
    assert_eq!(INSTRUMENT_PARAM_ID, param_id("instrument.id"));

    let mut ids = PARAM_METADATA.map(|metadata| metadata.param_id()).to_vec();
    ids.push(INSTRUMENT_PARAM_ID);
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), count);
}

#[test]
fn macro_params_and_schema_serialization_round_trip() {
    let params = MacroParams::default();
    let json = serde_json::to_string(&params).unwrap();
    assert_eq!(serde_json::from_str::<MacroParams>(&json).unwrap(), params);
    assert!(json.contains("\"room_mix\":0.5"));
    assert!(json.contains("\"perf_damping_pedal\":0.0"));
    assert!(json.contains("\"resonator_inharmonicity\":0.5"));

    let schema = macro_params_json_schema();
    assert_eq!(schema["type"], "object");
    let enum_slugs = schema["properties"]["instrument"]["enum"]
        .as_array()
        .expect("instrument enum slugs");
    assert_eq!(enum_slugs.len(), InstrumentId::all().len());
    for id in InstrumentId::all() {
        assert!(
            enum_slugs.iter().any(|v| v.as_str() == Some(id.slug())),
            "schema missing instrument slug {}",
            id.slug()
        );
    }
}
