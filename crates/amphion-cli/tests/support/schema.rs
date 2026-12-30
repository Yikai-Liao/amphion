use super::*;

#[test]
fn schema_includes_all_instruments_and_12_macro_parameters() {
    let schema = macro_params_json_schema();
    assert_eq!(schema["type"], "object");
    let slugs = schema["properties"]["instrument"]["enum"]
        .as_array()
        .expect("instrument enum");
    assert_eq!(slugs.len(), InstrumentId::all().len());
    assert_eq!(PARAM_METADATA.len(), 12);
}

#[test]
fn clap_preserves_render_flags_and_supports_all_registered_instruments() {
    for command in ["render", "render-midi"] {
        let cli = Cli::try_parse_from([
            "amphion",
            command,
            "--midi",
            "score.mid",
            "--out",
            "audio.wav",
            "--target-lufs",
            "-18",
        ])
        .unwrap();
        let (Command::Render(args) | Command::RenderMidi(args)) = cli.command else {
            panic!("expected render arguments");
        };
        assert_eq!(args.sample_rate, 48_000);
        assert_eq!(args.max_seconds, 120.0);
        assert_eq!(args.tail_seconds, 2.0);
        assert_eq!(args.target_lufs, -18.0);
        assert_eq!(args.backend, "auto");
        assert!(args.instrument.is_none());
    }

    for id in InstrumentId::all() {
        let cli = Cli::try_parse_from([
            "amphion",
            "render",
            "--midi",
            "score.mid",
            "--out",
            "audio.wav",
            "--instrument",
            id.slug(),
        ])
        .unwrap();
        let Command::Render(args) = cli.command else {
            panic!("expected render");
        };
        assert_eq!(parse_cli_instrument(args.instrument.as_deref()).unwrap(), *id);
    }
    assert!(parse_cli_instrument(Some("snare_membrane")).is_err());
    assert!(parse_cli_instrument(Some("unknown_slug")).is_err());

    // --defaults opts out of default presets and conflicts with --preset.
    let cli = Cli::try_parse_from([
        "amphion",
        "render",
        "--midi",
        "score.mid",
        "--out",
        "audio.wav",
        "--defaults",
    ])
    .unwrap();
    let Command::Render(args) = cli.command else {
        panic!("expected render");
    };
    assert!(args.defaults);
    assert!(
        Cli::try_parse_from([
            "amphion",
            "render",
            "--midi",
            "score.mid",
            "--out",
            "audio.wav",
            "--defaults",
            "--preset",
            "preset.json",
        ])
        .is_err()
    );

    // Reject removed legacy shims, invalid values, and out-of-bounds --macros JSON.
    for extra in [
        "--unknown",
        "--sample-rate=0",
        "--backend=invalid",
        "--instrument=invalid",
        "--instrument=snare_membrane",
        "--archetype=concert_piano",
        "--patch=macros.json",
    ] {
        assert!(
            Cli::try_parse_from([
                "amphion",
                "render",
                "--midi",
                "score.mid",
                "--out",
                "audio.wav",
                extra
            ])
            .is_err(),
            "CLI must reject '{extra}'"
        );
    }

    let bad = MacroParams {
        room_mix: 1.5,
        ..Default::default()
    };
    assert!(parse_macros_json(&serde_json::to_vec(&bad).unwrap()).is_err());
    let good = MacroParams {
        room_mix: 0.0,
        ..Default::default()
    };
    assert!(parse_macros_json(&serde_json::to_vec(&good).unwrap()).is_ok());
}
