use super::*;
#[test]
fn schema_includes_parameter_jacobian_hints() {
    assert_eq!(patch_json_schema()["type"], "object");
    assert!(
        !amphion_core::canonical_patch_json(&PatchState {
            archetype: Archetype::ConcertPiano,
            params: MacroParams::default()
        })
        .unwrap()
        .is_empty()
    );
    assert_eq!(PARAM_METADATA.len(), 12);
}

#[test]
fn clap_preserves_render_flags_and_defaults() {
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
        assert!(args.archetype.is_none());
    }
    for extra in [
        "--unknown",
        "--sample-rate=0",
        "--backend=invalid",
        "--archetype=invalid",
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
            .is_err()
        );
    }
}
