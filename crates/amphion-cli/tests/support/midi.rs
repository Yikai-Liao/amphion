use super::*;

fn decode_wav_fixture(fmt: &[u8], samples: &[u8], name: &str) -> Result<(Vec<f32>, u32)> {
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    let riff_len = 20 + fmt.len() + (fmt.len() & 1) + samples.len() + (samples.len() & 1);
    wav.extend_from_slice(&(riff_len as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    wav.extend_from_slice(fmt);
    if fmt.len() & 1 != 0 {
        wav.push(0);
    }
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    wav.extend_from_slice(samples);
    if samples.len() & 1 != 0 {
        wav.push(0);
    }
    let path = std::env::temp_dir().join(format!("amphion-wav-{}-{name}.wav", std::process::id()));
    fs::write(&path, wav)?;
    let result = read_wav(&path);
    fs::remove_file(path)?;
    result
}

fn wav_format(format: u16, bits: u16, subformat: u16) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&format.to_le_bytes());
    fmt.extend_from_slice(&2u16.to_le_bytes());
    fmt.extend_from_slice(&48_000u32.to_le_bytes());
    fmt.extend_from_slice(&(48_000 * 2 * u32::from(bits / 8)).to_le_bytes());
    fmt.extend_from_slice(&(2 * (bits / 8)).to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    if format == 0xfffe {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.extend_from_slice(&3u32.to_le_bytes());
        fmt.extend_from_slice(&u32::from(subformat).to_le_bytes());
        fmt.extend_from_slice(&[0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
    }
    fmt
}

#[test]
fn reads_extensible_pcm_and_ieee_float_wav() {
    for (format, subformat) in [(1, 1), (3, 3), (0xfffe, 1), (0xfffe, 3)] {
        let widths: &[u16] = if subformat == 1 { &[16, 24, 32] } else { &[32] };
        for &bits in widths {
            let mut samples = Vec::new();
            for value in [-1.0f32, 0.5, 0.5, 0.0] {
                if subformat == 3 {
                    samples.extend_from_slice(&value.to_le_bytes());
                } else {
                    let integer = (f64::from(value) * 2.0f64.powi(i32::from(bits) - 1)) as i32;
                    samples.extend_from_slice(&integer.to_le_bytes()[..usize::from(bits / 8)]);
                }
            }
            let fmt = wav_format(format, bits, subformat);
            let (mono, rate) = decode_wav_fixture(&fmt, &samples, "supported").unwrap();
            assert_eq!(rate, 48_000);
            assert_eq!(
                mono,
                [-0.25, 0.25],
                "format {format}, subformat {subformat}, bits {bits}"
            );
        }
    }
}

#[test]
fn rejects_truncated_or_unsupported_wav_formats() {
    let fmt = wav_format(0xfffe, 24, 1);
    for len in [0, 15, 16, 24, 26, 39] {
        assert!(decode_wav_fixture(&fmt[..len], &[0; 12], "truncated").is_err());
    }
    for (format, bits, subformat) in [(3, 16, 3), (0xfffe, 24, 3), (0xfffe, 32, 6), (6, 32, 6)] {
        let fmt = wav_format(format, bits, subformat);
        assert!(decode_wav_fixture(&fmt, &[0; 12], "unsupported").is_err());
    }
}

#[test]
fn rejects_zero_rate_and_non_finite_float_pcm() {
    let mut fmt = wav_format(3, 32, 3);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let samples = [value.to_le_bytes(), 0.0f32.to_le_bytes()].concat();
        assert!(decode_wav_fixture(&fmt, &samples, "non-finite").is_err());
    }
    fmt[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(decode_wav_fixture(&fmt, &[0; 8], "zero-rate").is_err());
}

#[test]
fn parses_running_status_channel_messages() {
    let track = [
        0, 0x90, 60, 100, // NoteOn with explicit status
        1, 61, 90, // running-status NoteOn
        1, 61, 0, // velocity-zero NoteOn becomes NoteOff
        1, 0xb0, 7, 100, // ControlChange with explicit status
        1, 10, 64, // running-status ControlChange
        0, 0xff, 0x2f, 0,
    ];
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MThd");
    bytes.extend_from_slice(&6u32.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&480u16.to_be_bytes());
    bytes.extend_from_slice(b"MTrk");
    bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
    bytes.extend_from_slice(&track);

    let events = parse(&bytes).unwrap();
    assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Midi { channel, message: NoteOn { key, vel } } if channel == 0 && key == 60 && vel == 100))
        );
    assert!(events.iter().any(|e| matches!(e.kind, Midi { channel, message: NoteOn { key, vel } } if channel == 0 && key == 61 && vel == 90)));
    assert!(events.iter().any(|e| matches!(e.kind, Midi { channel, message: NoteOn { key, vel } } if channel == 0 && key == 61 && vel == 0)));
    assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Midi { channel, message: Controller { controller, value } } if channel == 0 && controller == 7 && value == 100))
        );
    assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Midi { channel, message: Controller { controller, value } } if channel == 0 && controller == 10 && value == 64))
        );
}

#[test]
fn rounds_event_sample_timing_without_truncation_drift() {
    assert_eq!(event_sample_index(0.0, 48_000), 0);
    assert_eq!(event_sample_index((10.0 - 1e-9) / 48_000.0, 48_000), 10);
    assert_eq!(event_sample_index(10.4 / 48_000.0, 48_000), 10);
    assert_eq!(event_sample_index(10.6 / 48_000.0, 48_000), 11);
    assert_eq!(event_sample_index(-0.5, 48_000), 0);
}

#[test]
fn parses_format_one_tempo_changes_and_velocity_zero() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MThd");
    bytes.extend_from_slice(&6u32.to_be_bytes());
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&2u16.to_be_bytes());
    bytes.extend_from_slice(&480u16.to_be_bytes());
    let first = [
        0, 0xc0, 42, 0, 0xff, 0x51, 3, 7, 0xa1, 0x20, 0, 0x90, 60, 100, 0x83, 0x60, 0x90, 60, 0,
        0x83, 0x60, 0x90, 62, 80, 0, 0xff, 0x2f, 0,
    ];
    let second = [
        0x83, 0x60, 0xff, 0x51, 3, 3, 0xd0, 0x90, 0x83, 0x60, 0xff, 0x2f, 0,
    ];
    for track in [&first[..], &second[..]] {
        bytes.extend_from_slice(b"MTrk");
        bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
        bytes.extend_from_slice(track);
    }
    let events = parse(&bytes).unwrap();
    let note62 = events
        .iter()
        .find(|e| matches!(e.kind, Midi { message: NoteOn { key, .. }, .. } if key == 62))
        .unwrap();
    assert!((note62.seconds - 0.75).abs() < 1e-9);
    assert!(events.iter().any(
        |e| matches!(e.kind, Midi { message: NoteOn { key, vel }, .. } if key == 60 && vel == 0)
    ));
    assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Midi { channel, message: ProgramChange { program } } if channel == 0 && program == 42))
        );
}

#[test]
fn writes_stereo_24_bit_pcm_with_clamping() {
    let path = std::env::temp_dir().join(format!("amphion-write-{}.wav", std::process::id()));
    write_wav(&path, &[-2.0, 0.5], &[2.0, -0.5], 48_000).unwrap();
    let mut reader = hound::WavReader::open(&path).unwrap();
    assert_eq!(reader.spec().channels, 2);
    assert_eq!(reader.spec().bits_per_sample, 24);
    assert_eq!(reader.spec().sample_rate, 48_000);
    assert_eq!(
        reader
            .samples::<i32>()
            .collect::<hound::Result<Vec<_>>>()
            .unwrap(),
        [-8_388_607, 8_388_607, 4_194_304, -4_194_304]
    );
    assert_eq!(read_wav(&path).unwrap().0, [0.0, 0.0]);
    fs::remove_file(path).unwrap();
}

#[test]
fn render_distinguishes_cc120_reset_from_cc123_and_honors_cc66_sostenuto() {
    use amphion_core::MacroParams;
    use amphion_core::instruments::InstrumentId;
    use midly::num::{u4, u7};

    let render_cc = |hold_cc: u8, stop_cc: u8| -> f64 {
        let mut insts = crate::audio::build_instruments(
            48_000,
            InstrumentId::ConcertPiano,
            MacroParams::default(),
            None,
            false,
            false,
            "simd",
        )
        .unwrap();
        let events = vec![
            Event {
                seconds: 0.0,
                kind: Midi {
                    channel: u4::new(0),
                    message: NoteOn {
                        key: u7::new(60),
                        vel: u7::new(115),
                    },
                },
            },
            Event {
                seconds: 0.01,
                kind: Midi {
                    channel: u4::new(0),
                    message: Controller {
                        controller: u7::new(hold_cc),
                        value: u7::new(127),
                    },
                },
            },
            Event {
                seconds: 0.05,
                kind: Midi {
                    channel: u4::new(0),
                    message: Controller {
                        controller: u7::new(stop_cc),
                        value: u7::new(0),
                    },
                },
            },
        ];
        let total = 4_800_usize;
        let mut left = vec![0.0_f32; total];
        let mut right = vec![0.0_f32; total];
        render(&events, &mut left, &mut right, 48_000, &mut insts).unwrap();
        let tail_start = (0.055 * 48_000.0) as usize;
        left[tail_start..]
            .iter()
            .chain(&right[tail_start..])
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
    };
    let e_120 = render_cc(64, 120);
    let e_123 = render_cc(64, 123);
    let e_sost = render_cc(66, 123);
    assert!(e_120 < 1e-12, "CLI CC120 must reset engine silently, got e={e_120:.3e}");
    assert!(e_123 > 1e-4, "CLI CC123 must keep CC64 sustained tail alive, got e={e_123:.3e}");
    assert!(e_sost > 1e-4, "CLI CC123 must keep CC66 sostenuto tail alive, got e={e_sost:.3e}");
}
