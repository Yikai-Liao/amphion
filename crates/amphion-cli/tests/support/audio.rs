use super::audio::{build_instruments, condition, measure};
use amphion_core::MacroParams;
use amphion_core::instruments::InstrumentId;

#[test]
fn normalization_is_scalar_only_and_reports_bs1770_levels() {
    for rate in [44_100, 48_000, 96_000] {
        let source: Vec<f32> = (0..rate)
            .map(|i| {
                let t = f64::from(i) / f64::from(rate);
                (0.15 * (std::f64::consts::TAU * 997.0 * t).sin()
                    + 0.03 * (std::f64::consts::TAU * 8_003.0 * t).sin()) as f32
            })
            .collect();
        let mut left = source.clone();
        let mut right = source.clone();
        let levels = condition(&mut left, &mut right, rate, -23.0).unwrap();
        assert!((levels.integrated_lufs.unwrap() + 23.0).abs() < 0.01);
        assert!(levels.true_peak <= 10.0_f64.powf(-1.0 / 20.0) + 1e-6);
        let gain = left[123] / source[123];
        for (&a, &b) in left.iter().zip(&source) {
            assert!(
                (a - gain * b).abs() < 1e-7,
                "normalization changed waveform"
            );
        }
        assert_eq!(left, right);
    }
}

#[test]
fn silence_and_dc_are_reported_without_waveform_filtering() {
    let mut l = vec![0.01; 48_000];
    let mut r = l.clone();
    condition(&mut l, &mut r, 48_000, -23.0).unwrap();
    assert!(l.iter().all(|s| *s == l[0]));
    assert_eq!(
        measure(&[0.0; 64], &[0.0; 64], 48_000)
            .unwrap()
            .integrated_lufs,
        None
    );
}

fn build_single_note_smf(note: u8) -> Vec<u8> {
    let track = [
        0x00, 0xE0, 0x00, 0x40, // tick 0: center pitch bend (8192 -> 0.0 semitones)
        0x00, 0x90, note, 102, // tick 0: NoteOn
        0x87, 0x40, 0x80, note, 0, // tick 960 (1.0s at 120 BPM): NoteOff
        0x00, 0xFF, 0x2F, 0x00,
    ];
    let mut smf = Vec::new();
    smf.extend_from_slice(b"MThd");
    smf.extend_from_slice(&6u32.to_be_bytes());
    smf.extend_from_slice(&0u16.to_be_bytes());
    smf.extend_from_slice(&1u16.to_be_bytes());
    smf.extend_from_slice(&480u16.to_be_bytes());
    smf.extend_from_slice(b"MTrk");
    smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
    smf.extend_from_slice(&track);
    smf
}

fn measure_pitch_error_cents(mono: &[f32], note: u8) -> f64 {
    let f0 = 440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0);
    let win = &mono[4_800..24_000];
    let mut best_cents = 0.0;
    let mut best_pow = -1.0;
    for step in -120..=120 {
        let cents = f64::from(step) * 0.25;
        let freq = f0 * 2.0_f64.powf(cents / 1_200.0);
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, &s) in win.iter().enumerate() {
            let w = 0.5 - 0.5 * (std::f64::consts::TAU * idx as f64 / win.len() as f64).cos();
            let ang = std::f64::consts::TAU * freq * idx as f64 / 48_000.0;
            re += f64::from(s) * w * ang.cos();
            im -= f64::from(s) * w * ang.sin();
        }
        let p = re * re + im * im;
        if p > best_pow {
            best_pow = p;
            best_cents = cents;
        }
    }
    best_cents
}

#[test]
fn end_to_end_midi_renders_piano_gpu_parity_and_cpu_native_instruments() {
    let has_gpu = amphion_gpu::GpuRuntime::auto_hardware().is_ok();
    let macros = MacroParams::default();
    let frames = 36_000usize;

    // 1. ConcertPiano: verify exact GPU (auto + gpu-async) vs CPU SIMD parity and pitch accuracy.
    let piano_events = crate::midi::parse(&build_single_note_smf(60)).unwrap();
    let mut simd_l = vec![0.0_f32; frames];
    let mut simd_r = vec![0.0_f32; frames];
    let mut simd_insts = build_instruments(
        48_000,
        InstrumentId::ConcertPiano,
        macros,
        None,
        true,
        false,
        "simd",
    )
    .unwrap();
    let simd_stats =
        crate::midi::render(&piano_events, &mut simd_l, &mut simd_r, 48_000, &mut simd_insts)
            .unwrap();
    assert_eq!(simd_stats.gpu_blocks_used, 0);
    assert!(simd_stats.primitive_steps > 0);

    for backend in ["auto", "gpu-async"] {
        let mut l = vec![0.0_f32; frames];
        let mut r = vec![0.0_f32; frames];
        let mut insts = build_instruments(
            48_000,
            InstrumentId::ConcertPiano,
            macros,
            None,
            true,
            false,
            backend,
        )
        .unwrap();
        let stats = crate::midi::render(&piano_events, &mut l, &mut r, 48_000, &mut insts).unwrap();
        if has_gpu {
            assert!(
                stats.gpu_blocks_used >= 250,
                "ConcertPiano {backend}: expected >= 250 GPU blocks, got {}",
                stats.gpu_blocks_used
            );
        }
        let diff_rms = (l
            .iter()
            .zip(&simd_l)
            .chain(r.iter().zip(&simd_r))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / (2 * frames) as f64)
            .sqrt();
        assert!(
            diff_rms < 1e-4,
            "ConcertPiano {backend} vs simd RMS diff {diff_rms}"
        );

        condition(&mut l, &mut r, 48_000, -16.0).unwrap();
        let wav_path = std::env::temp_dir().join(format!(
            "amphion-e2e-piano-{}-{backend}.wav",
            std::process::id()
        ));
        crate::midi::write_wav(&wav_path, &l, &r, 48_000).unwrap();
        let (mono, sr) = crate::midi::read_wav(&wav_path).unwrap();
        let _ = std::fs::remove_file(&wav_path);
        assert_eq!(sr, 48_000);
        let cents = measure_pitch_error_cents(&mono, 60);
        println!(
            "e2e ConcertPiano {backend}: gpu_blocks={} pitch_err={cents:.2} cents diff_rms={diff_rms:.3e}",
            stats.gpu_blocks_used
        );
        assert!(cents.abs() < 15.0, "ConcertPiano {backend} pitch error {cents} cents");
    }

    // 2. CpuSimdNative instruments (Harpsichord, BowedCello, and frozen-preset Erhu): render cleanly via registry.
    for (id, note) in [
        (InstrumentId::Harpsichord, 60u8),
        (InstrumentId::BowedCello, 48u8),
        (InstrumentId::Erhu, 62u8),
    ] {
        let events = crate::midi::parse(&build_single_note_smf(note)).unwrap();
        let mut l = vec![0.0_f32; frames];
        let mut r = vec![0.0_f32; frames];
        let mut insts = build_instruments(48_000, id, macros, None, true, false, "auto").unwrap();
        let stats = crate::midi::render(&events, &mut l, &mut r, 48_000, &mut insts).unwrap();
        assert_eq!(stats.gpu_blocks_used, 0);
        assert!(stats.primitive_steps > 0);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        assert!(l.iter().chain(&r).any(|v| v.abs() > 1e-4));
    }
}

#[test]
fn cli_rpn_pitch_bend_cc2_and_simd_piano_sostenuto_work() {
    let macros = MacroParams::default();
    let make_smf = |rpn_semi: Option<u8>, cc2: u8, sostenuto: bool| -> Vec<u8> {
        let mut track = Vec::new();
        if let Some(semi) = rpn_semi {
            track.extend_from_slice(&[0x00, 0xB0, 101, 0, 0x00, 0xB0, 100, 0]);
            track.extend_from_slice(&[0x00, 0xB0, 6, semi, 0x00, 0xB0, 38, 0]);
        }
        track.extend_from_slice(&[0x00, 0xB0, 2, cc2]);
        track.extend_from_slice(&[0x00, 0xE0, 0x7F, 0x7F]); // max up bend
        track.extend_from_slice(&[0x00, 0x90, 48, 110]);
        if sostenuto {
            track.extend_from_slice(&[0x10, 0xB0, 66, 127]);
        }
        track.extend_from_slice(&[0x81, 0x40, 0x80, 48, 0]); // NoteOff
        track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
        let mut smf = Vec::new();
        smf.extend_from_slice(b"MThd");
        smf.extend_from_slice(&6u32.to_be_bytes());
        smf.extend_from_slice(&0u16.to_be_bytes());
        smf.extend_from_slice(&1u16.to_be_bytes());
        smf.extend_from_slice(&480u16.to_be_bytes());
        smf.extend_from_slice(b"MTrk");
        smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
        smf.extend_from_slice(&track);
        smf
    };

    let render_simd = |smf: &[u8]| -> (Vec<f32>, Vec<f32>) {
        let events = crate::midi::parse(smf).unwrap();
        let mut insts = build_instruments(
            48_000,
            InstrumentId::ConcertPiano,
            macros,
            None,
            true,
            false,
            "simd",
        )
        .unwrap();
        let mut l = vec![0.0_f32; 24_000];
        let mut r = vec![0.0_f32; 24_000];
        crate::midi::render(&events, &mut l, &mut r, 48_000, &mut insts).unwrap();
        (l, r)
    };

    // CC 2 = 0 silences output.
    let (ml, mr) = render_simd(&make_smf(None, 0, false));
    assert!(ml.iter().chain(&mr).all(|&s| s.abs() < 1e-6));

    // RPN (0, 0) ±12 st differs clearly from ±2 st default.
    let (bl2, _) = render_simd(&make_smf(None, 127, false));
    let (bl12, _) = render_simd(&make_smf(Some(12), 127, false));
    let diff = bl2
        .iter()
        .zip(&bl12)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(diff > 1e-2, "CLI RPN (0, 0) must change pitch bend (diff={diff})");

    // --backend simd Piano honors CC66 sostenuto identically to GPU.
    let (dl, dr) = render_simd(&make_smf(None, 127, false));
    let (sl, sr) = render_simd(&make_smf(None, 127, true));
    let e_dry: f64 = dl[16_000..]
        .iter()
        .chain(&dr[16_000..])
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    let e_sost: f64 = sl[16_000..]
        .iter()
        .chain(&sr[16_000..])
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    assert!(
        e_sost > e_dry * 4.0,
        "CLI simd Piano must honor CC66 sostenuto (e_sost={e_sost:.3e}, e_dry={e_dry:.3e})"
    );
}
