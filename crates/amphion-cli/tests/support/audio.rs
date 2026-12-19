use super::audio::{condition, measure};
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

#[test]
fn end_to_end_midi_with_center_pitch_bend_matches_pitch_and_hits_gpu_across_backends() {
    let has_gpu = amphion_gpu::GpuDirectBodySolver::new().is_ok();
    for (note, archetype) in [
        (60u8, amphion_core::Archetype::ConcertPiano),
        (48u8, amphion_core::Archetype::BowedCello),
    ] {
        // Build a valid Format-0 SMF containing center PitchBend (0xE0 0x00 0x40) + NoteOn + NoteOff.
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

        let events = crate::midi::parse(&smf).unwrap();
        let patch = amphion_core::PatchState {
            archetype,
            params: amphion_core::MacroParams::default(),
        };
        let frames = 48_000usize;
        let mut simd_l = vec![0.0f32; frames];
        let mut simd_r = vec![0.0f32; frames];
        let mut simd_synths = super::audio::synths(48_000, patch.clone(), false, "simd").unwrap();
        let simd_stats =
            crate::midi::render(&events, &mut simd_l, &mut simd_r, 48_000, &mut simd_synths);
        assert_eq!(simd_stats.gpu_blocks_used, 0);

        for backend in ["auto", "gpu-async"] {
            let mut l = vec![0.0f32; frames];
            let mut r = vec![0.0f32; frames];
            let mut synths = super::audio::synths(48_000, patch.clone(), false, backend).unwrap();
            let stats = crate::midi::render(&events, &mut l, &mut r, 48_000, &mut synths);
            if has_gpu {
                assert!(
                    stats.gpu_blocks_used > 150,
                    "{archetype:?} {backend}: expected >150 GPU blocks, got {}",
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
                "{archetype:?} {backend} vs simd RMS diff {diff_rms}"
            );

            // Round-trip through conditioned 24-bit WAV and measure fundamental pitch error.
            super::audio::condition(&mut l, &mut r, 48_000, -16.0).unwrap();
            let wav_path = std::env::temp_dir().join(format!(
                "amphion-e2e-{}-{note}-{backend}.wav",
                std::process::id()
            ));
            crate::midi::write_wav(&wav_path, &l, &r, 48_000).unwrap();
            let (mono, sr) = crate::midi::read_wav(&wav_path).unwrap();
            let _ = std::fs::remove_file(&wav_path);
            assert_eq!(sr, 48_000);

            let f0 = 440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0);
            let win = &mono[9_600..33_600];
            let mut best_cents = 0.0;
            let mut best_pow = -1.0;
            for step in -120..=120 {
                let cents = f64::from(step) * 0.25;
                let freq = f0 * 2.0_f64.powf(cents / 1_200.0);
                let (mut re, mut im) = (0.0, 0.0);
                for (idx, &s) in win.iter().enumerate() {
                    let w =
                        0.5 - 0.5 * (std::f64::consts::TAU * idx as f64 / win.len() as f64).cos();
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
            println!(
                "e2e {archetype:?} {backend}: gpu_blocks={} pitch_err={best_cents:.2} cents diff_rms={diff_rms:.3e}",
                stats.gpu_blocks_used
            );
            assert!(
                best_cents.abs() < 10.0,
                "{archetype:?} {backend} pitch error {best_cents} cents"
            );
        }
    }
}
