//! Deterministic falsification tests for `amphion_eval::metrics` matching `eval_acoustics.py`.

use amphion_eval::{
    AudioBuffer, EvaluationMode, MidiEvent, MidiEventKind, ScoreNote, SplitMix64, evaluate_buffers,
    evaluate_files, extract_score_notes, midi_to_hz, write_wav_f32,
};
use std::f64::consts::TAU;
use std::path::PathBuf;

fn synth_phrase(sr: u32, dur_s: f64, detune_cents: f64, delay_s: f64, gain: f64) -> Vec<f64> {
    let n = (f64::from(sr) * dur_s).round() as usize;
    let mut y = vec![0.0_f64; n];
    let notes = [(0.10, 60_u8, 60_u8), (0.60, 64, 90), (1.10, 67, 120)];
    for (t0, midi, vel) in notes {
        let ts = t0 + delay_s;
        let f0 = midi_to_hz(midi) * 2.0_f64.powf(detune_cents / 1200.0);
        let amp = (f64::from(vel) / 127.0) * 0.25 * gain;
        for (i, slot) in y.iter_mut().enumerate() {
            let t = i as f64 / f64::from(sr);
            if t >= ts && t < ts + 0.45 {
                let dt = t - ts;
                let env = (dt / 0.005).min(1.0) * (-dt * 4.0).exp();
                let mut sig = 0.0_f64;
                for h in 1..=5 {
                    sig += (TAU * f0 * f64::from(h) * dt).sin() / f64::from(h);
                }
                *slot += amp * env * sig;
            }
        }
    }
    y
}

fn phrase_notes() -> Vec<ScoreNote> {
    let events = vec![
        MidiEvent {
            seconds: 0.10,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 60,
                velocity: 60,
            },
        },
        MidiEvent {
            seconds: 0.50,
            channel: 0,
            kind: MidiEventKind::NoteOff { note: 60 },
        },
        MidiEvent {
            seconds: 0.60,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 64,
                velocity: 90,
            },
        },
        MidiEvent {
            seconds: 1.00,
            channel: 0,
            kind: MidiEventKind::NoteOff { note: 64 },
        },
        MidiEvent {
            seconds: 1.10,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 67,
                velocity: 120,
            },
        },
        MidiEvent {
            seconds: 1.50,
            channel: 0,
            kind: MidiEventKind::NoteOff { note: 67 },
        },
    ];
    extract_score_notes(&events, 2.0)
}

#[test]
fn identity_and_loudness_matching_produce_exact_zero_error() {
    let sr = 48_000_u32;
    let notes = phrase_notes();
    let ref_buf = AudioBuffer::from_mono(synth_phrase(sr, 2.0, 0.0, 0.0, 1.0), sr);

    let r_id = evaluate_buffers(
        &ref_buf,
        Some(&ref_buf),
        Some(&notes),
        EvaluationMode::Pitched,
    )
    .expect("identity eval");
    let raw = r_id.distance_raw.as_ref().unwrap();
    let matched = r_id.distance_loudness_matched.as_ref().unwrap();
    assert!(raw.mr_stft.mean_log_magnitude_mae_db < 1e-12);
    assert!(matched.mr_stft.mean_log_magnitude_mae_db < 1e-12);
    assert!(raw.erb_24band.erb_mae_db < 1e-12);
    assert!(raw.octave_10band.mae_db < 1e-12);
    assert!(
        r_id.pitch_fidelity
            .mean_frame_chroma_cosine_similarity
            .unwrap()
            > 0.999
    );
    assert!(r_id.pitch_fidelity.pitch_cent_error_p90.unwrap() < 3.0);
    assert_eq!(r_id.pitch_fidelity.tuning_gate_pass, Some(true));
    assert_eq!(r_id.pitch_fidelity.chroma_gate_pass, Some(true));

    let mo = r_id.onsets.midi_onsets.unwrap();
    assert!((mo.onset_recall_rate - 1.0).abs() < 1e-9);
    assert!(mo.onset_timing_mae_ms.unwrap() < 6.0);
    assert!(mo.velocity_to_onset_rank_correlation.unwrap() > 0.99);
    assert!(r_id.artifacts.dc_gate_pass);
    assert_eq!(r_id.artifacts.ultrasonic_gate_pass, Some(true));

    // -6 dB gain offset: raw catches ~6 dB error, loudness-matched recovers ~0 dB.
    let quiet = AudioBuffer::from_mono(synth_phrase(sr, 2.0, 0.0, 0.0, 0.5), sr);
    let r_q = evaluate_buffers(
        &quiet,
        Some(&ref_buf),
        Some(&notes),
        EvaluationMode::Pitched,
    )
    .expect("quiet eval");
    let lm = r_q.loudness_matching.as_ref().unwrap();
    assert!((lm.gain_applied_db - 6.02).abs() < 0.25);
    assert!(r_q.distance_raw.as_ref().unwrap().octave_10band.mae_db > 5.5);
    assert!(
        r_q.distance_loudness_matched
            .as_ref()
            .unwrap()
            .octave_10band
            .mae_db
            < 0.25
    );
    assert!(
        r_q.distance_loudness_matched
            .as_ref()
            .unwrap()
            .erb_24band
            .erb_active_mae_db
            < 0.25
    );
}

#[test]
fn detune_shift_noise_and_artifacts_are_caught() {
    let sr = 48_000_u32;
    let notes = phrase_notes();
    let ref_y = synth_phrase(sr, 2.0, 0.0, 0.0, 1.0);
    let ref_buf = AudioBuffer::from_mono(ref_y.clone(), sr);

    // 1. Detuned (+30 cents) fails 15-cent tuning gate.
    let det = AudioBuffer::from_mono(synth_phrase(sr, 2.0, 30.0, 0.0, 1.0), sr);
    let r_det =
        evaluate_buffers(&det, Some(&ref_buf), Some(&notes), EvaluationMode::Pitched).unwrap();
    assert!(r_det.pitch_fidelity.pitch_cent_error_p90.unwrap() > 25.0);
    assert_eq!(r_det.pitch_fidelity.tuning_gate_pass, Some(false));

    // 2. Time-shifted (+40 ms) + deterministic Gaussian noise degrades MR-STFT & timing MAE.
    let mut rng = SplitMix64::new(42);
    let mut shifted = synth_phrase(sr, 2.0, 0.0, 0.040, 1.0);
    for s in &mut shifted {
        *s += 0.02 * rng.next_normal();
    }
    let shift_buf = AudioBuffer::from_mono(shifted, sr);
    let r_s = evaluate_buffers(
        &shift_buf,
        Some(&ref_buf),
        Some(&notes),
        EvaluationMode::Pitched,
    )
    .unwrap();
    assert!(
        r_s.distance_loudness_matched
            .as_ref()
            .unwrap()
            .mr_stft
            .mean_log_magnitude_mae_db
            > 5.0
    );
    assert!(r_s.onsets.midi_onsets.unwrap().onset_timing_mae_ms.unwrap() > 25.0);

    // 3. DC + 20 kHz ultrasonic + clipping artifacts fail artifact gates.
    let bad_y: Vec<f64> = ref_y
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let t = i as f64 / f64::from(sr);
            let s = v + 0.05 + 0.08 * (TAU * 20_000.0 * t).sin();
            if i < 200 { 1.0 } else { s }
        })
        .collect();
    let bad_buf = AudioBuffer::from_mono(bad_y, sr);
    let r_b = evaluate_buffers(
        &bad_buf,
        Some(&ref_buf),
        Some(&notes),
        EvaluationMode::Pitched,
    )
    .unwrap();
    assert!(!r_b.artifacts.dc_gate_pass);
    assert_eq!(r_b.artifacts.ultrasonic_gate_pass, Some(false));
    assert!(r_b.artifacts.clipping_sample_fraction > 0.001);
}

#[test]
fn spectral_bloom_and_wav_file_roundtrip_work() {
    let sr = 48_000_u32;
    let n = (2.0 * f64::from(sr)) as usize;
    let mut gong = vec![0.0_f64; n];
    for (i, slot) in gong.iter_mut().enumerate() {
        let t = i as f64 / f64::from(sr);
        if t >= 0.10 {
            let dt = t - 0.10;
            let low_env = (-dt * 3.0).exp();
            let bloom_env = ((dt - 0.05) / 0.25).clamp(0.0, 1.0) * (-dt * 1.5).exp();
            *slot = 0.25 * low_env * (TAU * 180.0 * dt).sin()
                + 0.20 * bloom_env * ((TAU * 3200.0 * dt).sin() + (TAU * 4700.0 * dt).sin());
        }
    }
    let gong_f32: Vec<f32> = gong.iter().map(|&v| v as f32).collect();
    let tmp_wav: PathBuf = std::env::temp_dir().join("amphion_eval_bloom_test.wav");
    write_wav_f32(&tmp_wav, &gong_f32, &gong_f32, sr).expect("write wav");

    let report =
        evaluate_files(&tmp_wav, Some(&tmp_wav), None, EvaluationMode::Percussive).expect("eval");
    let _ = std::fs::remove_file(&tmp_wav);

    let blm = report.timbre_evolution.bloom_candidate;
    assert!(blm.centroid_bloom_ratio.unwrap() > 3.0);
    assert!(blm.hf_bloom_db.unwrap() > 6.0);
    assert!(report.distance_raw.as_ref().unwrap().octave_10band.mae_db < 1e-6);
}
