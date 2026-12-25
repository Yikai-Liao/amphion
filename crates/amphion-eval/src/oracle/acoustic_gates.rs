//! Gates G4 (clean-room purity), G7 (audible dynamic envelope & artifacts),
//! and G8 (reference spectral/pitch benchmark scorer).

use super::{CleanRoomMetadata, GateResult, InstrumentRegime, OracleConfig};
use crate::io::{
    AudioBuffer, MidiEvent, MidiEventKind, extract_score_notes, render_instrument_events,
};
use crate::metrics::{
    AcousticReport, ArtifactReport, EnvelopeMetrics, compute_artifacts, evaluate_buffers,
    measure_envelope_5ms_metrics,
};
use amphion_core::instruments::Instrument;
use std::fs;
use std::path::Path;

/// Gate G4: audits clean-room constraints (`post_eq_bypass`, zero nuisance L2, zero shaders/samples).
pub fn audit_g4_clean_room(meta: &CleanRoomMetadata) -> GateResult {
    let mut reasons = Vec::new();
    let nuis_l2 = meta
        .exported_nuisance_c
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    if !meta.post_eq_bypass {
        reasons.push("post_eq_bypass must be true".into());
    }
    if !(nuis_l2.is_finite() && nuis_l2 == 0.0) {
        reasons.push(format!(
            "exported nuisance vector L2 norm {nuis_l2:.6} must be exactly 0.0"
        ));
    }
    if meta.embedded_audio_samples > 0 {
        reasons.push(format!(
            "found {} embedded audio sample files (must be 0)",
            meta.embedded_audio_samples
        ));
    }
    if meta.hand_written_shader_files > 0 {
        reasons.push(format!(
            "found {} hand-written shader files (.wgsl/.cu/.spv, must be 0)",
            meta.hand_written_shader_files
        ));
    }
    if !meta.forbid_unsafe_declared {
        reasons.push("crate root missing #![forbid(unsafe_code)]".into());
    }
    GateResult {
        gate: "G4_clean_room".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "post_eq_bypass={}, nuisance_l2={nuis_l2:.3e}, shaders={}, samples={}",
            meta.post_eq_bypass, meta.hand_written_shader_files, meta.embedded_audio_samples
        ),
        reasons,
    }
}

/// Scans a crate directory on disk to populate [`CleanRoomMetadata`] for Gate G4.
pub fn scan_crate_clean_room(crate_root: &Path) -> Result<CleanRoomMetadata, String> {
    let lib_rs = crate_root.join("src/lib.rs");
    let forbid_unsafe_declared = fs::read_to_string(&lib_rs)
        .map(|s| s.contains("#![forbid(unsafe_code)]"))
        .unwrap_or(false);
    let mut shaders = 0_usize;
    let mut samples = 0_usize;
    scan_dir_recursive(&crate_root.join("src"), &mut shaders, &mut samples)?;
    Ok(CleanRoomMetadata {
        post_eq_bypass: true,
        exported_nuisance_c: Vec::new(),
        embedded_audio_samples: samples,
        hand_written_shader_files: shaders,
        forbid_unsafe_declared,
    })
}

fn scan_dir_recursive(dir: &Path, shaders: &mut usize, samples: &mut usize) -> Result<(), String> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir).map_err(|e| format!("read_dir '{}': {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("dir entry: {e}"))?.path();
        if path.is_dir() {
            scan_dir_recursive(&path, shaders, samples)?;
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            match ext.to_ascii_lowercase().as_str() {
                "wgsl" | "cu" | "spv" => *shaders += 1,
                "wav" | "flac" | "pcm" | "mp3" | "ogg" => *samples += 1,
                _ => {}
            }
        }
    }
    Ok(())
}

/// Gate G7: audits audible dynamic envelope bounds and DC/subsonic/ultrasonic/clipping artifacts.
pub(crate) fn audit_g7_envelope_and_artifacts(
    inst: &mut dyn Instrument,
    cfg: &OracleConfig,
) -> (GateResult, EnvelopeMetrics, ArtifactReport) {
    let sr_u32 = cfg.sample_rate_hz.round() as u32;
    let total_frames = (cfg.envelope_duration_s.max(0.8) * cfg.sample_rate_hz).round() as usize;
    let vel_u8 = (cfg.probe_velocity.clamp(0.01, 1.0) * 127.0).round() as u8;
    let mut events = vec![
        MidiEvent {
            seconds: 0.0,
            channel: 0,
            kind: MidiEventKind::Expression {
                value: cfg.probe_expression,
            },
        },
        MidiEvent {
            seconds: 0.01,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: cfg.probe_note,
                velocity: vel_u8.max(1),
            },
        },
    ];
    if cfg.regime == InstrumentRegime::SelfSustained {
        events.push(MidiEvent {
            seconds: (cfg.envelope_duration_s * 0.78).max(0.6),
            channel: 0,
            kind: MidiEventKind::NoteOff {
                note: cfg.probe_note,
            },
        });
    }

    let audio = match render_instrument_events(inst, &events, sr_u32, total_frames, cfg.block_size)
    {
        Ok(buf) => buf,
        Err(e) => {
            let env = measure_envelope_5ms_metrics(&[], cfg.sample_rate_hz);
            let art = compute_artifacts(&AudioBuffer::from_mono(vec![0.0; 64], sr_u32));
            return (
                GateResult::fail("G7_envelope_and_artifacts", vec![e]),
                env,
                art,
            );
        }
    };

    let env = measure_envelope_5ms_metrics(&audio.mono, cfg.sample_rate_hz);
    let art = compute_artifacts(&audio);
    let reasons = check_g7_bounds(&audio, env, art, cfg);
    let gate = GateResult {
        gate: "G7_envelope_and_artifacts".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "attack={:.2} ms, drop700={:.2} dB, dc={:.1} dB, clip={:.4}",
            env.attack_peak_ms,
            env.sustain_700ms_drop_db,
            art.dc_offset_db,
            art.clipping_sample_fraction
        ),
        reasons,
    };
    (gate, env, art)
}

fn check_g7_bounds(
    audio: &AudioBuffer,
    env: EnvelopeMetrics,
    art: ArtifactReport,
    cfg: &OracleConfig,
) -> Vec<String> {
    let mut reasons = Vec::new();
    let b = &cfg.envelope_bounds;
    if !audio.left.iter().chain(&audio.right).all(|v| v.is_finite()) {
        reasons.push("non-finite samples produced during G7 envelope render".into());
    }
    if !art.audible_signal_present {
        reasons.push("no audible signal produced during G7 envelope render".into());
    }
    if b.enforce_dc_gate && !art.dc_gate_pass {
        reasons.push(format!(
            "DC/subsonic gate failed (dc={:.2} dB, subsonic={:.2} dB)",
            art.dc_offset_db, art.subsonic_ratio_db
        ));
    }
    if b.enforce_ultrasonic_gate && art.ultrasonic_gate_pass == Some(false) {
        reasons.push(format!(
            "ultrasonic gate failed ({:?} dB >= -30 dB)",
            art.ultrasonic_nyquist_ratio_db
        ));
    }
    if art.clipping_sample_fraction > b.max_clipping_fraction {
        reasons.push(format!(
            "clipping fraction {:.4} exceeded {:.4}",
            art.clipping_sample_fraction, b.max_clipping_fraction
        ));
    }
    if let Some(max_att) = b.max_attack_peak_ms
        && env.attack_peak_ms > max_att
    {
        reasons.push(format!(
            "attack peak {:.2} ms exceeded max {:.2} ms",
            env.attack_peak_ms, max_att
        ));
    }
    if let Some(min_att) = b.min_attack_peak_ms
        && env.attack_peak_ms < min_att
    {
        reasons.push(format!(
            "attack peak {:.2} ms below min {:.2} ms",
            env.attack_peak_ms, min_att
        ));
    }
    if cfg.regime == InstrumentRegime::UnforcedPassive {
        if let Some(min_drop) = b.min_sustain_700ms_drop_db
            && env.sustain_700ms_drop_db < min_drop
        {
            reasons.push(format!(
                "700 ms sustain drop {:.2} dB below min {:.2} dB",
                env.sustain_700ms_drop_db, min_drop
            ));
        }
        if let Some(max_drop) = b.max_sustain_700ms_drop_db
            && env.sustain_700ms_drop_db > max_drop
        {
            reasons.push(format!(
                "700 ms sustain drop {:.2} dB exceeded max {:.2} dB",
                env.sustain_700ms_drop_db, max_drop
            ));
        }
    }
    reasons
}

/// Gate G8: scores rendered instrument audio against an optional reference benchmark.
pub(crate) fn audit_g8_reference_benchmark(
    inst: &mut dyn Instrument,
    cfg: &OracleConfig,
) -> (GateResult, Option<AcousticReport>) {
    let Some(bench) = &cfg.reference_benchmark else {
        return (
            GateResult {
                gate: "G8_reference_benchmark".into(),
                passed: true,
                summary: "no reference audio configured (skipped cleanly)".into(),
                reasons: Vec::new(),
            },
            None,
        );
    };
    let sr = bench.target_audio.sample_rate_hz;
    let cand = match render_instrument_events(
        inst,
        &bench.events,
        sr,
        bench.target_audio.len(),
        cfg.block_size,
    ) {
        Ok(b) => b,
        Err(e) => return (GateResult::fail("G8_reference_benchmark", vec![e]), None),
    };
    let notes = extract_score_notes(&bench.events, bench.target_audio.duration_s());
    let report = match evaluate_buffers(
        &cand,
        Some(&bench.target_audio),
        (!notes.is_empty()).then_some(notes.as_slice()),
        bench.mode,
    ) {
        Ok(r) => r,
        Err(e) => return (GateResult::fail("G8_reference_benchmark", vec![e]), None),
    };

    let (reasons, erb_mae, oct_mae) = check_g8_thresholds(bench, &report);
    let gate = GateResult {
        gate: "G8_reference_benchmark".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "erb_active_mae={erb_mae:.3} dB, oct10_mae={oct_mae:.3} dB, chroma={:?}, p90_cents={:?}",
            report.pitch_fidelity.mean_frame_chroma_cosine_similarity,
            report.pitch_fidelity.pitch_cent_error_p90
        ),
        reasons,
    };
    (gate, Some(report))
}

fn check_g8_thresholds(
    bench: &super::ReferenceBenchmark,
    report: &AcousticReport,
) -> (Vec<String>, f64, f64) {
    let mut reasons = Vec::new();
    let (mut erb_mae, mut oct_mae) = (0.0_f64, 0.0_f64);
    if let Some(dist) = &report.distance_loudness_matched {
        erb_mae = dist.erb_24band.erb_active_mae_db;
        oct_mae = dist.octave_10band.mae_db;
        if erb_mae > bench.max_erb_active_mae_db {
            reasons.push(format!(
                "ERB active MAE {erb_mae:.3} dB > {:.3} dB",
                bench.max_erb_active_mae_db
            ));
        }
        if oct_mae > bench.max_octave_10_mae_db {
            reasons.push(format!(
                "10-band octave MAE {oct_mae:.3} dB > {:.3} dB",
                bench.max_octave_10_mae_db
            ));
        }
    }
    if let (Some(min_ch), Some(ch)) = (
        bench.min_chroma_cosine,
        report.pitch_fidelity.mean_frame_chroma_cosine_similarity,
    ) && ch < min_ch
    {
        reasons.push(format!("chroma cosine {ch:.4} < {min_ch:.4}"));
    }
    if let (Some(max_c), Some(p90)) = (
        bench.max_pitch_cent_p90,
        report.pitch_fidelity.pitch_cent_error_p90,
    ) && p90 > max_c
    {
        reasons.push(format!("pitch cent error p90 {p90:.2} > {max_c:.2}"));
    }
    if let (Some(min_rec), Some(mo)) = (bench.min_onset_recall, report.onsets.midi_onsets)
        && mo.onset_recall_rate < min_rec
    {
        reasons.push(format!(
            "onset recall {:.4} < {:.4}",
            mo.onset_recall_rate, min_rec
        ));
    }
    (reasons, erb_mae, oct_mae)
}
