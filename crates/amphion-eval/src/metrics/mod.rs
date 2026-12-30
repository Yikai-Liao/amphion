//! Pure-Rust objective acoustic evaluation suite matching `benchmarks/eval_acoustics.py`.
//!
//! # Information Hiding & Contract
//! - **Hides**: Pure-Rust radix-2 STFT/Welch pipelines, BS.1770-4 integrated LUFS & true-peak
//!   metering (`ebur128-stream`), ERB band integration, parabolic pitch peak interpolation,
//!   and Spearman rank correlation.
//! - **Contract**: Produces deterministic, JSON-serializable [`AcousticReport`] values from
//!   in-memory [`AudioBuffer`]s ([`evaluate_buffers`]) or on-disk WAV/MIDI files
//!   ([`evaluate_files`]), separating raw vs loudness-matched spectral fidelity.
//! - **Failure**: [`evaluate_buffers`] returns `Err` only if candidate and reference sample
//!   rates differ; [`evaluate_files`] propagates WAV/MIDI I/O errors.

pub(crate) mod fft;
/// Pure-Rust anti-sawtooth, anti-buzz, harmonic-decay, and stereo-field hygiene metrics.
pub mod hygiene;
/// Chroma cosine similarity and pitch cent error analysis.
pub mod pitch;
/// Spectral distance metrics (MR-STFT, 24-band ERB, 10-band octave Welch, 16-band parity).
pub mod spectral;
/// Temporal onset detection, velocity rank correlation, and 5 ms dynamic envelope analysis.
pub mod temporal;
/// Timbre centroid trajectory, per-note harmonic evolution, spectral bloom, and artifacts.
pub mod timbre;

pub use hygiene::{
    StereoFieldHygiene, SustainHarmonicHygiene, attack_ultrasonic_ratio_db,
    partial_decay_rates_db_per_s, spectral_centroid_over_f0, stereo_field_hygiene,
    sustain_harmonic_hygiene, unpitched_hf_sustain_crest,
};
pub use pitch::{PitchFidelityReport, compute_pitch_fidelity};
pub use spectral::{
    ACTIVE_FRAME_FLOOR, DistanceReport, Erb24Report, MrStftReport, MrStftScale, OCTAVE_10_BANDS,
    ONSET_POWER_FLOOR, Octave10Report, POWER_FLOOR, compute_16band_parity_mae_db,
    compute_octave_10band, compute_reference_distances, welch_10band_db,
};
pub use temporal::{
    EnvelopeMetrics, MidiOnsetMetrics, OnsetReport, ReferenceOnsetMetrics, compute_onset_metrics,
    measure_envelope_5ms_metrics,
};
pub use timbre::{
    ArtifactReport, BloomMetrics, CentroidTrajectory, NoteEvolutionSummary, TimbreEvolutionReport,
    compute_artifacts, compute_bloom_for_signal, compute_timbre_evolution,
};

use crate::io::{AudioBuffer, ScoreNote, load_wav, parse_midi_notes};
use ebur128_stream::{AnalyzerBuilder, Channel, Mode};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Acoustic evaluation mode determining whether 12-TET tuning/chroma gates apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationMode {
    /// Pitched instruments (Piano, Cello, Guitar, Clarinet, Flute, Trumpet, Timpani, Marimba).
    #[default]
    Pitched,
    /// Unpitched / strongly inharmonic percussion (Snare, Gong, Cymbal).
    Percussive,
}

/// Integrated loudness, RMS, peak, and DC measurements for a single audio signal.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelReport {
    /// Audio duration in seconds.
    pub duration_s: f64,
    /// Sample rate in hertz.
    pub sample_rate_hz: u32,
    /// Original channel count.
    pub channels: u16,
    /// Total frame count.
    pub frames: usize,
    /// ITU-R BS.1770-4 integrated loudness in LUFS (if signal duration/level is measurable).
    pub integrated_lufs: Option<f64>,
    /// Whole-signal mono RMS in dBFS.
    pub rms_dbfs: f64,
    /// Active-frame (`rms > 1e-4`) mono RMS in dBFS.
    pub active_rms_dbfs: f64,
    /// Sample peak magnitude across stereo channels in dBFS.
    pub sample_peak_dbfs: f64,
    /// ITU-R BS.1770-4 oversampled true peak in dBTP.
    pub true_peak_dbtp: f64,
    /// Stereo DC mean `[left, right]`.
    pub dc_mean: [f64; 2],
}

/// Loudness-matching gain metadata applied to separate level offset from spectral timbre.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoudnessMatch {
    /// Method chosen (`"bs1770_lufs"`, `"active_rms"`, or `"silent_skip"`).
    pub method: String,
    /// Gain applied to candidate in dB.
    pub gain_applied_db: f64,
}

/// Complete objective acoustic evaluation report mirroring `benchmarks/eval_acoustics.py`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticReport {
    /// Evaluation mode (`pitched` or `percussive`).
    pub mode: EvaluationMode,
    /// Candidate loudness and peak metrics.
    pub candidate_levels: LevelReport,
    /// Reference loudness and peak metrics (if provided).
    pub reference_levels: Option<LevelReport>,
    /// Loudness matching metadata (if reference provided).
    pub loudness_matching: Option<LoudnessMatch>,
    /// Raw spectral distances without loudness alignment.
    pub distance_raw: Option<DistanceReport>,
    /// Loudness-matched spectral distances isolating pure timbral fidelity.
    pub distance_loudness_matched: Option<DistanceReport>,
    /// Time-aligned chroma cosine similarity and pitch cent errors.
    pub pitch_fidelity: PitchFidelityReport,
    /// MIDI-guided and/or reference-guided onset metrics.
    pub onsets: OnsetReport,
    /// Frame-wise centroid trajectory, note evolution, and spectral bloom.
    pub timbre_evolution: TimbreEvolutionReport,
    /// DC, subsonic, ultrasonic, and clipping artifact diagnostics.
    pub artifacts: ArtifactReport,
}

/// Measures ITU-R BS.1770-4 integrated LUFS, true peak dBTP, RMS, active RMS, and DC mean.
pub fn measure_levels(audio: &AudioBuffer) -> LevelReport {
    let n = audio.len();
    let sr = audio.sample_rate_hz;
    let left_f32: Vec<f32> = audio.left.iter().map(|&v| v as f32).collect();
    let right_f32: Vec<f32> = audio.right.iter().map(|&v| v as f32).collect();

    let (integrated_lufs, true_peak_dbtp) = match AnalyzerBuilder::new()
        .sample_rate(sr)
        .channels(&[Channel::Left, Channel::Right])
        .modes(Mode::Integrated | Mode::TruePeak)
        .build()
    {
        Ok(mut analyzer) => {
            if analyzer.push_planar(&[&left_f32, &right_f32]).is_ok() {
                let r = analyzer.finalize();
                let lufs = r.integrated_lufs().filter(|v| v.is_finite());
                let tp = r
                    .true_peak_dbtp()
                    .filter(|v| v.is_finite())
                    .unwrap_or(-300.0);
                (lufs, tp)
            } else {
                (None, -300.0)
            }
        }
        Err(_) => (None, -300.0),
    };

    let sample_peak = audio
        .left
        .iter()
        .chain(&audio.right)
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let rms_mono = if n > 0 {
        (audio.mono.iter().map(|&v| v * v).sum::<f64>() / n as f64).sqrt()
    } else {
        0.0
    };
    let active_rms = compute_active_rms(&audio.mono, rms_mono);
    let inv_n = 1.0 / n.max(1) as f64;
    let dc_l = audio.left.iter().sum::<f64>() * inv_n;
    let dc_r = audio.right.iter().sum::<f64>() * inv_n;

    LevelReport {
        duration_s: audio.duration_s(),
        sample_rate_hz: sr,
        channels: audio.channels_original,
        frames: n,
        integrated_lufs,
        rms_dbfs: 20.0 * rms_mono.max(1e-15).log10(),
        active_rms_dbfs: 20.0 * active_rms.max(1e-15).log10(),
        sample_peak_dbfs: 20.0 * sample_peak.max(1e-15).log10(),
        true_peak_dbtp: true_peak_dbtp.max(20.0 * sample_peak.max(1e-15).log10()),
        dc_mean: [dc_l, dc_r],
    }
}

fn compute_active_rms(mono: &[f64], fallback: f64) -> f64 {
    if mono.len() < 4096 {
        return fallback;
    }
    let mut sum_sq = 0.0_f64;
    let mut cnt = 0_usize;
    let mut start = 0_usize;
    while start + 4096 <= mono.len() {
        let frm_ms = mono[start..start + 4096]
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            / 4096.0;
        if frm_ms.sqrt() > 1e-4 {
            sum_sq += frm_ms;
            cnt += 1;
        }
        start += 2048;
    }
    if cnt > 0 {
        (sum_sq / cnt as f64).sqrt()
    } else {
        fallback
    }
}

/// Computes `(gain_db, method)` to match candidate loudness to reference loudness.
pub fn compute_loudness_match_gain(
    cand: &AudioBuffer,
    reference: &AudioBuffer,
    cand_levels: &LevelReport,
    ref_levels: &LevelReport,
) -> LoudnessMatch {
    let c_rms = (cand.mono.iter().map(|&v| v * v).sum::<f64>() / cand.len().max(1) as f64).sqrt();
    let r_rms =
        (reference.mono.iter().map(|&v| v * v).sum::<f64>() / reference.len().max(1) as f64).sqrt();
    if c_rms < 1e-10 || r_rms < 1e-10 {
        return LoudnessMatch {
            method: "silent_skip".into(),
            gain_applied_db: 0.0,
        };
    }
    if let (Some(cl), Some(rl)) = (cand_levels.integrated_lufs, ref_levels.integrated_lufs)
        && cl > -70.0
        && rl > -70.0
    {
        return LoudnessMatch {
            method: "bs1770_lufs".into(),
            gain_applied_db: rl - cl,
        };
    }
    LoudnessMatch {
        method: "active_rms".into(),
        gain_applied_db: ref_levels.active_rms_dbfs - cand_levels.active_rms_dbfs,
    }
}

/// Evaluates an in-memory candidate [`AudioBuffer`] against an optional reference and MIDI notes.
pub fn evaluate_buffers(
    cand: &AudioBuffer,
    reference: Option<&AudioBuffer>,
    notes: Option<&[ScoreNote]>,
    mode: EvaluationMode,
) -> Result<AcousticReport, String> {
    if let Some(ref_buf) = reference
        && ref_buf.sample_rate_hz != cand.sample_rate_hz
    {
        return Err(format!(
            "sample rate mismatch: candidate {} Hz vs reference {} Hz",
            cand.sample_rate_hz, ref_buf.sample_rate_hz
        ));
    }
    let cand_levels = measure_levels(cand);
    let ref_levels = reference.map(measure_levels);
    let (loudness_matching, distance_raw, distance_loudness_matched) =
        if let (Some(ref_buf), Some(rl)) = (reference, &ref_levels) {
            let lm = compute_loudness_match_gain(cand, ref_buf, &cand_levels, rl);
            let gain_lin = 10.0_f64.powf(lm.gain_applied_db / 20.0);
            let cand_matched: Vec<f64> = cand.mono.iter().map(|&v| v * gain_lin).collect();
            let raw = compute_reference_distances(&cand.mono, &ref_buf.mono, cand.sample_rate_hz);
            let matched =
                compute_reference_distances(&cand_matched, &ref_buf.mono, cand.sample_rate_hz);
            (Some(lm), Some(raw), Some(matched))
        } else {
            (None, None, None)
        };

    let ref_mono = reference.map(|r| r.mono.as_slice());
    let pitch_fidelity =
        compute_pitch_fidelity(&cand.mono, cand.sample_rate_hz, ref_mono, notes, mode);
    let onsets = compute_onset_metrics(&cand.mono, cand.sample_rate_hz, ref_mono, notes, mode);
    let timbre_evolution =
        compute_timbre_evolution(&cand.mono, cand.sample_rate_hz, ref_mono, notes);
    let artifacts = compute_artifacts(cand);

    Ok(AcousticReport {
        mode,
        candidate_levels: cand_levels,
        reference_levels: ref_levels,
        loudness_matching,
        distance_raw,
        distance_loudness_matched,
        pitch_fidelity,
        onsets,
        timbre_evolution,
        artifacts,
    })
}

/// Loads WAV/MIDI files from disk and evaluates them using [`evaluate_buffers`].
pub fn evaluate_files(
    candidate_wav: &Path,
    reference_wav: Option<&Path>,
    midi_path: Option<&Path>,
    mode: EvaluationMode,
) -> Result<AcousticReport, String> {
    let cand = load_wav(candidate_wav)?;
    let reference = reference_wav.map(load_wav).transpose()?;
    let max_dur = reference
        .as_ref()
        .map_or(cand.duration_s(), |r| cand.duration_s().max(r.duration_s()));
    let notes = midi_path
        .map(|p| parse_midi_notes(p, max_dur))
        .transpose()?;
    evaluate_buffers(&cand, reference.as_ref(), notes.as_deref(), mode)
}
