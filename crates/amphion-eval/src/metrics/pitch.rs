//! Time-aligned 12-bin chroma cosine similarity and pitch cent error fidelity metrics.

use super::EvaluationMode;
use super::fft::{Radix2Fft, next_pow2, periodic_hann, single_frame_power};
use super::spectral::ONSET_POWER_FLOOR;
use super::temporal::{mean_opt, percentile_opt};
use crate::io::{ScoreNote, midi_to_hz};
use serde::{Deserialize, Serialize};

const FRAME_HOP_SECONDS: f64 = 0.05;

/// Time-aligned 12-bin chroma cosine similarity and pitch cent error summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PitchFidelityReport {
    /// Evaluation regime (`Pitched` or `Percussive`).
    pub mode: EvaluationMode,
    /// Analysis frame hop in seconds (`0.05`).
    pub hop_seconds: f64,
    /// Number of analyzed frames.
    pub frame_count: usize,
    /// Headline chroma cosine similarity (reference if present, else MIDI score).
    pub mean_frame_chroma_cosine_similarity: Option<f64>,
    /// Candidate-vs-reference chroma cosine similarity.
    pub reference_chroma_cosine_similarity: Option<f64>,
    /// Candidate-vs-MIDI-score chroma cosine similarity.
    pub score_chroma_cosine_similarity: Option<f64>,
    /// 90th-percentile pitch error in cents.
    pub pitch_cent_error_p90: Option<f64>,
    /// Median pitch error in cents.
    pub pitch_cent_error_median: Option<f64>,
    /// Count of valid pitch observations.
    pub tuning_observation_count: usize,
    /// Whether 12-TET tuning gate applies (`mode == Pitched`).
    pub tuning_gate_applicable: bool,
    /// Passes `p90 <= 15.0` cents when applicable.
    pub tuning_gate_pass: Option<bool>,
    /// Passes `chroma >= 0.85` when applicable.
    pub chroma_gate_pass: Option<bool>,
}

/// Computes time-aligned 12-bin chroma cosine similarity and p90/median pitch cent error.
pub fn compute_pitch_fidelity(
    cand: &[f64],
    sample_rate_hz: u32,
    reference: Option<&[f64]>,
    notes: Option<&[ScoreNote]>,
    mode: EvaluationMode,
) -> PitchFidelityReport {
    let sr = f64::from(sample_rate_hz);
    let max_len = reference.map_or(cand.len(), |r| cand.len().max(r.len()));
    let mut dur = max_len as f64 / sr;
    if let Some(ns) = notes
        && let Some(max_t) = ns.iter().map(|n| n.start_s).reduce(f64::max)
    {
        dur = dur.max(max_t);
    }

    let size = next_pow2((sr * 0.17).round() as usize);
    let plan = Radix2Fft::new(size);
    let (win, we) = periodic_hann(size);

    let (mut ref_sims, mut score_sims, mut cents_errors) = (Vec::new(), Vec::new(), Vec::new());
    let mut frame_idx = 0_usize;
    while (frame_idx as f64) * FRAME_HOP_SECONDS < dur {
        let t = (frame_idx as f64 + 0.5) * FRAME_HOP_SECONDS;
        let center = (t * sr).round() as isize;
        let p_c = single_frame_power(cand, center, size, &plan, &win, we);
        let peaks = spectral_peaks(&p_c, sr);
        let actual_chroma = peaks_to_chroma(&peaks);

        if let Some(ref_buf) = reference {
            let p_r = single_frame_power(ref_buf, center, size, &plan, &win, we);
            let ref_chroma = peaks_to_chroma(&spectral_peaks(&p_r, sr));
            if ref_chroma.iter().sum::<f64>() > 0.0 || actual_chroma.iter().sum::<f64>() > 0.0 {
                ref_sims.push(cosine_sim(&actual_chroma, &ref_chroma));
            }
        }
        if let Some(ns) = notes {
            score_frame_pitch(t, ns, &peaks, mode, &mut score_sims, &mut cents_errors);
        } else if mode == EvaluationMode::Pitched {
            for &(hz, _) in &peaks {
                let pitch = 69.0 + 12.0 * (hz / 440.0).log2();
                cents_errors.push(100.0 * (pitch - pitch.round()).abs());
            }
        }
        frame_idx += 1;
    }

    let ref_mean = mean_opt(&ref_sims);
    let score_mean = mean_opt(&score_sims);
    let headline = ref_mean.or(score_mean);
    let p90 = percentile_opt(&mut cents_errors, 90.0);
    let med = percentile_opt(&mut cents_errors, 50.0);

    PitchFidelityReport {
        mode,
        hop_seconds: FRAME_HOP_SECONDS,
        frame_count: frame_idx,
        mean_frame_chroma_cosine_similarity: headline,
        reference_chroma_cosine_similarity: ref_mean,
        score_chroma_cosine_similarity: score_mean,
        pitch_cent_error_p90: p90,
        pitch_cent_error_median: med,
        tuning_observation_count: cents_errors.len(),
        tuning_gate_applicable: mode == EvaluationMode::Pitched,
        tuning_gate_pass: (mode == EvaluationMode::Pitched)
            .then(|| p90.map(|v| v <= 15.0))
            .flatten(),
        chroma_gate_pass: (mode == EvaluationMode::Pitched)
            .then(|| headline.map(|v| v >= 0.85))
            .flatten(),
    }
}

fn score_frame_pitch(
    t: f64,
    notes: &[ScoreNote],
    peaks: &[(f64, f64)],
    mode: EvaluationMode,
    score_sims: &mut Vec<f64>,
    cents_errors: &mut Vec<f64>,
) {
    let active: Vec<&ScoreNote> = notes
        .iter()
        .filter(|n| n.start_s <= t && t < n.end_s)
        .collect();
    let mut expected = [0.0_f64; 12];
    for n in &active {
        let v = f64::from(n.velocity) / 127.0;
        expected[usize::from(n.note % 12)] += v * v;
        if mode == EvaluationMode::Pitched && n.channel != 9 {
            let f0 = midi_to_hz(n.note);
            if let Some(&(best_hz, _)) = peaks
                .iter()
                .filter(|&&(hz, _)| (1200.0 * (hz / f0).log2()).abs() < 80.0)
                .max_by(|a, b| a.1.total_cmp(&b.1))
            {
                cents_errors.push((1200.0 * (best_hz / f0).log2()).abs());
            }
        }
    }
    let mut score_actual = [0.0_f64; 12];
    for &(hz, p) in peaks {
        let matched = active.iter().any(|n| {
            let f0 = midi_to_hz(n.note);
            (1..=8).any(|h| (1200.0 * (hz / (f0 * h as f64)).log2()).abs() < 80.0)
        });
        if matched {
            let pitch = 69.0 + 12.0 * (hz / 440.0).log2();
            score_actual[(pitch.round() as i64).rem_euclid(12) as usize] += p;
        }
    }
    if expected.iter().sum::<f64>() > 0.0 || score_actual.iter().sum::<f64>() > 0.0 {
        score_sims.push(cosine_sim(&score_actual, &expected));
    }
}

/// Parabolic log-interpolated spectral peaks in `40..=8000 Hz`.
pub(crate) fn spectral_peaks(power: &[f64], sr: f64) -> Vec<(f64, f64)> {
    if power.len() < 3 {
        return Vec::new();
    }
    let n_fft = ((power.len() - 1) * 2) as f64;
    let bin_hz = sr / n_fft;
    let maximum = power.iter().copied().fold(0.0_f64, f64::max);
    if maximum < ONSET_POWER_FLOOR {
        return Vec::new();
    }
    let mut peaks = Vec::new();
    for b in 1..(power.len() - 1) {
        let hz = b as f64 * bin_hz;
        let mid = power[b];
        if (40.0..=8000.0).contains(&hz)
            && mid > maximum * 0.001
            && mid >= ONSET_POWER_FLOOR
            && mid > power[b - 1]
            && mid > power[b + 1]
        {
            let ll = power[b - 1].max(1e-30).ln();
            let lm = mid.ln();
            let lr = power[b + 1].max(1e-30).ln();
            let denom = ll - 2.0 * lm + lr;
            let offset = if denom.abs() > 1e-18 {
                (0.5 * (ll - lr) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            peaks.push(((b as f64 + offset) * bin_hz, mid));
        }
    }
    peaks
}

fn peaks_to_chroma(peaks: &[(f64, f64)]) -> [f64; 12] {
    let mut ch = [0.0_f64; 12];
    for &(hz, p) in peaks {
        let pitch = 69.0 + 12.0 * (hz / 440.0).log2();
        let lower = pitch.floor();
        let frac = pitch - lower;
        let idx = (lower as i64).rem_euclid(12) as usize;
        ch[idx] += p * (1.0 - frac);
        ch[(idx + 1) % 12] += p * frac;
    }
    ch
}

fn cosine_sim(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x * y).sum();
    let na = a.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let nb = b.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let denom = na * nb;
    if denom <= 1e-30 {
        0.0
    } else {
        (dot / denom).clamp(0.0, 1.0)
    }
}
