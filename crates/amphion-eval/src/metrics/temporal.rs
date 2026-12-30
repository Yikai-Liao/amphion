//! Temporal onset detection, velocity rank correlation, and 5 ms dynamic envelope metrics.

use super::EvaluationMode;
use super::fft::{Radix2Fft, centered_stft_power, next_pow2, periodic_hann, single_frame_power};
use super::spectral::ONSET_POWER_FLOOR;
use super::timbre::harmonic_energy;
use crate::io::{ScoreNote, midi_to_hz};
use serde::{Deserialize, Serialize};

/// MIDI-guided onset detection recall, timing accuracy, and velocity correlation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MidiOnsetMetrics {
    /// Total notes in the MIDI score.
    pub expected_note_count: usize,
    /// Notes detected in the rendered audio.
    pub detected_note_count: usize,
    /// Missed notes (`expected - detected`).
    pub missed_note_count: usize,
    /// Fraction of MIDI notes detected (`0.0..=1.0`).
    pub onset_recall_rate: f64,
    /// Mean absolute onset timing error in milliseconds.
    pub onset_timing_mae_ms: Option<f64>,
    /// Median absolute onset timing error in milliseconds.
    pub onset_timing_median_ms: Option<f64>,
    /// Mean signed onset timing bias (`detected - score`) in milliseconds.
    pub onset_timing_bias_ms: Option<f64>,
    /// Spearman rank correlation between MIDI velocity and onset power jump.
    pub velocity_to_onset_rank_correlation: Option<f64>,
}

/// Reference-waveform spectral-flux onset alignment metrics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceOnsetMetrics {
    /// Pearson correlation of 5 ms spectral-flux onset strength envelopes.
    pub onset_envelope_correlation: Option<f64>,
    /// Number of onsets peak-picked in the reference.
    pub reference_detected_onsets: usize,
    /// Number of onsets peak-picked in the candidate.
    pub candidate_detected_onsets: usize,
    /// Reference onsets matched within `±50 ms`.
    pub matched_onsets_50ms: usize,
    /// Fraction of reference onsets matched within `±50 ms`.
    pub reference_onset_recall_50ms: Option<f64>,
    /// Mean absolute timing error across matched onsets (ms).
    pub reference_onset_timing_mae_ms: Option<f64>,
}

/// Aggregated MIDI-guided and reference-guided onset metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OnsetReport {
    /// MIDI-guided onset metrics (present when a MIDI score is supplied).
    pub midi_onsets: Option<MidiOnsetMetrics>,
    /// Audio-to-audio onset metrics (present when a reference waveform is supplied).
    pub reference_onsets: Option<ReferenceOnsetMetrics>,
}

/// 5 ms sliding-RMS dynamic envelope summary (generalized from `amphion-piano` Oracle Gate 7).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeMetrics {
    /// Time from `-35 dB` onset threshold to first impact peak (`-0.6 dB` of local max), in ms.
    pub attack_peak_ms: f64,
    /// Level drop from local attack peak to `660..740 ms` sustain window, in dB.
    pub sustain_700ms_drop_db: f64,
    /// Peak 5 ms RMS level in dBFS.
    pub peak_rms_db: f64,
    /// Fraction of 2.5 ms hops within 45 dB of peak RMS.
    pub active_ratio: f64,
}

/// Measures 5 ms sliding-RMS attack peak time and 700 ms sustain drop at arbitrary sample rate.
pub fn measure_envelope_5ms_metrics(mono: &[f64], sample_rate_hz: f64) -> EnvelopeMetrics {
    let win = ((0.005 * sample_rate_hz).round() as usize).max(16);
    let hop = ((0.0025 * sample_rate_hz).round() as usize).max(8);
    if mono.len() < win * 4 {
        return EnvelopeMetrics {
            attack_peak_ms: 999.0,
            sustain_700ms_drop_db: 999.0,
            peak_rms_db: -200.0,
            active_ratio: 0.0,
        };
    }

    let mut rms_db = Vec::with_capacity(mono.len() / hop);
    let mut peak_db = -200.0_f64;
    let mut start = 0_usize;
    while start + win <= mono.len() {
        let s2: f64 = mono[start..start + win].iter().map(|&v| v * v).sum();
        let db = 10.0 * (s2 / win as f64 + 1e-24).log10();
        peak_db = peak_db.max(db);
        rms_db.push((start, db));
        start += hop;
    }

    let onset_thresh = peak_db - 35.0;
    let onset_sample = rms_db
        .iter()
        .find(|&&(_, db)| db >= onset_thresh)
        .map_or(0, |&(s, _)| s);
    let search_end = (onset_sample + (0.250 * sample_rate_hz) as usize).min(mono.len());
    let mut local_peak_db = -200.0_f64;
    let mut peak_sample = onset_sample;
    for &(s, db) in &rms_db {
        if s >= onset_sample && s <= search_end && db > local_peak_db {
            local_peak_db = db;
            peak_sample = s;
        }
    }
    let first_impact = rms_db
        .iter()
        .find(|&&(s, db)| s >= onset_sample && s <= peak_sample && db >= local_peak_db - 0.6)
        .map_or(peak_sample, |&(s, _)| s);
    let attack_peak_ms = first_impact.saturating_sub(onset_sample) as f64 * 1000.0 / sample_rate_hz;

    let s_lo = onset_sample + (0.660 * sample_rate_hz) as usize;
    let s_hi = onset_sample + (0.740 * sample_rate_hz) as usize;
    let (mut sust_acc, mut sust_cnt) = (0.0_f64, 0_usize);
    for &(s, db) in &rms_db {
        if s >= s_lo && s <= s_hi {
            sust_acc += db;
            sust_cnt += 1;
        }
    }
    let sust_db = if sust_cnt > 0 {
        sust_acc / sust_cnt as f64
    } else {
        rms_db.last().map_or(local_peak_db - 40.0, |&(_, db)| db)
    };
    let active_cnt = rms_db
        .iter()
        .filter(|&&(_, db)| db >= peak_db - 45.0)
        .count();
    EnvelopeMetrics {
        attack_peak_ms,
        sustain_700ms_drop_db: local_peak_db - sust_db,
        peak_rms_db: peak_db,
        active_ratio: active_cnt as f64 / rms_db.len().max(1) as f64,
    }
}

/// Computes MIDI-guided and/or reference-guided onset recall, timing MAE, and velocity rank corr.
pub fn compute_onset_metrics(
    cand: &[f64],
    sample_rate_hz: u32,
    reference: Option<&[f64]>,
    notes: Option<&[ScoreNote]>,
    mode: EvaluationMode,
) -> OnsetReport {
    let sr = f64::from(sample_rate_hz);
    OnsetReport {
        midi_onsets: notes.map(|ns| compute_midi_onsets(cand, sr, ns, mode)),
        reference_onsets: reference.map(|r| compute_reference_onsets(cand, r, sr)),
    }
}

fn compute_midi_onsets(
    cand: &[f64],
    sr: f64,
    notes: &[ScoreNote],
    mode: EvaluationMode,
) -> MidiOnsetMetrics {
    let default_size = next_pow2((sr * 0.03).round() as usize);
    let fine_hop = ((sr * 0.002).round() as usize).max(1);
    let fine_win = next_pow2((sr * 0.01).round() as usize);
    let (fine_p, nf, nb) = centered_stft_power(cand, fine_win, fine_hop, cand.len());
    let fine_flux = spectral_flux_curve(&fine_p, nf, nb);
    let mut distinct_times: Vec<f64> = notes.iter().map(|n| n.start_s).collect();
    distinct_times.sort_by(f64::total_cmp);
    distinct_times.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    let (mut detected, mut vels, mut jumps, mut abs_ms, mut signed_ms) =
        (0_usize, Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for note in notes {
        let next_t = distinct_times
            .iter()
            .copied()
            .find(|&t| t > note.start_s + 1e-6)
            .unwrap_or(f64::INFINITY);
        let avail = (next_t - note.start_s).min(0.10);
        let mut size = default_size;
        while size > 2 && (size as f64 / sr) > avail {
            size /= 2;
        }
        let (heard, best_jump) = detect_single_note_onset(cand, sr, note, mode, size, avail);
        if heard {
            detected += 1;
            let lo_t = (note.start_s - 0.025).max(0.0);
            let hi_t = note.start_s + avail.min(0.080);
            if let Some((peak_t, peak_v)) = (0..nf)
                .map(|i| (i as f64 * fine_hop as f64 / sr, fine_flux[i]))
                .filter(|&(t, _)| t >= lo_t && t <= hi_t)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                && peak_v > 0.0
            {
                let err = (peak_t - note.start_s) * 1000.0;
                signed_ms.push(err);
                abs_ms.push(err.abs());
            }
        }
        vels.push(f64::from(note.velocity));
        jumps.push(best_jump);
    }

    MidiOnsetMetrics {
        expected_note_count: notes.len(),
        detected_note_count: detected,
        missed_note_count: notes.len().saturating_sub(detected),
        onset_recall_rate: if notes.is_empty() {
            0.0
        } else {
            detected as f64 / notes.len() as f64
        },
        onset_timing_mae_ms: mean_opt(&abs_ms),
        onset_timing_median_ms: percentile_opt(&mut abs_ms.clone(), 50.0),
        onset_timing_bias_ms: mean_opt(&signed_ms),
        velocity_to_onset_rank_correlation: spearman_rank_corr(&vels, &jumps),
    }
}

fn detect_single_note_onset(
    cand: &[f64],
    sr: f64,
    note: &ScoreNote,
    mode: EvaluationMode,
    size: usize,
    avail: f64,
) -> (bool, f64) {
    let plan = Radix2Fft::new(size);
    let (win, we) = periodic_hann(size);
    let half_w = (size as f64 / sr) * 0.5;
    let before = single_frame_power(
        cand,
        ((note.start_s - half_w) * sr).round() as isize,
        size,
        &plan,
        &win,
        we,
    );
    let is_perc = mode == EvaluationMode::Percussive || note.channel == 9;
    let pre = if is_perc {
        before.iter().sum()
    } else {
        harmonic_energy(&before, sr, midi_to_hz(note.note))
    };
    let pre_total: f64 = before.iter().sum();

    let (mut best_jump, mut heard) = (0.0_f64, false);
    for delay in [0.0, 0.02, 0.04, 0.06] {
        let center_s = note.start_s + half_w + delay;
        if center_s + half_w > note.start_s + avail + 1e-6 {
            continue;
        }
        let after = single_frame_power(
            cand,
            (center_s * sr).round() as isize,
            size,
            &plan,
            &win,
            we,
        );
        let post = if is_perc {
            after.iter().sum()
        } else {
            harmonic_energy(&after, sr, midi_to_hz(note.note))
        };
        let flux: f64 = after
            .iter()
            .zip(&before)
            .map(|(&a, &b)| (a - b).max(0.0))
            .sum();
        let jump = (post - pre).max(0.0);
        best_jump = best_jump.max(jump);
        let cond_main = post > ONSET_POWER_FLOOR
            && jump > ONSET_POWER_FLOOR.max(pre * 0.15)
            && flux > ONSET_POWER_FLOOR.max(pre_total * 0.10);
        if cond_main || (post > ONSET_POWER_FLOOR && flux > 1e-5) {
            heard = true;
        }
    }
    (heard, best_jump)
}

fn compute_reference_onsets(cand: &[f64], reference: &[f64], sr: f64) -> ReferenceOnsetMetrics {
    let hop = ((sr * 0.005).round() as usize).max(1);
    let win = next_pow2((sr * 0.02).round() as usize);
    let total = cand.len().max(reference.len());
    let (pc, nf, nb) = centered_stft_power(cand, win, hop, total);
    let (pr, _, _) = centered_stft_power(reference, win, hop, total);
    let env_c = spectral_flux_curve(&pc, nf, nb);
    let env_r = spectral_flux_curve(&pr, nf, nb);

    let on_r = pick_flux_onsets(&env_r, hop as f64 / sr);
    let on_c = pick_flux_onsets(&env_c, hop as f64 / sr);
    let mut used = vec![false; on_c.len()];
    let mut errs_ms = Vec::new();
    for &tr in &on_r {
        let mut best: Option<(usize, f64)> = None;
        for (j, &tc) in on_c.iter().enumerate() {
            if !used[j] {
                let d = (tc - tr).abs();
                if d <= 0.050 && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((j, d));
                }
            }
        }
        if let Some((j, d)) = best {
            used[j] = true;
            errs_ms.push(d * 1000.0);
        }
    }
    ReferenceOnsetMetrics {
        onset_envelope_correlation: pearson_corr(&env_c, &env_r),
        reference_detected_onsets: on_r.len(),
        candidate_detected_onsets: on_c.len(),
        matched_onsets_50ms: errs_ms.len(),
        reference_onset_recall_50ms: if on_r.is_empty() {
            None
        } else {
            Some(errs_ms.len() as f64 / on_r.len() as f64)
        },
        reference_onset_timing_mae_ms: mean_opt(&errs_ms),
    }
}

fn spectral_flux_curve(power: &[f64], n_frames: usize, n_bins: usize) -> Vec<f64> {
    let mut flux = vec![0.0_f64; n_frames];
    for f in 1..n_frames {
        let cur = &power[f * n_bins..(f + 1) * n_bins];
        let prev = &power[(f - 1) * n_bins..f * n_bins];
        flux[f] = cur.iter().zip(prev).map(|(&c, &p)| (c - p).max(0.0)).sum();
    }
    flux
}

fn pick_flux_onsets(flux: &[f64], hop_s: f64) -> Vec<f64> {
    if flux.len() < 3 {
        return Vec::new();
    }
    let max_f = flux.iter().copied().fold(0.0_f64, f64::max);
    if max_f <= ONSET_POWER_FLOOR {
        return Vec::new();
    }
    let thresh = max_f * 0.08;
    let min_sep = (0.04 / hop_s).round() as usize;
    let mut peaks = Vec::new();
    let mut last_idx = 0_usize;
    for i in 1..(flux.len() - 1) {
        if flux[i] >= thresh
            && flux[i] >= flux[i - 1]
            && flux[i] > flux[i + 1]
            && (peaks.is_empty() || i >= last_idx + min_sep)
        {
            peaks.push(i as f64 * hop_s);
            last_idx = i;
        }
    }
    peaks
}

pub(crate) fn spearman_rank_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return None;
    }
    pearson_corr(&average_ranks(xs), &average_ranks(ys))
}

fn average_ranks(xs: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0_f64; xs.len()];
    let mut i = 0_usize;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && (xs[order[j]] - xs[order[i]]).abs() <= 1e-15 {
            j += 1;
        }
        let avg_rank = 0.5 * (i + j - 1) as f64 + 1.0;
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn pearson_corr(a: &[f64], b: &[f64]) -> Option<f64> {
    let n = a.len().min(b.len());
    if n < 2 {
        return None;
    }
    let ma = a[..n].iter().sum::<f64>() / n as f64;
    let mb = b[..n].iter().sum::<f64>() / n as f64;
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (da, db) = (a[i] - ma, b[i] - mb);
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    (denom > 1e-15).then(|| (cov / denom).clamp(-1.0, 1.0))
}

pub(crate) fn mean_opt(xs: &[f64]) -> Option<f64> {
    (!xs.is_empty()).then(|| xs.iter().sum::<f64>() / xs.len() as f64)
}

pub(crate) fn percentile_opt(xs: &mut [f64], pct: f64) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    let pos = (pct / 100.0).clamp(0.0, 1.0) * (xs.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    Some(xs[lo] * (1.0 - frac) + xs[hi] * frac)
}
