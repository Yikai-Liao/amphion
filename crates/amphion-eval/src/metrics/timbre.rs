//! Timbre centroid trajectory, per-note harmonic evolution, struck spectral bloom,
//! and DC/subsonic/ultrasonic/clipping artifact diagnostics.

use super::fft::{
    Radix2Fft, centered_stft_power, energy_between, next_pow2, periodic_hann, single_frame_power,
    spectral_centroid_from_power,
};
use super::spectral::ONSET_POWER_FLOOR;
use crate::io::{AudioBuffer, ScoreNote, midi_to_hz};
use serde::{Deserialize, Serialize};

/// Struck/nonlinear spectral bloom measurements (`[0..40 ms]` attack vs `[120..600 ms]` bloom).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BloomMetrics {
    /// Number of valid strikes measured.
    pub strikes_measured: usize,
    /// Mean attack-window spectral centroid (Hz).
    pub attack_centroid_hz: Option<f64>,
    /// Mean post-attack bloom-window spectral centroid (Hz).
    pub bloom_centroid_hz: Option<f64>,
    /// Ratio `bloom_centroid_hz / attack_centroid_hz` (`> 1` indicates upward bloom).
    pub centroid_bloom_ratio: Option<f64>,
    /// Relative high-frequency (2..12 kHz) energy bloom change (dB).
    pub hf_bloom_db: Option<f64>,
}

/// Frame-wise spectral centroid trajectory summary on active frames.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CentroidTrajectory {
    /// Number of active frames evaluated.
    pub active_frames: usize,
    /// Mean candidate spectral centroid (Hz).
    pub candidate_mean_centroid_hz: Option<f64>,
    /// Mean reference spectral centroid (Hz), if a reference was provided.
    pub reference_mean_centroid_hz: Option<f64>,
    /// Mean absolute centroid error (Hz), if a reference was provided.
    pub centroid_mae_hz: Option<f64>,
    /// Mean absolute log-centroid error (cents), if a reference was provided.
    pub centroid_mae_cents: Option<f64>,
}

/// Per-note early-to-late centroid and harmonic evolution summary.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoteEvolutionSummary {
    /// Count of notes long enough (`>= 100 ms`) to measure.
    pub measurable_notes: usize,
    /// Mean ratio of early (`+30 ms`) to late spectral centroid.
    pub candidate_mean_early_to_late_centroid_ratio: Option<f64>,
    /// Mean harmonic energy retention (`late / early`).
    pub candidate_mean_harmonic_retention: Option<f64>,
    /// Mean steady-state harmonic-to-noise ratio (dB).
    pub candidate_mean_steady_hnr_db: Option<f64>,
    /// Mean active harmonic partial count (`1..=8`).
    pub candidate_mean_harmonic_count: Option<f64>,
}

/// Combined spectral centroid, note evolution, and bloom evolution report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimbreEvolutionReport {
    /// Frame-wise active spectral centroid comparison.
    pub centroid_trajectory: CentroidTrajectory,
    /// Per-note early vs late harmonic/centroid evolution (when MIDI notes provided).
    pub note_evolution: Option<NoteEvolutionSummary>,
    /// Candidate spectral bloom measurement.
    pub bloom_candidate: BloomMetrics,
    /// Optional reference spectral bloom measurement.
    pub bloom_reference: Option<BloomMetrics>,
    /// Difference `candidate - reference` in centroid bloom ratio, when both available.
    pub centroid_bloom_ratio_diff: Option<f64>,
}

/// DC, subsonic, ultrasonic/Nyquist, and clipping artifact diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArtifactReport {
    /// DC mean-to-RMS ratio in dB (gate: `< -60 dB`).
    pub dc_offset_db: f64,
    /// Sub-20 Hz energy relative to 20..18000 Hz audible band in dB (gate: `< -30 dB`).
    pub subsonic_ratio_db: f64,
    /// `>= 18 kHz` energy relative to 50..16000 Hz musical band in dB (`None` if `sr <= 36 kHz`).
    pub ultrasonic_nyquist_ratio_db: Option<f64>,
    /// Fraction of stereo samples with `|x| >= 0.9999`.
    pub clipping_sample_fraction: f64,
    /// Whether audible energy exceeds [`ONSET_POWER_FLOOR`].
    pub audible_signal_present: bool,
    /// Passes DC (`< -60 dB`) and subsonic (`< -30 dB`) hygiene thresholds.
    pub dc_gate_pass: bool,
    /// Passes ultrasonic (`< -30 dB`) threshold (`None` if `sr <= 36 kHz`).
    pub ultrasonic_gate_pass: Option<bool>,
    /// Passes strict ultrasonic (`< -45 dB`) threshold (`None` if `sr <= 36 kHz`).
    pub ultrasonic_strict_gate_pass: Option<bool>,
}

/// Measures struck/nonlinear spectral bloom comparing `[0, 40 ms]` attack vs `[120, 600 ms]` bloom.
pub fn compute_bloom_for_signal(
    samples: &[f64],
    sample_rate_hz: u32,
    onset_times: &[f64],
) -> BloomMetrics {
    let sr = f64::from(sample_rate_hz);
    let owned_onsets: Vec<f64> = if onset_times.is_empty() {
        let pk = samples.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if pk < 1e-6 {
            return empty_bloom();
        }
        let idx0 = samples
            .iter()
            .position(|&v| v.abs() > 0.05 * pk)
            .unwrap_or(0);
        vec![idx0 as f64 / sr]
    } else {
        onset_times.to_vec()
    };

    let plan_att = Radix2Fft::new(2048);
    let (win_att, we_att) = periodic_hann(2048);
    let plan_blm = Radix2Fft::new(4096);
    let (win_blm, we_blm) = periodic_hann(4096);
    let dur = samples.len() as f64 / sr;
    let (mut att_cs, mut blm_cs, mut hf_dbs) = (Vec::new(), Vec::new(), Vec::new());

    for (i, &t0) in owned_onsets.iter().enumerate() {
        let t_next = owned_onsets.get(i + 1).copied().unwrap_or(dur);
        if let Some((c_att, c_blm, hf_db)) = measure_strike_bloom(
            samples,
            sr,
            t0,
            t_next,
            (&plan_att, &win_att, we_att),
            (&plan_blm, &win_blm, we_blm),
        ) {
            att_cs.push(c_att);
            blm_cs.push(c_blm);
            hf_dbs.push(hf_db);
        }
    }
    if att_cs.is_empty() {
        return empty_bloom();
    }
    let mean_att = att_cs.iter().sum::<f64>() / att_cs.len() as f64;
    let mean_blm = blm_cs.iter().sum::<f64>() / blm_cs.len() as f64;
    BloomMetrics {
        strikes_measured: att_cs.len(),
        attack_centroid_hz: Some(mean_att),
        bloom_centroid_hz: Some(mean_blm),
        centroid_bloom_ratio: Some(mean_blm / mean_att.max(1.0)),
        hf_bloom_db: Some(hf_dbs.iter().sum::<f64>() / hf_dbs.len() as f64),
    }
}

fn measure_strike_bloom(
    samples: &[f64],
    sr: f64,
    t0: f64,
    t_next: f64,
    att_ctx: (&Radix2Fft, &[f64], f64),
    blm_ctx: (&Radix2Fft, &[f64], f64),
) -> Option<(f64, f64, f64)> {
    let t_b0 = t0 + 0.120;
    let t_b1 = (t0 + 0.600).min(t_next - 0.020);
    if t_next - t0 < 0.20 || t_b1 <= t_b0 {
        return None;
    }
    let p_att = single_frame_power(
        samples,
        ((t0 + 0.020) * sr).round() as isize,
        2048,
        att_ctx.0,
        att_ctx.1,
        att_ctx.2,
    );
    let mut p_blm = vec![0.0_f64; 2049];
    for step in 0..5 {
        let t = t_b0 + (step as f64 / 4.0) * (t_b1 - t_b0);
        let p = single_frame_power(
            samples,
            (t * sr).round() as isize,
            4096,
            blm_ctx.0,
            blm_ctx.1,
            blm_ctx.2,
        );
        for (acc, &v) in p_blm.iter_mut().zip(&p) {
            *acc += v * 0.2;
        }
    }
    let e_att = energy_between(&p_att, sr, 50.0, 16_000.0);
    let e_blm = energy_between(&p_blm, sr, 50.0, 16_000.0);
    if e_att < ONSET_POWER_FLOOR || e_blm < ONSET_POWER_FLOOR {
        return None;
    }
    let c_att = spectral_centroid_from_power(&p_att, sr, 50.0, 16_000.0);
    let c_blm = spectral_centroid_from_power(&p_blm, sr, 50.0, 16_000.0);
    if c_att <= 1.0 {
        return None;
    }
    let hf_att = energy_between(&p_att, sr, 2000.0, 12_000.0) / e_att.max(1e-30);
    let hf_blm = energy_between(&p_blm, sr, 2000.0, 12_000.0) / e_blm.max(1e-30);
    let hf_db = 10.0 * (hf_blm.max(1e-12) / hf_att.max(1e-12)).log10();
    Some((c_att, c_blm, hf_db))
}

fn empty_bloom() -> BloomMetrics {
    BloomMetrics {
        strikes_measured: 0,
        attack_centroid_hz: None,
        bloom_centroid_hz: None,
        centroid_bloom_ratio: None,
        hf_bloom_db: None,
    }
}

/// Computes frame-wise centroid trajectory, per-note evolution, and spectral bloom.
pub fn compute_timbre_evolution(
    cand: &[f64],
    sample_rate_hz: u32,
    reference: Option<&[f64]>,
    notes: Option<&[ScoreNote]>,
) -> TimbreEvolutionReport {
    let sr = f64::from(sample_rate_hz);
    let total_len = reference.map_or(cand.len(), |r| cand.len().max(r.len()));
    let (p_c, n_frames, n_bins) = centered_stft_power(cand, 4096, 1024, total_len);
    let p_r_opt = reference.map(|r| centered_stft_power(r, 4096, 1024, total_len).0);
    let centroid_trajectory =
        summarize_centroid_trajectory(&p_c, p_r_opt.as_deref(), n_frames, n_bins, sr);
    let note_evolution = notes.map(|ns| compute_note_evolution(cand, sr, ns));

    let distinct_onsets: Vec<f64> = notes.map_or_else(Vec::new, |ns| {
        let mut ts: Vec<f64> = ns.iter().map(|n| (n.start_s * 1e4).round() / 1e4).collect();
        ts.sort_by(f64::total_cmp);
        ts.dedup();
        ts
    });
    let bloom_candidate = compute_bloom_for_signal(cand, sample_rate_hz, &distinct_onsets);
    let bloom_reference =
        reference.map(|r| compute_bloom_for_signal(r, sample_rate_hz, &distinct_onsets));
    let centroid_bloom_ratio_diff = bloom_candidate
        .centroid_bloom_ratio
        .zip(bloom_reference.and_then(|b| b.centroid_bloom_ratio))
        .map(|(c, r)| c - r);

    TimbreEvolutionReport {
        centroid_trajectory,
        note_evolution,
        bloom_candidate,
        bloom_reference,
        centroid_bloom_ratio_diff,
    }
}

fn summarize_centroid_trajectory(
    p_c: &[f64],
    p_r: Option<&[f64]>,
    n_frames: usize,
    n_bins: usize,
    sr: f64,
) -> CentroidTrajectory {
    let (mut active, mut sum_c, mut sum_r, mut mae_hz, mut mae_cents) =
        (0_usize, 0.0, 0.0, 0.0, 0.0);
    for f in 0..n_frames {
        let rc = &p_c[f * n_bins..(f + 1) * n_bins];
        let ec = energy_between(rc, sr, 50.0, 16_000.0);
        let cc = spectral_centroid_from_power(rc, sr, 50.0, 16_000.0);
        if let Some(pr_all) = p_r {
            let rr = &pr_all[f * n_bins..(f + 1) * n_bins];
            let er = energy_between(rr, sr, 50.0, 16_000.0);
            if er > 1e-6 && ec > 1e-9 {
                let cr = spectral_centroid_from_power(rr, sr, 50.0, 16_000.0);
                active += 1;
                sum_c += cc;
                sum_r += cr;
                mae_hz += (cc - cr).abs();
                mae_cents += (1200.0 * (cc.max(1.0) / cr.max(1.0)).log2()).abs();
            }
        } else if ec > 1e-6 {
            active += 1;
            sum_c += cc;
        }
    }
    if active == 0 {
        return CentroidTrajectory {
            active_frames: 0,
            candidate_mean_centroid_hz: None,
            reference_mean_centroid_hz: None,
            centroid_mae_hz: None,
            centroid_mae_cents: None,
        };
    }
    let inv = 1.0 / active as f64;
    CentroidTrajectory {
        active_frames: active,
        candidate_mean_centroid_hz: Some(sum_c * inv),
        reference_mean_centroid_hz: p_r.map(|_| sum_r * inv),
        centroid_mae_hz: p_r.map(|_| mae_hz * inv),
        centroid_mae_cents: p_r.map(|_| mae_cents * inv),
    }
}

fn compute_note_evolution(cand: &[f64], sr: f64, notes: &[ScoreNote]) -> NoteEvolutionSummary {
    let size = next_pow2((sr * 0.04).round() as usize);
    let plan = Radix2Fft::new(size);
    let (win, we) = periodic_hann(size);
    let bin_hz = sr / size as f64;
    let (mut ratios, mut retentions, mut hnrs, mut hcounts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for n in notes {
        let dur = n.end_s - n.start_s;
        if dur < 0.10 {
            continue;
        }
        let f0 = midi_to_hz(n.note);
        let pe = single_frame_power(
            cand,
            ((n.start_s + 0.03) * sr).round() as isize,
            size,
            &plan,
            &win,
            we,
        );
        let pl = single_frame_power(
            cand,
            ((n.start_s + (dur * 0.75).min(0.50)) * sr).round() as isize,
            size,
            &plan,
            &win,
            we,
        );
        let ce = spectral_centroid_from_power(&pe, sr, 50.0, 16_000.0);
        let cl = spectral_centroid_from_power(&pl, sr, 50.0, 16_000.0);
        let he = harmonic_energy(&pe, sr, f0);
        let hl = harmonic_energy(&pl, sr, f0);
        let aud_l = energy_between(&pl, sr, 50.0, 16_000.0);
        if ce > 1.0 && cl > 1.0 {
            ratios.push(ce / cl);
        }
        if he > ONSET_POWER_FLOOR {
            retentions.push(hl / he);
        }
        let h_clamped = hl.min(aud_l);
        hnrs.push(10.0 * (h_clamped.max(1e-30) / (aud_l - h_clamped).max(1e-30)).log10());
        let hc = (1..=8)
            .filter(|&h| {
                let fh = f0 * h as f64;
                energy_between(&pl, sr, fh - 1.5 * bin_hz, fh + 1.5 * bin_hz) > aud_l * 0.001
            })
            .count() as f64;
        hcounts.push(hc);
    }
    let avg = |xs: &[f64]| (!xs.is_empty()).then(|| xs.iter().sum::<f64>() / xs.len() as f64);
    NoteEvolutionSummary {
        measurable_notes: hnrs.len(),
        candidate_mean_early_to_late_centroid_ratio: avg(&ratios),
        candidate_mean_harmonic_retention: avg(&retentions),
        candidate_mean_steady_hnr_db: avg(&hnrs),
        candidate_mean_harmonic_count: avg(&hcounts),
    }
}

/// Sums power within `±max(1.5 * bin_hz, 2.5% * f0)` of harmonics `1..=8` of `f0`.
pub(crate) fn harmonic_energy(power: &[f64], sample_rate_hz: f64, fundamental_hz: f64) -> f64 {
    let n_fft = ((power.len() - 1) * 2) as f64;
    let bin_hz = sample_rate_hz / n_fft;
    let f0 = fundamental_hz.max(1e-6);
    let tol = (bin_hz * 1.5).max(f0 * 0.025);
    let mut sum = 0.0_f64;
    for (k, &p) in power.iter().enumerate() {
        let hz = k as f64 * bin_hz;
        let harm = (hz / f0).round();
        if (1.0..=8.0).contains(&harm) && (hz - harm * f0).abs() <= tol {
            sum += p;
        }
    }
    sum
}

/// Evaluates DC, subsonic (`<= 20 Hz`), ultrasonic (`>= 18 kHz`), and clipping artifacts.
pub fn compute_artifacts(audio: &AudioBuffer) -> ArtifactReport {
    let sr = f64::from(audio.sample_rate_hz);
    let size = 16_384_usize;
    let (power, n_frames, n_bins) = centered_stft_power(&audio.mono, size, size / 2, audio.len());
    let bin_hz = sr / size as f64;
    let (mut low, mut audible, mut musical, mut ultra) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for f in 0..n_frames {
        let row = &power[f * n_bins..(f + 1) * n_bins];
        for (k, &p) in row.iter().enumerate() {
            let hz = k as f64 * bin_hz;
            if hz <= 20.0 {
                low += p;
            }
            if (20.0..=18_000.0).contains(&hz) {
                audible += p;
            }
            if (50.0..=16_000.0).contains(&hz) {
                musical += p;
            }
            if hz >= 18_000.0 {
                ultra += p;
            }
        }
    }

    let subsonic_ratio_db = 10.0 * (low.max(1e-30) / audible.max(1e-30)).log10();
    let ultrasonic_nyquist_ratio_db = (audio.sample_rate_hz > 36_000)
        .then(|| 10.0 * (ultra.max(1e-30) / musical.max(1e-30)).log10());

    let n = audio.len().max(1) as f64;
    let mean_val = audio.mono.iter().sum::<f64>() / n;
    let rms = (audio.mono.iter().map(|&v| v * v).sum::<f64>() / n).sqrt();
    let dc_offset_db = 20.0 * (mean_val.abs().max(1e-30) / rms.max(1e-30)).log10();

    let clip_cnt = audio
        .left
        .iter()
        .chain(&audio.right)
        .filter(|&&v| v.abs() >= 0.9999)
        .count();
    let clip_frac = clip_cnt as f64 / (audio.left.len() + audio.right.len()).max(1) as f64;

    ArtifactReport {
        dc_offset_db,
        subsonic_ratio_db,
        ultrasonic_nyquist_ratio_db,
        clipping_sample_fraction: clip_frac,
        audible_signal_present: audible > ONSET_POWER_FLOOR,
        dc_gate_pass: dc_offset_db < -60.0 && subsonic_ratio_db < -30.0,
        ultrasonic_gate_pass: ultrasonic_nyquist_ratio_db.map(|db| db < -30.0),
        ultrasonic_strict_gate_pass: ultrasonic_nyquist_ratio_db.map(|db| db < -45.0),
    }
}
