//! Spectral distance metrics: MR-STFT (`512/1024/4096`), 24-band ERB MAE,
//! 10-band octave Welch MAE, and 16-band cross-backend parity MAE.

use super::fft::{
    Radix2Fft, centered_stft_power, energy_between, erb_band_bins, next_pow2, symmetric_hann,
};
use serde::{Deserialize, Serialize};

/// Spectral power floor (`-120 dBFS`), matching `benchmarks/eval_acoustics.py`.
pub const POWER_FLOOR: f64 = 1e-12;
/// Onset / audible spectral peak floor (`-90 dBFS`).
pub const ONSET_POWER_FLOOR: f64 = 1e-9;
/// Active frame total power threshold (`-70 dBFS`).
pub const ACTIVE_FRAME_FLOOR: f64 = 1e-7;

/// Canonical 10-band octave/third-octave edges (60 Hz .. 13 kHz) matching `eval_acoustics.py`.
pub const OCTAVE_10_BANDS: [(f64, f64); 10] = [
    (60.0, 120.0),
    (120.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 1600.0),
    (1600.0, 2500.0),
    (2500.0, 4000.0),
    (4000.0, 6000.0),
    (6000.0, 9000.0),
    (9000.0, 13000.0),
];

/// Single-resolution STFT distance metrics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MrStftScale {
    /// FFT window length in samples.
    pub window_samples: usize,
    /// Hop length in samples (`window_samples / 4`).
    pub hop_samples: usize,
    /// Mean absolute log-magnitude error in dB.
    pub log_magnitude_mae_db: f64,
    /// Frobenius spectral convergence ratio `|| |X| - |Y| ||_F / || |Y| ||_F`.
    pub spectral_convergence: f64,
}

/// Multi-resolution STFT summary across `[512, 1024, 4096]` windows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MrStftReport {
    /// Per-scale STFT metrics.
    pub scales: Vec<MrStftScale>,
    /// Mean log-magnitude MAE across all scales (dB).
    pub mean_log_magnitude_mae_db: f64,
    /// Mean spectral convergence across all scales.
    pub mean_spectral_convergence: f64,
}

/// 24-band ERB perceptual spectral distance summary (4096-pt STFT).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Erb24Report {
    /// Mean absolute ERB error across all frames (dB).
    pub erb_mae_db: f64,
    /// Mean absolute ERB error across active frames only (dB).
    pub erb_active_mae_db: f64,
    /// Mean signed error (candidate - reference) per ERB band (dB).
    pub per_band_signed_err_db: Vec<f64>,
}

/// 10-band octave Welch PSD spectral balance distance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Octave10Report {
    /// Mean absolute error across the 10 bands (dB).
    pub mae_db: f64,
    /// Signed error (candidate - reference) for each of the 10 canonical bands (dB).
    pub signed_band_err_db: [f64; 10],
}

/// Aggregated spectral distances between candidate and reference waveforms.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistanceReport {
    /// Multi-resolution STFT (`512`, `1024`, `4096`).
    pub mr_stft: MrStftReport,
    /// 24-band ERB perceptual distance.
    pub erb_24band: Erb24Report,
    /// 10-band octave Welch PSD distance.
    pub octave_10band: Octave10Report,
}

/// Computes MR-STFT (`512`, `1024`, `4096`), 24-band ERB MAE, and 10-band octave Welch MAE.
pub fn compute_reference_distances(
    cand: &[f64],
    reference: &[f64],
    sample_rate_hz: u32,
) -> DistanceReport {
    let total_len = cand.len().max(reference.len());
    let sr = f64::from(sample_rate_hz);
    let mut scales = Vec::with_capacity(3);
    let mut erb_report = Erb24Report {
        erb_mae_db: 0.0,
        erb_active_mae_db: 0.0,
        per_band_signed_err_db: vec![0.0; 24],
    };

    for size in [512_usize, 1024, 4096] {
        let hop = size / 4;
        let (p_c, n_frames, n_bins) = centered_stft_power(cand, size, hop, total_len);
        let (p_r, _, _) = centered_stft_power(reference, size, hop, total_len);
        let (log_mae, sc) = stft_log_mae_and_sc(&p_c, &p_r);
        scales.push(MrStftScale {
            window_samples: size,
            hop_samples: hop,
            log_magnitude_mae_db: log_mae,
            spectral_convergence: sc,
        });
        if size == 4096 {
            erb_report = compute_erb_24(&p_c, &p_r, n_frames, n_bins, sr);
        }
    }

    let mean_log_mae =
        scales.iter().map(|s| s.log_magnitude_mae_db).sum::<f64>() / scales.len() as f64;
    let mean_sc = scales.iter().map(|s| s.spectral_convergence).sum::<f64>() / scales.len() as f64;
    DistanceReport {
        mr_stft: MrStftReport {
            scales,
            mean_log_magnitude_mae_db: mean_log_mae,
            mean_spectral_convergence: mean_sc,
        },
        erb_24band: erb_report,
        octave_10band: compute_octave_10band(cand, reference, sample_rate_hz),
    }
}

fn stft_log_mae_and_sc(p_c: &[f64], p_r: &[f64]) -> (f64, f64) {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut log_abs = 0.0_f64;
    for (&pc, &pr) in p_c.iter().zip(p_r) {
        let d = pc.max(0.0).sqrt() - pr.max(0.0).sqrt();
        diff_sq += d * d;
        ref_sq += pr;
        let lc = 10.0 * pc.max(POWER_FLOOR).log10();
        let lr = 10.0 * pr.max(POWER_FLOOR).log10();
        log_abs += (lc - lr).abs();
    }
    let sc = (diff_sq / ref_sq.max(POWER_FLOOR)).sqrt();
    let log_mae = log_abs / p_c.len().max(1) as f64;
    (log_mae, sc)
}

fn compute_erb_24(
    p_c: &[f64],
    p_r: &[f64],
    n_frames: usize,
    n_bins: usize,
    sr: f64,
) -> Erb24Report {
    let bins = erb_band_bins(n_bins, sr, 24);
    let mut all_abs = 0.0_f64;
    let mut active_abs = 0.0_f64;
    let mut active_frames = 0_usize;
    let mut signed_active = [0.0_f64; 24];
    let mut signed_all = [0.0_f64; 24];

    for f in 0..n_frames {
        let rc = &p_c[f * n_bins..(f + 1) * n_bins];
        let rr = &p_r[f * n_bins..(f + 1) * n_bins];
        let active = rr.iter().sum::<f64>() > ACTIVE_FRAME_FLOOR
            || rc.iter().sum::<f64>() > ACTIVE_FRAME_FLOOR;
        if active {
            active_frames += 1;
        }
        for (b, idxs) in bins.iter().enumerate() {
            let (ec, er) = if idxs.is_empty() {
                (-120.0, -120.0)
            } else {
                let sc: f64 = idxs.iter().map(|&k| rc[k]).sum();
                let sr_e: f64 = idxs.iter().map(|&k| rr[k]).sum();
                (
                    10.0 * sc.max(POWER_FLOOR).log10(),
                    10.0 * sr_e.max(POWER_FLOOR).log10(),
                )
            };
            let diff = ec - er;
            all_abs += diff.abs();
            signed_all[b] += diff;
            if active {
                active_abs += diff.abs();
                signed_active[b] += diff;
            }
        }
    }
    let erb_mae_db = all_abs / (n_frames * 24).max(1) as f64;
    let (erb_active_mae_db, per_band_signed_err_db) = if active_frames > 0 {
        (
            active_abs / (active_frames * 24) as f64,
            signed_active
                .iter()
                .map(|&v| v / active_frames as f64)
                .collect(),
        )
    } else {
        (
            erb_mae_db,
            signed_all
                .iter()
                .map(|&v| v / n_frames.max(1) as f64)
                .collect(),
        )
    };
    Erb24Report {
        erb_mae_db,
        erb_active_mae_db,
        per_band_signed_err_db,
    }
}

/// Computes the exact 10-band octave Welch PSD vector in dB matching `eval_acoustics.py`.
pub fn welch_10band_db(samples: &[f64], sample_rate_hz: u32) -> [f64; 10] {
    let win_len = 8192_usize;
    let hop = 4096_usize;
    let padded: Vec<f64> = if samples.len() < win_len {
        let mut v = samples.to_vec();
        v.resize(win_len, 0.0);
        v
    } else {
        samples.to_vec()
    };
    let win = symmetric_hann(win_len);
    let plan = Radix2Fft::new(win_len);
    let n_bins = win_len / 2 + 1;

    let mut active_starts = Vec::new();
    let mut start = 0_usize;
    while start + win_len <= padded.len() {
        let slice = &padded[start..start + win_len];
        let rms = (slice.iter().map(|&v| v * v).sum::<f64>() / win_len as f64).sqrt();
        if rms > 1e-4 {
            active_starts.push(start);
        }
        start += hop;
    }
    if active_starts.is_empty() {
        active_starts.push(0);
    }

    let mut psd = vec![0.0_f64; n_bins];
    let mut frame = vec![0.0_f64; win_len];
    let mut spec_sq = vec![0.0_f64; n_bins];
    for &st in &active_starts {
        for i in 0..win_len {
            frame[i] = padded[st + i] * win[i];
        }
        plan.real_power_spectrum(&frame, &mut spec_sq);
        for k in 0..n_bins {
            psd[k] += spec_sq[k];
        }
    }
    let inv_n = 1.0 / active_starts.len() as f64;
    for p in &mut psd {
        *p *= inv_n;
    }

    let bin_hz = f64::from(sample_rate_hz) / win_len as f64;
    let mut out = [0.0_f64; 10];
    for (b, &(lo, hi)) in OCTAVE_10_BANDS.iter().enumerate() {
        let mut sum = 0.0_f64;
        let mut cnt = 0_usize;
        for (k, &p) in psd.iter().enumerate() {
            let hz = k as f64 * bin_hz;
            if hz >= lo && hz < hi {
                sum += p;
                cnt += 1;
            }
        }
        let val = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
        out[b] = 10.0 * (val + 1e-25).log10();
    }
    out
}

/// Computes 10-band octave Welch MAE and signed per-band errors between candidate and reference.
pub fn compute_octave_10band(
    cand: &[f64],
    reference: &[f64],
    sample_rate_hz: u32,
) -> Octave10Report {
    let bc = welch_10band_db(cand, sample_rate_hz);
    let br = welch_10band_db(reference, sample_rate_hz);
    let mut signed = [0.0_f64; 10];
    let mut abs_sum = 0.0_f64;
    for i in 0..10 {
        signed[i] = bc[i] - br[i];
        abs_sum += signed[i].abs();
    }
    Octave10Report {
        mae_db: abs_sum / 10.0,
        signed_band_err_db: signed,
    }
}

/// Computes 16-band log-spaced (55..11,500 Hz) early and sustain spectral MAE for Gate G5 parity.
pub fn compute_16band_parity_mae_db(a: &[f64], b: &[f64], sample_rate_hz: f64) -> (f64, f64) {
    let n = a.len().min(b.len());
    if n < 64 {
        return (0.0, 0.0);
    }
    let mid = n / 2;
    (
        band16_window_mae_db(&a[..mid], &b[..mid], sample_rate_hz),
        band16_window_mae_db(&a[mid..n], &b[mid..n], sample_rate_hz),
    )
}

fn band16_window_mae_db(a: &[f64], b: &[f64], sr: f64) -> f64 {
    let size = next_pow2(a.len().min(4096)).max(256);
    let (pa, na, nb) = centered_stft_power(a, size, size / 2, a.len());
    let (pb, _, _) = centered_stft_power(b, size, size / 2, b.len());
    let mut ma = vec![0.0_f64; nb];
    let mut mb = vec![0.0_f64; nb];
    for f in 0..na {
        for k in 0..nb {
            ma[k] += pa[f * nb + k] / na as f64;
            mb[k] += pb[f * nb + k] / na as f64;
        }
    }
    let f_min = 55.0_f64;
    let f_max = 11_500.0_f64.min(0.49 * sr);
    let mut mae = 0.0_f64;
    for band in 0..16 {
        let lo = f_min * (f_max / f_min).powf(band as f64 / 16.0);
        let hi = f_min * (f_max / f_min).powf((band + 1) as f64 / 16.0);
        let da = 10.0 * (energy_between(&ma, sr, lo, hi) + POWER_FLOOR).log10();
        let db = 10.0 * (energy_between(&mb, sr, lo, hi) + POWER_FLOOR).log10();
        mae += (da - db).abs() / 16.0;
    }
    mae
}
