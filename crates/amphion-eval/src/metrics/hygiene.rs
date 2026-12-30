//! Pure-Rust anti-sawtooth, anti-buzz, harmonic-decay, and stereo-field hygiene metrics.
//!
//! Designed for fast Tier-1 `cargo test` signal-hygiene verification on single-note and
//! short-phrase renders without requiring a reference `master.wav`. All spectral operations
//! reuse [`super::fft::Radix2Fft`] with zero unsafe code and zero external C dependencies.

use super::fft::{Radix2Fft, next_pow2, periodic_hann, spectral_centroid_from_power};
use serde::{Deserialize, Serialize};
use std::f64::consts::{SQRT_2, TAU};

const DB_FLOOR: f64 = -120.0;
const POWER_EPS: f64 = 1e-24;
const CYCLE_RESAMPLE_LEN: usize = 128;
const SAW_MAX_HARMONICS: usize = 16;

/// Sustain-window harmonic-balance, periodicity, and cycle-shape hygiene metrics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SustainHarmonicHygiene {
    /// Energy ratio of upper harmonics `H4..=H16` over `H1..=H3` in dB.
    pub h4_plus_over_h1_3_db: f64,
    /// Energy ratio of odd harmonics (`H3, H5, ..., H15`) over even harmonics (`H2, H4, ..., H16`) in dB.
    pub odd_over_even_db: f64,
    /// Maximum normalized cross-correlation of high-passed sustain waveform near lag `sr / f0`.
    pub hf_wave_ncc: f64,
    /// Median phase-invariant correlation difference `corr_saw - corr_sine` across sustain cycles.
    pub cycle_saw_minus_sine: f64,
    /// Harmonic-to-interharmonic energy ratio (dB) across `[0.5 * f0, min(20.5 * f0, 0.45 * sr)]`.
    pub hir_db: f64,
}

/// Stereo spatial-decorrelation and side-to-mid energy hygiene metrics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StereoFieldHygiene {
    /// Interaural cross-correlation peak (`|tau| <= 1 ms`) in the `0.5–4 kHz` mid band.
    pub iacc_mid_0_5_4k: f64,
    /// Interaural cross-correlation peak (`|tau| <= 1 ms`) in the `4–12 kHz` high band.
    pub iacc_hi_4_12k: f64,
    /// Stereo side-to-mid power ratio `10 log10(sum S^2 / sum M^2)` in dB (floored at `-120 dB`).
    pub side_over_mid_db: f64,
}

/// Computes `spectral_centroid_hz / f0` across `[t_start_s, t_end_s]`.
///
/// Returns `0.0` if `f0 <= 0`, `sr == 0`, the slice is empty, or the signal is silent.
pub fn spectral_centroid_over_f0(
    mono: &[f64],
    sr: u32,
    f0: f64,
    t_start_s: f64,
    t_end_s: f64,
) -> f64 {
    if sr == 0 || f0 <= 0.0 || !f0.is_finite() {
        return 0.0;
    }
    let slice = window_slice(mono, sr, t_start_s, t_end_s);
    if slice.len() < 8 {
        return 0.0;
    }
    let power = hann_power_spectrum(slice);
    let centroid = spectral_centroid_from_power(
        &power,
        f64::from(sr),
        0.5 * f0,
        16_000.0_f64.min(0.5 * f64::from(sr)),
    );
    if centroid <= 0.0 { 0.0 } else { centroid / f0 }
}

/// Fits linear decay slopes (`dB / s`, negative for decaying partials) for harmonics `k = 1..=max_k`.
///
/// Entries whose harmonic frequency exceeds `0.47 * sr`, or that lack at least two frames
/// above the noise gate, are returned as `f64::NAN`.
pub fn partial_decay_rates_db_per_s(
    mono: &[f64],
    sr: u32,
    f0: f64,
    max_k: usize,
    t0_s: f64,
    t1_s: f64,
) -> Vec<f64> {
    if max_k == 0 {
        return Vec::new();
    }
    if sr == 0 || f0 <= 0.0 || !f0.is_finite() {
        return vec![f64::NAN; max_k];
    }
    let sr_f = f64::from(sr);
    let seg = window_slice(mono, sr, t0_s, t1_s);
    if seg.len() < 64 {
        return vec![f64::NAN; max_k];
    }

    // Choose FFT size resolving adjacent harmonics (`bin_hz <= 0.25 * f0`) while fitting segment.
    let target_n = (sr_f / (f0 * 0.25)).clamp(512.0, 8192.0) as usize;
    let win_len = next_pow2(target_n).min(next_pow2((seg.len() / 2).max(256)));
    let n_fft = win_len.max(next_pow2((sr_f / (f0 * 0.35)).clamp(512.0, 8192.0) as usize));
    let actual_win = win_len.min(seg.len());
    let hop = (actual_win / 4).max((seg.len() / 16).max(32)).min(actual_win);
    if seg.len() < actual_win + hop {
        return vec![f64::NAN; max_k];
    }

    let plan = Radix2Fft::new(n_fft);
    let (win, _) = periodic_hann(actual_win);
    let bin_hz = sr_f / n_fft as f64;
    let mut frame_buf = vec![0.0_f64; n_fft];
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut power = vec![0.0_f64; n_fft / 2 + 1];

    let mut times_s = Vec::new();
    let mut per_harmonic_db = vec![Vec::new(); max_k];
    let mut start = 0_usize;
    while start + actual_win <= seg.len() {
        frame_buf.fill(0.0);
        for (i, &w) in win.iter().enumerate() {
            frame_buf[i] = seg[start + i] * w;
        }
        plan.real_power_spectrum_with_scratch(&frame_buf, &mut re, &mut im, &mut power);
        let t_center = (start as f64 + 0.5 * actual_win as f64) / sr_f;
        times_s.push(t_center);
        for (idx, series) in per_harmonic_db.iter_mut().enumerate() {
            let k = idx + 1;
            let fk = f0 * k as f64;
            if fk >= 0.47 * sr_f {
                series.push(f64::NAN);
                continue;
            }
            let tol = (1.5 * bin_hz).max(0.03 * f0);
            let e = band_power_sum(&power, bin_hz, fk - tol, fk + tol);
            series.push(10.0 * e.max(POWER_EPS).log10());
        }
        start += hop;
    }

    per_harmonic_db
        .iter()
        .map(|series| fit_decay_slope_db_per_s(&times_s, series))
        .collect()
}

/// Evaluates sustain harmonic balance, HF periodicity, cycle saw-vs-sine shape, and HIR.
pub fn sustain_harmonic_hygiene(
    mono: &[f64],
    sr: u32,
    f0: f64,
    t0_s: f64,
    t1_s: f64,
) -> SustainHarmonicHygiene {
    if sr == 0 || f0 <= 0.0 || !f0.is_finite() {
        return SustainHarmonicHygiene {
            h4_plus_over_h1_3_db: DB_FLOOR,
            odd_over_even_db: 0.0,
            hf_wave_ncc: 0.0,
            cycle_saw_minus_sine: 0.0,
            hir_db: 0.0,
        };
    }
    let sr_f = f64::from(sr);
    let seg = window_slice(mono, sr, t0_s, t1_s);
    if seg.len() < 32 {
        return SustainHarmonicHygiene {
            h4_plus_over_h1_3_db: DB_FLOOR,
            odd_over_even_db: 0.0,
            hf_wave_ncc: 0.0,
            cycle_saw_minus_sine: 0.0,
            hir_db: 0.0,
        };
    }

    let power = hann_power_spectrum(seg);
    let n_fft = (power.len() - 1) * 2;
    let bin_hz = sr_f / n_fft as f64;
    let tol = (1.5 * bin_hz).max(0.03 * f0);
    let nyq_cap = 0.48 * sr_f;

    let mut e_h1_3 = 0.0_f64;
    let mut e_h4_16 = 0.0_f64;
    let mut e_odd = 0.0_f64;
    let mut e_even = 0.0_f64;
    for k in 1..=16_usize {
        let fk = f0 * k as f64;
        if fk >= nyq_cap {
            break;
        }
        let ek = band_power_sum(&power, bin_hz, fk - tol, fk + tol);
        if k <= 3 {
            e_h1_3 += ek;
        } else {
            e_h4_16 += ek;
        }
        if k >= 2 {
            if k % 2 == 1 {
                e_odd += ek;
            } else {
                e_even += ek;
            }
        }
    }

    let h4_plus_over_h1_3_db = ratio_db(e_h4_16, e_h1_3);
    let odd_over_even_db = ratio_db(e_odd, e_even);
    let hir_db = harmonic_to_interharmonic_db(&power, sr_f, f0, bin_hz, tol);
    let hf_wave_ncc = compute_hf_wave_ncc(seg, sr_f, f0);
    let cycle_saw_minus_sine = compute_cycle_saw_minus_sine(seg, sr_f, f0);

    SustainHarmonicHygiene {
        h4_plus_over_h1_3_db,
        odd_over_even_db,
        hf_wave_ncc,
        cycle_saw_minus_sine,
        hir_db,
    }
}

/// Computes mid (`0.5–4 kHz`) and high (`4–12 kHz`) IACC (`|tau| <= 1 ms`) and side/mid dB.
pub fn stereo_field_hygiene(left: &[f64], right: &[f64], sr: u32) -> StereoFieldHygiene {
    let n = left.len().min(right.len());
    if sr == 0 || n < 16 {
        return StereoFieldHygiene {
            iacc_mid_0_5_4k: 1.0,
            iacc_hi_4_12k: 1.0,
            side_over_mid_db: DB_FLOOR,
        };
    }
    let l = &left[..n];
    let r = &right[..n];
    let sr_f = f64::from(sr);

    let mut mid_e = 0.0_f64;
    let mut side_e = 0.0_f64;
    for (&lv, &rv) in l.iter().zip(r) {
        let m = 0.5 * (lv + rv);
        let s = 0.5 * (lv - rv);
        mid_e += m * m;
        side_e += s * s;
    }
    let side_over_mid_db = if mid_e <= POWER_EPS && side_e <= POWER_EPS {
        DB_FLOOR
    } else {
        (10.0 * (side_e.max(POWER_EPS) / mid_e.max(POWER_EPS)).log10()).clamp(DB_FLOOR, 60.0)
    };

    let max_lag = (sr_f * 0.001).round() as usize;
    let iacc_mid_0_5_4k = band_iacc(l, r, sr_f, 500.0, 4_000.0, max_lag);
    let iacc_hi_4_12k = band_iacc(l, r, sr_f, 4_000.0, 12_000.0, max_lag);

    StereoFieldHygiene {
        iacc_mid_0_5_4k,
        iacc_hi_4_12k,
        side_over_mid_db,
    }
}

/// Computes linear crest factor (`peak / rms`) of the `2.5–8 kHz` band in the sustain window.
pub fn unpitched_hf_sustain_crest(mono: &[f64], sr: u32) -> f64 {
    if sr == 0 || mono.len() < 32 {
        return 0.0;
    }
    let sr_f = f64::from(sr);
    let pk_idx = mono
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map_or(0, |(i, _)| i);
    let global_pk = mono[pk_idx].abs();
    if global_pk <= 1e-12 {
        return 0.0;
    }

    let s0 = pk_idx + (0.080 * sr_f).round() as usize;
    let s1 = (pk_idx + (0.600 * sr_f).round() as usize).min(mono.len());
    let (start, end) = if s1 > s0 + 32 {
        (s0, s1)
    } else {
        let fallback_start = mono.len() / 4;
        (fallback_start, mono.len())
    };
    if end <= start + 16 {
        return 0.0;
    }

    let bp = bandpass_zero_phase(mono, sr_f, 2_500.0, 8_000.0);
    let seg = &bp[start..end];
    let peak = seg.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let rms = (seg.iter().map(|&v| v * v).sum::<f64>() / seg.len() as f64).sqrt();
    if rms <= 1e-15 { 0.0 } else { peak / rms }
}

/// Computes `10 log10(E(>14 kHz) / E(total))` across the `0–20 ms` onset attack window.
pub fn attack_ultrasonic_ratio_db(mono: &[f64], sr: u32) -> f64 {
    if sr <= 28_000 || mono.len() < 16 {
        return DB_FLOOR;
    }
    let sr_f = f64::from(sr);
    let global_pk = mono.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    if global_pk <= 1e-12 {
        return DB_FLOOR;
    }
    let idx0 = mono
        .iter()
        .position(|&v| v.abs() >= 0.10 * global_pk)
        .unwrap_or(0);
    let win_len = (0.020 * sr_f).round().max(16.0) as usize;
    let idx1 = (idx0 + win_len).min(mono.len());
    if idx1 <= idx0 + 8 {
        return DB_FLOOR;
    }

    let power = hann_power_spectrum(&mono[idx0..idx1]);
    let n_fft = (power.len() - 1) * 2;
    let bin_hz = sr_f / n_fft as f64;
    let e_ultra = band_power_sum(&power, bin_hz, 14_000.0, 0.5 * sr_f);
    let e_total = band_power_sum(&power, bin_hz, 20.0, 0.5 * sr_f);
    ratio_db(e_ultra, e_total)
}

fn window_slice(mono: &[f64], sr: u32, t0_s: f64, t1_s: f64) -> &[f64] {
    if mono.is_empty() || sr == 0 || !t0_s.is_finite() || !t1_s.is_finite() || t1_s <= t0_s {
        return &[];
    }
    let sr_f = f64::from(sr);
    let i0 = (t0_s.max(0.0) * sr_f).round() as usize;
    let i1 = ((t1_s.max(0.0) * sr_f).round() as usize).min(mono.len());
    if i1 <= i0 { &[] } else { &mono[i0..i1] }
}

fn hann_power_spectrum(samples: &[f64]) -> Vec<f64> {
    let n_fft = next_pow2(samples.len().max(1024));
    let plan = Radix2Fft::new(n_fft);
    let (win, _) = periodic_hann(samples.len());
    let mut buf = vec![0.0_f64; n_fft];
    for (i, (&x, &w)) in samples.iter().zip(&win).enumerate() {
        buf[i] = x * w;
    }
    let mut power = vec![0.0_f64; n_fft / 2 + 1];
    plan.real_power_spectrum(&buf, &mut power);
    power
}

fn band_power_sum(power: &[f64], bin_hz: f64, lo_hz: f64, hi_hz: f64) -> f64 {
    let max_bin = power.len().saturating_sub(1);
    let k0 = (lo_hz.max(0.0) / bin_hz).floor() as usize;
    let k1 = ((hi_hz.max(0.0) / bin_hz).ceil() as usize).min(max_bin);
    let mut sum = 0.0_f64;
    for (k, &p) in power.iter().enumerate().take(k1 + 1).skip(k0) {
        let hz = k as f64 * bin_hz;
        if hz >= lo_hz && hz <= hi_hz {
            sum += p;
        }
    }
    sum
}

fn ratio_db(num: f64, den: f64) -> f64 {
    if num <= POWER_EPS && den <= POWER_EPS {
        return 0.0;
    }
    (10.0 * (num.max(POWER_EPS) / den.max(POWER_EPS)).log10()).clamp(DB_FLOOR, -DB_FLOOR)
}

fn harmonic_to_interharmonic_db(
    power: &[f64],
    sr_f: f64,
    f0: f64,
    bin_hz: f64,
    tol: f64,
) -> f64 {
    let hi_hz = (20.5 * f0).min(0.45 * sr_f);
    let lo_hz = 0.5 * f0;
    let max_k = (hi_hz / f0).floor().max(1.0) as usize;
    let mut e_harm = 0.0_f64;
    let mut e_inter = 0.0_f64;
    for (k, &p) in power.iter().enumerate() {
        let hz = k as f64 * bin_hz;
        if hz < lo_hz || hz > hi_hz {
            continue;
        }
        let h_idx = (hz / f0).round() as usize;
        let is_harm = (1..=max_k).contains(&h_idx) && (hz - h_idx as f64 * f0).abs() <= tol;
        if is_harm {
            e_harm += p;
        } else {
            e_inter += p;
        }
    }
    let total = (e_harm + e_inter).max(POWER_EPS);
    let floor = total * 1e-12;
    (10.0 * (e_harm.max(floor) / e_inter.max(floor)).log10()).clamp(DB_FLOOR, 120.0)
}

fn fit_decay_slope_db_per_s(times_s: &[f64], db_vals: &[f64]) -> f64 {
    let peak_db = db_vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !peak_db.is_finite() || peak_db <= -100.0 {
        return f64::NAN;
    }
    let gate = (peak_db - 45.0).max(-110.0);
    let mut pts = Vec::new();
    for (&t, &y) in times_s.iter().zip(db_vals) {
        if y.is_finite() && y >= gate {
            pts.push((t, y));
        }
    }
    if pts.len() < 2 {
        return f64::NAN;
    }
    let n = pts.len() as f64;
    let mean_t = pts.iter().map(|(t, _)| *t).sum::<f64>() / n;
    let mean_y = pts.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (t, y) in pts {
        let dt = t - mean_t;
        num += dt * (y - mean_y);
        den += dt * dt;
    }
    if den <= 1e-18 { f64::NAN } else { num / den }
}

fn compute_hf_wave_ncc(seg: &[f64], sr_f: f64, f0: f64) -> f64 {
    let fc = (2.0 * f0).max(1_200.0);
    if fc >= 0.40 * sr_f {
        return 0.0;
    }
    let total_e: f64 = seg.iter().map(|&v| v * v).sum();
    if total_e <= POWER_EPS {
        return 0.0;
    }
    let hf = highpass_zero_phase(seg, sr_f, fc);
    let hf_e: f64 = hf.iter().map(|&v| v * v).sum();
    // Skip negligible HPF residual leakage so a pure low-frequency sine does not read as periodic HF.
    if hf_e < total_e * 1e-8 {
        return 0.0;
    }

    let t0 = sr_f / f0;
    let lag_lo = (t0 * 0.97).floor().max(1.0) as usize;
    let lag_hi = (t0 * 1.03).ceil().max(lag_lo as f64) as usize;
    if lag_hi + 16 >= hf.len() {
        return 0.0;
    }

    let mut best = 0.0_f64;
    for lag in lag_lo..=lag_hi {
        let n = hf.len() - lag;
        let mut dot = 0.0_f64;
        let mut e0 = 0.0_f64;
        let mut e1 = 0.0_f64;
        for i in 0..n {
            let a = hf[i];
            let b = hf[i + lag];
            dot += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let denom = (e0 * e1).sqrt();
        if denom > 1e-24 {
            best = best.max(dot / denom);
        }
    }
    best.clamp(0.0, 1.0)
}

fn compute_cycle_saw_minus_sine(seg: &[f64], sr_f: f64, f0: f64) -> f64 {
    let period = sr_f / f0;
    let n_cycles_avail = ((seg.len() as f64) / period).floor() as usize;
    if n_cycles_avail < 1 || period < 4.0 {
        return 0.0;
    }
    let max_h = SAW_MAX_HARMONICS.min(((0.45 * sr_f) / f0).floor().max(1.0) as usize);
    let saw_norm = (1..=max_h)
        .map(|k| 1.0 / (k * k) as f64)
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    let fft = Radix2Fft::new(CYCLE_RESAMPLE_LEN);
    let sample_count = n_cycles_avail.min(7);
    let max_start = (seg.len() as f64 - period - 1.0).max(0.0);

    let mut diffs = Vec::with_capacity(sample_count);
    let mut cycle = [0.0_f64; CYCLE_RESAMPLE_LEN];
    let mut re = [0.0_f64; CYCLE_RESAMPLE_LEN];
    let mut im = [0.0_f64; CYCLE_RESAMPLE_LEN];
    for c_idx in 0..sample_count {
        let start = if sample_count == 1 {
            0.0
        } else {
            max_start * (c_idx as f64 / (sample_count - 1) as f64)
        };
        let mut mean = 0.0_f64;
        for (i, slot) in cycle.iter_mut().enumerate() {
            let pos = start + period * (i as f64 / CYCLE_RESAMPLE_LEN as f64);
            let s = lerp_sample(seg, pos);
            *slot = s;
            mean += s;
        }
        mean /= CYCLE_RESAMPLE_LEN as f64;
        let mut energy = 0.0_f64;
        for s in &mut cycle {
            *s -= mean;
            energy += *s * *s;
        }
        if energy <= POWER_EPS {
            continue;
        }
        let inv_norm = 1.0 / energy.sqrt();
        for i in 0..CYCLE_RESAMPLE_LEN {
            re[i] = cycle[i] * inv_norm;
            im[i] = 0.0;
        }
        fft.complex_fft_in_place(&mut re, &mut im);

        // Parseval scaling for unit-L2 real cycle: |c_k| = sqrt(2 / N) * |X[k]| for k >= 1.
        let scale = (2.0 / CYCLE_RESAMPLE_LEN as f64).sqrt();
        let corr_sine = (scale * (re[1] * re[1] + im[1] * im[1]).sqrt()).clamp(0.0, 1.0);

        // Phase-invariant circular correlation against ideal bandlimited sawtooth:
        // s_k = (-1)^{k+1} / (k * saw_norm) * sin(k * theta) -> Fourier coeff -j * s_k.
        let mut best_saw = 0.0_f64;
        for p in 0..CYCLE_RESAMPLE_LEN {
            let phi = TAU * (p as f64 / CYCLE_RESAMPLE_LEN as f64);
            let mut acc = 0.0_f64;
            for k in 1..=max_h {
                let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
                let sk = sign / (k as f64 * saw_norm);
                let (sn, cs) = (k as f64 * phi).sin_cos();
                // Real part of X[k] * conj(-j * sk * exp(-j*k*phi)) = sk * (im[k]*cos - re[k]*sin)
                acc += sk * (im[k] * cs - re[k] * sn);
            }
            best_saw = best_saw.max((scale * acc).abs());
        }
        diffs.push(best_saw.clamp(0.0, 1.0) - corr_sine);
    }

    if diffs.is_empty() {
        return 0.0;
    }
    diffs.sort_by(f64::total_cmp);
    diffs[diffs.len() / 2]
}

fn lerp_sample(xs: &[f64], pos: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let max_idx = (xs.len() - 1) as f64;
    let clamped = pos.clamp(0.0, max_idx);
    let i0 = clamped.floor() as usize;
    let i1 = (i0 + 1).min(xs.len() - 1);
    let frac = clamped - i0 as f64;
    xs[i0] * (1.0 - frac) + xs[i1] * frac
}

fn band_iacc(left: &[f64], right: &[f64], sr_f: f64, lo_hz: f64, hi_hz: f64, max_lag: usize) -> f64 {
    if lo_hz >= 0.45 * sr_f {
        return 1.0;
    }
    let hi_clamped = hi_hz.min(0.45 * sr_f);
    if hi_clamped <= lo_hz * 1.05 {
        return 1.0;
    }
    let lb = bandpass_zero_phase(left, sr_f, lo_hz, hi_clamped);
    let rb = bandpass_zero_phase(right, sr_f, lo_hz, hi_clamped);
    let e_l: f64 = lb.iter().map(|&v| v * v).sum();
    let e_r: f64 = rb.iter().map(|&v| v * v).sum();
    if e_l <= POWER_EPS || e_r <= POWER_EPS {
        return 1.0;
    }
    let n = lb.len();
    let lag_lim = max_lag.min(n.saturating_sub(16));
    let mut best = 0.0_f64;
    for lag in -(lag_lim as isize)..=(lag_lim as isize) {
        let (l_start, r_start, len) = if lag >= 0 {
            let l0 = lag as usize;
            (l0, 0, n - l0)
        } else {
            let r0 = (-lag) as usize;
            (0, r0, n - r0)
        };
        let mut dot = 0.0_f64;
        let mut sl = 0.0_f64;
        let mut sr_e = 0.0_f64;
        for i in 0..len {
            let a = lb[l_start + i];
            let b = rb[r_start + i];
            dot += a * b;
            sl += a * a;
            sr_e += b * b;
        }
        let denom = (sl * sr_e).sqrt();
        if denom > 1e-24 {
            best = best.max((dot / denom).abs());
        }
    }
    best.clamp(0.0, 1.0)
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    fn lowpass(sr: f64, fc: f64) -> Self {
        let w0 = TAU * (fc.clamp(10.0, 0.45 * sr) / sr);
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 - cs)) / a0,
            b1: (1.0 - cs) / a0,
            b2: (0.5 * (1.0 - cs)) / a0,
            a1: (-2.0 * cs) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn highpass(sr: f64, fc: f64) -> Self {
        let w0 = TAU * (fc.clamp(10.0, 0.45 * sr) / sr);
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 + cs)) / a0,
            b1: (-(1.0 + cs)) / a0,
            b2: (0.5 * (1.0 + cs)) / a0,
            a1: (-2.0 * cs) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn apply_in_place(&self, xs: &mut [f64]) {
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        for x in xs {
            let y = self.b0 * *x + z1;
            z1 = self.b1 * *x - self.a1 * y + z2;
            z2 = self.b2 * *x - self.a2 * y;
            *x = y;
        }
    }

    fn filtfilt(&self, xs: &[f64]) -> Vec<f64> {
        let mut buf = xs.to_vec();
        self.apply_in_place(&mut buf);
        buf.reverse();
        self.apply_in_place(&mut buf);
        buf.reverse();
        buf
    }
}

fn highpass_zero_phase(xs: &[f64], sr: f64, fc: f64) -> Vec<f64> {
    Biquad::highpass(sr, fc).filtfilt(xs)
}

fn bandpass_zero_phase(xs: &[f64], sr: f64, lo_hz: f64, hi_hz: f64) -> Vec<f64> {
    let hi_buf = Biquad::lowpass(sr, hi_hz).filtfilt(xs);
    Biquad::highpass(sr, lo_hz).filtfilt(&hi_buf)
}
