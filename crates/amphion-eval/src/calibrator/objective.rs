//! Precomputed acoustic loss features and passive-bound coordinate transforms
//! for [`super::physical_calibrator::PhysicalCalibrator`].

use super::physical_calibrator::CalibrationConfig;
use crate::io::AudioBuffer;
use crate::metrics::fft::{
    Radix2Fft, centered_stft_power_with_plan, erb_band_bins, periodic_hann, symmetric_hann,
};
use crate::metrics::spectral::{ACTIVE_FRAME_FLOOR, OCTAVE_10_BANDS, POWER_FLOOR};
use amphion_core::instruments::PhysicalParamBound;

/// Precomputed target spectral + temporal envelope summary reused across all CMA-ES candidates.
pub(crate) struct TargetFeatures {
    sample_rate_hz: u32,
    total_len: usize,
    plan_2k: Radix2Fft,
    win_2k: Vec<f64>,
    we_2k: f64,
    plan_8k: Radix2Fft,
    win_8k: Vec<f64>,
    erb_bins: Vec<Vec<usize>>,
    erb_target_db: Vec<f64>,
    erb_active_mask: Vec<bool>,
    oct10_target_db: [f64; 10],
    stft_target_db: Vec<f64>,
    env_target_db: Vec<f64>,
}

impl TargetFeatures {
    /// Extracts reusable FFT plans and target ERB, 10-band Welch, STFT, and RMS envelope features.
    pub(crate) fn extract(audio: &AudioBuffer) -> Self {
        let sr = audio.sample_rate_hz;
        let norm = normalize_rms(&audio.mono);
        let plan_2k = Radix2Fft::new(2048);
        let (win_2k, we_2k) = periodic_hann(2048);
        let plan_8k = Radix2Fft::new(8192);
        let win_8k = symmetric_hann(8192);

        let (p2k, nf2k, nb2k) =
            centered_stft_power_with_plan(&plan_2k, &win_2k, we_2k, &norm, 2048, 1024, norm.len());
        let erb_bins = erb_band_bins(nb2k, f64::from(sr), 24);
        let mut erb_target_db = vec![-120.0_f64; nf2k * 24];
        let mut erb_active_mask = vec![false; nf2k];
        for f in 0..nf2k {
            let row = &p2k[f * nb2k..(f + 1) * nb2k];
            erb_active_mask[f] = row.iter().sum::<f64>() > ACTIVE_FRAME_FLOOR;
            for (b, idxs) in erb_bins.iter().enumerate() {
                let s: f64 = idxs.iter().map(|&k| row[k]).sum();
                erb_target_db[f * 24 + b] = 10.0 * s.max(POWER_FLOOR).log10();
            }
        }
        let oct10_target_db = welch_10band_with_plan(&plan_8k, &win_8k, &norm, sr);
        let stft_target_db: Vec<f64> = p2k
            .iter()
            .map(|&p| 10.0 * p.max(POWER_FLOOR).log10())
            .collect();
        let env_target_db = rms_envelope_10ms_db(&norm, sr);
        Self {
            sample_rate_hz: sr,
            total_len: norm.len(),
            plan_2k,
            win_2k,
            we_2k,
            plan_8k,
            win_8k,
            erb_bins,
            erb_target_db,
            erb_active_mask,
            oct10_target_db,
            stft_target_db,
            env_target_db,
        }
    }

    /// Computes weighted ERB + 10-band Welch + fine STFT + attack/decay envelope loss (dB).
    pub(crate) fn loss_against(&self, cand_mono: &[f64], cfg: &CalibrationConfig) -> f64 {
        let rms =
            (cand_mono.iter().map(|&v| v * v).sum::<f64>() / cand_mono.len().max(1) as f64).sqrt();
        if !rms.is_finite() || rms < 1e-10 {
            return 1e5;
        }
        let norm: Vec<f64> = cand_mono.iter().map(|&v| v / rms).collect();

        // Single cached 2048-pt STFT feeds both 24-band ERB and fine log-magnitude STFT loss!
        let (p2k, nf2k, nb2k) = centered_stft_power_with_plan(
            &self.plan_2k,
            &self.win_2k,
            self.we_2k,
            &norm,
            2048,
            1024,
            self.total_len,
        );
        let erb_mae = self.erb_loss_from_power(&p2k, nf2k, nb2k);
        let stft_mae: f64 = p2k
            .iter()
            .zip(&self.stft_target_db)
            .map(|(&p, &t_db)| (10.0 * p.max(POWER_FLOOR).log10() - t_db).abs())
            .sum::<f64>()
            / self.stft_target_db.len().max(1) as f64;

        let oct_c = welch_10band_with_plan(&self.plan_8k, &self.win_8k, &norm, self.sample_rate_hz);
        let oct_mae: f64 = oct_c
            .iter()
            .zip(&self.oct10_target_db)
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / 10.0;

        let env_c = rms_envelope_10ms_db(&norm, self.sample_rate_hz);
        let env_mae: f64 = env_c
            .iter()
            .zip(&self.env_target_db)
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / self.env_target_db.len().max(1) as f64;

        cfg.weight_erb * erb_mae
            + cfg.weight_octave10 * oct_mae
            + cfg.weight_stft * stft_mae
            + cfg.weight_envelope * env_mae
    }

    fn erb_loss_from_power(&self, power: &[f64], nf: usize, nb: usize) -> f64 {
        let mut erb_abs = 0.0_f64;
        let mut erb_cnt = 0_usize;
        for f in 0..nf.min(self.erb_active_mask.len()) {
            let row = &power[f * nb..(f + 1) * nb];
            let active = self.erb_active_mask[f] || row.iter().sum::<f64>() > ACTIVE_FRAME_FLOOR;
            if active {
                for (b, idxs) in self.erb_bins.iter().enumerate() {
                    let s: f64 = idxs.iter().map(|&k| row[k]).sum();
                    let db = 10.0 * s.max(POWER_FLOOR).log10();
                    erb_abs += (db - self.erb_target_db[f * 24 + b]).abs();
                }
                erb_cnt += 24;
            }
        }
        if erb_cnt > 0 {
            erb_abs / erb_cnt as f64
        } else {
            100.0
        }
    }
}

fn welch_10band_with_plan(plan: &Radix2Fft, win: &[f64], samples: &[f64], sr: u32) -> [f64; 10] {
    let win_len = 8192_usize;
    let hop = 4096_usize;
    let padded: Vec<f64> = if samples.len() < win_len {
        let mut v = samples.to_vec();
        v.resize(win_len, 0.0);
        v
    } else {
        samples.to_vec()
    };
    let n_bins = win_len / 2 + 1;
    let mut psd = vec![0.0_f64; n_bins];
    let mut frame = vec![0.0_f64; win_len];
    let mut re = vec![0.0_f64; win_len];
    let mut im = vec![0.0_f64; win_len];
    let mut spec_sq = vec![0.0_f64; n_bins];
    let mut active_cnt = 0_usize;
    let mut start = 0_usize;
    while start + win_len <= padded.len() {
        let slice = &padded[start..start + win_len];
        let rms = (slice.iter().map(|&v| v * v).sum::<f64>() / win_len as f64).sqrt();
        if rms > 1e-4 || (active_cnt == 0 && start + hop + win_len > padded.len()) {
            for i in 0..win_len {
                frame[i] = slice[i] * win[i];
            }
            plan.real_power_spectrum_with_scratch(&frame, &mut re, &mut im, &mut spec_sq);
            for k in 0..n_bins {
                psd[k] += spec_sq[k];
            }
            active_cnt += 1;
        }
        start += hop;
    }
    let inv_n = 1.0 / active_cnt.max(1) as f64;
    let bin_hz = f64::from(sr) / win_len as f64;
    let mut out = [0.0_f64; 10];
    for (b, &(lo, hi)) in OCTAVE_10_BANDS.iter().enumerate() {
        let (mut sum, mut cnt) = (0.0_f64, 0_usize);
        for (k, &p) in psd.iter().enumerate() {
            let hz = k as f64 * bin_hz;
            if hz >= lo && hz < hi {
                sum += p * inv_n;
                cnt += 1;
            }
        }
        out[b] = 10.0 * (if cnt > 0 { sum / cnt as f64 } else { 0.0 } + 1e-25).log10();
    }
    out
}

fn normalize_rms(x: &[f64]) -> Vec<f64> {
    let rms = (x.iter().map(|&v| v * v).sum::<f64>() / x.len().max(1) as f64)
        .sqrt()
        .max(1e-12);
    x.iter().map(|&v| v / rms).collect()
}

fn rms_envelope_10ms_db(mono: &[f64], sr: u32) -> Vec<f64> {
    let win = ((0.010 * f64::from(sr)).round() as usize).max(32);
    let hop = (win / 2).max(16);
    let mut out = Vec::new();
    let mut start = 0_usize;
    while start + win <= mono.len() {
        let ms = mono[start..start + win].iter().map(|&v| v * v).sum::<f64>() / win as f64;
        out.push(10.0 * ms.max(POWER_FLOOR).log10());
        start += hop;
    }
    if out.is_empty() {
        out.push(-120.0);
    }
    out
}

/// Maps passive SI values to normalized `[0.0, 1.0]^D` search coordinates (respecting `log_scale`).
pub(crate) fn si_to_unit(si: &[f64], specs: &[PhysicalParamBound]) -> Vec<f64> {
    si.iter()
        .zip(specs)
        .map(|(&v, s)| {
            let clamped = s.sanitize(v);
            if s.max <= s.min {
                0.5
            } else if s.log_scale && s.min > 0.0 {
                ((clamped / s.min).ln() / (s.max / s.min).ln()).clamp(0.0, 1.0)
            } else {
                ((clamped - s.min) / (s.max - s.min)).clamp(0.0, 1.0)
            }
        })
        .collect()
}

/// Maps normalized `[0.0, 1.0]^D` coordinates back to strictly bounded passive SI values.
pub(crate) fn unit_to_si(u: &[f64], specs: &[PhysicalParamBound]) -> Vec<f64> {
    u.iter()
        .zip(specs)
        .map(|(&ui, s)| {
            let uc = ui.clamp(0.0, 1.0);
            let raw = if s.max <= s.min {
                s.min
            } else if s.log_scale && s.min > 0.0 {
                s.min * (s.max / s.min).powf(uc)
            } else {
                s.min + (s.max - s.min) * uc
            };
            s.sanitize(raw)
        })
        .collect()
}
