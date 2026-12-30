//! Precomputed acoustic loss features, `audit_instrument.py` v2 anti-overfitting
//! perceptual penalties, and passive-bound coordinate transforms for
//! [`super::physical_calibrator::PhysicalCalibrator`].

use super::physical_calibrator::CalibrationConfig;
use crate::io::{AudioBuffer, MidiEvent, extract_score_notes, midi_to_hz};
use crate::metrics::fft::{
    Radix2Fft, centered_stft_power_with_plan, erb_band_bins, periodic_hann, symmetric_hann,
};
use crate::metrics::spectral::{ACTIVE_FRAME_FLOOR, OCTAVE_10_BANDS, POWER_FLOOR};
use amphion_core::instruments::PhysicalParamBound;
use serde::{Deserialize, Serialize};

const ATTACK_SIX_BANDS_HZ: [(f64, f64); 6] = [
    (20.0, 80.0),
    (80.0, 250.0),
    (250.0, 800.0),
    (800.0, 2_500.0),
    (2_500.0, 8_000.0),
    (8_000.0, 16_000.0),
];
const MAX_TRACKED_ATTACK_ONSETS: usize = 64;
const OVERTONE_RATIO_COUNT: usize = 9; // f/f0 = 2..=10

/// Per-component breakdown of the v3 perceptual calibration objective.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveBreakdown {
    /// 24-band ERB active-frame MAE (dB).
    pub erb_mae_db: f64,
    /// 10-band octave Welch spectral MAE (dB).
    pub octave10_mae_db: f64,
    /// Fine 2048-pt STFT log-magnitude MAE (dB).
    pub stft_mae_db: f64,
    /// 10 ms RMS attack/decay envelope MAE (dB).
    pub envelope_mae_db: f64,
    /// Worst 1.0 s window STFT spike penalty aligned with `audit_instrument.py` v2 (dB).
    pub worst_1s_stft_penalty: f64,
    /// 100–2500 Hz 1/12-octave narrowband comb spike/p2v penalty aligned with v2 (dB).
    pub narrowband_comb_penalty: f64,
    /// Dynamic range (P95–P10) + RMS envelope correlation penalty aligned with v2.
    pub dynamics_corr_penalty: f64,
    /// Upper-third vs lower-two-thirds pitch-register balance penalty aligned with v2.
    pub register_balance_penalty: f64,
    /// Presence/air spectral flatness (2.5–16 kHz) + inter-harmonic noise floor + HNR match penalty.
    #[serde(default)]
    pub texture_hnr_penalty: f64,
    /// Aligned `0..60 ms` onset attack-window HF/percussive transient MAE + deficit penalty (dB).
    #[serde(default)]
    pub attack_transient_mae_db: f64,
    /// Aligned `0..60 ms` `f/f0` overtone-ratio (`2..=10`) partial chime MAE + deficit penalty (dB).
    #[serde(default)]
    pub overtone_chime_mae_db: f64,
    /// Weighted sum minimized by [`super::physical_calibrator::PhysicalCalibrator`].
    pub total_loss: f64,
}

/// Evaluates the full v2 perceptual objective breakdown for `cand_mono` against `(target_audio, events)`.
pub fn evaluate_objective_breakdown(
    target_audio: &AudioBuffer,
    events: &[MidiEvent],
    cand_mono: &[f64],
    cfg: &CalibrationConfig,
) -> ObjectiveBreakdown {
    let feats = TargetFeatures::extract(target_audio, events);
    feats.breakdown_against(cand_mono, cfg)
}

/// Precomputed target spectral, narrowband, envelope, and pitch-register features reused across CMA-ES candidates.
pub(crate) struct TargetFeatures {
    sample_rate_hz: u32,
    total_len: usize,
    plan_2k: Radix2Fft,
    win_2k: Vec<f64>,
    we_2k: f64,
    plan_512: Radix2Fft,
    win_512: Vec<f64>,
    we_512: f64,
    plan_8k: Radix2Fft,
    win_8k: Vec<f64>,
    attack_onsets_s: Vec<f64>,
    attack_six_band_bins: [Vec<usize>; 6],
    attack_hf_bins: Vec<usize>,
    target_attack_bands_db: [f64; 6],
    target_attack_band_active: [bool; 6],
    target_attack_hf_contrast_db: Option<f64>,
    pitched_onsets: Vec<(f64, f64)>,
    target_overtone_rel_db: [f64; OVERTONE_RATIO_COUNT],
    target_overtone_active: [bool; OVERTONE_RATIO_COUNT],
    plan_ac: Option<Radix2Fft>,
    hnr_n_fft: usize,
    hnr_decim: usize,
    win_ac: Vec<f64>,
    w_ac_norm: Vec<f64>,
    hnr_win_n: usize,
    hnr_step_n: usize,
    hnr_lag_min: usize,
    hnr_lag_max: usize,
    pres_bins: Vec<usize>,
    air_bins: Vec<usize>,
    target_pres_active: bool,
    target_air_active: bool,
    target_pres_flat_med_db: f64,
    target_pres_flat_mean_db: f64,
    target_air_flat_med_db: f64,
    target_air_flat_mean_db: f64,
    target_hnr_db: Option<f64>,
    erb_bins: Vec<Vec<usize>>,
    erb_target_db: Vec<f64>,
    erb_active_mask: Vec<bool>,
    oct10_target_db: [f64; 10],
    nb12_bins: Vec<Vec<usize>>,
    nb12_target_db: Vec<f64>,
    nb12_active_mask: Vec<bool>,
    stft_target_db: Vec<f64>,
    env_target_db: Vec<f64>,
    env_target_lin: Vec<f64>,
    target_dynamic_range_db: f64,
    hi_stft_mask: Vec<bool>,
    lo_stft_mask: Vec<bool>,
    hi_env_mask: Vec<bool>,
    lo_env_mask: Vec<bool>,
    has_register_split: bool,
}

impl TargetFeatures {
    /// Extracts reusable FFT plans and target ERB, 10-band Welch, 1/12-octave narrowband,
    /// STFT, RMS envelope, dynamic range, and pitch-register masks.
    pub(crate) fn extract(audio: &AudioBuffer, events: &[MidiEvent]) -> Self {
        let sr = audio.sample_rate_hz;
        let norm = normalize_rms(&audio.mono);
        let plan_2k = Radix2Fft::new(2048);
        let (win_2k, we_2k) = periodic_hann(2048);
        let plan_512 = Radix2Fft::new(512);
        let (win_512, we_512) = periodic_hann(512);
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

        let psd_8k = welch_psd_8k_with_plan(&plan_8k, &win_8k, &norm);
        let oct10_target_db = oct10_from_psd_8k(&psd_8k, sr);
        let nb12_bins = narrowband_12th_octave_bins(8192, sr);
        let nb12_target_db = narrowband_db_from_psd(&psd_8k, &nb12_bins);
        let nb12_peak = nb12_target_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let nb12_active_mask: Vec<bool> = nb12_target_db
            .iter()
            .map(|&v| v > nb12_peak - 35.0)
            .collect();

        let stft_target_db: Vec<f64> = p2k
            .iter()
            .map(|&p| 10.0 * p.max(POWER_FLOOR).log10())
            .collect();
        let (env_target_db, env_target_lin) = rms_envelope_10ms(&norm, sr);
        let target_dynamic_range_db = dynamic_range_p95_p10(&env_target_db);

        let dur_s = norm.len() as f64 / f64::from(sr.max(1));
        let (hi_stft_mask, lo_stft_mask, hi_env_mask, lo_env_mask, has_register_split) =
            build_register_masks(events, dur_s, sr, nf2k, env_target_db.len());

        // Precompute aligned 0..60 ms attack-window spectral & f/f0 overtone target profiles
        // so Stage-1 CMA-ES cannot fall into the L1 over-smoothing trap by muting chimes/plucks.
        let (attack_onsets_s, pitched_onsets) = extract_attack_and_pitched_onsets(events, dur_s);
        let attack_six_band_bins = six_band_bins_for_fft(512, sr);
        let bin_hz_512 = f64::from(sr) / 512.0;
        let nyq_hz_512 = 0.5 * f64::from(sr);
        let attack_hf_bins: Vec<usize> = (0..257)
            .filter(|&k| {
                let hz = k as f64 * bin_hz_512;
                hz >= 1_500.0 && hz <= 12_000.0_f64.min(nyq_hz_512)
            })
            .collect();
        let (target_attack_bands_db, target_attack_hf_contrast_db) =
            compute_attack_window_profile(
                &norm,
                sr,
                &attack_onsets_s,
                &plan_512,
                &win_512,
                we_512,
                &attack_six_band_bins,
                &attack_hf_bins,
            );
        let att_peak_db = target_attack_bands_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut target_attack_band_active = [false; 6];
        if !attack_onsets_s.is_empty() && att_peak_db > -100.0 {
            for b in 0..6 {
                target_attack_band_active[b] =
                    !attack_six_band_bins[b].is_empty() && target_attack_bands_db[b] > att_peak_db - 45.0;
            }
        }
        let (target_overtone_rel_db, target_overtone_counts) =
            compute_attack_overtone_profile(&norm, sr, &pitched_onsets, &plan_2k, &win_2k);
        let mut target_overtone_active = [false; OVERTONE_RATIO_COUNT];
        for r in 0..OVERTONE_RATIO_COUNT {
            target_overtone_active[r] =
                target_overtone_counts[r] >= 1 && target_overtone_rel_db[r] > -58.0;
        }

        // Presence (2.5–8 kHz) and Air (8–16 kHz) spectral flatness + inter-harmonic contrast
        // directly from the cached 2048-pt STFT power spectrum.
        let bin_hz_2k = f64::from(sr) / 2048.0;
        let nyq_hz = 0.5 * f64::from(sr);
        let pres_bins: Vec<usize> = (0..nb2k)
            .filter(|&k| {
                let hz = k as f64 * bin_hz_2k;
                hz >= 2_500.0 && hz <= 8_000.0_f64.min(nyq_hz)
            })
            .collect();
        let air_bins: Vec<usize> = (0..nb2k)
            .filter(|&k| {
                let hz = k as f64 * bin_hz_2k;
                hz >= 8_000.0 && hz <= 16_000.0_f64.min(nyq_hz)
            })
            .collect();
        let (
            target_pres_flat_med_db,
            target_pres_flat_mean_db,
            target_air_flat_med_db,
            target_air_flat_mean_db,
            target_pres_rel_db,
            target_air_rel_db,
        ) = spectral_texture_stats(&p2k, nf2k, nb2k, &pres_bins, &air_bins);
        // Only match spectral flatness in bands carrying genuine audible target energy
        // (avoids chasing Hann window sidelobe floors on band-limited low-register targets).
        let target_pres_active = !pres_bins.is_empty() && target_pres_rel_db > -45.0;
        let target_air_active = !air_bins.is_empty() && target_air_rel_db > -50.0;

        // Precompute Boersma 40 ms autocorrelation HNR plan & window autocorrelation
        // (2x decimated when sr >= 36 kHz so 50-2000 Hz lag scan stays fast even in debug tests).
        let hnr_decim = if sr >= 36_000 { 2_usize } else { 1_usize };
        let sr_hnr = f64::from(sr) / hnr_decim as f64;
        let hnr_win_n = ((0.040 * sr_hnr).round() as usize).max(64);
        let hnr_step_n = ((0.060 * sr_hnr).round() as usize).max(32);
        let hnr_lag_min = (sr_hnr / 2_000.0).floor().max(1.0) as usize;
        let hnr_lag_max = (hnr_win_n / 2).min((sr_hnr / 50.0).floor() as usize);
        let (plan_ac, hnr_n_fft, win_ac, w_ac_norm, target_hnr_db) =
            if norm.len() / hnr_decim >= hnr_win_n && hnr_lag_max > hnr_lag_min {
                let n_fft_ac = (2 * hnr_win_n - 1).next_power_of_two();
                let plan = Radix2Fft::new(n_fft_ac);
                let win = symmetric_hann(hnr_win_n);
                let w_ac = window_autocorr_norm(&plan, n_fft_ac, &win, hnr_lag_max);
                let t_hnr = median_active_hnr_db(
                    &norm,
                    hnr_decim,
                    &plan,
                    n_fft_ac,
                    &win,
                    &w_ac,
                    hnr_win_n,
                    hnr_step_n,
                    hnr_lag_min,
                    hnr_lag_max,
                );
                (Some(plan), n_fft_ac, win, w_ac, t_hnr)
            } else {
                (None, 0, Vec::new(), Vec::new(), None)
            };

        Self {
            sample_rate_hz: sr,
            total_len: norm.len(),
            plan_2k,
            win_2k,
            we_2k,
            plan_512,
            win_512,
            we_512,
            plan_8k,
            win_8k,
            attack_onsets_s,
            attack_six_band_bins,
            attack_hf_bins,
            target_attack_bands_db,
            target_attack_band_active,
            target_attack_hf_contrast_db,
            pitched_onsets,
            target_overtone_rel_db,
            target_overtone_active,
            plan_ac,
            hnr_n_fft,
            hnr_decim,
            win_ac,
            w_ac_norm,
            hnr_win_n,
            hnr_step_n,
            hnr_lag_min,
            hnr_lag_max,
            pres_bins,
            air_bins,
            target_pres_active,
            target_air_active,
            target_pres_flat_med_db,
            target_pres_flat_mean_db,
            target_air_flat_med_db,
            target_air_flat_mean_db,
            target_hnr_db,
            erb_bins,
            erb_target_db,
            erb_active_mask,
            oct10_target_db,
            nb12_bins,
            nb12_target_db,
            nb12_active_mask,
            stft_target_db,
            env_target_db,
            env_target_lin,
            target_dynamic_range_db,
            hi_stft_mask,
            lo_stft_mask,
            hi_env_mask,
            lo_env_mask,
            has_register_split,
        }
    }

    /// Computes total weighted v2 perceptual calibration loss (dB-comparable).
    pub(crate) fn loss_against(&self, cand_mono: &[f64], cfg: &CalibrationConfig) -> f64 {
        self.breakdown_against(cand_mono, cfg).total_loss
    }

    /// Computes full per-component breakdown of the v2 perceptual objective.
    pub(crate) fn breakdown_against(
        &self,
        cand_mono: &[f64],
        cfg: &CalibrationConfig,
    ) -> ObjectiveBreakdown {
        let rms =
            (cand_mono.iter().map(|&v| v * v).sum::<f64>() / cand_mono.len().max(1) as f64).sqrt();
        if !rms.is_finite() || rms < 1e-10 {
            return ObjectiveBreakdown {
                total_loss: 1e5,
                ..ObjectiveBreakdown::default()
            };
        }
        let norm: Vec<f64> = cand_mono.iter().map(|&v| v / rms).collect();

        // Single cached 2048-pt STFT feeds ERB-24, global STFT MAE, worst-1s STFT, and register STFT.
        let (p2k, nf2k, nb2k) = centered_stft_power_with_plan(
            &self.plan_2k,
            &self.win_2k,
            self.we_2k,
            &norm,
            2048,
            1024,
            self.total_len,
        );
        let erb_mae_db = self.erb_loss_from_power(&p2k, nf2k, nb2k);

        let mut frame_stft_mae = vec![0.0_f64; nf2k];
        let mut stft_sum = 0.0_f64;
        for (f, mae_slot) in frame_stft_mae.iter_mut().enumerate().take(nf2k) {
            let row_off = f * nb2k;
            let mut row_abs = 0.0_f64;
            for k in 0..nb2k {
                let c_db = 10.0 * p2k[row_off + k].max(POWER_FLOOR).log10();
                row_abs += (c_db - self.stft_target_db[row_off + k]).abs();
            }
            let f_mae = row_abs / nb2k.max(1) as f64;
            *mae_slot = f_mae;
            stft_sum += f_mae;
        }
        let stft_mae_db = stft_sum / nf2k.max(1) as f64;
        let worst_1s_stft_penalty = worst_1s_window_penalty(&frame_stft_mae, self.sample_rate_hz);

        // Single cached 8192-pt Welch PSD feeds both 10-band octave MAE and 100–2500 Hz 1/12-oct comb penalty.
        let psd_8k = welch_psd_8k_with_plan(&self.plan_8k, &self.win_8k, &norm);
        let oct_c = oct10_from_psd_8k(&psd_8k, self.sample_rate_hz);
        let octave10_mae_db: f64 = oct_c
            .iter()
            .zip(&self.oct10_target_db)
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / 10.0;
        let narrowband_comb_penalty = self.narrowband_comb_loss_from_psd(&psd_8k);

        // Single 10 ms RMS envelope feeds envelope MAE, dynamic range, correlation, and register RMS balance.
        let (env_c_db, env_c_lin) = rms_envelope_10ms(&norm, self.sample_rate_hz);
        let n_env = env_c_db.len().min(self.env_target_db.len());
        let envelope_mae_db: f64 = env_c_db[..n_env]
            .iter()
            .zip(&self.env_target_db[..n_env])
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / n_env.max(1) as f64;
        let dynamics_corr_penalty = self.dynamics_and_corr_penalty(&env_c_db, &env_c_lin);
        let register_balance_penalty = self.register_balance_loss(&frame_stft_mae, &env_c_db);
        let texture_hnr_penalty = self.texture_and_hnr_penalty(&p2k, nf2k, nb2k, &norm);
        let attack_transient_mae_db = self.attack_transient_loss(&norm);
        let overtone_chime_mae_db = self.overtone_chime_loss(&norm);

        // Scale texture/HNR matching alongside `weight_stft` so CMA-ES genuinely fits physical
        // horsehair-rosin / breath / wire broadband texture & HNR rather than sterile pure tones.
        let weight_texture_hnr = 1.60 * cfg.weight_stft;
        let total_loss = cfg.weight_erb * erb_mae_db
            + cfg.weight_octave10 * octave10_mae_db
            + cfg.weight_stft * stft_mae_db
            + cfg.weight_envelope * envelope_mae_db
            + cfg.weight_worst_1s_stft * worst_1s_stft_penalty
            + cfg.weight_narrowband_comb * narrowband_comb_penalty
            + cfg.weight_dynamics_corr * dynamics_corr_penalty
            + cfg.weight_register_balance * register_balance_penalty
            + weight_texture_hnr * texture_hnr_penalty
            + cfg.weight_attack_transient * attack_transient_mae_db
            + cfg.weight_overtone_chime * overtone_chime_mae_db;

        ObjectiveBreakdown {
            erb_mae_db,
            octave10_mae_db,
            stft_mae_db,
            envelope_mae_db,
            worst_1s_stft_penalty,
            narrowband_comb_penalty,
            dynamics_corr_penalty,
            register_balance_penalty,
            texture_hnr_penalty,
            attack_transient_mae_db,
            overtone_chime_mae_db,
            total_loss,
        }
    }

    fn attack_transient_loss(&self, cand_norm: &[f64]) -> f64 {
        if self.attack_onsets_s.is_empty() || !self.target_attack_band_active.iter().any(|&a| a) {
            return 0.0;
        }
        let (cand_bands_db, cand_hf_contrast_db) = compute_attack_window_profile(
            cand_norm,
            self.sample_rate_hz,
            &self.attack_onsets_s,
            &self.plan_512,
            &self.win_512,
            self.we_512,
            &self.attack_six_band_bins,
            &self.attack_hf_bins,
        );
        // Emphasize Mid (0.8-2.5k), Presence (2.5-8k), and Air (8-16k) inside 0..60 ms so
        // CMA-ES cannot improve global L1 average by killing mallet/pluck/stick transients.
        const BAND_W: [f64; 6] = [0.6, 0.8, 1.0, 1.4, 1.6, 1.4];
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut hf_deficit_hinge = 0.0_f64;
        for b in 0..6 {
            if !self.target_attack_band_active[b] {
                continue;
            }
            let diff = cand_bands_db[b] - self.target_attack_bands_db[b];
            num += BAND_W[b] * diff.abs();
            den += BAND_W[b];
            if b >= 3 && diff < -2.5 {
                hf_deficit_hinge += 0.55 * (-diff - 2.5);
            }
        }
        let band_mae = if den > 0.0 { num / den } else { 0.0 };
        let contrast_pen = match (cand_hf_contrast_db, self.target_attack_hf_contrast_db) {
            (Some(c), Some(t)) => 0.35 * (c - t).abs() + 0.30 * (t - c - 2.5).max(0.0),
            _ => 0.0,
        };
        band_mae + hf_deficit_hinge + contrast_pen
    }

    fn overtone_chime_loss(&self, cand_norm: &[f64]) -> f64 {
        if self.pitched_onsets.is_empty() || !self.target_overtone_active.iter().any(|&a| a) {
            return 0.0;
        }
        let (cand_rel_db, cand_counts) = compute_attack_overtone_profile(
            cand_norm,
            self.sample_rate_hz,
            &self.pitched_onsets,
            &self.plan_2k,
            &self.win_2k,
        );
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut deficit_hinge = 0.0_f64;
        for r in 0..OVERTONE_RATIO_COUNT {
            if !self.target_overtone_active[r] {
                continue;
            }
            let t_db = self.target_overtone_rel_db[r];
            let c_db = if cand_counts[r] >= 1 {
                cand_rel_db[r]
            } else {
                -70.0
            };
            let diff = c_db - t_db;
            // Emphasize audible overtone chimes (e.g. Marimba 4x/10x, Guitar/Violin upper harmonics).
            let w = if t_db > -35.0 { 1.5 } else { 0.85 };
            num += w * diff.abs();
            den += w;
            if t_db > -48.0 && diff < -3.0 {
                deficit_hinge += 0.40 * (-diff - 3.0);
            }
        }
        let mae = if den > 0.0 { num / den } else { 0.0 };
        mae + deficit_hinge
    }

    fn texture_and_hnr_penalty(
        &self,
        p2k: &[f64],
        nf2k: usize,
        nb2k: usize,
        cand_norm: &[f64],
    ) -> f64 {
        let (c_pres_med, c_pres_mean, c_air_med, c_air_mean, _, _) =
            spectral_texture_stats(p2k, nf2k, nb2k, &self.pres_bins, &self.air_bins);
        let mut pen = 0.0_f64;
        // Match BOTH sustained active-frame median flatness (prevents steady legato hiss) AND
        // active-frame linear-mean flatness (captures transient bow-change / attack rosin chiff),
        // gated on median flatness > -26 dB so dry pure-tone chimes aren't perturbed by 1-frame impulses.
        if self.target_pres_active && self.target_pres_flat_med_db > -26.0 {
            pen += 0.30 * (c_pres_med - self.target_pres_flat_med_db).abs()
                + 0.35 * (c_pres_mean - self.target_pres_flat_mean_db).abs();
        }
        if self.target_air_active && self.target_air_flat_med_db > -26.0 {
            pen += 0.30 * (c_air_med - self.target_air_flat_med_db).abs()
                + 0.35 * (c_air_mean - self.target_air_flat_mean_db).abs();
        }
        if let (Some(plan), Some(t_hnr)) = (self.plan_ac.as_ref(), self.target_hnr_db) {
            let c_hnr = median_active_hnr_db(
                cand_norm,
                self.hnr_decim,
                plan,
                self.hnr_n_fft,
                &self.win_ac,
                &self.w_ac_norm,
                self.hnr_win_n,
                self.hnr_step_n,
                self.hnr_lag_min,
                self.hnr_lag_max,
            )
            .unwrap_or(0.0);
            let hnr_diff = c_hnr - t_hnr;
            // Balanced L1 HNR match plus mild scratch-safety hinge if candidate gets >2.5 dB noisier than master.
            pen += 0.50 * hnr_diff.abs() + 0.60 * (-hnr_diff - 2.5).max(0.0);
        }
        pen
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

    fn narrowband_comb_loss_from_psd(&self, cand_psd_8k: &[f64]) -> f64 {
        let nb = self.nb12_bins.len();
        if nb < 7 {
            return 0.0;
        }
        let c12 = narrowband_db_from_psd(cand_psd_8k, &self.nb12_bins);
        let c12_peak = c12.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let r12_peak = self
            .nb12_target_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let c_floor = c12_peak - 45.0;
        let r_floor = r12_peak - 45.0;
        let mut d12 = vec![0.0_f64; nb];
        for b in 0..nb {
            d12[b] = c12[b].max(c_floor) - self.nb12_target_db[b].max(r_floor);
        }
        let med7 = running_median_7(&d12);
        let mut max_det = f64::NEG_INFINITY;
        let mut min_det = f64::INFINITY;
        let mut active_cnt = 0_usize;
        for b in 0..nb {
            if self.nb12_active_mask[b] || c12[b] > c12_peak - 35.0 {
                let det = d12[b] - med7[b];
                max_det = max_det.max(det);
                min_det = min_det.min(det);
                active_cnt += 1;
            }
        }
        if active_cnt < 4 {
            return 0.0;
        }
        let nb_spike_max = max_det.max(0.0);
        let nb_p2v = (max_det - min_det).max(0.0);
        // Smooth L1 + hinge ramp approaching audit_instrument.py v2 hard-fail gates (+8 dB spike / 14 dB p2v).
        0.25 * nb_spike_max
            + 0.12 * nb_p2v
            + (nb_spike_max - 6.0).max(0.0)
            + 0.5 * (nb_p2v - 11.0).max(0.0)
    }

    fn dynamics_and_corr_penalty(&self, env_c_db: &[f64], env_c_lin: &[f64]) -> f64 {
        let n = env_c_db.len().min(self.env_target_db.len());
        if n < 4 {
            return 0.0;
        }
        let cand_dr = dynamic_range_p95_p10(&env_c_db[..n]);
        let dr_err = (cand_dr - self.target_dynamic_range_db).abs();

        let r_lin = envelope_corr_against_target(&env_c_lin[..n], &self.env_target_lin[..n]);
        let c_pk = env_c_db[..n]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let t_pk = self.env_target_db[..n]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let c_rel: Vec<f64> = env_c_db[..n]
            .iter()
            .map(|&v| (v - c_pk).clamp(-60.0, 0.0))
            .collect();
        let t_rel: Vec<f64> = self.env_target_db[..n]
            .iter()
            .map(|&v| (v - t_pk).clamp(-60.0, 0.0))
            .collect();
        let r_db = envelope_corr_against_target(&c_rel, &t_rel);
        let corr_term = match (r_lin, r_db) {
            (Some(rl), Some(rd)) => 8.0 * (1.0 - (0.5 * (rl + rd)).clamp(-1.0, 1.0)),
            (Some(rl), None) => 8.0 * (1.0 - rl.clamp(-1.0, 1.0)),
            (None, Some(rd)) => 8.0 * (1.0 - rd.clamp(-1.0, 1.0)),
            (None, None) => 0.0,
        };
        dr_err + corr_term
    }

    fn register_balance_loss(&self, frame_stft_mae: &[f64], env_c_db: &[f64]) -> f64 {
        if !self.has_register_split {
            return 0.0;
        }
        let nf = frame_stft_mae.len().min(self.hi_stft_mask.len());
        let (mut hi_s, mut hi_n, mut lo_s, mut lo_n) = (0.0_f64, 0_usize, 0.0_f64, 0_usize);
        for f in 0..nf {
            if self.hi_stft_mask[f] {
                hi_s += frame_stft_mae[f];
                hi_n += 1;
            } else if self.lo_stft_mask[f] {
                lo_s += frame_stft_mae[f];
                lo_n += 1;
            }
        }
        let mr_diff = if hi_n >= 4 && lo_n >= 4 {
            (hi_s / hi_n as f64 - lo_s / lo_n as f64).abs()
        } else {
            0.0
        };

        let ne = env_c_db
            .len()
            .min(self.env_target_db.len())
            .min(self.hi_env_mask.len());
        let (mut hi_r, mut hi_rn, mut lo_r, mut lo_rn) = (0.0_f64, 0_usize, 0.0_f64, 0_usize);
        for i in 0..ne {
            let diff = env_c_db[i] - self.env_target_db[i];
            if self.hi_env_mask[i] {
                hi_r += diff;
                hi_rn += 1;
            } else if self.lo_env_mask[i] {
                lo_r += diff;
                lo_rn += 1;
            }
        }
        let rms_collapse = if hi_rn >= 4 && lo_rn >= 4 {
            (hi_r / hi_rn as f64 - lo_r / lo_rn as f64).abs()
        } else {
            0.0
        };
        0.5 * mr_diff + 0.6 * rms_collapse
    }
}

fn worst_1s_window_penalty(frame_mae: &[f64], sr: u32) -> f64 {
    let nf = frame_mae.len();
    if nf == 0 {
        return 0.0;
    }
    let hop_s = 1024.0 / f64::from(sr.max(1));
    let w_frames = (1.0 / hop_s).round().max(1.0) as usize;
    let h_frames = (0.5 / hop_s).round().max(1.0) as usize;
    if nf <= w_frames {
        return frame_mae.iter().sum::<f64>() / nf as f64;
    }
    let mut worst = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut count_w = 0_usize;
    let mut start = 0_usize;
    while start + w_frames <= nf {
        let mean_w = frame_mae[start..start + w_frames].iter().sum::<f64>() / w_frames as f64;
        worst = worst.max(mean_w);
        sum_w += mean_w;
        count_w += 1;
        start += h_frames;
    }
    let tail_start = nf - w_frames;
    if tail_start > start.saturating_sub(h_frames) {
        let mean_w = frame_mae[tail_start..nf].iter().sum::<f64>() / w_frames as f64;
        worst = worst.max(mean_w);
        sum_w += mean_w;
        count_w += 1;
    }
    let mean_all = sum_w / count_w.max(1) as f64;
    worst + 0.5 * (worst - mean_all).max(0.0)
}

fn welch_psd_8k_with_plan(plan: &Radix2Fft, win: &[f64], samples: &[f64]) -> Vec<f64> {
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
    for v in &mut psd {
        *v *= inv_n;
    }
    psd
}

fn oct10_from_psd_8k(psd: &[f64], sr: u32) -> [f64; 10] {
    let bin_hz = f64::from(sr) / 8192.0;
    let mut out = [0.0_f64; 10];
    for (b, &(lo, hi)) in OCTAVE_10_BANDS.iter().enumerate() {
        let (mut sum, mut cnt) = (0.0_f64, 0_usize);
        for (k, &p) in psd.iter().enumerate() {
            let hz = k as f64 * bin_hz;
            if hz >= lo && hz < hi {
                sum += p;
                cnt += 1;
            }
        }
        out[b] = 10.0 * (if cnt > 0 { sum / cnt as f64 } else { 0.0 } + 1e-25).log10();
    }
    out
}

fn narrowband_12th_octave_bins(n_fft: usize, sr: u32) -> Vec<Vec<usize>> {
    let nyq = 0.45 * f64::from(sr);
    let hi_cap = 2_600.0_f64.min(nyq);
    let bin_hz = f64::from(sr) / n_fft as f64;
    let n_bins = n_fft / 2 + 1;
    let mut edges = Vec::new();
    let mut step = 0_usize;
    loop {
        let f = 100.0 * 2.0_f64.powf(step as f64 / 12.0);
        if f > hi_cap {
            break;
        }
        edges.push(f);
        step += 1;
    }
    if edges.len() < 8 {
        return Vec::new();
    }
    let mut bands = Vec::with_capacity(edges.len() - 1);
    for w in edges.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let mut idxs: Vec<usize> = (0..n_bins)
            .filter(|&k| {
                let hz = k as f64 * bin_hz;
                hz >= lo && hz < hi
            })
            .collect();
        if idxs.is_empty() {
            let ctr = (lo * hi).sqrt();
            let nearest = ((ctr / bin_hz).round() as usize).min(n_bins.saturating_sub(1));
            idxs.push(nearest);
        }
        bands.push(idxs);
    }
    bands
}

fn narrowband_db_from_psd(psd: &[f64], bands: &[Vec<usize>]) -> Vec<f64> {
    bands
        .iter()
        .map(|idxs| {
            let mean = idxs.iter().map(|&k| psd[k]).sum::<f64>() / idxs.len().max(1) as f64;
            10.0 * mean.max(1e-14).log10()
        })
        .collect()
}

fn running_median_7(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0_f64; n];
    let mut buf = [0.0_f64; 7];
    for (i, slot_out) in out.iter_mut().enumerate() {
        for (j, slot) in buf.iter_mut().enumerate() {
            let idx = (i as isize + j as isize - 3).clamp(0, n as isize - 1) as usize;
            *slot = x[idx];
        }
        buf.sort_by(f64::total_cmp);
        *slot_out = buf[3];
    }
    out
}

fn normalize_rms(x: &[f64]) -> Vec<f64> {
    let rms = (x.iter().map(|&v| v * v).sum::<f64>() / x.len().max(1) as f64)
        .sqrt()
        .max(1e-12);
    x.iter().map(|&v| v / rms).collect()
}

fn rms_envelope_10ms(mono: &[f64], sr: u32) -> (Vec<f64>, Vec<f64>) {
    let win = ((0.010 * f64::from(sr)).round() as usize).max(32);
    let hop = (win / 2).max(16);
    let mut db_out = Vec::new();
    let mut lin_out = Vec::new();
    let mut start = 0_usize;
    while start + win <= mono.len() {
        let ms = mono[start..start + win].iter().map(|&v| v * v).sum::<f64>() / win as f64;
        db_out.push(10.0 * ms.max(POWER_FLOOR).log10());
        lin_out.push(ms.max(0.0).sqrt());
        start += hop;
    }
    if db_out.is_empty() {
        db_out.push(-120.0);
        lin_out.push(0.0);
    }
    (db_out, lin_out)
}

fn dynamic_range_p95_p10(env_db: &[f64]) -> f64 {
    if env_db.is_empty() {
        return 0.0;
    }
    let pk = env_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let thresh = (-65.0_f64).max(pk - 50.0);
    let mut act: Vec<f64> = env_db.iter().copied().filter(|&v| v > thresh).collect();
    if act.len() < 4 {
        act = env_db.to_vec();
    }
    act.sort_by(f64::total_cmp);
    (percentile_sorted(&act, 0.95) - percentile_sorted(&act, 0.10)).max(0.0)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Pearson correlation between `cand` and `target` envelopes:
/// returns `None` only when `target` itself has zero variance (uninformative),
/// and `Some(0.0)` when `target` is dynamic but `cand` collapses to a flat constant envelope.
fn envelope_corr_against_target(cand: &[f64], target: &[f64]) -> Option<f64> {
    let n = cand.len().min(target.len());
    if n < 4 {
        return None;
    }
    let mean_c = cand[..n].iter().sum::<f64>() / n as f64;
    let mean_t = target[..n].iter().sum::<f64>() / n as f64;
    let (mut cov, mut vc, mut vt) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let dc = cand[i] - mean_c;
        let dt = target[i] - mean_t;
        cov += dc * dt;
        vc += dc * dc;
        vt += dt * dt;
    }
    if vt <= 1e-18 {
        return None;
    }
    if vc <= 1e-18 {
        return Some(0.0);
    }
    Some((cov / (vc * vt).sqrt()).clamp(-1.0, 1.0))
}

type RegisterMasks = (Vec<bool>, Vec<bool>, Vec<bool>, Vec<bool>, bool);

fn build_register_masks(
    events: &[MidiEvent],
    dur_s: f64,
    sr: u32,
    nf2k: usize,
    n_env: usize,
) -> RegisterMasks {
    let notes = extract_score_notes(events, dur_s);
    if notes.is_empty() {
        return (
            vec![false; nf2k],
            vec![false; nf2k],
            vec![false; n_env],
            vec![false; n_env],
            false,
        );
    }
    let p_min = notes.iter().map(|n| n.note).min().unwrap_or(60);
    let p_max = notes.iter().map(|n| n.note).max().unwrap_or(60);
    if p_max.saturating_sub(p_min) < 5 {
        return (
            vec![false; nf2k],
            vec![false; nf2k],
            vec![false; n_env],
            vec![false; n_env],
            false,
        );
    }
    let p_cut = f64::from(p_min) + (2.0 / 3.0) * f64::from(p_max - p_min);
    let hop_stft_s = 1024.0 / f64::from(sr.max(1));
    let win_env = ((0.010 * f64::from(sr)).round() as usize).max(32);
    let win_env_s = win_env as f64 / f64::from(sr.max(1));
    let hop_env_s = ((win_env / 2).max(16)) as f64 / f64::from(sr.max(1));

    let mut hi_stft = vec![false; nf2k];
    let mut lo_stft = vec![false; nf2k];
    for f in 0..nf2k {
        let t = f as f64 * hop_stft_s;
        if let Some(max_p) = notes
            .iter()
            .filter(|n| n.start_s <= t && t <= n.end_s)
            .map(|n| n.note)
            .max()
        {
            if f64::from(max_p) >= p_cut {
                hi_stft[f] = true;
            } else {
                lo_stft[f] = true;
            }
        }
    }
    let mut hi_env = vec![false; n_env];
    let mut lo_env = vec![false; n_env];
    for i in 0..n_env {
        let t = i as f64 * hop_env_s + 0.5 * win_env_s;
        if let Some(max_p) = notes
            .iter()
            .filter(|n| n.start_s <= t && t <= n.end_s)
            .map(|n| n.note)
            .max()
        {
            if f64::from(max_p) >= p_cut {
                hi_env[i] = true;
            } else {
                lo_env[i] = true;
            }
        }
    }
    let has_split = hi_stft.iter().filter(|&&b| b).count() >= 4
        && lo_stft.iter().filter(|&&b| b).count() >= 4;
    (hi_stft, lo_stft, hi_env, lo_env, has_split)
}

fn six_band_bins_for_fft(n_fft: usize, sr: u32) -> [Vec<usize>; 6] {
    let bin_hz = f64::from(sr) / n_fft as f64;
    let n_bins = n_fft / 2 + 1;
    let nyq = 0.5 * f64::from(sr);
    std::array::from_fn(|b| {
        let (lo, hi) = ATTACK_SIX_BANDS_HZ[b];
        let hi_c = hi.min(nyq);
        (0..n_bins)
            .filter(|&k| {
                let hz = k as f64 * bin_hz;
                hz >= lo && hz < hi_c
            })
            .collect()
    })
}

fn extract_attack_and_pitched_onsets(
    events: &[MidiEvent],
    dur_s: f64,
) -> (Vec<f64>, Vec<(f64, f64)>) {
    let mut notes = extract_score_notes(events, dur_s);
    if notes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    notes.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));

    let mut distinct_onsets: Vec<f64> = Vec::new();
    let mut pitched: Vec<(f64, f64)> = Vec::new();
    for n in &notes {
        if n.start_s < 0.0 || n.start_s >= dur_s {
            continue;
        }
        if distinct_onsets
            .last()
            .is_none_or(|&prev| n.start_s - prev >= 0.025)
        {
            distinct_onsets.push(n.start_s);
        }
        if n.channel != 9 {
            let f0 = midi_to_hz(n.note);
            if f0.is_finite() && (27.5..=4_500.0).contains(&f0) {
                pitched.push((n.start_s, f0));
            }
        }
    }

    let subsample = |v: &mut Vec<f64>| {
        if v.len() > MAX_TRACKED_ATTACK_ONSETS {
            let n = v.len();
            let picked: Vec<f64> = (0..MAX_TRACKED_ATTACK_ONSETS)
                .map(|i| v[(i * n) / MAX_TRACKED_ATTACK_ONSETS])
                .collect();
            *v = picked;
        }
    };
    subsample(&mut distinct_onsets);
    if pitched.len() > MAX_TRACKED_ATTACK_ONSETS {
        let n = pitched.len();
        pitched = (0..MAX_TRACKED_ATTACK_ONSETS)
            .map(|i| pitched[(i * n) / MAX_TRACKED_ATTACK_ONSETS])
            .collect();
    }
    (distinct_onsets, pitched)
}

#[allow(clippy::too_many_arguments)]
fn compute_attack_window_profile(
    mono: &[f64],
    sr: u32,
    onsets_s: &[f64],
    plan_512: &Radix2Fft,
    win_512: &[f64],
    we_512: f64,
    six_band_bins: &[Vec<usize>; 6],
    hf_bins: &[usize],
) -> ([f64; 6], Option<f64>) {
    if onsets_s.is_empty() || mono.len() < 512 {
        return ([-120.0; 6], None);
    }
    let sr_f = f64::from(sr.max(1));
    let att_len = ((0.060 * sr_f).round() as usize).max(512);
    let sus_off = (0.080 * sr_f).round() as usize;
    let sus_len = ((0.140 * sr_f).round() as usize).max(512);

    let mut band_sum = [0.0_f64; 6];
    let mut band_frames = 0_usize;
    let mut hf_contrasts: Vec<f64> = Vec::with_capacity(onsets_s.len());

    for (idx, &t0) in onsets_s.iter().enumerate() {
        let i0 = ((t0 * sr_f).round() as usize).min(mono.len());
        let i1 = (i0 + att_len).min(mono.len());
        if i1.saturating_sub(i0) < 256 {
            continue;
        }
        let seg = &mono[i0..i1];
        let (p_att, nf_att, nb_att) =
            centered_stft_power_with_plan(plan_512, win_512, we_512, seg, 512, 128, seg.len());
        let mut att_hf_sum = 0.0_f64;
        for f in 0..nf_att {
            let row = &p_att[f * nb_att..(f + 1) * nb_att];
            for (b, idxs) in six_band_bins.iter().enumerate() {
                band_sum[b] += idxs.iter().map(|&k| row[k]).sum::<f64>();
            }
            att_hf_sum += hf_bins.iter().map(|&k| row[k]).sum::<f64>();
            band_frames += 1;
        }
        let att_hf_mean = att_hf_sum / nf_att.max(1) as f64;

        // Compare 0..60 ms HF attack energy against 80..220 ms sustain (clipped before next onset).
        let s0 = i0 + sus_off;
        let next_i0 = onsets_s
            .get(idx + 1)
            .map_or(mono.len(), |&tn| (tn * sr_f).round() as usize);
        let s1 = (s0 + sus_len).min(next_i0).min(mono.len());
        if s1.saturating_sub(s0) >= 512 && !hf_bins.is_empty() {
            let s_seg = &mono[s0..s1];
            let (p_sus, nf_sus, nb_sus) = centered_stft_power_with_plan(
                plan_512,
                win_512,
                we_512,
                s_seg,
                512,
                256,
                s_seg.len(),
            );
            let mut sus_hf_sum = 0.0_f64;
            for f in 0..nf_sus {
                let row = &p_sus[f * nb_sus..(f + 1) * nb_sus];
                sus_hf_sum += hf_bins.iter().map(|&k| row[k]).sum::<f64>();
            }
            let sus_hf_mean = sus_hf_sum / nf_sus.max(1) as f64;
            if att_hf_mean > 1e-10 || sus_hf_mean > 1e-10 {
                let ratio_db = 10.0 * (att_hf_mean.max(POWER_FLOOR) / sus_hf_mean.max(POWER_FLOOR)).log10();
                hf_contrasts.push(ratio_db.clamp(-30.0, 40.0));
            }
        }
    }

    let mut out_db = [-120.0_f64; 6];
    if band_frames > 0 {
        let inv = 1.0 / band_frames as f64;
        for b in 0..6 {
            out_db[b] = 10.0 * (band_sum[b] * inv).max(POWER_FLOOR).log10();
        }
    }
    let med_contrast = if hf_contrasts.is_empty() {
        None
    } else {
        hf_contrasts.sort_by(f64::total_cmp);
        Some(hf_contrasts[hf_contrasts.len() / 2])
    };
    (out_db, med_contrast)
}

fn compute_attack_overtone_profile(
    mono: &[f64],
    sr: u32,
    pitched_onsets: &[(f64, f64)],
    plan_2k: &Radix2Fft,
    win_2k: &[f64],
) -> ([f64; OVERTONE_RATIO_COUNT], [usize; OVERTONE_RATIO_COUNT]) {
    if pitched_onsets.is_empty() || mono.len() < 256 {
        return ([-70.0; OVERTONE_RATIO_COUNT], [0; OVERTONE_RATIO_COUNT]);
    }
    let sr_f = f64::from(sr.max(1));
    let bin_hz = sr_f / 2048.0;
    let nyq_cap = 0.45 * sr_f;
    let n_bins = 1025_usize;
    let att_cap = ((0.060 * sr_f).round() as usize).clamp(256, 2048);

    let mut per_ratio: [Vec<f64>; OVERTONE_RATIO_COUNT] =
        std::array::from_fn(|_| Vec::with_capacity(pitched_onsets.len()));
    let mut frame = vec![0.0_f64; 2048];
    let mut re = vec![0.0_f64; 2048];
    let mut im = vec![0.0_f64; 2048];
    let mut spec = vec![0.0_f64; n_bins];
    let mut bg_buf = Vec::with_capacity(128);

    for &(t0, f0) in pitched_onsets {
        let i0 = ((t0 * sr_f).round() as usize).min(mono.len());
        let i1 = (i0 + att_cap).min(mono.len());
        let seg_len = i1.saturating_sub(i0);
        if seg_len < 256 {
            continue;
        }
        frame.fill(0.0);
        // Apply Hann window over the exact `seg_len` attack slice, zero-padded to 2048.
        let denom = (seg_len.saturating_sub(1)).max(1) as f64;
        if seg_len == 2048 {
            for i in 0..2048 {
                frame[i] = mono[i0 + i] * win_2k[i];
            }
        } else {
            for i in 0..seg_len {
                let w = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / denom).cos());
                frame[i] = mono[i0 + i] * w;
            }
        }
        plan_2k.real_power_spectrum_with_scratch(&frame, &mut re, &mut im, &mut spec);

        let k1_lo = ((f0 * 0.94 / bin_hz).floor() as usize).clamp(1, n_bins - 1);
        let k1_hi = ((f0 * 1.06 / bin_hz).ceil() as usize).clamp(k1_lo, n_bins - 1);
        let mut p1 = 0.0_f64;
        for &p in &spec[k1_lo..=k1_hi] {
            p1 = p1.max(p);
        }
        if p1 <= 1e-12 {
            continue;
        }
        // Verify genuine tonal fundamental peak (+6 dB above local [0.5*f0, 2.0*f0] median)
        // so unpitched broadband drums do not inject spurious f/f0 measurements.
        let bg_lo = ((f0 * 0.5 / bin_hz).floor() as usize).clamp(1, n_bins - 1);
        let bg_hi = ((f0 * 2.0 / bin_hz).ceil() as usize).clamp(bg_lo, n_bins - 1);
        bg_buf.clear();
        bg_buf.extend_from_slice(&spec[bg_lo..=bg_hi]);
        bg_buf.sort_by(f64::total_cmp);
        let bg_med = bg_buf[bg_buf.len() / 2].max(1e-18);
        if p1 < 4.0 * bg_med {
            continue;
        }

        for (r_idx, ratio_vals) in per_ratio.iter_mut().enumerate() {
            let fr = (r_idx + 2) as f64 * f0;
            if fr >= nyq_cap {
                continue;
            }
            let kr_lo = ((fr * 0.94 / bin_hz).floor() as usize).clamp(1, n_bins - 1);
            let kr_hi = ((fr * 1.06 / bin_hz).ceil() as usize).clamp(kr_lo, n_bins - 1);
            let mut pr = 0.0_f64;
            for &p in &spec[kr_lo..=kr_hi] {
                pr = pr.max(p);
            }
            let rel_db = (10.0 * (pr.max(1e-18) / p1).log10()).clamp(-70.0, 25.0);
            ratio_vals.push(rel_db);
        }
    }

    let mut medians = [-70.0_f64; OVERTONE_RATIO_COUNT];
    let mut counts = [0_usize; OVERTONE_RATIO_COUNT];
    for r in 0..OVERTONE_RATIO_COUNT {
        counts[r] = per_ratio[r].len();
        if !per_ratio[r].is_empty() {
            per_ratio[r].sort_by(f64::total_cmp);
            medians[r] = per_ratio[r][per_ratio[r].len() / 2];
        }
    }
    (medians, counts)
}

/// Computes active-frame presence (`2.5–8 kHz`) and air (`8–16 kHz`) median & linear-mean
/// spectral flatness (dB) and relative band energies (dB) from the cached 2048-pt STFT.
fn spectral_texture_stats(
    p2k: &[f64],
    nf: usize,
    nb: usize,
    pres_bins: &[usize],
    air_bins: &[usize],
) -> (f64, f64, f64, f64, f64, f64) {
    if nf == 0 || nb == 0 {
        return (-35.0, -35.0, -35.0, -35.0, -120.0, -120.0);
    }
    let mut frame_e = vec![0.0_f64; nf];
    let mut max_e = 0.0_f64;
    for f in 0..nf {
        let row = &p2k[f * nb..(f + 1) * nb];
        let e: f64 = row.iter().sum();
        frame_e[f] = e;
        max_e = max_e.max(e);
    }
    // Gate out quiet studio room-tone silence (`-30 dB` below peak) so calibration fits
    // genuine played-note rosin/breath/wire texture rather than silence-floor noise.
    let thresh = (max_e * 1e-3).max(1e-9);
    let mut pres_flats_db = Vec::with_capacity(nf);
    let mut air_flats_db = Vec::with_capacity(nf);
    let mut pres_flat_lin_sum = 0.0_f64;
    let mut air_flat_lin_sum = 0.0_f64;
    let mut total_e_sum = 0.0_f64;
    let mut pres_e_sum = 0.0_f64;
    let mut air_e_sum = 0.0_f64;

    let band_flatness = |row: &[f64], bins: &[usize], floor: f64| -> f64 {
        if bins.is_empty() {
            return 1.0;
        }
        let mut ln_sum = 0.0_f64;
        let mut ar_sum = 0.0_f64;
        for &k in bins {
            let p = row[k].max(floor);
            ln_sum += p.ln();
            ar_sum += p;
        }
        let inv_n = 1.0 / bins.len() as f64;
        (ln_sum * inv_n).exp() / (ar_sum * inv_n).max(floor)
    };

    for f in 0..nf {
        if frame_e[f] <= thresh && max_e > 1e-9 {
            continue;
        }
        let row = &p2k[f * nb..(f + 1) * nb];
        let floor = (frame_e[f] * 1e-8).max(POWER_FLOOR);
        total_e_sum += frame_e[f];
        if !pres_bins.is_empty() {
            let fl = band_flatness(row, pres_bins, floor).clamp(1e-12, 1.0);
            pres_flats_db.push((10.0 * fl.log10()).clamp(-35.0, 0.0));
            pres_flat_lin_sum += fl;
            for &k in pres_bins {
                pres_e_sum += row[k];
            }
        }
        if !air_bins.is_empty() {
            let fl = band_flatness(row, air_bins, floor).clamp(1e-12, 1.0);
            air_flats_db.push((10.0 * fl.log10()).clamp(-35.0, 0.0));
            air_flat_lin_sum += fl;
            for &k in air_bins {
                air_e_sum += row[k];
            }
        }
    }
    if pres_flats_db.is_empty() && air_flats_db.is_empty() {
        return (-35.0, -35.0, -35.0, -35.0, -120.0, -120.0);
    }
    let median_db = |vals: &mut [f64]| -> f64 {
        if vals.is_empty() {
            return -35.0;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2].clamp(-35.0, 0.0)
    };
    let pres_med_db = median_db(&mut pres_flats_db);
    let air_med_db = median_db(&mut air_flats_db);
    let pres_mean_db = if pres_flats_db.is_empty() {
        -35.0
    } else {
        (10.0 * (pres_flat_lin_sum / pres_flats_db.len() as f64).max(1e-12).log10())
            .clamp(-35.0, 0.0)
    };
    let air_mean_db = if air_flats_db.is_empty() {
        -35.0
    } else {
        (10.0 * (air_flat_lin_sum / air_flats_db.len() as f64).max(1e-12).log10())
            .clamp(-35.0, 0.0)
    };
    let denom_e = total_e_sum.max(1e-24);
    let pres_rel_db = 10.0 * (pres_e_sum / denom_e).max(1e-12).log10();
    let air_rel_db = 10.0 * (air_e_sum / denom_e).max(1e-12).log10();
    (
        pres_med_db,
        pres_mean_db,
        air_med_db,
        air_mean_db,
        pres_rel_db,
        air_rel_db,
    )
}

fn window_autocorr_norm(plan: &Radix2Fft, n_fft: usize, win: &[f64], lag_max: usize) -> Vec<f64> {
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for (i, &w) in win.iter().enumerate() {
        re[i] = w;
    }
    plan.complex_fft_in_place(&mut re, &mut im);
    for k in 0..n_fft {
        re[k] = re[k] * re[k] + im[k] * im[k];
        im[k] = 0.0;
    }
    plan.complex_fft_in_place(&mut re, &mut im);
    let ac0 = re[0].max(1e-20);
    (0..=lag_max).map(|l| (re[l] / ac0).max(1e-6)).collect()
}

#[allow(clippy::too_many_arguments)]
fn median_active_hnr_db(
    mono: &[f64],
    decim: usize,
    plan: &Radix2Fft,
    n_fft: usize,
    win: &[f64],
    w_ac: &[f64],
    win_n: usize,
    step_n: usize,
    lag_min: usize,
    lag_max: usize,
) -> Option<f64> {
    let dec = decim.max(1);
    let dec_buf: Vec<f64>;
    let sig: &[f64] = if dec == 1 {
        mono
    } else {
        let m_len = mono.len() / dec;
        let inv_d = 1.0 / dec as f64;
        dec_buf = (0..m_len)
            .map(|i| {
                let mut s = 0.0;
                for j in 0..dec {
                    s += mono[i * dec + j];
                }
                s * inv_d
            })
            .collect();
        &dec_buf
    };
    if sig.len() < win_n || lag_max <= lag_min {
        return None;
    }
    let mut frame_starts = Vec::new();
    let mut frame_rms_db = Vec::new();
    let mut pk_db = f64::NEG_INFINITY;
    let mut pos = 0_usize;
    while pos + win_n <= sig.len() {
        let seg = &sig[pos..pos + win_n];
        let ms = seg.iter().map(|&v| v * v).sum::<f64>() / win_n as f64;
        let r_db = 10.0 * ms.max(1e-24).log10();
        pk_db = pk_db.max(r_db);
        frame_starts.push(pos);
        frame_rms_db.push(r_db);
        pos += step_n;
    }
    if frame_starts.is_empty() {
        return None;
    }
    let active_thresh = (-100.0_f64).max(pk_db - 30.46);
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut hnrs = Vec::with_capacity(frame_starts.len());

    for (&start, &r_db) in frame_starts.iter().zip(&frame_rms_db) {
        if r_db <= active_thresh {
            continue;
        }
        let seg = &sig[start..start + win_n];
        let mean = seg.iter().sum::<f64>() / win_n as f64;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..win_n {
            re[i] = (seg[i] - mean) * win[i];
        }
        plan.complex_fft_in_place(&mut re, &mut im);
        for k in 0..n_fft {
            re[k] = re[k] * re[k] + im[k] * im[k];
            im[k] = 0.0;
        }
        plan.complex_fft_in_place(&mut re, &mut im);
        let ac0 = re[0];
        if ac0 <= 1e-20 || !ac0.is_finite() {
            continue;
        }
        let inv_ac0 = 1.0 / ac0;
        let mut r_peak = 0.001_f64;
        for lag in lag_min..=lag_max {
            let rn = (re[lag] * inv_ac0) / w_ac[lag];
            if rn > r_peak {
                r_peak = rn;
            }
        }
        let rp = r_peak.clamp(0.001, 0.999);
        hnrs.push(10.0 * (rp / (1.0 - rp)).log10());
    }
    if hnrs.len() < 8 {
        return None;
    }
    hnrs.sort_by(f64::total_cmp);
    // Smooth 10%-90% trimmed mean across active frames (robust like median without discrete jumps).
    let trim = hnrs.len() / 10;
    let slice = &hnrs[trim..(hnrs.len() - trim).max(trim + 1)];
    Some(slice.iter().sum::<f64>() / slice.len() as f64)
}

/// Strictly clamps a finite value inside `[spec.min, spec.max]` for CMA-ES unit-cube mapping.
#[inline]
pub(crate) fn clamp_finite_bound(value: f64, spec: &PhysicalParamBound) -> f64 {
    assert!(
        value.is_finite(),
        "non-finite value {value} for calibrator parameter '{}'",
        spec.name
    );
    value.clamp(spec.min, spec.max)
}

/// Maps passive SI values to normalized `[0.0, 1.0]^D` search coordinates (respecting `log_scale`).
pub(crate) fn si_to_unit(si: &[f64], specs: &[PhysicalParamBound]) -> Vec<f64> {
    si.iter()
        .zip(specs)
        .map(|(&v, s)| {
            let clamped = clamp_finite_bound(v, s);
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
            clamp_finite_bound(raw, s)
        })
        .collect()
}
