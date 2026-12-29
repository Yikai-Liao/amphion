//! Pure-data GPU modal-body + unitary FDN table export for chordophone instruments.
//!
//! Keeps `amphion-core` strictly independent of `amphion-gpu` while providing exact
//! `f32`/`f64` interleaved parameter tables consumed by `amphion-gpu::ModalBodyTables`
//! for Gate G5 cross-backend CPU-vs-CubeCL parity (`< 0.05 dB`) and RTX latency benchmarks.
//!
//! # Invariants
//! - Every active source mode in `bank` appears **exactly once** (no double-counting of
//!   FDN-coupled modes across slots `0..fdn_channels` and `fdn_channels..upper_modes`),
//!   preserving exact energy-isometric drive and radiation sums of squares.
//! - Discrete Cayley rotations match `bank.discretization` (`tan(0.5 * TAU * f * dt)` for
//!   [`ModalDiscretization::PrewarpedCayley`], avoiding upper-band pitch flattening).
//! - Nyquist-culled source modes (`f <= 0` or `f >= 0.44 * sr` or `omega_prewarped <= 0`)
//!   are emitted as zero-drive, zero-radiation passive slots with zeroed FDN port coupling.
//! - Passive 1-pole FDN HF absorption (`fdn.lp_alpha`) is both exported explicitly in
//!   [`Self::fdn_lp_alpha`] and folded via exact magnitude response `|H_lp(e^{j w_k dt})|`
//!   into each FDN channel's passive feedback gain.

use crate::phs::{
    FdnMixerKind, ModalBank, ModalDiscretization, SubspaceFdnCoupler, UnitaryFdnBank,
};
use std::f64::consts::TAU;

/// Interleaved modal-body and unitary FDN parameter tables for CubeCL GPU execution.
#[derive(Clone, Debug)]
pub struct ChordophoneGpuBodyTables {
    /// Number of GPU-stepped radiating body modes (`256..=4096`).
    pub upper_modes: usize,
    /// Number of coupled unitary FDN channels (`16` for chordophone bodies).
    pub fdn_channels: usize,
    /// Unitary FDN mixer family (`Fwht16`).
    pub mixer_kind: FdnMixerKind,
    /// Packed `[upper_modes * 7]` (`[cs, sn, dc, bw_v, bw_h, rad_l, rad_r]`).
    pub upper_params_f32: Vec<f32>,
    /// Prime delay-line lengths `[fdn_channels]`.
    pub fdn_lens: Vec<u32>,
    /// Packed `[fdn_channels * 5]` (`[fcos, fsin, fgain, frad_l, frad_r]`).
    pub fdn_params_f32: Vec<f32>,
    /// Exported passive 1-pole FDN HF absorption coefficient in `(0, 1]` (`1.0` = LP bypassed).
    pub fdn_lp_alpha: f32,
}

impl ChordophoneGpuBodyTables {
    /// Expands a chordophone [`ModalBank`] + [`UnitaryFdnBank`] energy-isometrically into
    /// `target_upper_modes` GPU-ready modes (`>= bank.freq_hz.len()`, multiple of 256).
    ///
    /// FDN-coupled modes occupy slots `0..fdn_channels` exactly once; the remaining active
    /// non-FDN source modes are split energy-isometrically (`1 / sqrt(mult)` drive and
    /// radiation weights) across `fdn_channels..upper_modes` with zero mode duplication.
    #[allow(clippy::too_many_arguments)]
    pub fn from_modal_and_fdn(
        bank: &ModalBank,
        bridge_v: &[f64],
        bridge_h: &[f64],
        rad_l: &[f64],
        rad_r: &[f64],
        fdn: &UnitaryFdnBank,
        fdn_modes: &[usize],
        target_upper_modes: usize,
        sample_rate_hz: f64,
    ) -> Self {
        let sr = sample_rate_hz.max(1.0);
        let dt = 1.0 / sr;
        let nyquist_cap = 0.44 * sr;
        let prewarp = bank.discretization == ModalDiscretization::PrewarpedCayley;
        let src_modes = bank
            .freq_hz
            .len()
            .min(bridge_v.len())
            .min(bridge_h.len())
            .min(rad_l.len())
            .min(rad_r.len());
        let fdn_ch = fdn.channels;
        let upper_modes = target_upper_modes.max(src_modes).max(fdn_ch);
        let mut upper_params_f32 = Vec::with_capacity(upper_modes * 7);

        let pitch_ratio = bank.pitch_ratio;
        let eff_freq = |k: usize| -> f64 { bank.freq_hz[k] * pitch_ratio };
        let is_mode_active = |k: usize| -> bool {
            if k >= src_modes || bank.omega_prewarped[k] <= 0.0 {
                return false;
            }
            let f = eff_freq(k);
            f.is_finite() && f > 0.0 && f < nyquist_cap
        };

        let push_mode = |dst: &mut Vec<f32>,
                         f_hz: f64,
                         sig: f64,
                         bv: f64,
                         bh: f64,
                         rl: f64,
                         rr: f64| {
            let f_clamped = f_hz.clamp(20.0, nyquist_cap);
            let half_w_dt = 0.5 * (TAU * f_clamped) * dt;
            let a = if prewarp { half_w_dt.tan() } else { half_w_dt };
            let den = 1.0 + a * a;
            let cs = (1.0 - a * a) / den;
            let sn = (2.0 * a) / den;
            let dc = (-sig.max(0.0) * dt).exp().clamp(1e-6, 0.999_999);
            dst.push(cs as f32);
            dst.push(sn as f32);
            dst.push(dc as f32);
            dst.push(bv as f32);
            dst.push(bh as f32);
            dst.push(rl as f32);
            dst.push(rr as f32);
        };

        let push_silent_passive = |dst: &mut Vec<f32>| {
            dst.push(1.0_f32);
            dst.push(0.0_f32);
            dst.push(0.99_f32);
            dst.push(0.0_f32);
            dst.push(0.0_f32);
            dst.push(0.0_f32);
            dst.push(0.0_f32);
        };

        // First `fdn_ch` slots carry each FDN-coupled body mode exactly once (`0..fdn_ch`).
        let mut used_in_fdn = vec![false; src_modes];
        let mut fdn_slot_active = vec![false; fdn_ch];
        let mut fdn_slot_freq_hz = vec![0.0_f64; fdn_ch];
        for ch in 0..fdn_ch {
            if let Some(&m_idx) = fdn_modes.get(ch)
                && is_mode_active(m_idx)
                && !used_in_fdn[m_idx]
            {
                let f_m = eff_freq(m_idx);
                used_in_fdn[m_idx] = true;
                fdn_slot_active[ch] = true;
                fdn_slot_freq_hz[ch] = f_m;
                push_mode(
                    &mut upper_params_f32,
                    f_m,
                    bank.sigma_s_inv[m_idx],
                    bridge_v[m_idx],
                    bridge_h[m_idx],
                    rad_l[m_idx],
                    rad_r[m_idx],
                );
            } else {
                push_silent_passive(&mut upper_params_f32);
            }
        }

        // Fill remaining `upper_modes - fdn_ch` slots exclusively from non-FDN active modes.
        let non_fdn_active: Vec<usize> = (0..src_modes)
            .filter(|&k| !used_in_fdn[k] && is_mode_active(k))
            .collect();
        let rem_slots = upper_modes - fdn_ch;
        if non_fdn_active.is_empty() {
            for _ in 0..rem_slots {
                push_silent_passive(&mut upper_params_f32);
            }
        } else {
            let n_rem = non_fdn_active.len();
            let base_mult = rem_slots / n_rem;
            let extra = rem_slots % n_rem;
            let mut emitted = 0_usize;
            for (pos, &k) in non_fdn_active.iter().enumerate() {
                let mult = base_mult + usize::from(pos < extra);
                if mult == 0 {
                    continue;
                }
                let inv_sqrt = 1.0 / (mult as f64).sqrt();
                let f0 = eff_freq(k).max(20.0);
                for j in 0..mult {
                    let u = if mult > 1 {
                        j as f64 / (mult - 1) as f64 - 0.5
                    } else {
                        0.0
                    };
                    let fj = (f0 * (1.0 + 0.0024 * u)).min(nyquist_cap);
                    push_mode(
                        &mut upper_params_f32,
                        fj,
                        bank.sigma_s_inv[k],
                        bridge_v[k] * inv_sqrt,
                        bridge_h[k] * inv_sqrt,
                        rad_l[k] * inv_sqrt,
                        rad_r[k] * inv_sqrt,
                    );
                    emitted += 1;
                }
            }
            for _ in emitted..rem_slots {
                push_silent_passive(&mut upper_params_f32);
            }
        }

        let lp_alpha = fdn.lp_alpha.clamp(1e-4, 1.0);
        let mut fdn_lens = Vec::with_capacity(fdn_ch);
        let mut fdn_params_f32 = Vec::with_capacity(fdn_ch * 5);
        for ch in 0..fdn_ch {
            fdn_lens.push(fdn.lens[ch].max(1) as u32);
            let (fcos, fsin) = if fdn_slot_active[ch] {
                (fdn.cos_port[ch], fdn.sin_port[ch])
            } else {
                (1.0, 0.0)
            };
            let lp_mag = if lp_alpha < 0.999_999 && fdn_slot_active[ch] {
                one_pole_lp_magnitude(lp_alpha, fdn_slot_freq_hz[ch], sr)
            } else {
                1.0
            };
            let fgain = (fdn.gain[ch] * lp_mag).clamp(1e-6, 0.999_999);
            fdn_params_f32.push(fcos as f32);
            fdn_params_f32.push(fsin as f32);
            fdn_params_f32.push(fgain as f32);
            fdn_params_f32.push(fdn.rad_l[ch] as f32);
            fdn_params_f32.push(fdn.rad_r[ch] as f32);
        }

        Self {
            upper_modes,
            fdn_channels: fdn_ch,
            mixer_kind: fdn.mixer,
            upper_params_f32,
            fdn_lens,
            fdn_params_f32,
            fdn_lp_alpha: lp_alpha as f32,
        }
    }

    /// Exports GPU modal-body + unitary FDN tables directly from a [`SubspaceFdnCoupler`],
    /// folding live `room_mix` into exported FDN radiation weights so pure-dry (`room_mix == 0`)
    /// exports exact zero FDN wave-port coupling and zero wet radiation to `amphion-gpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_modal_and_subspace_fdn(
        bank: &ModalBank,
        bridge_v: &[f64],
        bridge_h: &[f64],
        rad_l: &[f64],
        rad_r: &[f64],
        room: &SubspaceFdnCoupler,
        fdn_modes: &[usize],
        target_upper_modes: usize,
        sample_rate_hz: f64,
    ) -> Self {
        let mut tbl = Self::from_modal_and_fdn(
            bank,
            bridge_v,
            bridge_h,
            rad_l,
            rad_r,
            room.fdn(),
            fdn_modes,
            target_upper_modes,
            sample_rate_hz,
        );
        let mix = room.room_mix() as f32;
        for ch in 0..tbl.fdn_channels {
            tbl.fdn_params_f32[ch * 5 + 3] *= mix;
            tbl.fdn_params_f32[ch * 5 + 4] *= mix;
        }
        tbl
    }
}

/// Exact passive magnitude response `|H_lp(e^{j w})|` of 1-pole LP `y[n] = (1-a)*y[n-1] + a*x[n]`.
#[inline]
fn one_pole_lp_magnitude(alpha: f64, freq_hz: f64, sr_hz: f64) -> f64 {
    let a = alpha.clamp(1e-4, 1.0);
    let b = 1.0 - a;
    let w = (TAU * freq_hz / sr_hz).clamp(0.0, std::f64::consts::PI);
    let den_sq = (1.0 - 2.0 * b * w.cos() + b * b).max(a * a);
    (a / den_sq.sqrt()).clamp(1e-4, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phs::{ModalBankSpec, PassiveSubsystem};

    #[test]
    fn from_modal_and_fdn_avoids_duplicate_modes_prewarps_and_folds_lp_alpha() {
        let sr = 48_000.0_f64;
        let n = 64_usize;
        let freqs: Vec<f64> = (0..n).map(|k| 220.0 + 210.0 * k as f64).collect();
        let sigmas: Vec<f64> = (0..n).map(|k| 8.0 + 0.5 * k as f64).collect();
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs.clone(),
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; n],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let bv: Vec<f64> = (0..n).map(|k| 0.25 + 0.01 * k as f64).collect();
        let bh: Vec<f64> = (0..n).map(|k| -0.10 + 0.004 * k as f64).collect();
        let rl: Vec<f64> = (0..n).map(|k| 0.30 + 0.005 * k as f64).collect();
        let rr: Vec<f64> = (0..n).map(|k| 0.28 + 0.005 * k as f64).collect();

        let delays: Vec<f64> = (0..16).map(|c| (211 + 19 * c) as f64 / sr).collect();
        let rt60s = vec![0.45_f64; 16];
        let mut fdn =
            UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &rt60s, 3_200.0, sr, 96_000.0)
                .unwrap();
        for ch in 0..16 {
            fdn.set_port_angle(ch, 0.06);
        }
        let fdn_modes: [usize; 16] = core::array::from_fn(|c| c * 3 + 1);

        let tbl = ChordophoneGpuBodyTables::from_modal_and_fdn(
            &bank, &bv, &bh, &rl, &rr, &fdn, &fdn_modes, 256, sr,
        );

        // 1. Exact energy-isometric partition: zero double counting of the 16 FDN modes!
        let ref_bv2: f64 = bv.iter().map(|v| v * v).sum();
        let ref_bh2: f64 = bh.iter().map(|v| v * v).sum();
        let ref_rl2: f64 = rl.iter().map(|v| v * v).sum();
        let ref_rr2: f64 = rr.iter().map(|v| v * v).sum();
        let mut got_bv2 = 0.0_f64;
        let mut got_bh2 = 0.0_f64;
        let mut got_rl2 = 0.0_f64;
        let mut got_rr2 = 0.0_f64;
        for m in 0..tbl.upper_modes {
            let base = m * 7;
            let cs = f64::from(tbl.upper_params_f32[base]);
            let sn = f64::from(tbl.upper_params_f32[base + 1]);
            let dc = f64::from(tbl.upper_params_f32[base + 2]);
            assert!((cs * cs + sn * sn - 1.0).abs() < 2e-5);
            assert!(dc > 0.0 && dc < 1.0);
            got_bv2 += f64::from(tbl.upper_params_f32[base + 3]).powi(2);
            got_bh2 += f64::from(tbl.upper_params_f32[base + 4]).powi(2);
            got_rl2 += f64::from(tbl.upper_params_f32[base + 5]).powi(2);
            got_rr2 += f64::from(tbl.upper_params_f32[base + 6]).powi(2);
        }
        assert!((got_bv2 - ref_bv2).abs() / ref_bv2 < 1e-4, "bv^2 mismatch: {got_bv2} vs {ref_bv2}");
        assert!((got_bh2 - ref_bh2).abs() / ref_bh2 < 1e-4, "bh^2 mismatch: {got_bh2} vs {ref_bh2}");
        assert!((got_rl2 - ref_rl2).abs() / ref_rl2 < 1e-4, "rl^2 mismatch: {got_rl2} vs {ref_rl2}");
        assert!((got_rr2 - ref_rr2).abs() / ref_rr2 < 1e-4, "rr^2 mismatch: {got_rr2} vs {ref_rr2}");

        // 2. Tangent prewarping matches ModalBank at high frequency (ch=15 -> mode 46 ~ 9.88 kHz).
        let k_hi = fdn_modes[15];
        let cs_got = f64::from(tbl.upper_params_f32[15 * 7]);
        let sn_got = f64::from(tbl.upper_params_f32[15 * 7 + 1]);
        let a_pre = (0.5 * TAU * freqs[k_hi] / sr).tan();
        let cs_pre = (1.0 - a_pre * a_pre) / (1.0 + a_pre * a_pre);
        let sn_pre = (2.0 * a_pre) / (1.0 + a_pre * a_pre);
        assert!((cs_got - cs_pre).abs() < 1e-5 && (sn_got - sn_pre).abs() < 1e-5);

        // 3. LP alpha exported and folded passively: higher-frequency FDN channel has lower gain.
        assert!((f64::from(tbl.fdn_lp_alpha) - fdn.lp_alpha).abs() < 1e-6);
        let g_lo = f64::from(tbl.fdn_params_f32[2]);
        let g_hi = f64::from(tbl.fdn_params_f32[15 * 5 + 2]);
        assert!(g_hi > 0.0 && g_hi < g_lo && g_lo < 1.0);
    }

    #[test]
    fn from_modal_and_fdn_masks_nyquist_culled_modes_at_32khz() {
        let sr = 32_000.0_f64;
        let freqs: Vec<f64> = (0..32).map(|k| 1_000.0 + 600.0 * k as f64).collect(); // up to 19.6 kHz > 0.44*32k
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: vec![12.0; 32],
                inv_mass: vec![1.0; 32],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            48_000.0,
        )
        .unwrap();
        bank.prepare(sr).unwrap();
        let bv = vec![0.4; 32];
        let bh = vec![0.2; 32];
        let rl = vec![0.3; 32];
        let rr = vec![0.3; 32];
        let delays: Vec<f64> = (0..16).map(|c| (181 + 17 * c) as f64 / 48_000.0).collect();
        let mut fdn =
            UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &[0.4; 16], 0.0, sr, 96_000.0)
                .unwrap();
        for ch in 0..16 {
            fdn.set_port_angle(ch, 0.08);
        }
        // Channel 15 points at culled mode 31 (19.6 kHz > 14.08 kHz).
        let fdn_modes: [usize; 16] = core::array::from_fn(|c| c * 2 + 1);
        let tbl = ChordophoneGpuBodyTables::from_modal_and_fdn(
            &bank, &bv, &bh, &rl, &rr, &fdn, &fdn_modes, 64, sr,
        );
        // Culled FDN channel 15 must have zeroed drive/rad and decoupled sin_port == 0.
        assert_eq!(tbl.upper_params_f32[15 * 7 + 3], 0.0);
        assert_eq!(tbl.upper_params_f32[15 * 7 + 5], 0.0);
        assert_eq!(tbl.fdn_params_f32[15 * 5 + 1], 0.0);
        assert_eq!(tbl.fdn_params_f32[15 * 5], 1.0);
    }

    #[test]
    fn from_modal_and_fdn_respects_pitch_ratio_and_preserves_mixer_channel_count() {
        let sr = 48_000.0_f64;
        let freqs = vec![400.0, 1_200.0, 3_600.0, 16_000.0];
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs.clone(),
                sigma_s_inv: vec![10.0; 4],
                inv_mass: vec![1.0; 4],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        bank.set_pitch_ratio(1.5); // mode 0 -> 600 Hz, mode 3 -> 24 kHz (culled!)
        assert!(!bank.is_mode_active(3));
        let bv = vec![0.5; 4];
        let bh = vec![0.1; 4];
        let rl = vec![0.4; 4];
        let rr = vec![0.4; 4];
        let delays: Vec<f64> = (0..16).map(|c| (181 + 17 * c) as f64 / sr).collect();
        let mut fdn =
            UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &[0.4; 16], 0.0, sr, 96_000.0)
                .unwrap();
        for ch in 0..16 {
            fdn.set_port_angle(ch, 0.07);
        }
        // Supply fewer coupled modes (2) than mixer channels (16).
        let tbl = ChordophoneGpuBodyTables::from_modal_and_fdn(
            &bank,
            &bv,
            &bh,
            &rl,
            &rr,
            &fdn,
            &[0, 3],
            32,
            sr,
        );
        // Must still emit all 16 mixer channels so amphion-gpu ModalBodyConfig validates!
        assert_eq!(tbl.fdn_channels, 16);
        assert_eq!(tbl.fdn_lens.len(), 16);
        assert_eq!(tbl.fdn_params_f32.len(), 16 * 5);
        // Slot 0 matches pitch-shifted 600 Hz (400 * 1.5).
        let a_600 = (0.5 * TAU * 600.0 / sr).tan();
        let cs_600 = (1.0 - a_600 * a_600) / (1.0 + a_600 * a_600);
        let sn_600 = (2.0 * a_600) / (1.0 + a_600 * a_600);
        assert!((f64::from(tbl.upper_params_f32[0]) - cs_600).abs() < 1e-5);
        assert!((f64::from(tbl.upper_params_f32[1]) - sn_600).abs() < 1e-5);
        // Slot 1 (culled mode 3) and trailing slots 2..16 must be decoupled (sin_port == 0).
        for ch in 1..16 {
            assert_eq!(tbl.fdn_params_f32[ch * 5], 1.0);
            assert_eq!(tbl.fdn_params_f32[ch * 5 + 1], 0.0);
        }
    }

    #[test]
    fn from_modal_and_subspace_fdn_scales_wet_and_zeroes_dry_room_mix() {
        let sr = 48_000.0_f64;
        let n = 64_usize;
        let freqs: Vec<f64> = (0..n).map(|k| 190.0 + 180.0 * k as f64).collect();
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: vec![12.0; n],
                inv_mass: vec![1.0; n],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let bv = vec![0.35; n];
        let bh = vec![0.12; n];
        let rl = vec![0.40; n];
        let rr = vec![0.38; n];
        let delays: Vec<f64> = (0..16).map(|c| (211 + 29 * c) as f64 / sr).collect();
        let fdn =
            UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &[0.24; 16], 3_800.0, sr, 96_000.0)
                .unwrap();
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..n,
            bank.padded_len,
            0.03,
            1.0,
            sr,
        )
        .unwrap();
        room.set_radiation_weights(&[0.25; 16], &[-0.25; 16]);
        let fdn_modes: [usize; 16] = core::array::from_fn(|c| c * 3);

        room.set_room_mix(1.0);
        let wet = ChordophoneGpuBodyTables::from_modal_and_subspace_fdn(
            &bank, &bv, &bh, &rl, &rr, &room, &fdn_modes, 256, sr,
        );
        for ch in 0..16 {
            assert!(wet.fdn_params_f32[ch * 5 + 1].abs() > 1e-4);
            assert!((wet.fdn_params_f32[ch * 5 + 3] - 0.25).abs() < 1e-5);
            assert!((wet.fdn_params_f32[ch * 5 + 4] + 0.25).abs() < 1e-5);
        }

        room.set_room_mix(0.0);
        let dry = ChordophoneGpuBodyTables::from_modal_and_subspace_fdn(
            &bank, &bv, &bh, &rl, &rr, &room, &fdn_modes, 256, sr,
        );
        for ch in 0..16 {
            assert_eq!(dry.fdn_params_f32[ch * 5], 1.0);
            assert_eq!(dry.fdn_params_f32[ch * 5 + 1], 0.0);
            assert_eq!(dry.fdn_params_f32[ch * 5 + 3], 0.0);
            assert_eq!(dry.fdn_params_f32[ch * 5 + 4], 0.0);
        }
    }
}
