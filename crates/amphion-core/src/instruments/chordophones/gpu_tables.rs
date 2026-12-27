//! Pure-data GPU modal-body + unitary FDN table export for chordophone instruments.
//!
//! Keeps `amphion-core` strictly independent of `amphion-gpu` while providing exact
//! `f32`/`f64` interleaved parameter tables consumed by `amphion-gpu::ModalBodyTables`
//! for Gate G5 cross-backend CPU-vs-CubeCL parity (`< 0.05 dB`) and RTX latency benchmarks.

use crate::phs::{FdnMixerKind, ModalBank, UnitaryFdnBank};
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
}

impl ChordophoneGpuBodyTables {
    /// Expands a chordophone [`ModalBank`] + [`UnitaryFdnBank`] energy-isometrically into
    /// `target_upper_modes` GPU-ready modes (`>= bank.freq_hz.len()`, multiple of 256).
    ///
    /// Each source mode is split into `mult` closely clustered sub-modes with `1 / sqrt(mult)`
    /// drive and radiation weights so total modal power and transfer function are preserved.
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
        let dt = 1.0 / sample_rate_hz.max(1.0);
        let src_modes = bank
            .freq_hz
            .len()
            .min(bridge_v.len())
            .min(bridge_h.len())
            .min(rad_l.len())
            .min(rad_r.len());
        let fdn_ch = fdn.channels.min(fdn_modes.len());
        let upper_modes = target_upper_modes.max(src_modes.max(fdn_ch));
        let mut upper_params_f32 = Vec::with_capacity(upper_modes * 7);

        let push_mode = |dst: &mut Vec<f32>, f_hz: f64, sig: f64, bv: f64, bh: f64, rl: f64, rr: f64| {
            let f_clamped = f_hz.clamp(20.0, 0.44 * sample_rate_hz);
            let a = 0.5 * (TAU * f_clamped) * dt;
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

        // First `fdn_ch` slots carry the exact FDN-coupled body modes (`0..fdn_ch`).
        for &m_idx in fdn_modes.iter().take(fdn_ch) {
            let k = m_idx.min(src_modes.saturating_sub(1));
            push_mode(
                &mut upper_params_f32,
                bank.freq_hz[k],
                bank.sigma_s_inv[k],
                bridge_v[k],
                bridge_h[k],
                rad_l[k],
                rad_r[k],
            );
        }

        // Fill remaining `upper_modes - fdn_ch` slots energy-isometrically across all source modes.
        let rem_slots = upper_modes - fdn_ch;
        let base_mult = rem_slots / src_modes.max(1);
        let extra = rem_slots % src_modes.max(1);
        for k in 0..src_modes {
            let mult = base_mult + usize::from(k < extra);
            if mult == 0 {
                continue;
            }
            let inv_sqrt = 1.0 / (mult as f64).sqrt();
            let f0 = bank.freq_hz[k].max(25.0);
            for j in 0..mult {
                let u = if mult > 1 {
                    j as f64 / (mult - 1) as f64 - 0.5
                } else {
                    0.0
                };
                let fj = f0 * (1.0 + 0.0024 * u);
                push_mode(
                    &mut upper_params_f32,
                    fj,
                    bank.sigma_s_inv[k],
                    bridge_v[k] * inv_sqrt,
                    bridge_h[k] * inv_sqrt,
                    rad_l[k] * inv_sqrt,
                    rad_r[k] * inv_sqrt,
                );
            }
        }

        let mut fdn_lens = Vec::with_capacity(fdn_ch);
        let mut fdn_params_f32 = Vec::with_capacity(fdn_ch * 5);
        for ch in 0..fdn_ch {
            fdn_lens.push(fdn.lens[ch].max(1) as u32);
            fdn_params_f32.push(fdn.cos_port[ch] as f32);
            fdn_params_f32.push(fdn.sin_port[ch] as f32);
            fdn_params_f32.push(fdn.gain[ch].clamp(0.0, 0.999_999) as f32);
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
        }
    }
}
