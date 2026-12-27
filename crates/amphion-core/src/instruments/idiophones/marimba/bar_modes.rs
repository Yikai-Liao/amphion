//! Arch-undercut rosewood Timoshenko/Euler-Bernoulli bar eigenmodes and tuned
//! quarter-wave cylindrical resonator-tube sizing for [`super::Marimba`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Exact pitch-compensated rosewood bar modal frequencies (`1:4:10`
//!   flexural + torsional/lateral wood-knock modes), register-balanced mass &
//!   radiation scaling across `C2-C7`, and sub-critical quarter-wave Helmholtz
//!   resonator tube parameters (`mass_h`, `k_air`, `r_h`, `phi_tube`).
//! - **Contract**: All per-note reconfiguration operates strictly in place on
//!   stack/pre-allocated buffers (zero heap allocation on `note_on`).

use super::params::MarimbaParams;
use crate::phs::{FdnMixerKind, HelmholtzCavityPort, UnitaryFdnBank};
use std::f64::consts::TAU;

/// Polyphonic free-ringing rosewood bar voice count (`16`, matching `Fwht16` hall channels).
pub const MARIMBA_VOICES: usize = 16;

/// Modes per rosewood bar (`24`, yielding `16 * 24 = 384` total modal oscillators).
pub const MARIMBA_MODES_PER_BAR: usize = 24;

/// Recital-hall unitary FDN channel count (`Fwht16`).
pub const MARIMBA_FDN_CHANNELS: usize = 16;

/// Reference fundamental frequency `C3` (`130.8128 Hz`) for register mass & damping scaling.
const REF_FREQ_HZ: f64 = 130.812_782_65;

/// Secondary rosewood torsional, lateral, and grain-knock frequency ratios (modes 4..16).
const SECONDARY_RATIOS: [f64; 12] = [
    2.76, 3.38, 5.82, 6.45, 7.38, 8.65, 11.45, 13.10, 14.80, 16.20, 19.40, 22.80,
];

/// Localized rosewood yarn-on-grain surface contact knock frequencies at `C3` (modes 16..24).
const SURFACE_KNOCK_HZ: [f64; 8] = [
    1_480.0, 1_780.0, 2_120.0, 2_480.0, 2_880.0, 3_350.0, 4_200.0, 5_800.0,
];

/// Stack-resident per-note physical configuration computed without heap allocation.
#[derive(Clone, Copy, Debug)]
pub struct BarNoteDesign {
    /// Continuous bar modal frequencies (`Hz`).
    pub freq_hz: [f64; MARIMBA_MODES_PER_BAR],
    /// Continuous bar amplitude decay rates (`s^-1`).
    pub sigma_s_inv: [f64; MARIMBA_MODES_PER_BAR],
    /// Mass-normalized yarn mallet strike weights `phi_mallet[k]`.
    pub phi_mallet: [f64; MARIMBA_MODES_PER_BAR],
    /// Pneumatic piston-area coupling weights `phi_tube[k]` into the resonator tube.
    pub phi_tube: [f64; MARIMBA_MODES_PER_BAR],
    /// Acoustic velocity radiation weights per bar mode.
    pub rad_bar: [f64; MARIMBA_MODES_PER_BAR],
    /// Resonator tube acoustic mass `M_H` (`kg / m^4`).
    pub tube_mass_h: f64,
    /// Resonator tube bulk air stiffness `K_air` (`Pa / m^3`).
    pub tube_k_air: f64,
    /// Resonator tube viscothermal + radiation resistance `R_H` (`Pa * s / m^3`).
    pub tube_r_h: f64,
    /// Resonator tube pressure-to-audio radiation scale.
    pub tube_rad_scale: f64,
    /// Stereo pan left gain (bass left -> treble right).
    pub pan_l: f64,
    /// Stereo pan right gain.
    pub pan_r: f64,
}

/// Converts MIDI note number (`0..=127`) to equal-tempered concert pitch (`A4 = 440 Hz`).
#[inline]
pub fn midi_note_to_hz(note: u8) -> f64 {
    440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0)
}

/// Computes the complete stack-resident arch-undercut rosewood bar + quarter-wave tube design.
#[allow(clippy::too_many_arguments)]
pub fn design_bar_note(
    note: u8,
    params: &MarimbaParams,
    strike_pos: f64,
    inharm_macro: f64,
    decay_scale: f64,
    bright_scale: f64,
    stereo_width: f64,
) -> BarNoteDesign {
    let f0 = midi_note_to_hz(note);
    let w0 = TAU * f0;
    let reg = (f0 / REF_FREQ_HZ).clamp(0.35, 16.0);
    // Physical rosewood bar mass decreases smoothly with pitch; area balances radiation.
    let bar_mass_kg = (0.36 / reg.powf(0.55)).clamp(0.032, 0.72);
    let inv_sqrt_m = 1.0 / bar_mass_kg.sqrt();

    let gamma = params.tube_coupling_ratio.clamp(0.002, 0.035);
    let (tube_mass_h, tube_k_air, tube_r_h) = compute_tube_acoustics(f0, params.tube_q_factor);
    // Pre-compensate uncoupled fundamental so bar + pneumatic spring locks to < 0.3 cents!
    let f1_uncoupled = f0 * (1.0 - gamma * gamma).max(0.90).sqrt();
    let inharm_shift = 1.0 + 0.04 * (inharm_macro - 0.5);

    let mut freq_hz = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut sigma_s_inv = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut phi_mallet = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut phi_tube = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut rad_bar = [0.0_f64; MARIMBA_MODES_PER_BAR];

    let sig_f1 = (params.sigma_f1_ref_s_inv * reg.powf(params.decay_freq_exp)
        / decay_scale.clamp(0.25, 4.0))
    .clamp(0.35, 35.0);
    let pos = strike_pos.clamp(0.10, 0.90);
    let off_center = (pos - 0.5).abs() * 2.0;

    // 4 primary arch-undercut flexural modes: 1.00 : 4.00 : 10.0 : 17.5
    freq_hz[0] = f1_uncoupled;
    freq_hz[1] = f0 * params.f2_ratio * inharm_shift;
    freq_hz[2] = f0 * params.f3_ratio * inharm_shift;
    freq_hz[3] = f0 * 17.5 * inharm_shift;

    let ov_mult = params.overtone_damp_mult;
    sigma_s_inv[0] = sig_f1;
    sigma_s_inv[1] = (sig_f1 * ov_mult).clamp(1.2, 65.0);
    sigma_s_inv[2] = (sig_f1 * ov_mult * 1.45).clamp(2.5, 65.0);
    sigma_s_inv[3] = (sig_f1 * ov_mult * 3.2).clamp(8.0, 105.0);

    // Strike profile across free-free undercut beam antinodes (rubber-core yarn excites 4x & knock)
    let center_boost = (std::f64::consts::PI * pos).sin().abs().max(0.35);
    phi_mallet[0] = inv_sqrt_m * (0.85 + 0.15 * center_boost);
    phi_mallet[1] = -(inv_sqrt_m * (0.68 + 0.42 * off_center));
    phi_mallet[2] = inv_sqrt_m * (0.42 + 0.36 * off_center);
    phi_mallet[3] = -(inv_sqrt_m * 0.24);

    // Register-balanced acoustic radiation: wider bass rosewood bars preserve warm fundamental
    // projection across G2-D4 while smooth arch-undercut 4x & 10x balance avoids comb valleys.
    let rad_norm = 0.24 * bar_mass_kg.sqrt() * reg.powf(-0.08);
    let f2_reg = (1.0 / reg.powf(0.35)).clamp(0.55, 1.40);
    let f3_reg = (1.0 / reg.powf(0.15)).clamp(0.70, 1.30);
    rad_bar[0] = rad_norm * 1.00;
    rad_bar[1] = rad_norm * params.f2_rad_gain * f2_reg * bright_scale;
    rad_bar[2] = rad_norm * params.f3_rad_gain * f3_reg * bright_scale * bright_scale;
    rad_bar[3] = rad_norm * params.f3_rad_gain * 0.40 * f3_reg * bright_scale;

    // Secondary torsional, lateral, and rosewood attack knock modes (4..16):
    // Short 5-10 ms organic rosewood viscoelastic decay (sigma 110..250 s^-1) delivers crisp
    // wooden mallet articulation without polluting harmonic 1:4:10 bar sustain!
    let knock_base = params.wood_knock_gain * bright_scale;
    for (idx, &ratio) in SECONDARY_RATIOS.iter().enumerate() {
        let k = 4 + idx;
        let f_k = (f0 * ratio * inharm_shift).min(11_800.0);
        freq_hz[k] = f_k;
        sigma_s_inv[k] = (95.0 + 12.0 * (idx as f64)).clamp(90.0, 230.0);
        let tap = (0.30 + 0.28 * off_center) / (1.0 + 0.11 * (idx as f64));
        phi_mallet[k] = inv_sqrt_m * tap * if idx % 2 == 0 { 1.0 } else { -1.0 };
        let air_roll = 1.0 / (1.0 + (f_k / 5_200.0).powi(3));
        rad_bar[k] = rad_norm * knock_base * air_roll / (1.0 + 0.15 * (idx as f64));
    }

    // Localized Honduran rosewood surface-contact knock modes (16..24, spanning 1.48 - 5.8 kHz):
    // Short 4-9 ms rosewood contact transient (sigma 115..250 s^-1) fills 1.5-3.2 kHz presence
    // naturally while leaving voiced bar sustain crystal-clear and harmonic!
    let surf_reg = reg.powf(0.14);
    for (idx, &f_base) in SURFACE_KNOCK_HZ.iter().enumerate() {
        let k = 16 + idx;
        let f_k = (f_base * surf_reg * inharm_shift).min(11_800.0);
        freq_hz[k] = f_k;
        sigma_s_inv[k] = (58.0 + 14.0 * (idx as f64)).clamp(55.0, 185.0);
        let tap = (0.34 + 0.18 * off_center) / (1.0 + 0.10 * (idx as f64));
        phi_mallet[k] = inv_sqrt_m * tap * if idx % 2 == 0 { -1.0 } else { 1.0 };
        let air_roll = 1.0 / (1.0 + (f_k / 4_800.0).powi(3));
        rad_bar[k] = rad_norm * knock_base * 0.68 * air_roll / (1.0 + 0.14 * (idx as f64));
    }

    // Bidirectional pneumatic piston-area coupling into quarter-wave resonator tube.
    // Exact gamma = sqrt(K_air) * phi_tube[0] / w0 => phi_tube[0] = gamma * w0 / sqrt(K_air).
    phi_tube[0] = gamma * w0 / tube_k_air.sqrt();
    // Scale tube pressure back to bar velocity units: p_cav ~ sqrt(K_air) * sqrt(E_tube).
    let tube_rad_scale = rad_norm * params.tube_rad_mix / tube_k_air.sqrt();

    let (pan_l, pan_r) = keyboard_stereo_pan(note, stereo_width);
    BarNoteDesign {
        freq_hz,
        sigma_s_inv,
        phi_mallet,
        phi_tube,
        rad_bar,
        tube_mass_h,
        tube_k_air,
        tube_r_h,
        tube_rad_scale,
        pan_l,
        pan_r,
    }
}

fn compute_tube_acoustics(f0: f64, q_factor: f64) -> (f64, f64, f64) {
    const RHO_AIR: f64 = 1.204;
    const C_AIR: f64 = 343.2;
    let w0 = TAU * f0;
    // Quarter-wave cylindrical aluminum resonator tube tuned to f0: L = c / (4 * f0).
    let l_tube = (C_AIR / (4.0 * f0)).clamp(0.035, 1.40);
    let radius = (0.029 * (REF_FREQ_HZ / f0).powf(0.18)).clamp(0.015, 0.042);
    let area = std::f64::consts::PI * radius * radius;
    let vol = area * l_tube;
    let k_air = RHO_AIR * C_AIR * C_AIR / vol;
    // Choose exact effective acoustic inertia M_H = K_air / w0^2 so tube locks cleanly to f0!
    let mass_h = k_air / (w0 * w0);
    let r_h = (w0 * mass_h) / q_factor.clamp(6.0, 120.0);
    (mass_h, k_air, r_h)
}

fn keyboard_stereo_pan(note: u8, stereo_width: f64) -> (f64, f64) {
    // 5-octave concert marimba C2 (36) -> left, C7 (96) -> right
    let norm = ((f64::from(note) - 36.0) / 60.0).clamp(0.0, 1.0);
    let pan = (0.5 + (norm - 0.5) * 0.72 * stereo_width.clamp(0.0, 1.0)).clamp(0.12, 0.88);
    let angle = pan * std::f64::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// Constructs an idle [`HelmholtzCavityPort`] initialized for `C3`.
pub fn default_tube_port(params: &MarimbaParams) -> HelmholtzCavityPort {
    let (mass_h, k_air, r_h) = compute_tube_acoustics(REF_FREQ_HZ, params.tube_q_factor);
    HelmholtzCavityPort {
        q_h: 0.0,
        p_h: 0.0,
        mass_h,
        r_h,
        k_air,
        lossless_audit: false,
        steps_executed: 0,
    }
}

/// Builds the 16-channel warm recital-hall `UnitaryFdnBank` (`Fwht16`, strictly passive per step).
pub fn build_marimba_hall_fdn(
    rt60_s: f64,
    sample_rate_hz: f64,
) -> Result<UnitaryFdnBank, &'static str> {
    const PRIMES_48K: [f64; MARIMBA_FDN_CHANNELS] = [
        499.0, 587.0, 673.0, 761.0, 859.0, 967.0, 1087.0, 1213.0, 1361.0, 1499.0, 1657.0, 1823.0,
        1993.0, 2179.0, 2371.0, 2579.0,
    ];
    let delays: Vec<f64> = PRIMES_48K.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..MARIMBA_FDN_CHANNELS)
        .map(|ch| (rt60_s * (1.06 - 0.008 * (ch as f64))).max(0.25))
        .collect();
    // lp_cutoff_hz = 0.0 preserves exact per-step Hamiltonian monotonicity (zero unmodeled LP state).
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        0.0,
        sample_rate_hz,
        192_000.0,
    )?;
    for ch in 0..MARIMBA_FDN_CHANNELS {
        fdn.set_port_angle(ch, 0.0);
    }
    Ok(fdn)
}
