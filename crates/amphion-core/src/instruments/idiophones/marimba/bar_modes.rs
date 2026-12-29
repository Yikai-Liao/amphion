//! Arch-undercut Honduran rosewood Timoshenko/Euler-Bernoulli bar eigenmodes,
//! Chaigne-Doutaut Kelvin-Voigt wood damping, physical dipole radiation, and
//! quarter-wave resonator-tube sizing for [`super::Marimba`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Honduran rosewood bar dimensions (`L, w, h, m` with realistic
//!   register-varying arch undercut depth), exact free-free beam eigenfunctions
//!   with center node `W_2(0.5) == 0`, viscoelastic Kelvin-Voigt flexural and
//!   cross-grain/surface-knock damping, finite-distance unbaffled dipole +
//!   monopole tube radiation, and studio `FreeBarRoomBus` sizing.
//! - **Contract**: All per-note design computation runs strictly on the stack
//!   (zero heap allocation on `note_on`).

use super::params::MarimbaParams;
use crate::instruments::idiophones::free_bar::{
    C_AIR, DualLayerMalletStrike, FREE_BAR_FDN_CHANNELS, FREE_FREE_BETAS, FreeBarRoomBus,
    FreeBarVoiceDesign, free_free_beam_mode_shape, mallet_patch_mode_shape,
    size_quarter_wave_tube, unbaffled_bar_dipole_rad_pa,
};
use std::f64::consts::{PI, TAU};

/// Polyphonic free-ringing rosewood bar voice count (`64`, covering full 5-octave `C2-C7`
/// with zero voice-stealing resets and physical re-strike on already-vibrating bars).
pub const MARIMBA_VOICES: usize = 64;

/// Modes per rosewood bar (`32`: 4 arch-undercut flexural + 12 torsional/lateral + 16 surface knock).
pub const MARIMBA_MODES_PER_BAR: usize = 32;

/// Close-mic studio FDN channel count (`Fwht16`).
pub const MARIMBA_FDN_CHANNELS: usize = FREE_BAR_FDN_CHANNELS;

/// Stack-resident per-note physical configuration alias for [`super::Marimba`].
pub type BarNoteDesign = FreeBarVoiceDesign<MARIMBA_MODES_PER_BAR>;

/// Reference fundamental frequency `C3` (`130.8128 Hz`) for rosewood bar geometry scaling.
const REF_FREQ_HZ: f64 = 130.812_782_65;

/// Honduran rosewood (*Dalbergia stevensonii*) bulk density (`kg / m^3`).
const RHO_ROSEWOOD: f64 = 960.0;

/// Cross-grain transverse arch-plate bending & high orthotropic wood-thud modes at `C3`
/// (`1.39 kHz - 3.50 kHz`, modes 4..16).
///
/// On an arch-undercut Honduran rosewood bar (Bork 1995; Rossing 2000), vertical center strikes
/// sit on a node of antisymmetric torsion (`T1`) while strongly exciting symmetric cross-grain
/// transverse plate bending across bar width `w` (`f_cross ~ h_arch / w^2`). Starting at `1.39 kHz`
/// at `C3` (`~1.31 kHz` at `G2`) places the warm woody body thud cleanly in `1.30-3.5 kHz` without
/// polluting the `0.9-1.3 kHz` flexural overtone band around `4*f0`.
const CROSS_GRAIN_C3_HZ: [f64; 12] = [
    1_390.0, 1_510.0, 1_640.0, 1_785.0, 1_940.0, 2_110.0,
    2_295.0, 2_500.0, 2_720.0, 2_960.0, 3_220.0, 3_500.0,
];

/// Broadband localized Honduran rosewood thickness-shear & yarn-fiber micro-contact modes
/// at `C3` spanning `3.15 kHz – 18.8 kHz` (modes 16..32), radiated by the compact Hertzian
/// contact spot (`a_H ≈ 0.35 * r_c`).
const SURFACE_KNOCK_C3_HZ: [f64; 16] = [
    3_150.0, 3_545.0, 3_990.0, 4_490.0, 5_055.0, 5_690.0, 6_405.0, 7_210.0,
    8_115.0, 9_135.0, 10_280.0, 11_570.0, 13_025.0, 14_660.0, 16_500.0, 18_570.0,
];

/// Converts MIDI note number (`0..=127`) to equal-tempered concert pitch (`A4 = 440 Hz`).
#[inline]
pub fn midi_note_to_hz(note: u8) -> f64 {
    440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0)
}

/// Deterministic per-bar wood grain micro-variation in `[-1.0, 1.0]` (zero allocation).
#[inline]
fn det_wood_grain(seed: u64) -> f64 {
    let mut z = seed
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
    2.0 * u - 1.0
}

/// Computes physical Honduran rosewood bar dimensions `(length_m, width_m, height_m, mass_kg)`.
///
/// Reflects real concert marimba arch-undercutting (Henrique & Antunes 2003): bass bars are
/// deeply arch-undercut (`fill ~ 0.56`) to tune `f2 = 4*f1` without excessive length, whereas
/// high treble bars require shallow arches (`fill ~ 0.88`).
#[inline]
fn rosewood_bar_geometry(f0_hz: f64) -> (f64, f64, f64, f64, f64) {
    let l_bar = (0.385 * (REF_FREQ_HZ / f0_hz).powf(0.32)).clamp(0.155, 0.500);
    let w_bar = (0.062 * (REF_FREQ_HZ / f0_hz).powf(0.16)).clamp(0.036, 0.074);
    let h_bar = (0.021 * (REF_FREQ_HZ / f0_hz).powf(0.08)).clamp(0.015, 0.026);
    let oct_from_c2 = (f0_hz / 65.406_391).max(0.5).log2().clamp(0.0, 5.0);
    let undercut_fill = (0.56 + 0.072 * oct_from_c2).clamp(0.54, 0.92);
    let m_bar = RHO_ROSEWOOD * undercut_fill * l_bar * w_bar * h_bar;
    (l_bar, w_bar, h_bar, m_bar, undercut_fill)
}

/// Evaluates orthotropic Timoshenko + Chaigne-Doutaut (1997) Kelvin-Voigt viscoelastic
/// amplitude decay rate (`s^-1`) for flexural mode `mode_idx` (`0..4`) of an arch-undercut
/// Honduran rosewood bar (`E_L / G_LT ≈ 12.5`, shear loss tangent `tan(delta_G) ≈ 3.8 * tan(delta_L)`,
/// Bucur 2006):
/// `sigma(f, n) = sigma_0 + pi * eta_eff(n) * f + 0.5 * tau_kv * (2 * pi * f)^2`.
#[inline]
fn viscoelastic_flexural_sigma(
    f_hz: f64,
    mode_idx: usize,
    h_over_l: f64,
    params: &MarimbaParams,
    decay_scale: f64,
) -> f64 {
    let beta = FREE_FREE_BETAS[mode_idx.min(FREE_FREE_BETAS.len() - 1)];
    // Timoshenko transverse-shear-to-bending strain energy ratio: (E_L / (kappa * G_LT)) * (beta*h/(sqrt(12)*L))^2.
    let shear_ratio = 1.25 * (beta * h_over_l).powi(2);
    // Orthotropic wood transverse shear loss tangent is ~3.8x longitudinal bending loss tangent.
    let eta_eff = params.loss_factor_eta * (1.0 + 3.8 * shear_ratio) / (1.0 + shear_ratio);
    let tau_kv_s = params.kelvin_voigt_tau_us * 1.0e-6;
    let omega = TAU * f_hz;
    let raw = params.sigma_0_s_inv + PI * eta_eff * f_hz + 0.5 * tau_kv_s * omega * omega;
    raw / decay_scale.clamp(0.25, 4.0)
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
    let (l_bar, w_bar, h_bar, m_bar, undercut_fill) = rosewood_bar_geometry(f0);
    let h_over_l = h_bar / l_bar;
    let bar_area = l_bar * w_bar;
    let inv_sqrt_m = 1.0 / m_bar.sqrt();
    let w1_center = free_free_beam_mode_shape(0, 0.5);
    let r_mic = params.mic_distance_m;

    let tube = size_quarter_wave_tube(
        f0,
        REF_FREQ_HZ,
        w_bar,
        m_bar,
        w1_center,
        params.tube_q_ref,
        params.tube_aperture_coupling,
        params.tube_mouth_rad_efficiency,
        r_mic,
    );

    let inharm_shift = 1.0 + 0.04 * (inharm_macro - 0.5);
    let pos = strike_pos.clamp(0.08, 0.92);
    let off_center = (pos - 0.5).abs() * 2.0;
    let patch_hw = (params.mallet_contact_radius_m / l_bar).clamp(0.012, 0.095);

    let mut freq_hz = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut sigma_s_inv = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut phi_mallet = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut phi_tube = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut rad_bar = [0.0_f64; MARIMBA_MODES_PER_BAR];
    let mut rad_room = [0.0_f64; MARIMBA_MODES_PER_BAR];

    // 1. Primary arch-undercut flexural modes (0..4): 1.00 : 4.00 : 10.0 : 17.5.
    //    Exact Euler-Bernoulli free-free eigenfunctions enforce W_2(0.5) == 0 & W_4(0.5) == 0!
    freq_hz[0] = tube.f1_uncoupled_hz;
    freq_hz[1] = f0 * params.f2_ratio * inharm_shift;
    freq_hz[2] = f0 * params.f3_ratio * inharm_shift;
    freq_hz[3] = f0 * 17.5 * inharm_shift;

    sigma_s_inv[0] =
        viscoelastic_flexural_sigma(f0, 0, h_over_l, params, decay_scale).clamp(0.4, 45.0);
    sigma_s_inv[1] =
        viscoelastic_flexural_sigma(freq_hz[1], 1, h_over_l, params, decay_scale).clamp(2.0, 180.0);
    sigma_s_inv[2] =
        viscoelastic_flexural_sigma(freq_hz[2], 2, h_over_l, params, decay_scale).clamp(4.0, 320.0);
    sigma_s_inv[3] =
        viscoelastic_flexural_sigma(freq_hz[3], 3, h_over_l, params, decay_scale).clamp(8.0, 480.0);

    // Exact free-free beam modal excitation integrated over the finite mallet yarn-crown patch
    // (preserves exact W_2(0.5) == 0 and W_4(0.5) == 0 center nodes).
    for (k, slot) in phi_mallet.iter_mut().enumerate().take(4) {
        *slot = inv_sqrt_m * mallet_patch_mode_shape(k, pos, patch_hw);
    }

    // Physical finite-distance 3D unbaffled rectangular-bar dipole radiation (in SI Pascals).
    let rad_f1 = unbaffled_bar_dipole_rad_pa(f0, bar_area, w_bar, m_bar, r_mic);
    let rad_f2_base = unbaffled_bar_dipole_rad_pa(freq_hz[1], bar_area, w_bar, m_bar, r_mic);
    let rad_f3_base = unbaffled_bar_dipole_rad_pa(freq_hz[2], bar_area, w_bar, m_bar, r_mic);
    let rad_f4_base = unbaffled_bar_dipole_rad_pa(freq_hz[3], bar_area, w_bar, m_bar, r_mic);

    // Free-free beam modal acoustic radiation cancellations (Fletcher & Rossing Ch. 19; Bork 1995):
    // - Mode 1 (f0): an unconstrained uniform free-free bar has zero net volume velocity
    //   (integral W_1(xi) dxi == 0; center lobe opposes the two free ends separated by ~0.36*L),
    //   leaving only the arch-undercut mass-asymmetry residual (~0.30) plus longitudinal
    //   quadrupole radiation (k*d1)^2 / (1 + (k*d1)^2). This is why the quarter-wave tube
    //   dominates concert marimba fundamental projection over the unresonated bar.
    // - Mode 2 (4*f0): two opposite-phase antinodes separated by ~0.50*L (longitudinal dipole).
    // - Mode 3 (10*f0): above/near acoustic coincidence (k*L > 4); central antinode sits over the
    //   deep arch undercut and radiates efficiently as a longitudinal multipole.
    // - Mode 4 (17.5*f0): short-wavelength multi-lobe bending.
    let kd1 = (TAU * f0 / C_AIR) * (0.36 * l_bar);
    let free_quad1 = (0.30 + (kd1 * kd1) / (1.0 + kd1 * kd1)).min(1.0);
    let kl3 = (TAU * freq_hz[2] / C_AIR) * (0.16 * l_bar);
    let quad3 = (kl3 * kl3) / (1.0 + kl3 * kl3);
    let kl4 = (TAU * freq_hz[3] / C_AIR) * (0.14 * l_bar);
    let lon_rad4 = (kl4 * kl4) / (1.0 + kl4 * kl4);

    rad_bar[0] = rad_f1 * free_quad1;
    // Mode 2 (4*f0) already includes front-back strip dipole efficiency in `rad_f2_base`.
    rad_bar[1] = rad_f2_base * params.f2_rad_efficiency * bright_scale;
    rad_bar[2] = rad_f3_base * quad3 * params.f3_rad_efficiency * bright_scale;
    rad_bar[3] = rad_f4_base * lon_rad4 * 0.45 * params.f3_rad_efficiency * bright_scale;
    rad_room[0] = rad_bar[0];
    rad_room[1] = rad_bar[1];
    rad_room[2] = 0.0;
    rad_room[3] = 0.0;

    // 2. Symmetric orthotropic cross-grain arch-plate bending modes (4..16),
    //    scaling physically with arch cross-section `(h_bar * undercut_fill) / w_bar^2`
    //    normalized to `C3` (`3.4525 m^-1`). Produces warm `1.35-3.5 kHz` rosewood body
    //    thud under the plush yarn-crown footprint (`crown_lpf`) without spilling into
    //    the `0.9-1.3 kHz` flexural overtone band or harsh `4-6.3 kHz` band.
    let knock_base = params.wood_knock_coupling * bright_scale;
    let knock_sigma = params.wood_knock_sigma_s_inv;
    let patch_area = PI * params.mallet_contact_radius_m * params.mallet_contact_radius_m * 3.4;
    let cross_reg =
        (((h_bar * undercut_fill) / (w_bar * w_bar)) / 3.4525).powf(0.45).clamp(0.92, 1.25);
    for (idx, &f_base) in CROSS_GRAIN_C3_HZ.iter().enumerate() {
        let k = 4 + idx;
        let grain = 1.0 + 0.045 * det_wood_grain(0x4100 + u64::from(note) * 32 + idx as u64);
        let f_k = (f_base * cross_reg * grain * inharm_shift).min(15_800.0);
        freq_hz[k] = f_k;
        sigma_s_inv[k] =
            (knock_sigma * (0.90 + 0.05 * idx as f64) + 0.032 * f_k).clamp(180.0, 880.0);
        let kr_c = (TAU * f_k / C_AIR) * (1.20 * params.mallet_contact_radius_m);
        let crown_lpf = 1.0 / (1.0 + kr_c * kr_c);
        let tap = (0.76 + 0.20 * off_center) * crown_lpf / (1.0 + 0.05 * idx as f64);
        let sgn = if idx % 2 == 0 { 1.0 } else { -1.0 };
        phi_mallet[k] = inv_sqrt_m * tap * sgn;
        let rad_k = unbaffled_bar_dipole_rad_pa(f_k, patch_area, w_bar, m_bar, r_mic);
        let rad_pol = if idx % 3 == 0 { -1.0 } else { 1.0 };
        rad_bar[k] = rad_pol * rad_k * knock_base * 2.05 / (1.0 + 0.05 * idx as f64);
        rad_room[k] = 0.0;
    }

    // 3. Broadband localized Honduran rosewood thickness-shear & yarn-fiber micro-contact
    //    modes (16..32), spanning `3.15 kHz - 18.8 kHz`. Radiated via compact Rayleigh
    //    Hertzian contact-spot volume acceleration (`a_H ~ 0.27 * r_c ~ 4.0 mm`,
    //    `p_rad ~ k * a_H`), keeping `4-6.3 kHz` plush & controlled while preserving
    //    natural `8-16 kHz` wool-yarn contact air.
    let surf_reg = (f0 / REF_FREQ_HZ).powf(0.10).clamp(0.86, 1.30);
    for (idx, &f_base) in SURFACE_KNOCK_C3_HZ.iter().enumerate() {
        let k = 16 + idx;
        let grain = 1.0 + 0.07 * det_wood_grain(0x8200 + u64::from(note) * 32 + idx as u64);
        let f_k = (f_base * surf_reg * grain * inharm_shift).min(19_800.0);
        freq_hz[k] = f_k;
        sigma_s_inv[k] =
            (knock_sigma * (0.90 + 0.04 * idx as f64) + 0.012 * f_k).clamp(210.0, 950.0);
        let tap = 0.50 + 0.10 * off_center;
        let sgn = if idx % 2 == 0 { -1.0 } else { 1.0 };
        phi_mallet[k] = inv_sqrt_m * tap * sgn;
        let rad_k = unbaffled_bar_dipole_rad_pa(f_k, patch_area, w_bar, m_bar, r_mic);
        let ka_h = (TAU * f_k / C_AIR) * (0.27 * params.mallet_contact_radius_m);
        let compact_rad = ka_h * (1.0 + 1.45 * ka_h * ka_h).sqrt().min(5.6);
        let rad_pol = if (idx / 2) % 2 == 0 { 1.0 } else { -1.0 };
        rad_bar[k] = rad_pol * rad_k * compact_rad * knock_base * 1.35;
        rad_room[k] = 0.0;
    }

    // Bidirectional pneumatic coupling between bar fundamental antinode and quarter-wave tube.
    phi_tube[0] = tube.phi_tube_f1;

    let (pan_l, pan_r) = keyboard_stereo_pan(note, stereo_width);
    BarNoteDesign {
        freq_hz,
        sigma_s_inv,
        phi_mallet,
        phi_tube,
        rad_bar,
        rad_room,
        tube_mass_h: tube.mass_h,
        tube_k_air: tube.k_air,
        tube_r_h: tube.r_h,
        tube_rad_scale: tube.mouth_pressure_scale,
        pan_l,
        pan_r,
    }
}

/// Computes physical dual-layer yarn+core SI mallet launch parameters for a note strike.
///
/// Uses Weber-Fechner perceptual dB-linear MIDI velocity mapping directly between physical
/// SI striking speeds `[mallet_v_min_m_s, mallet_v_max_m_s]` (equal MIDI velocity increments
/// correspond to equal dB dynamic steps; zero ad-hoc calibrated curve exponents).
pub fn build_mallet_strike(
    velocity: f64,
    expression: f64,
    params: &MarimbaParams,
    hardness: f64,
    friction: f64,
) -> DualLayerMalletStrike {
    let vel = velocity.clamp(0.01, 1.0);
    let expr = expression.clamp(0.05, 1.0);
    let dyn_norm = (vel * expr).clamp(0.0, 1.0);
    let v_min = params.mallet_v_min_m_s.max(1e-4);
    let v_max = params.mallet_v_max_m_s.max(v_min * 1.5);
    let strike_vel_m_s = v_min * (v_max / v_min).powf(dyn_norm);
    let h2 = hardness.clamp(0.25, 2.5).powi(2);
    let f_sc = friction.clamp(0.25, 2.5);
    DualLayerMalletStrike {
        mass_kg: params.mallet_mass_kg,
        outer_stiffness_k: params.yarn_stiffness_k * h2,
        outer_exponent_p: params.yarn_exponent_p,
        outer_damping_eta: params.yarn_damping_eta * f_sc,
        inner_stiffness_k: params.core_stiffness_k * h2,
        inner_exponent_p: params.core_exponent_p,
        inner_damping_eta: params.core_damping_eta * f_sc,
        strike_vel_m_s,
    }
}

fn keyboard_stereo_pan(note: u8, stereo_width: f64) -> (f64, f64) {
    // 5-octave concert marimba (`C2=36 .. C7=96`): bass bars are ~2x wider than treble bars,
    // so cumulative physical distance along the 2.5 m frame follows a concave power curve
    // placing the geometric midpoint near `G3/G#3` (`MIDI 55-56`) directly beneath an overhead
    // stereo microphone pair.
    let lin = ((f64::from(note) - 36.0) / 60.0).clamp(0.0, 1.0);
    let phys_pos = lin.powf(0.62);
    let pan = (0.5 + (phys_pos - 0.5) * 0.72 * stereo_width.clamp(0.0, 1.0)).clamp(0.14, 0.86);
    let angle = pan * std::f64::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// Sabine diffuse-field SI acoustic pressure conversion (`Pa / sqrt(J)`) from 16-channel FDN
/// stereo tap output to close-mic pressure so `room.fdn_wet_gain ~ 0.12..0.28` yields clean
/// `-14..-20 dB` close-mic studio room presence (never heavy reverb; strictly `0.0` at `room_mix == 0.0`).
pub const STUDIO_FDN_RAD_PA_PER_SQRT_J: f64 = 9_000.0;

/// Builds the 16-channel close-mic studio [`FreeBarRoomBus`] (`SubspaceFdnCoupler` + `Fwht16`).
pub fn build_marimba_studio_room(
    params: &MarimbaParams,
    sample_rate_hz: f64,
) -> Result<FreeBarRoomBus, &'static str> {
    // Close-mic studio prime delay lengths (~7.8..34.5 ms at 48 kHz; dense natural studio wood warmth).
    const STUDIO_PRIMES_48K: [f64; MARIMBA_FDN_CHANNELS] = [
        373.0, 439.0, 509.0, 587.0, 661.0, 743.0, 829.0, 919.0, 1_013.0, 1_109.0, 1_213.0,
        1_319.0, 1_429.0, 1_543.0, 1_657.0, 1_777.0,
    ];
    let wet_rad_scale = params.room_fdn_wet_gain * STUDIO_FDN_RAD_PA_PER_SQRT_J;
    FreeBarRoomBus::new(
        &STUDIO_PRIMES_48K,
        params.room_fdn_rt60_s,
        params.room_fdn_lp_hz,
        params.room_fdn_coupling_rad,
        0.75,
        wet_rad_scale,
        sample_rate_hz,
    )
}
