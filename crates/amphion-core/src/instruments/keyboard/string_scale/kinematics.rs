//! String geometry, hammer/damper/longitudinal kinematics, and 2-DOF hammer-shank matrices.

use super::super::piano_spec::{ACTION_SAMPLES, LONG_MODES, MAX_PARTIALS, PianoPhysicalSpec};
use super::super::soundboard_fem::bridge_coord;
use super::{HammerShankStepMatrix, KeyScale, PluckedChoirSpec};
use crate::phs::exciter::CROWN_QUAD_PTS;
use std::f64::consts::PI;

pub(crate) struct KeyGeometry {
    pub f0_target: f64,
    pub inharm_b: f64,
    pub length_m: f64,
    pub n_physical: usize,
    pub n_slots: usize,
    pub tension_n: f64,
    pub mu_kg_m: f64,
    pub m_single_kg: f64,
    pub ea_core_n: f64,
    pub b1_air: f64,
    pub b_winding: f64,
    pub det_mult: [f64; 3],
}

pub(crate) struct KeyKinematics {
    pub hammer_head_kg: f64,
    pub hammer_shank_kg: f64,
    pub shank_k_n_m: f64,
    pub shank_c_ns_m: f64,
    pub felt_f_ref_n: f64,
    pub felt_u_ref_m: f64,
    pub felt_p: f64,
    pub damper_k: f64,
    pub damper_alpha: f64,
    pub damper_c: f64,
    pub damper_preload_m: f64,
    pub action_wood_gain: f64,
    pub action_pulse: [f64; ACTION_SAMPLES],
    pub action_len: usize,
    pub crown_weights: [f64; CROWN_QUAD_PTS],
    pub crown_profile_m: [f64; CROWN_QUAD_PTS],
    pub crown_u: [f64; CROWN_QUAD_PTS],
    pub long_tl_base: f64,
    pub long_f1_hz: f64,
    pub long_bridge_kappa: [f64; LONG_MODES],
}

pub(crate) fn compute_key_geometry(ki: usize, spec: &PianoPhysicalSpec) -> KeyGeometry {
    let s = &spec.strings;
    let midi = (ki + 21) as f64;
    let kt = ki as f64 / 87.0;
    let nm = (midi - 60.0) / 36.0;
    let railsback = if nm < 0.0 {
        -s.railsback_low_cents * (-nm).powf(s.railsback_low_exp)
    } else {
        s.railsback_high_cents * nm.powf(s.railsback_high_exp)
    };
    let f0_target = 440.0 * ((midi - 69.0 + railsback / 100.0) / 12.0).exp2();
    let inharm_b = ((s.inharm_low_slope * midi + s.inharm_low_intercept).exp()
        + (s.inharm_high_slope * midi + s.inharm_high_intercept).exp())
    .clamp(6.5e-5, 0.016);
    let length_m = if midi < s.bass_break_midi {
        let sb = (midi - 21.0) / (s.bass_break_midi - 21.0).max(1.0);
        s.bass_max_length_m * (s.bass_break_length_m / s.bass_max_length_m).powf(sb)
    } else {
        let sp = (midi - s.bass_break_midi) / (108.0 - s.bass_break_midi).max(1.0);
        let c_st = s.plain_wave_speed_base_m_s + s.plain_wave_speed_span_m_s * sp.powf(0.85);
        (c_st / (2.0 * f0_target)).clamp(0.050, 1.30)
    };
    let n_physical = if ki < 8 {
        1
    } else if ki < 20 {
        2
    } else {
        3
    };
    let n_slots = if n_physical == 1 { 2 } else { 3 };
    let tension_n = if ki < 8 {
        s.tension_single_bass_n
    } else if ki < 20 {
        s.tension_bichord_bass_n
    } else {
        s.tension_trichord_base_n - s.tension_trichord_slope_n * (ki as f64 - 20.0).max(0.0)
    };
    let mu_kg_m = tension_n / (4.0 * length_m * length_m * f0_target * f0_target);
    let core_mu = if midi < s.bass_break_midi {
        let d_core = 0.00145 - 0.00040 * (ki as f64 / 27.0).clamp(0.0, 1.0);
        s.steel_density_kg_m3 * PI * 0.25 * d_core * d_core
    } else {
        mu_kg_m
    };
    let ea_core_n = s.steel_young_pa * (core_mu / s.steel_density_kg_m3);
    let b1_air = (s.air_loss_slope * midi + s.air_loss_intercept)
        .exp()
        .clamp(0.04, 3.8);
    let b_winding = if midi < s.bass_break_midi {
        s.copper_wrap_loss_s * (1.0 - ki as f64 / (s.bass_break_midi - 20.0)).powf(1.25)
    } else {
        0.0
    };
    let det_c = if ki < 10 {
        s.unison_detune_bass_cents
    } else if ki < 24 {
        s.unison_detune_mid_cents
    } else {
        s.unison_detune_mid_cents + s.unison_detune_treble_span_cents * kt
    };
    let d_fac = (det_c / 1200.0) * 2.0_f64.ln();
    let det_mult = match n_slots {
        2 => [1.0 - 0.55 * d_fac, 1.0 + 0.55 * d_fac, 1.0],
        _ => [1.0 - d_fac, 1.0 + 0.16 * d_fac, 1.0 + 0.88 * d_fac],
    };
    KeyGeometry {
        f0_target,
        inharm_b,
        length_m,
        n_physical,
        n_slots,
        tension_n,
        mu_kg_m,
        m_single_kg: 0.5 * mu_kg_m * length_m,
        ea_core_n,
        b1_air,
        b_winding,
        det_mult,
    }
}

pub(crate) fn compute_key_kinematics(
    ki: usize,
    g: &KeyGeometry,
    spec: &PianoPhysicalSpec,
    sr: f64,
) -> KeyKinematics {
    let kt = ki as f64 / 87.0;
    let h_tot = spec.hammer.mass_treble_kg
        + spec.hammer.mass_bass_add_kg * (1.0 - kt).powf(spec.hammer.mass_curve_exp);
    let hammer_head_kg = spec.hammer.head_mass_fraction * h_tot;
    let hammer_shank_kg = (1.0 - spec.hammer.head_mass_fraction) * h_tot;
    let w_sh = 2.0 * PI * (spec.hammer.shank_freq_bass_hz + spec.hammer.shank_freq_span_hz * kt);
    let m_red = (hammer_head_kg * hammer_shank_kg) / h_tot;
    let (shank_k_n_m, shank_c_ns_m) = (
        m_red * w_sh * w_sh,
        2.0 * spec.hammer.shank_damping_zeta * m_red * w_sh,
    );
    let felt_p = spec.hammer.felt_exponent_bass
        + spec.hammer.felt_exponent_linear_add * kt
        + spec.hammer.felt_exponent_cubic_add * kt.powi(3);
    let treb_k = (kt - 0.36).max(0.0) / 0.64;
    let felt_f_ref_n = spec.hammer.felt_stiff_bass_n
        + spec.hammer.felt_stiff_mid_n * kt.powf(1.45)
        + spec.hammer.felt_stiff_treble_n * treb_k.powf(2.25);
    let felt_u_ref_m = spec.hammer.felt_ref_disp_m;
    let (crown_weights, crown_profile_m, crown_u) = build_crown_profile(spec, felt_u_ref_m);
    let (action_pulse, action_len) = build_action_pulse(kt, spec, sr);
    let action_wood_gain =
        spec.hammer.keybed_force_bass_n + spec.hammer.keybed_force_treble_n * kt.powf(1.30);
    let damper_alpha = if ki < 26 {
        spec.dampers.damper_alpha_wedge
    } else {
        spec.dampers.damper_alpha_flat
    };
    let damper_preload_m = spec.dampers.damper_preload_bass_m
        - (spec.dampers.damper_preload_bass_m - spec.dampers.damper_preload_treble_m) * kt;
    let damper_k = spec.dampers.damper_preload_force_n / damper_preload_m.powf(damper_alpha);
    let damper_c =
        (if ki < 26 { 1.38 } else { 1.0 }) * spec.dampers.damper_dissipation_rate * g.m_single_kg
            / damper_preload_m.powf(0.65);
    let (long_f1_hz, long_tl_base, long_bridge_kappa) = compute_longitudinal_scale(ki, g, spec);
    KeyKinematics {
        hammer_head_kg,
        hammer_shank_kg,
        shank_k_n_m,
        shank_c_ns_m,
        felt_f_ref_n,
        felt_u_ref_m,
        felt_p,
        damper_k,
        damper_alpha,
        damper_c,
        damper_preload_m,
        action_wood_gain,
        action_pulse,
        action_len,
        crown_weights,
        crown_profile_m,
        crown_u,
        long_tl_base,
        long_f1_hz,
        long_bridge_kappa,
    }
}

fn compute_longitudinal_scale(
    ki: usize,
    g: &KeyGeometry,
    spec: &PianoPhysicalSpec,
) -> (f64, f64, [f64; LONG_MODES]) {
    let c_long = (spec.strings.steel_young_pa / spec.strings.steel_density_kg_m3).sqrt();
    let long_f1_hz = (c_long / (2.0 * g.length_m)).clamp(480.0, 7200.0);
    let (_, _, f_bar) = bridge_coord(spec, ki);
    let long_tl_base =
        0.25 * g.ea_core_n * PI / (g.m_single_kg.max(1.0e-5).sqrt() * 2.0 * PI * long_f1_hz);
    let z_long = (g.ea_core_n * g.m_single_kg / g.length_m)
        .max(1.0e-6)
        .sqrt();
    let mut long_bridge_kappa = [0.0; LONG_MODES];
    for (m, slot) in long_bridge_kappa.iter_mut().enumerate() {
        let tf = 1.0 / (1.0 + (long_f1_hz * (m + 1) as f64 / f_bar).powi(2)).powf(0.55);
        *slot = (if m % 2 == 0 { 1.0 } else { -1.0 })
            * spec.strings.long_coupling_gain
            * (g.n_physical as f64).sqrt()
            * (z_long / g.m_single_kg.max(1.0e-5).sqrt())
            * tf;
    }
    (long_f1_hz, long_tl_base, long_bridge_kappa)
}

pub(crate) fn populate_partials(
    sc: &mut KeyScale,
    kt: f64,
    g: &KeyGeometry,
    spec: &PianoPhysicalSpec,
    sr: f64,
    crown_u: &[f64; CROWN_QUAD_PTS],
) {
    let strike_ratio = (spec.hammer.strike_ratio_bass
        - spec.hammer.strike_ratio_treble_drop * kt.powf(1.25))
    .clamp(0.072, 0.135);
    let h_width = (spec.hammer.contact_arc_bass_m * (1.0 - kt).powf(spec.hammer.contact_arc_exp))
        .clamp(
            spec.hammer.contact_arc_min_m,
            spec.hammer.contact_arc_bass_m,
        );
    let term_frac = spec.strings.bridge_term_frac_bass
        + (spec.strings.bridge_term_frac_treble - spec.strings.bridge_term_frac_bass)
            * kt.powf(1.45);
    let ell_b = (term_frac * g.length_m).clamp(0.0007, 0.0085);
    let z_char = (g.tension_n * g.mu_kg_m).sqrt();
    let port_scale = 1.0 + spec.strings.bridge_port_damping_ratio;
    let max_pf = (0.43 * sr).min(spec.solver.max_part_freq_hz);
    let (n_f, inv_sqrt_m) = (g.n_slots as f64, 1.0 / sc.sqrt_m_single);
    let mut n_partials = 0usize;
    for k_idx in 0..MAX_PARTIALS {
        let k = (k_idx + 1) as f64;
        let fk = k * g.f0_target * (1.0 + g.inharm_b * k * k).sqrt();
        if fk >= max_pf {
            break;
        }
        let wk = 2.0 * PI * fk;
        sc.part_freqs_hz[k_idx] = fk;
        sc.part_omega0[k_idx] = wk;
        for (q, &uq) in crown_u.iter().enumerate() {
            let xq = (strike_ratio + 0.5 * (h_width / g.length_m) * uq).clamp(0.002, 0.998);
            sc.part_shape_hq[q][k_idx] = (k * PI * xq).sin();
        }
        let arg_d = (k * PI * (spec.dampers.damper_pad_width_m * (1.0 - 0.55 * kt))
            / (2.0 * g.length_m))
            .min(2.6);
        let phi_d = (k * PI * spec.dampers.damper_pos_ratio).sin() * sinc_safe(arg_d);
        sc.damper_disp_proj[k_idx] = phi_d * inv_sqrt_m / wk;
        sc.damper_vel_norm[k_idx] = phi_d * inv_sqrt_m;
        sc.damper_inv_m_cum[k_idx + 1] =
            sc.damper_inv_m_cum[k_idx] + (phi_d * phi_d) / g.m_single_kg;
        let sign_b = if k_idx % 2 == 0 { 1.0 } else { -1.0 };
        let g_bk = sign_b
            * port_scale
            * z_char
            * (g.n_physical as f64 / n_f).sqrt()
            * sinc_safe(k * PI * ell_b / g.length_m)
            / (1.0 + g.inharm_b * k * k).sqrt();
        sc.bridge_phi_norm[k_idx] = g_bk * inv_sqrt_m;
        sc.bridge_inv_m_cum[k_idx + 1] =
            sc.bridge_inv_m_cum[k_idx] + (n_f * g_bk * g_bk) / g.m_single_kg;
        sc.bridge_inv_m_horiz_cum[k_idx + 1] =
            sc.bridge_inv_m_horiz_cum[k_idx] + (g_bk * g_bk) / g.m_single_kg;
        let pin_band = ((fk / 850.0).powi(2) / (1.0 + (fk / 1850.0).powi(4))).sqrt();
        let g_pin =
            sign_b * spec.strings.pin_microslip_coupling * (g.m_single_kg * 18.0).sqrt() * pin_band
                / (n_f.sqrt() * (1.0 + 0.08 * k));
        sc.pin_phi_norm[k_idx] = g_pin * inv_sqrt_m;
        sc.pin_inv_m_cum[k_idx + 1] =
            sc.pin_inv_m_cum[k_idx] + (n_f * g_pin * g_pin) / g.m_single_kg;
        sc.part_sigma[k_idx] = g.b1_air
            + 0.5 * spec.strings.thermoelastic_eta * wk
            + 0.5 * spec.strings.bending_visco_tau_s * (g.inharm_b * k * k) * wk * wk
            + spec.strings.bridge_pin_shear_1khz_s * (fk / 1000.0).powf(1.92)
            + g.b_winding * (fk / 1000.0).powf(1.65);
        sc.slope_k[k_idx] = (k * PI) / (g.n_physical as f64 * g.length_m);
        n_partials += 1;
    }
    sc.n_partials = n_partials;
}

pub(crate) fn rebuild_contact_compliance(sc: &mut KeyScale, sub_dt: f64) {
    let (h2, inv_m) = (sub_dt * sub_dt, 1.0 / sc.m_single_kg);
    for k in 0..sc.n_partials {
        let w2 = sc.part_omega0[k] * sc.part_omega0[k];
        sc.contact_part_inv_d[k] = 1.0 / (2.0 + 0.5 * h2 * w2 + 2.0 * sub_dt * sc.part_sigma[k]);
        sc.contact_part_inv_d_lossless[k] = 1.0 / (2.0 + 0.5 * h2 * w2);
    }
    for qa in 0..CROWN_QUAD_PTS {
        for qb in 0..CROWN_QUAD_PTS {
            let (mut gd, mut gl) = (0.0, 0.0);
            for k in 0..sc.n_partials {
                let p = sc.part_shape_hq[qa][k] * sc.part_shape_hq[qb][k] * h2 * inv_m;
                gd += p * sc.contact_part_inv_d[k];
                gl += p * sc.contact_part_inv_d_lossless[k];
            }
            sc.contact_comp_g[qa][qb] = gd;
            sc.contact_comp_g_lossless[qa][qb] = gl;
        }
    }
}

pub(crate) fn compute_polarizations(
    n_phys: usize,
    n_slots: usize,
    sb_h_inv: f64,
) -> ([f64; 3], [f64; 3], [f64; 3], bool) {
    let (pol_v, strike, raw_h) = match n_phys {
        1 => {
            let norm = (2.0 / (1.0 + 0.24_f64.powi(2))).sqrt();
            (
                [norm, 0.24 * norm, 0.0],
                [0.97, 0.25, 0.0],
                [-0.24, 1.0, 0.0],
            )
        }
        2 => {
            let norm = (3.0 / (1.0 + 0.91_f64.powi(2) + 0.24_f64.powi(2))).sqrt();
            (
                [norm, 0.91 * norm, 0.24 * norm],
                [0.96, 0.96, 0.28],
                [-0.25, -0.22, 1.0],
            )
        }
        _ => {
            let norm = (3.0 / (1.0 + 0.93_f64.powi(2) + 0.34_f64.powi(2))).sqrt();
            (
                [norm, 0.93 * norm, 0.34 * norm],
                [1.0, 1.0, 0.36],
                [-0.30, -0.25, 1.0],
            )
        }
    };
    let dot: f64 = (0..n_slots).map(|m| raw_h[m] * pol_v[m]).sum();
    let nv2: f64 = (0..n_slots).map(|m| pol_v[m] * pol_v[m]).sum();
    let mut pol_h = [0.0; 3];
    for m in 0..n_slots {
        pol_h[m] = raw_h[m] - (dot / nv2.max(1.0e-12)) * pol_v[m];
    }
    let nh2: f64 = (0..n_slots).map(|m| pol_h[m] * pol_h[m]).sum();
    let has_h = nh2 > 1.0e-10 && sb_h_inv > 1.0e-12;
    if has_h {
        let inv = 1.0 / nh2.sqrt();
        for v in &mut pol_h[..n_slots] {
            *v *= inv;
        }
    }
    (pol_v, strike, pol_h, has_h)
}

fn build_crown_profile(
    spec: &PianoPhysicalSpec,
    u_ref: f64,
) -> (
    [f64; CROWN_QUAD_PTS],
    [f64; CROWN_QUAD_PTS],
    [f64; CROWN_QUAD_PTS],
) {
    let (mut w, mut prof, mut u) = (
        [0.0; CROWN_QUAD_PTS],
        [0.0; CROWN_QUAD_PTS],
        [0.0; CROWN_QUAD_PTS],
    );
    let mut w_sum = 0.0;
    for q in 0..CROWN_QUAD_PTS {
        let uq = -1.0 + 2.0 * (q as f64) / ((CROWN_QUAD_PTS - 1) as f64);
        u[q] = uq;
        w[q] = 0.5 * (1.0 + (0.88 * PI * uq).cos());
        w_sum += w[q];
        prof[q] = spec.hammer.crown_curvature_ratio * u_ref * uq * uq;
    }
    for v in &mut w {
        *v /= w_sum.max(1.0e-12);
    }
    (w, prof, u)
}

pub(crate) fn build_action_pulse(
    kt: f64,
    spec: &PianoPhysicalSpec,
    sr: f64,
) -> ([f64; ACTION_SAMPLES], usize) {
    let dt = 1.0 / sr;
    let action_len = ((spec.hammer.keybed_pulse_dur_s * sr) as usize).clamp(32, ACTION_SAMPLES);
    let tau =
        (spec.hammer.keybed_tau_bass_s - spec.hammer.keybed_tau_treble_drop_s * kt).max(0.0008);
    let mut pulse = [0.0_f64; ACTION_SAMPLES];
    let (mut p_sum, mut c_sum) = (0.0, 0.0);
    for (n, slot) in pulse.iter_mut().take(action_len).enumerate() {
        let sw = n as f64 / (action_len - 1).max(1) as f64;
        let ut = (n as f64 * dt) / tau;
        let raw = ut * (1.0 - ut).exp() * (1.0 - 0.48 * ut) * (1.0 - sw * sw).powi(2);
        *slot = raw;
        p_sum += raw;
        c_sum += sw * (1.0 - sw).powi(2);
    }
    let corr = p_sum / c_sum.max(1.0e-12);
    for (n, slot) in pulse.iter_mut().take(action_len).enumerate() {
        let sw = n as f64 / (action_len - 1).max(1) as f64;
        *slot -= corr * sw * (1.0 - sw).powi(2);
    }
    (pulse, action_len)
}

/// Builds the exact 4x4 trapezoidal midpoint step matrix for the 2-DOF hammer-shank assembly.
pub fn build_hammer_shank_matrix(
    m_h: f64,
    m_s: f64,
    k_s: f64,
    c_s: f64,
    sub_dt: f64,
) -> HammerShankStepMatrix {
    let (hh, ks, cs) = (0.5 * sub_dt, 0.5 * sub_dt * k_s, 0.5 * sub_dt * c_s);
    let a4 = [
        [1.0, -hh, 0.0, 0.0],
        [ks, m_h + cs, -ks, -cs],
        [0.0, 0.0, 1.0, -hh],
        [-ks, -cs, ks, m_s + cs],
    ];
    let b4 = [
        [1.0, hh, 0.0, 0.0],
        [-ks, m_h - cs, ks, cs],
        [0.0, 0.0, 1.0, hh],
        [ks, cs, -ks, m_s - cs],
    ];
    let mut aug = [[0.0_f64; 8]; 4];
    for r in 0..4 {
        aug[r][..4].copy_from_slice(&a4[r]);
        aug[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let mut piv = col;
        for r in (col + 1)..4 {
            if aug[r][col].abs() > aug[piv][col].abs() {
                piv = r;
            }
        }
        aug.swap(col, piv);
        let div = aug[col][col];
        for val in &mut aug[col] {
            *val /= div;
        }
        for r in 0..4 {
            if r != col {
                let f = aug[r][col];
                for c in 0..8 {
                    aug[r][c] -= f * aug[col][c];
                }
            }
        }
    }
    let mut mat = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            mat[r][c] = (0..4).map(|j| aug[r][4 + j] * b4[j][c]).sum();
        }
    }
    HammerShankStepMatrix {
        mat,
        c_uh: sub_dt * aug[0][5],
        c_vh: sub_dt * aug[1][5],
        c_us: sub_dt * aug[2][5],
        c_vs: sub_dt * aug[3][5],
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn populate_plucked_choir_partials(
    spec: &PluckedChoirSpec,
    mu_kg_m: f64,
    m_single_kg: f64,
    inharm_b: f64,
    max_part_freq_hz: f64,
    sr: f64,
    part_freqs_hz: &mut [f64; MAX_PARTIALS],
    part_omega0: &mut [f64; MAX_PARTIALS],
    part_sigma: &mut [f64; MAX_PARTIALS],
    bridge_phi_norm: &mut [f64; MAX_PARTIALS],
    bridge_inv_m_cum: &mut [f64; MAX_PARTIALS + 1],
    damper_vel_norm: &mut [[f64; MAX_PARTIALS]; 3],
    damper_inv_m_cum: &mut [f64; MAX_PARTIALS + 1],
    mut slope_k_opt: Option<&mut [f64; MAX_PARTIALS]>,
    n_partials_out: &mut usize,
) {
    let ell_b = (spec.bridge_term_frac * spec.length_m).clamp(0.0005, 0.0065);
    let z_char = (spec.tension_n * mu_kg_m).sqrt() * spec.bridge_coupling_scale;
    let max_pf = (0.43 * sr).min(max_part_freq_hz);
    let inv_sqrt_m = 1.0 / m_single_kg.sqrt();
    // 3-point Gauss-Legendre distributed broadcloth flag offsets across `damper_pad_width_m`.
    let half_w_ratio = (0.5 * spec.damper_pad_width_m / spec.length_m).clamp(0.003, 0.06);
    let gl_offsets = [-0.774_596_669_241_483 * half_w_ratio, 0.0, 0.774_596_669_241_483 * half_w_ratio];
    let sub_w_m = spec.damper_pad_width_m / 3.0;
    let mut n_partials = 0usize;
    bridge_inv_m_cum[0] = 0.0;
    damper_inv_m_cum[0] = 0.0;
    for k_idx in 0..MAX_PARTIALS {
        let k = (k_idx + 1) as f64;
        let fk = k * spec.f0_hz * (1.0 + inharm_b * k * k).sqrt();
        if fk >= max_pf {
            break;
        }
        let wk = 2.0 * PI * fk;
        part_freqs_hz[k_idx] = fk;
        part_omega0[k_idx] = wk;

        let arg_d = (k * PI * sub_w_m / (2.0 * spec.length_m)).min(2.6);
        let sinc_d = sinc_safe(arg_d);
        let mut phi_d_sq_sum = 0.0_f64;
        for (q, &off) in gl_offsets.iter().enumerate() {
            let xq = (spec.damper_pos_ratio + off).clamp(0.02, 0.94);
            let phi_q = (k * PI * xq).sin() * sinc_d;
            damper_vel_norm[q][k_idx] = phi_q * inv_sqrt_m;
            phi_d_sq_sum += phi_q * phi_q;
        }
        damper_inv_m_cum[k_idx + 1] = damper_inv_m_cum[k_idx] + (phi_d_sq_sum / 3.0) / m_single_kg;

        let sign_b = if k_idx % 2 == 0 { 1.0 } else { -1.0 };
        let g_bk = sign_b * z_char * sinc_safe(k * PI * ell_b / spec.length_m)
            / (1.0 + inharm_b * k * k).sqrt();
        bridge_phi_norm[k_idx] = g_bk * inv_sqrt_m;
        bridge_inv_m_cum[k_idx + 1] = bridge_inv_m_cum[k_idx] + (g_bk * g_bk) / m_single_kg;

        part_sigma[k_idx] = spec.air_loss_s_inv
            + 0.5 * spec.thermoelastic_eta * wk
            + 0.5 * spec.bending_visco_tau_s * (inharm_b * k * k) * wk * wk
            + spec.bridge_pin_shear_1khz_s * (fk / 1000.0).powf(1.85);
        if let Some(ref mut sk) = slope_k_opt {
            sk[k_idx] = (k * PI) / spec.length_m;
        }
        n_partials += 1;
    }
    *n_partials_out = n_partials;
}

#[inline]
fn sinc_safe(x: f64) -> f64 {
    if x.abs() < 1.0e-6 { 1.0 } else { x.sin() / x }
}
