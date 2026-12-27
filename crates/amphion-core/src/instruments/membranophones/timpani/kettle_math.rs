//! Rhaouti baffled-kettle air added-mass model, modal builders, and 3x3 Schur solver for [`super::kettle::CopperKettle`].

use super::kettle::{BERGER_EH_TERM, KETTLE_MODES, KETTLE_STRIKE_SLOTS};
use super::spec::{KettleGeometry, TimpaniPhysicalParams};
use crate::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, RadiationPickupSpec, build_berger_gamma,
    build_broadband_circular_modes, build_point_access, fill_radiation_weights,
};
use crate::math::{pad_to_simd, simd};
use crate::phs::{
    DiracJunction, HelmholtzCavityPort, MAX_SCHUR_PORTS, MalletContactSav, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, ModalNonlinearity, SchurPortWorkspace,
    van_walstijn_contact_guard,
};
use std::f64::consts::PI;

/// Builds 160 circular Bessel modes: 80 dense low/mid modes (preserving exact Rhaouti
/// air-loaded `1:1.5:2:2.47:2.95` kettle harmonics) plus 80 high-order calfskin modes spanning
/// up to ~9.5 kHz (`alpha_max = 200`) with steep viscoelastic damping so upper modes form an
/// organic, non-spiky drumhead skin thud rather than long-ringing pitched chimes.
pub(crate) fn build_kettle_modes(geom: KettleGeometry) -> Vec<CircularMembraneMode> {
    build_broadband_circular_modes(
        80,
        KETTLE_MODES,
        16,
        12,
        200.0,
        geom.radius_m,
        geom.areal_density_kg_m2,
        0.0012,
    )
}

#[inline]
pub(crate) fn midi_to_hz(note: u8) -> f64 {
    440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0)
}

#[inline]
pub(crate) fn air_added_mass_ratio(alpha: f64, m: usize, coeff: f64, exp: f64) -> f64 {
    let base = coeff / alpha.max(1.0).powf(exp);
    if m == 0 { 0.45 * base } else { base }
}

#[inline]
pub(crate) fn air_loaded_factor(alpha: f64, m: usize, coeff: f64, exp: f64, flex_b: f64) -> f64 {
    let mu = air_added_mass_ratio(alpha, m, coeff, exp);
    alpha * ((1.0 + flex_b * alpha * alpha) / (1.0 + mu)).sqrt()
}

pub(crate) fn find_alpha_11(modes: &[CircularMembraneMode]) -> f64 {
    modes
        .iter()
        .find(|m| m.m == 1 && m.n == 1)
        .map_or(3.831_705_970_2, |m| m.alpha)
}

pub(crate) fn build_kettle_membrane(
    modes: &[CircularMembraneMode],
    geom: KettleGeometry,
    base_f11_hz: f64,
    params: &TimpaniPhysicalParams,
    sr: f64,
) -> Result<ModalBank, &'static str> {
    let n = modes.len();
    let padded = pad_to_simd(n);
    let alpha11 = find_alpha_11(modes);
    let loaded_11 = air_loaded_factor(
        alpha11,
        1,
        params.membrane_air_mass_coeff,
        params.membrane_air_mass_exp,
        params.membrane_flex_stiffness,
    );
    let mut freqs = Vec::with_capacity(n);
    let mut sigmas = Vec::with_capacity(n);
    let mut inv_m = Vec::with_capacity(n);
    for m in modes {
        let mu_air = air_added_mass_ratio(
            m.alpha,
            m.m,
            params.membrane_air_mass_coeff,
            params.membrane_air_mass_exp,
        );
        inv_m.push(1.0 / (m.modal_mass_kg * (1.0 + mu_air)));
        let f_ratio = air_loaded_factor(
            m.alpha,
            m.m,
            params.membrane_air_mass_coeff,
            params.membrane_air_mass_exp,
            params.membrane_flex_stiffness,
        ) / loaded_11;
        let f = (base_f11_hz * f_ratio * m.split_mult).min(11_800.0);
        freqs.push(f);
        let norm_f = (f / base_f11_hz).max(0.5);
        let size_damp = (base_f11_hz / 123.47).powf(0.28);
        let mono_mult = if m.m == 0 && m.n == 1 {
            params.membrane_mono_damp_mult
        } else if m.m == 0 {
            2.8
        } else if m.n > 1 {
            1.85
        } else if m.m >= 3 {
            1.35 + 0.14 * (m.m - 3) as f64
        } else {
            1.0
        };
        // Steep calfskin viscoelastic + acoustic radiation damping: upper modes (> 250 Hz)
        // deliver an organic 25-140 ms drumskin bloom that decays cleanly into the booming
        // (1,1) fundamental + warm (2,1) fifth rather than ringing like pitched chimes.
        let sig = params.membrane_sigma0_s_inv
            * size_damp
            * mono_mult
            * norm_f.powf(params.membrane_sigma_freq_exp);
        sigmas.push(sig.clamp(0.50, 260.0));
    }
    let gamma = build_berger_gamma(modes, padded, geom.radius_m, geom.areal_density_kg_m2);
    let alpha_nom = BERGER_EH_TERM / (PI * geom.radius_m * geom.radius_m);
    let nl = ModalNonlinearity::QuarticStretching {
        alpha: alpha_nom * params.membrane_berger_scale,
        shift_c0: 1.0e-6,
        drift_lambda: 15.0,
        gamma,
        g_scratch: vec![0.0_f64; padded].into_boxed_slice(),
        r_sav: 0.0,
    };
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: inv_m,
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: Some(nl),
        },
        sr,
    )
}

pub(crate) fn build_kettle_strikes(
    modes: &[CircularMembraneMode],
    bank: &ModalBank,
    params: &TimpaniPhysicalParams,
) -> Box<[ModalAccess]> {
    let r_offs = [-0.032, 0.025, -0.018, 0.035, -0.022, 0.015];
    let thetas = [0.0, 0.24, -0.21, 0.15, -0.12, 0.30];
    (0..KETTLE_STRIKE_SLOTS)
        .map(|s| {
            let r = (params.mallet_strike_radius_frac + r_offs[s]).clamp(0.45, 0.88);
            build_point_access(modes, &bank.inv_mass, bank.padded_len, r, thetas[s], 1.0)
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

pub(crate) fn fill_kettle_rad_weights(
    out: &mut [f64],
    modes: &[CircularMembraneMode],
    bank: &ModalBank,
    geom: KettleGeometry,
    _base_f11_hz: f64,
    params: &TimpaniPhysicalParams,
    bright_shift: f64,
) {
    // Use a common concert reference frequency (145 Hz) across all 4 kettles so natural
    // acoustic radiation balance matches the orchestral set (smaller 23"-29" kettles project
    // cleanly against the 32" G2 kettle instead of G2 overpowering the upper kettles).
    fill_radiation_weights(
        out,
        modes,
        &bank.freq_hz,
        &bank.inv_mass,
        RadiationPickupSpec {
            radius_m: geom.radius_m,
            mic_r_frac: 0.68,
            mic_theta: 2.55,
            rad_tilt: params.radiation_rad_tilt + bright_shift,
            ref_freq_hz: 123.47,
        },
    );
    const C_AIR: f64 = 343.2;
    for (k, m) in modes.iter().enumerate() {
        let f = bank.freq_hz[k];
        // Physical baffled-kettle acoustic radiation efficiency: kR / sqrt(1 + (kR)^2) keeps
        // concert fundamental authority (105-210 Hz) full while naturally rolling off sub-95 Hz.
        let kr = (2.0 * PI * f / C_AIR) * geom.radius_m;
        let rad_eff = kr / (1.0 + kr * kr).sqrt();
        out[k] *= rad_eff;
        if m.m == 1 && m.n == 1 {
            // Concert parabolic copper bowl strongly projects the preferred (1,1) fundamental.
            out[k] *= 1.65;
        } else if m.m == 2 && m.n == 1 {
            out[k] *= 1.05;
        } else if m.m == 0 && m.n == 1 {
            // Axisymmetric (0,1) mode is heavily damped and produces negligible far-field pitch.
            out[k] = 0.0;
        }
    }
}

/// Picks the 4 warm booming low/mid kettle modes per drum (`(1,1), (2,1), (3,1), (1,2)`) for
/// the 16-channel concert hall FDN so the hall enriches low kettle boom and cross-kettle
/// sympathetic resonance without creating discrete high-frequency chime tails.
pub(crate) fn select_preferred_modes(
    modes: &[CircularMembraneMode],
    _freq_hz: &[f64],
) -> [usize; 4] {
    let mut picks = [0_usize; 4];
    let targets = [(1, 1), (2, 1), (3, 1), (1, 2)];
    for (slot, &(tm, tn)) in targets.iter().enumerate() {
        picks[slot] = modes
            .iter()
            .position(|m| m.m == tm && m.n == tn && !m.is_sine)
            .unwrap_or(slot);
    }
    picks
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_kettle_schur(
    membrane: &ModalBank,
    cavity: &HelmholtzCavityPort,
    mallet: &MalletContactSav,
    area_acc: &ModalAccess,
    strike_acc: &ModalAccess,
    g_berger: &[f64],
    ws: &mut SchurPortWorkspace,
    p_cav_n: f64,
    r_berger_n: f64,
    u_h0: f64,
    y_h: f64,
    delta_pred: f64,
    m_active: &mut bool,
    g_m: &mut f64,
    r_hc_m: &mut f64,
    dt: f64,
    lossless: bool,
) -> (f64, f64, f64) {
    let h = 0.5 * dt;
    let level = membrane.simd_level();
    for pass in 0..2 {
        let n_ports = if *m_active { 3 } else { 2 };
        ws.clear(n_ports);
        let mut f0 = [0.0_f64; MAX_SCHUR_PORTS];
        let mut w_free = [0.0_f64; MAX_SCHUR_PORTS];

        w_free[0] = u_h0 - membrane.gather_port_velocity(area_acc);
        f0[0] = p_cav_n;
        ws.k_port[0][0] = -h * cavity.k_air;

        w_free[1] = simd::dot_f64(level, g_berger, &membrane.p_mid);
        f0[1] = r_berger_n;
        ws.k_port[1][1] = -h;

        let y_aa = membrane.port_mobility(area_acc, area_acc);
        let y_ag = simd::dot3_f64(level, &area_acc.phi, g_berger, &membrane.inv_mid_denom);
        let y_gg = simd::dot3_f64(level, g_berger, g_berger, &membrane.inv_mid_denom);
        ws.y_port[0][0] = y_h + y_aa;
        ws.y_port[0][1] = -y_ag;
        ws.y_port[1][0] = -y_ag;
        ws.y_port[1][1] = y_gg;

        if *m_active {
            w_free[2] = mallet.vel_m_s - membrane.gather_port_velocity(strike_acc);
            f0[2] = (*g_m) * mallet.r_sav;
            ws.k_port[2][2] = -(h * (*g_m) * (*g_m) + (*r_hc_m));
            let y_sa = membrane.port_mobility(strike_acc, area_acc);
            let y_sg = simd::dot3_f64(level, &strike_acc.phi, g_berger, &membrane.inv_mid_denom);
            let y_ss = membrane.port_mobility(strike_acc, strike_acc) + 1.0 / mallet.mass_kg;
            ws.y_port[0][2] = y_sa;
            ws.y_port[2][0] = y_sa;
            ws.y_port[1][2] = -y_sg;
            ws.y_port[2][1] = -y_sg;
            ws.y_port[2][2] = y_ss;
        }

        for i in 0..n_ports {
            let mut yf = 0.0_f64;
            for j in 0..n_ports {
                yf += ws.y_port[i][j] * f0[j];
            }
            ws.w0[i] = w_free[i] - h * yf;
        }
        DiracJunction::solve_schur_ports(ws, dt);

        let p_cav_mid = f0[0] - ws.lambda[0];
        let r_berger_mid = f0[1] - ws.lambda[1];
        let f_mallet = if *m_active { f0[2] - ws.lambda[2] } else { 0.0 };
        if lossless || !*m_active || pass == 1 {
            return (p_cav_mid, r_berger_mid, f_mallet);
        }
        let r_mid = mallet.r_sav + h * (*g_m) * ws.w_sol[2];
        if f_mallet < 0.0
            || !van_walstijn_contact_guard(delta_pred, mallet.r_sav, r_mid, mallet.shift_c0)
        {
            *m_active = false;
            *g_m = 0.0;
            *r_hc_m = 0.0;
            continue;
        }
        return (p_cav_mid, r_berger_mid, f_mallet);
    }
    (0.0, r_berger_n, 0.0)
}
