//! Rhaouti baffled-kettle air added-mass model, modal builders, 3D retarded
//! Rayleigh–Sommerfeld ORTF stereo array builder, and 3x3 Schur solver for
//! [`super::kettle::CopperKettle`].

use super::kettle::{BERGER_EH_TERM, KETTLE_MODES, KETTLE_STRIKE_SLOTS};
use super::spec::{KettleGeometry, NUM_KETTLES, TimpaniPhysicalParams};
use crate::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, build_berger_gamma, build_broadband_circular_modes, build_point_access,
    eval_rayleigh_surface_integral,
};
use crate::math::{pad_to_simd, simd};
use crate::phs::radiation::{
    AirMedium, AperturePort3D, MicCapsuleSpec, ModalRayleighArray, PolarPattern,
};
use crate::phs::{
    DiracJunction, HelmholtzCavityPort, MAX_SCHUR_PORTS, MalletContactSav, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, ModalNonlinearity, SchurPortWorkspace,
    van_walstijn_contact_guard,
};
use std::f64::consts::{PI, TAU};

/// Concave orchestral timpani arc placements `(x_m, y_m)` (`32"` G2 left to `23"` E3 right).
const KETTLE_ARC_XY_M: [[f64; 2]; NUM_KETTLES] = [
    [-1.18, 0.16],
    [-0.36, -0.05],
    [0.40, -0.05],
    [1.10, 0.16],
];
/// Concert front-overhead ORTF stereo pair placement (`1.75 m` in front of arc, `1.55 m` high,
/// `48.5°` off vertical normal — eliminates the dead-overhead `(1,1)` dipole null and L/R phase
/// inversion while preserving genuine orchestral arc ITD/ILD localization).
const TIMPANI_ORTF_Y_M: f64 = -1.75;
const TIMPANI_ORTF_Z_M: f64 = 1.55;
const TIMPANI_ORTF_HALF_BASE_M: f64 = 0.085;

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

/// Builds the alias-free 3D retarded Rayleigh–Sommerfeld front-overhead `StereoORTF` array
/// for one copper kettle drumhead and its bottom pinhole vent monopole aperture.
///
/// Uses adaptive composite 16-point Gauss–Legendre circular quadrature
/// ([`eval_rayleigh_surface_integral`], `< 0.01 dB` up to `alpha >= 200`) so high-order
/// calfskin modes undergo genuine physical nodal cancellation instead of coarse-grid aliasing,
/// while the `48.5°` front-overhead ORTF placement captures strong in-phase `(1,1)` dipole bass
/// and authentic orchestral left-to-right arc localization.
pub(crate) fn build_kettle_rayleigh(
    geom: KettleGeometry,
    kettle_idx: usize,
    modes: &[CircularMembraneMode],
    bank: &ModalBank,
    sr: f64,
    max_sr: f64,
) -> Result<ModalRayleighArray, &'static str> {
    let [cx, cy] = KETTLE_ARC_XY_M[kettle_idx.min(NUM_KETTLES - 1)];
    let centroid_m = [cx, cy, 0.0];
    let r_max = geom.radius_m;

    // Front-overhead ORTF pair (`17 cm` spacing, ±55° outward cardioids aimed toward arc origin).
    let fwd_len = TIMPANI_ORTF_Y_M.hypot(TIMPANI_ORTF_Z_M);
    let fy = -TIMPANI_ORTF_Y_M / fwd_len;
    let fz = -TIMPANI_ORTF_Z_M / fwd_len;
    let (s55, c55) = 55.0_f64.to_radians().sin_cos();
    let mics = [
        MicCapsuleSpec {
            pos_m: [-TIMPANI_ORTF_HALF_BASE_M, TIMPANI_ORTF_Y_M, TIMPANI_ORTF_Z_M],
            aim_unit: [-s55, c55 * fy, c55 * fz],
            pattern: PolarPattern::Cardioid,
        },
        MicCapsuleSpec {
            pos_m: [TIMPANI_ORTF_HALF_BASE_M, TIMPANI_ORTF_Y_M, TIMPANI_ORTF_Z_M],
            aim_unit: [s55, c55 * fy, c55 * fz],
            pattern: PolarPattern::Cardioid,
        },
    ];
    let vent_aperture = [AperturePort3D {
        pos_m: [cx, cy, -0.52 * r_max],
        area_m2: PI * 0.005 * 0.005,
    }];

    let air = AirMedium::standard_20c();
    let n_modes = modes.len();
    let n_mics = mics.len();
    let mut g_re = vec![0.0_f64; n_mics * n_modes];
    let mut g_im = vec![0.0_f64; n_mics * n_modes];

    for (m_idx, mic) in mics.iter().enumerate() {
        let dx = mic.pos_m[0] - cx;
        let dy = mic.pos_m[1] - cy;
        let dz = mic.pos_m[2];
        let r_mic = dx.hypot(dy);
        let z_mic = dz.max(0.05);
        let dist = r_mic.hypot(z_mic);
        let phi_mic = dy.atan2(dx);
        let u_to_src = [-dx / dist, -dy / dist, -dz / dist];
        let cos_theta = mic.aim_unit[0] * u_to_src[0]
            + mic.aim_unit[1] * u_to_src[1]
            + mic.aim_unit[2] * u_to_src[2];
        let directivity = mic.pattern.gain(cos_theta);
        // Exact Rayleigh I baffled circular head pressure factor: `(rho_0 / (2 pi)) * D(theta)`.
        let base_coeff = (air.rho_air / (2.0 * PI)) * directivity;
        let row = m_idx * n_modes;

        for (k, mode) in modes.iter().enumerate() {
            let f_hz = bank.freq_hz[k].max(1.0);
            let k_wave = TAU * f_hz / air.c_air;
            let az = if mode.m == 0 {
                1.0
            } else {
                let ang = mode.m as f64 * phi_mic;
                if mode.is_sine { ang.sin() } else { ang.cos() }
            };
            if az.abs() < 1e-12 {
                continue;
            }
            let (z_re, z_im) = eval_rayleigh_surface_integral(
                mode.m,
                mode.alpha,
                k_wave,
                r_max,
                r_mic,
                z_mic,
            );
            let scale = base_coeff * az * mode.weyl_mult.sqrt();
            g_re[row + k] = scale * z_re;
            g_im[row + k] = scale * z_im;
        }
    }

    ModalRayleighArray::from_modal_transfer(
        bank,
        centroid_m,
        &g_re,
        &g_im,
        &vent_aperture,
        &mics,
        air,
        sr,
        max_sr,
    )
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
