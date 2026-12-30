//! Exact simultaneous 2-port Schur (Airy-FvK shallow shell + Hunt-Crossley mallet)
//! and contact-free r-SAV stepping kernel for [`super::BronzeGong`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Closed-form simultaneous 2-port Woodbury/Schur coupling of
//!   [`ModalNonlinearity::FactoredAiryShell`] and [`MalletContactSav`] through
//!   [`DiracJunction::solve_schur_ports`] during mallet contact, plus fast-path
//!   [`ModalBank::step_nonlinear_sav_simd`] + passive r-SAV during free bloom/decay.
//! - **Contract**: Zero heap allocations; preserves exact `< 1e-12` discrete
//!   Hamiltonian conservation in `lossless_audit` mode and exact `<= 1e-12`
//!   per-step dissipative monotonicity in normal operation.

use crate::phs::{
    DiracJunction, MalletContactSav, ModalAccess, ModalBank, ModalNonlinearity, SchurPortWorkspace,
    van_walstijn_contact_guard,
};

/// Advances one substep (`dt_sub`) of coupled shallow-shell Airy-FvK + plush mallet.
///
/// Uses `bank.step_nonlinear_sav_simd` when contact is inactive (99% of sustain) and
/// simultaneous 2-port [`DiracJunction::solve_schur_ports`] whenever `delta_pred > 0`.
pub(crate) fn step_gong_substep(
    bank: &mut ModalBank,
    mallet: &mut MalletContactSav,
    mallet_access: &ModalAccess,
    ws: &mut SchurPortWorkspace,
    dt: f64,
    lossless: bool,
    apply_rsav: bool,
) -> f64 {
    let h = 0.5 * dt;
    let w_s_n = bank.current_port_displacement(mallet_access);
    let in_approach = mallet.active && (mallet.pos_m > -0.025 || mallet.vel_m_s > 0.0);
    if !in_approach {
        let mut diss = bank.step_nonlinear_sav_simd(dt);
        if !lossless && apply_rsav {
            let sav_before = bank.sav_energy_j();
            bank.apply_rsav_relaxation(diss);
            diss += sav_before - bank.sav_energy_j();
        }
        return diss;
    }

    // Predict unconstrained midpoint velocities to detect genuine unilateral contact.
    bank.predict_midpoint_simd(dt);
    let v_m0 = bank.gather_port_velocity(mallet_access);
    let delta_pred = (mallet.pos_m + h * mallet.vel_m_s) - (w_s_n + h * v_m0);

    if delta_pred <= 0.0 {
        let mut extra_diss = 0.0_f64;
        mallet.pos_m += dt * mallet.vel_m_s;
        if !lossless && mallet.pos_m < -0.025 && mallet.vel_m_s <= 0.0 {
            extra_diss += 0.5 * mallet.mass_kg * mallet.vel_m_s * mallet.vel_m_s
                + 0.5 * mallet.r_sav * mallet.r_sav;
            mallet.active = false;
            mallet.vel_m_s = 0.0;
            mallet.r_sav = 0.0;
        }
        let mut diss = bank.step_nonlinear_sav_simd(dt);
        if !lossless && apply_rsav {
            let sav_before = bank.sav_energy_j();
            bank.apply_rsav_relaxation(diss);
            diss += sav_before - bank.sav_energy_j();
        }
        return diss + extra_diss;
    }

    step_simultaneous_contact_and_airy(
        bank,
        mallet,
        mallet_access,
        ws,
        dt,
        delta_pred,
        v_m0,
        lossless,
        apply_rsav,
    )
}

#[allow(clippy::too_many_arguments)]
fn step_simultaneous_contact_and_airy(
    bank: &mut ModalBank,
    mallet: &mut MalletContactSav,
    mallet_access: &ModalAccess,
    ws: &mut SchurPortWorkspace,
    dt: f64,
    delta_pred: f64,
    v_m0: f64,
    lossless: bool,
    apply_rsav: bool,
) -> f64 {
    let h = 0.5 * dt;
    let v_p = mallet.potential(delta_pred);
    let dv = mallet.stiffness_k * delta_pred.powf(mallet.exponent_p);
    let g_h = dv / (2.0 * (v_p + mallet.shift_c0)).max(1e-30).sqrt();
    let r_hc = if lossless {
        0.0
    } else {
        mallet.damping_eta * dv
    };
    let b_m = h * g_h * g_h + r_hc;

    let Some((_, _, r_s_old)) = bank.eval_sav_gradient() else {
        let diss = bank.step_nonlinear_sav_simd(dt);
        return diss;
    };
    let (v_s0, y_mm, y_ms, y_ss) = compute_contact_airy_mobilities(bank, mallet_access);
    let inv_m = 1.0 / mallet.mass_kg;
    let f_m0 = g_h * mallet.r_sav;
    let f_s0 = -r_s_old;

    // Formulate exact 2-port passive Schur system (Theorem 1):
    // Port 0: mallet relative velocity w_0 = v_h_mid - v_m_mid, force f_m = f_m0 + b_m * w_0
    // Port 1: Airy SAV velocity w_1 = g_s^T p_mid, force on bank = -(r_s_old + h * w_1)
    ws.clear(2);
    ws.w0[0] = (mallet.vel_m_s - h * inv_m * f_m0) - (v_m0 + h * (y_mm * f_m0 + y_ms * f_s0));
    ws.w0[1] = v_s0 + h * (y_ms * f_m0 + y_ss * f_s0);
    ws.y_port[0][0] = inv_m + y_mm;
    ws.y_port[0][1] = -y_ms;
    ws.y_port[1][0] = -y_ms;
    ws.y_port[1][1] = y_ss;
    ws.k_port[0][0] = -b_m;
    ws.k_port[1][1] = -h;
    DiracJunction::solve_schur_ports(ws, dt);

    let w_rel = ws.w_sol[0];
    let w_sav = ws.w_sol[1];
    let r_h_mid = mallet.r_sav + h * g_h * w_rel;
    let f_m = f_m0 + b_m * w_rel;

    if !lossless
        && (!van_walstijn_contact_guard(delta_pred, mallet.r_sav, r_h_mid, mallet.shift_c0)
            || f_m < 0.0)
    {
        mallet.pos_m += dt * mallet.vel_m_s;
        let mut diss = bank.step_nonlinear_sav_simd(dt);
        if apply_rsav {
            let sav_before = bank.sav_energy_j();
            bank.apply_rsav_relaxation(diss);
            diss += sav_before - bank.sav_energy_j();
        }
        return diss;
    }

    let r_s_mid = r_s_old + h * w_sav;
    mallet.steps_executed += 1;
    mallet.r_sav += dt * g_h * w_rel;
    let v_h_new = mallet.vel_m_s - dt * inv_m * f_m;
    mallet.pos_m += 0.5 * dt * (v_h_new + mallet.vel_m_s);
    mallet.vel_m_s = v_h_new;

    bank.scatter_midpoint_simd(mallet_access, f_m, dt);
    scatter_airy_sav_force_and_update(bank, -r_s_mid, r_s_old + dt * w_sav, dt);
    let diss_mod = bank.midpoint_dissipation_j(dt);
    let diss_mallet = if lossless {
        0.0
    } else {
        dt * r_hc * w_rel * w_rel
    };
    bank.sav_steps_executed += 1;
    bank.reflect_state_simd();

    let mut total_diss = diss_mod + diss_mallet;
    if !lossless && apply_rsav {
        let sav_before = bank.sav_energy_j();
        bank.apply_rsav_relaxation(total_diss);
        total_diss += sav_before - bank.sav_energy_j();
    }
    total_diss
}

fn compute_contact_airy_mobilities(
    bank: &ModalBank,
    mallet_access: &ModalAccess,
) -> (f64, f64, f64, f64) {
    let y_mm = bank.port_mobility(mallet_access, mallet_access);
    let Some(ModalNonlinearity::FactoredAiryShell { g_scratch, .. }) = bank.nonlinear.as_ref()
    else {
        return (0.0, y_mm, 0.0, 0.0);
    };
    let (mut v_s0, mut y_ms, mut y_ss) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..bank.padded_len {
        let g = g_scratch[k];
        let inv_d = bank.inv_mid_denom[k];
        v_s0 += g * bank.p_mid[k];
        y_ms += mallet_access.phi[k] * g * inv_d;
        y_ss += g * g * inv_d;
    }
    (v_s0, y_mm, y_ms, y_ss)
}

fn scatter_airy_sav_force_and_update(bank: &mut ModalBank, force: f64, r_new: f64, dt: f64) {
    let h = 0.5 * dt;
    if let Some(ModalNonlinearity::FactoredAiryShell {
        g_scratch, r_sav, ..
    }) = bank.nonlinear.as_mut()
    {
        *r_sav = r_new;
        for k in 0..bank.padded_len {
            let dp = h * force * g_scratch[k] * bank.inv_mid_denom[k];
            bank.q_mid[k] += dp * h * bank.omega_prewarped[k];
            bank.p_mid[k] += dp;
        }
    }
}
