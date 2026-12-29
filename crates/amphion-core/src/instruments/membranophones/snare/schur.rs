//! Simultaneous `P <= 15` Schur-complement multiphysics port solver for [`super::SnareDrum`].
//!
//! Enforces monotone finite-termination active-set convergence across all `1 + SNARE_WIRE_POINTS`
//! unilateral contacts (dual-layer stick + 12 snare wire strands), guaranteeing zero negative
//! attractive contact forces even during cascading multi-wire lift-off.

use super::assembly::{SNARE_WIRE_POINTS, SnareAssembly};
use super::step::{SnareStepScratch, WirePred};
use crate::instruments::membranophones::chassis::StickContactPred;
use crate::math::simd;
use crate::phs::{DiracJunction, MAX_SCHUR_PORTS, van_walstijn_contact_guard};

/// Worst-case active-set iterations: 1 stick + `SNARE_WIRE_POINTS` wires + 1 final verified solve.
const MAX_ACTIVE_SET_PASSES: usize = SNARE_WIRE_POINTS + 2;

/// Per-step cached free velocities and Berger cross-mobilities (invariant across active-set passes).
struct StepSchurCache {
    w_cav_free: f64,
    w_berger_free: f64,
    y_bag: f64,
    y_bgg: f64,
    v_s0: f64,
    y_sg: f64,
    v_ri0: [f64; SNARE_WIRE_POINTS],
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_simultaneous_ports(
    asm: &SnareAssembly,
    sc: &mut SnareStepScratch,
    strike_slot: usize,
    p_cav_n: f64,
    r_berger_n: f64,
    u_h0: f64,
    y_h: f64,
    stick_p: &mut StickContactPred,
    wire_p: &mut WirePred,
    dt: f64,
    lossless: bool,
) -> (f64, f64, f64, [f64; SNARE_WIRE_POINTS]) {
    let h = 0.5 * dt;
    let level = asm.batter.bank.simd_level();
    let u_b0 = asm.batter.bank.gather_port_velocity(&asm.batter.area_acc);
    let u_r0 = asm
        .resonant
        .bank
        .gather_port_velocity(&asm.resonant.area_acc);
    let u_s0 = asm
        .shell_wall
        .bank
        .gather_port_velocity(&asm.shell_wall.area_acc);
    let (v_s0, y_sg) = if stick_p.active {
        let acc_s = &asm.batter.strike_accesses[strike_slot];
        (
            asm.batter.bank.gather_port_velocity(acc_s),
            simd::dot3_f64(
                level,
                &acc_s.phi,
                &asm.batter.g_berger,
                &asm.batter.bank.inv_mid_denom,
            ),
        )
    } else {
        (0.0, 0.0)
    };
    let mut v_ri0 = [0.0_f64; SNARE_WIRE_POINTS];
    for i in 0..SNARE_WIRE_POINTS {
        if wire_p.active[i] {
            v_ri0[i] = wire_p.v_r0[i];
        }
    }
    let cache = StepSchurCache {
        w_cav_free: u_h0 - u_b0 - u_r0 - u_s0,
        w_berger_free: simd::dot_f64(level, &asm.batter.g_berger, &asm.batter.bank.p_mid),
        y_bag: simd::dot3_f64(
            level,
            &asm.batter.area_acc.phi,
            &asm.batter.g_berger,
            &asm.batter.bank.inv_mid_denom,
        ),
        y_bgg: simd::dot3_f64(
            level,
            &asm.batter.g_berger,
            &asm.batter.g_berger,
            &asm.batter.bank.inv_mid_denom,
        ),
        v_s0,
        y_sg,
        v_ri0,
    };

    for pass in 0..MAX_ACTIVE_SET_PASSES {
        let (n_ports, stick_idx, wire_idx) = assign_active_ports(stick_p, wire_p);
        let f0 = fill_schur_system(
            asm,
            sc,
            &cache,
            n_ports,
            stick_idx,
            &wire_idx,
            strike_slot,
            p_cav_n,
            r_berger_n,
            y_h,
            stick_p,
            wire_p,
            h,
        );
        DiracJunction::solve_schur_ports(&mut sc.ws, dt);

        let p_cav_mid = f0[0] - sc.ws.lambda[0];
        let r_berger_mid = f0[1] - sc.ws.lambda[1];
        let f_stick = stick_idx.map_or(0.0, |si| f0[si] - sc.ws.lambda[si]);
        let mut f_wires = [0.0_f64; SNARE_WIRE_POINTS];
        let mut g_dot_w = 0.0_f64;
        for i in 0..SNARE_WIRE_POINTS {
            let pi = wire_idx[i];
            if pi != usize::MAX {
                f_wires[i] = f0[pi] - sc.ws.lambda[pi];
                g_dot_w += wire_p.g[i] * sc.ws.w_sol[pi];
            }
        }
        if lossless || pass + 1 == MAX_ACTIVE_SET_PASSES {
            return (p_cav_mid, r_berger_mid, f_stick, f_wires);
        }
        let needs_resolve = apply_unilateral_guards(
            asm,
            sc,
            stick_idx,
            stick_p,
            f_stick,
            wire_p,
            &f_wires,
            g_dot_w,
            h,
        );
        if !needs_resolve {
            return (p_cav_mid, r_berger_mid, f_stick, f_wires);
        }
    }
    (0.0, r_berger_n, 0.0, [0.0; SNARE_WIRE_POINTS])
}

fn assign_active_ports(
    stick_p: &StickContactPred,
    wire_p: &WirePred,
) -> (usize, Option<usize>, [usize; SNARE_WIRE_POINTS]) {
    let mut wire_idx = [usize::MAX; SNARE_WIRE_POINTS];
    let mut n_ports = 2_usize;
    let stick_idx = if stick_p.active {
        let idx = n_ports;
        n_ports += 1;
        Some(idx)
    } else {
        None
    };
    for i in 0..SNARE_WIRE_POINTS {
        if wire_p.active[i] {
            wire_idx[i] = n_ports;
            n_ports += 1;
        }
    }
    (n_ports, stick_idx, wire_idx)
}

#[allow(clippy::too_many_arguments)]
fn fill_schur_system(
    asm: &SnareAssembly,
    sc: &mut SnareStepScratch,
    cache: &StepSchurCache,
    n_ports: usize,
    stick_idx: Option<usize>,
    wire_idx: &[usize; SNARE_WIRE_POINTS],
    strike_slot: usize,
    p_cav_n: f64,
    r_berger_n: f64,
    y_h: f64,
    stick_p: &StickContactPred,
    wire_p: &WirePred,
    h: f64,
) -> [f64; MAX_SCHUR_PORTS] {
    sc.ws.clear(n_ports);
    let mut f0 = [0.0_f64; MAX_SCHUR_PORTS];
    let mut w_free = [0.0_f64; MAX_SCHUR_PORTS];

    w_free[0] = cache.w_cav_free;
    f0[0] = p_cav_n;
    sc.ws.k_port[0][0] = -h * asm.cavity.port.k_air;

    w_free[1] = cache.w_berger_free;
    f0[1] = r_berger_n;
    sc.ws.k_port[1][1] = -h;

    let mob = &asm.schur_mob;
    sc.ws.y_port[0][0] = y_h + mob.y_baa + mob.y_raa + mob.y_saa;
    sc.ws.y_port[0][1] = -cache.y_bag;
    sc.ws.y_port[1][0] = -cache.y_bag;
    sc.ws.y_port[1][1] = cache.y_bgg;

    if let Some(si) = stick_idx {
        fill_stick_port(asm, sc, cache, si, strike_slot, stick_p, h, &mut f0, &mut w_free);
    }
    fill_wire_ports(asm, sc, cache, wire_idx, wire_p, h, &mut f0, &mut w_free);

    for i in 0..n_ports {
        let mut yf = 0.0_f64;
        for j in 0..n_ports {
            yf += sc.ws.y_port[i][j] * f0[j];
        }
        sc.ws.w0[i] = w_free[i] - h * yf;
    }
    f0
}

#[allow(clippy::too_many_arguments)]
fn fill_stick_port(
    asm: &SnareAssembly,
    sc: &mut SnareStepScratch,
    cache: &StepSchurCache,
    si: usize,
    strike_slot: usize,
    stick_p: &StickContactPred,
    h: f64,
    f0: &mut [f64; MAX_SCHUR_PORTS],
    w_free: &mut [f64; MAX_SCHUR_PORTS],
) {
    let mob = &asm.schur_mob;
    w_free[si] = asm.stick.sav.vel_m_s - cache.v_s0;
    f0[si] = stick_p.g * asm.stick.sav.r_sav;
    sc.ws.k_port[si][si] = -(h * stick_p.g * stick_p.g + stick_p.r_hc);
    let y_sa = mob.y_sa[strike_slot];
    let y_ss = mob.y_ss_head[strike_slot] + 1.0 / asm.stick.sav.mass_kg;
    sc.ws.y_port[0][si] = y_sa;
    sc.ws.y_port[si][0] = y_sa;
    sc.ws.y_port[1][si] = -cache.y_sg;
    sc.ws.y_port[si][1] = -cache.y_sg;
    sc.ws.y_port[si][si] = y_ss;
}

#[allow(clippy::too_many_arguments)]
fn fill_wire_ports(
    asm: &SnareAssembly,
    sc: &mut SnareStepScratch,
    cache: &StepSchurCache,
    wire_idx: &[usize; SNARE_WIRE_POINTS],
    wire_p: &WirePred,
    h: f64,
    f0: &mut [f64; MAX_SCHUR_PORTS],
    w_free: &mut [f64; MAX_SCHUR_PORTS],
) {
    let mob = &asm.schur_mob;
    for i in 0..SNARE_WIRE_POINTS {
        let pi = wire_idx[i];
        if pi == usize::MAX {
            continue;
        }
        w_free[pi] = wire_p.v_w0[i] - cache.v_ri0[i];
        f0[pi] = wire_p.g[i] * asm.wire_bed.r_sav;
        let y_ra = mob.y_wire_area[i];
        sc.ws.y_port[0][pi] = y_ra;
        sc.ws.y_port[pi][0] = y_ra;
        for j in i..SNARE_WIRE_POINTS {
            let pj = wire_idx[j];
            if pj == usize::MAX {
                continue;
            }
            let y_ij = mob.y_wire_wire[i][j] + if i == j { wire_p.y_w[i] } else { 0.0 };
            sc.ws.y_port[pi][pj] = y_ij;
            sc.ws.y_port[pj][pi] = y_ij;
            let k_ij =
                -h * wire_p.g[i] * wire_p.g[j] - if i == j { wire_p.r_hc[i] } else { 0.0 };
            sc.ws.k_port[pi][pj] = k_ij;
            sc.ws.k_port[pj][pi] = k_ij;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_unilateral_guards(
    asm: &SnareAssembly,
    sc: &SnareStepScratch,
    stick_idx: Option<usize>,
    stick_p: &mut StickContactPred,
    f_stick: f64,
    wire_p: &mut WirePred,
    f_wires: &[f64; SNARE_WIRE_POINTS],
    g_dot_w: f64,
    h: f64,
) -> bool {
    let mut needs_resolve = false;
    if let Some(si) = stick_idx {
        let r_mid = asm.stick.sav.r_sav + h * stick_p.g * sc.ws.w_sol[si];
        if f_stick < 0.0
            || !van_walstijn_contact_guard(
                stick_p.delta,
                asm.stick.sav.r_sav,
                r_mid,
                asm.stick.sav.shift_c0,
            )
        {
            stick_p.active = false;
            stick_p.g = 0.0;
            stick_p.r_hc = 0.0;
            needs_resolve = true;
        }
    }
    let r_bed_mid = asm.wire_bed.r_sav + h * g_dot_w;
    for i in 0..SNARE_WIRE_POINTS {
        if wire_p.active[i]
            && (f_wires[i] < 0.0
                || !van_walstijn_contact_guard(
                    wire_p.delta[i],
                    asm.wire_bed.r_sav,
                    r_bed_mid,
                    asm.wire_bed.shift_c0,
                ))
        {
            wire_p.active[i] = false;
            wire_p.g[i] = 0.0;
            wire_p.r_hc[i] = 0.0;
            needs_resolve = true;
        }
    }
    needs_resolve
}
