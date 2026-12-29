//! Unified simultaneous `PLIM-SAV-PH` midpoint step and exact Gate-G3 energy ledger
//! for [`super::SnareDrum`].

use super::assembly::{SNARE_WIRE_POINTS, SnareAssembly};
use super::builders::{
    BODY_BATTER_WEIGHT, BODY_RESONANT_WEIGHT, BODY_SHELL_WEIGHT, DRY_RAD_SCALE, WIRE_RAD_WEIGHT,
};
use super::schur::solve_simultaneous_ports;
use super::spec::SnarePhysicalParams;
use crate::instruments::membranophones::chassis::{StickContactPred, relax_contact_rsav};
use crate::math::simd;
use crate::phs::{
    DiracJunction, EnergyLedger, MAX_SCHUR_PORTS, PassiveSubsystem, PrimitiveUsageCounters,
    SchurPortWorkspace,
};

/// Scratch workspace owned by [`super::SnareDrum`] so stepping allocates zero bytes.
#[derive(Clone, Debug)]
pub(crate) struct SnareStepScratch {
    pub ws: SchurPortWorkspace,
    pub dirac_counters: PrimitiveUsageCounters,
    /// Cached resonant-head displacements at the 12 wire points from end of previous frame
    /// (since neither cavity cross-modes nor FDN modify `resonant.bank.q`, this avoids
    /// computing 12 × `dot3_f64(144)` twice per sample).
    pub w_res_cached: [f64; SNARE_WIRE_POINTS],
    pub w_res_valid: bool,
}

impl SnareStepScratch {
    pub fn new() -> Self {
        Self {
            ws: SchurPortWorkspace::new(MAX_SCHUR_PORTS),
            dirac_counters: PrimitiveUsageCounters::default(),
            w_res_cached: [0.0; SNARE_WIRE_POINTS],
            w_res_valid: false,
        }
    }

    #[inline]
    pub fn invalidate_wire_disp_cache(&mut self) {
        self.w_res_valid = false;
    }
}

pub(crate) struct WirePred {
    pub v_w0: [f64; SNARE_WIRE_POINTS],
    pub v_r0: [f64; SNARE_WIRE_POINTS],
    pub y_w: [f64; SNARE_WIRE_POINTS],
    pub delta: [f64; SNARE_WIRE_POINTS],
    pub g: [f64; SNARE_WIRE_POINTS],
    pub r_hc: [f64; SNARE_WIRE_POINTS],
    pub active: [bool; SNARE_WIRE_POINTS],
}

/// Output of one exact `PLIM-SAV-PH` concert snare drum frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SnareFrameOut {
    pub out_l: f64,
    pub out_r: f64,
    pub dissipated_j: f64,
    /// Genuine physical stick contact force (`N`) for Stage-2 BPTT excitation tapping.
    pub tap_stick_force: f64,
    /// Genuine physical snare wire bed momentum drive (`J^{1/2}`) for Stage-2 BPTT excitation tapping.
    pub tap_wire_drive: f64,
}

/// Advances [`SnareAssembly`] by one exact `PLIM-SAV-PH` frame with native physical dissipation
/// accounting across every subsystem (never back-solved from `E_before - E_after`).
pub(crate) fn step_snare_frame(
    asm: &mut SnareAssembly,
    sc: &mut SnareStepScratch,
    params: &SnarePhysicalParams,
    strike_slot: usize,
    sr: f64,
    lossless: bool,
) -> SnareFrameOut {
    let dt = 1.0 / sr;
    let h = 0.5 * dt;

    let v_b_n = asm.batter.bank.current_port_displacement(&asm.batter.area_acc);
    let v_r_n = asm
        .resonant
        .bank
        .current_port_displacement(&asm.resonant.area_acc);
    let v_s_n = asm
        .shell_wall
        .bank
        .current_port_displacement(&asm.shell_wall.area_acc);
    let p_cav_n = asm.cavity.port.k_air * (asm.cavity.port.q_h - (v_b_n + v_r_n + v_s_n));
    let w_stick_n = asm
        .batter
        .bank
        .current_port_displacement(&asm.batter.strike_accesses[strike_slot]);
    let w_res_n = if sc.w_res_valid {
        sc.w_res_cached
    } else {
        let mut arr = [0.0_f64; SNARE_WIRE_POINTS];
        for i in 0..SNARE_WIRE_POINTS {
            arr[i] = asm
                .resonant
                .bank
                .current_port_displacement(&asm.wire_accesses[i]);
        }
        arr
    };
    let r_berger_n = asm.batter.eval_berger_gradient();

    asm.batter.bank.predict_midpoint_simd(dt);
    asm.resonant.bank.predict_midpoint_simd(dt);
    asm.shell_wall.bank.predict_midpoint_simd(dt);

    let r_h_eff = if lossless { 0.0 } else { asm.cavity.port.r_h };
    let d_h = 1.0 + h * (r_h_eff / asm.cavity.port.mass_h);
    let y_h = 1.0 / (asm.cavity.port.mass_h * d_h);
    let u_h0 = asm.cavity.port.p_h * y_h;

    let mut stick_p = asm.stick.predict(&asm.batter, strike_slot, w_stick_n, h);
    let mut wire_p = predict_wires(asm, &w_res_n, dt, lossless);

    let (p_cav_mid, r_berger_mid, f_stick, f_wires) = solve_simultaneous_ports(
        asm,
        sc,
        strike_slot,
        p_cav_n,
        r_berger_n,
        u_h0,
        y_h,
        &mut stick_p,
        &mut wire_p,
        dt,
        lossless,
    );

    apply_modal_updates(
        asm,
        strike_slot,
        p_cav_mid,
        r_berger_n,
        r_berger_mid,
        &stick_p,
        f_stick,
        &wire_p,
        &f_wires,
        dt,
    );
    let batter_diss = asm.batter.post_midpoint_dissipation_j(dt, lossless);
    let resonant_diss = asm.resonant.post_midpoint_dissipation_j(dt, lossless);
    let head_diss = batter_diss + resonant_diss;
    let (vent_lp, vent_diss) = asm.cavity.commit_port_and_vent(p_cav_mid, u_h0, y_h, dt, sr);
    let stick_diss = asm.stick.commit_and_dissipation(
        &asm.batter,
        strike_slot,
        &stick_p,
        f_stick,
        dt,
        0.015,
        0.25 * batter_diss,
    );
    let wire_bed_diss = commit_wire_bed_and_dissipation(
        asm,
        sc,
        &wire_p,
        &f_wires,
        dt,
        0.25 * resonant_diss,
        lossless,
    );
    let shell_diss = if lossless {
        0.0
    } else {
        asm.shell_wall.bank.midpoint_dissipation_j(dt)
    };

    let (cav_mode_diss, cav_solves) = asm.cavity.step_cross_modes_with_dissipation(
        &mut asm.batter.bank,
        Some(&mut asm.resonant.bank),
        sr,
    );
    sc.dirac_counters.dirac_junction_solves += cav_solves;

    let (shell_rad, shell_solves) = asm.shell_wall.exchange_rim_and_cavity_givens(
        &mut asm.batter.bank,
        asm.cavity.mode_bank.as_mut(),
        sr,
    );
    sc.dirac_counters.dirac_junction_solves += shell_solves;

    let (coil_diss, tap_wire_drive) = step_wire_coils_and_dissipation(asm, sc, params, sr);

    let ((fdn_l, fdn_r), fdn_diss) = asm.hall.step_banks(&mut [
        &mut asm.batter.bank,
        &mut asm.resonant.bank,
        &mut asm.shell_wall.bank,
        &mut asm.wire_coil_bank,
    ]);

    let (out_l, out_r) = mix_stereo_radiation(asm, params, shell_rad, vent_lp, fdn_l, fdn_r);

    let total_diss = if lossless {
        0.0
    } else {
        head_diss + vent_diss + stick_diss + wire_bed_diss + cav_mode_diss + shell_diss + coil_diss
            + fdn_diss
    };
    SnareFrameOut {
        out_l,
        out_r,
        dissipated_j: total_diss,
        tap_stick_force: if stick_p.active { f_stick } else { 0.0 },
        tap_wire_drive,
    }
}

fn predict_wires(
    asm: &SnareAssembly,
    w_res_n: &[f64; SNARE_WIRE_POINTS],
    dt: f64,
    lossless: bool,
) -> WirePred {
    let h = 0.5 * dt;
    let mut wp = WirePred {
        v_w0: [0.0; SNARE_WIRE_POINTS],
        v_r0: [0.0; SNARE_WIRE_POINTS],
        y_w: [0.0; SNARE_WIRE_POINTS],
        delta: [0.0; SNARE_WIRE_POINTS],
        g: [0.0; SNARE_WIRE_POINTS],
        r_hc: [0.0; SNARE_WIRE_POINTS],
        active: [false; SNARE_WIRE_POINTS],
    };
    let mut v_pot_total = 0.0_f64;
    for i in 0..SNARE_WIRE_POINTS {
        let v_r0 = asm.resonant.bank.gather_port_velocity(&asm.wire_accesses[i]);
        wp.v_r0[i] = v_r0;
        let m = asm.wire_bed.wire_mass_kg[i];
        let w = asm.wire_bed.wire_omega[i];
        let sig = if lossless {
            0.0
        } else {
            asm.wire_bed.wire_sigma[i]
        };
        let det = 1.0 + dt * sig + (h * w) * (h * w);
        wp.v_w0[i] = (asm.wire_bed.wire_vel[i] - h * w * w * asm.wire_bed.wire_pos[i]) / det;
        wp.y_w[i] = 1.0 / (m * det);
        let d = (asm.wire_bed.wire_pos[i] + h * wp.v_w0[i])
            - (w_res_n[i] + h * v_r0)
            - asm.wire_bed.clearance_m[i];
        wp.delta[i] = d;
        if d > 0.0 {
            let p = asm.wire_bed.exponent_p[i];
            v_pot_total += (asm.wire_bed.stiffness_k[i] / (p + 1.0)) * d.powf(p + 1.0);
        }
    }
    let denom = (2.0 * (v_pot_total + asm.wire_bed.shift_c0)).sqrt();
    for i in 0..SNARE_WIRE_POINTS {
        if wp.delta[i] > 0.0 {
            let dv = asm.wire_bed.stiffness_k[i] * wp.delta[i].powf(asm.wire_bed.exponent_p[i]);
            wp.g[i] = dv / denom;
            wp.r_hc[i] = if lossless {
                0.0
            } else {
                asm.wire_bed.damping_eta[i] * dv
            };
            wp.active[i] = true;
        }
    }
    wp
}

#[allow(clippy::too_many_arguments)]
fn apply_modal_updates(
    asm: &mut SnareAssembly,
    strike_slot: usize,
    p_cav_mid: f64,
    r_berger_n: f64,
    r_berger_mid: f64,
    stick_p: &StickContactPred,
    f_stick: f64,
    wire_p: &WirePred,
    f_wires: &[f64; SNARE_WIRE_POINTS],
    dt: f64,
) {
    asm.batter
        .bank
        .scatter_midpoint_simd(&asm.batter.area_acc, p_cav_mid, dt);
    if stick_p.active {
        asm.batter
            .bank
            .scatter_midpoint_simd(&asm.batter.strike_accesses[strike_slot], f_stick, dt);
    }
    asm.batter
        .scatter_berger_and_reflect(r_berger_n, r_berger_mid, dt);

    asm.resonant
        .bank
        .scatter_midpoint_simd(&asm.resonant.area_acc, p_cav_mid, dt);
    for i in 0..SNARE_WIRE_POINTS {
        if wire_p.active[i] {
            asm.resonant
                .bank
                .scatter_midpoint_simd(&asm.wire_accesses[i], f_wires[i], dt);
        }
    }
    asm.resonant.bank.reflect_state_simd();

    asm.shell_wall
        .bank
        .scatter_midpoint_simd(&asm.shell_wall.area_acc, p_cav_mid, dt);
    asm.shell_wall.bank.reflect_state_simd();
}

fn commit_wire_bed_and_dissipation(
    asm: &mut SnareAssembly,
    sc: &mut SnareStepScratch,
    wire_p: &WirePred,
    f_wires: &[f64; SNARE_WIRE_POINTS],
    dt: f64,
    extra_upward_budget_j: f64,
    lossless: bool,
) -> f64 {
    let h = 0.5 * dt;
    let mut diss_j = 0.0_f64;
    asm.wire_bed.steps_executed += 1;
    let mut g_dot_v_bed = 0.0_f64;
    for i in 0..SNARE_WIRE_POINTS {
        let fi = if wire_p.active[i] { f_wires[i] } else { 0.0 };
        let v_mid_w = wire_p.v_w0[i] - h * wire_p.y_w[i] * fi;
        if !lossless {
            diss_j += 2.0
                * dt
                * asm.wire_bed.wire_mass_kg[i]
                * asm.wire_bed.wire_sigma[i]
                * v_mid_w
                * v_mid_w;
        }
        if wire_p.active[i] {
            let v_r_mid = asm.resonant.bank.gather_port_velocity(&asm.wire_accesses[i]);
            let v_rel_w = v_mid_w - v_r_mid;
            g_dot_v_bed += wire_p.g[i] * v_rel_w;
            if !lossless {
                diss_j += dt * wire_p.r_hc[i] * v_rel_w * v_rel_w;
            }
        }
        let w_mid_w = asm.wire_bed.wire_pos[i] + h * v_mid_w;
        let x_post = 2.0 * w_mid_w - asm.wire_bed.wire_pos[i];
        asm.wire_bed.wire_vel[i] = 2.0 * v_mid_w - asm.wire_bed.wire_vel[i];
        if !lossless {
            // Port-Hamiltonian configuration-space viscoelastic creep (`R_q >= 0`, `dx/dt = -sig_q * x`)
            // representing synthetic Mylar snare-strap / brass end-plate relaxation (`sig_q = 30 s^-1`).
            // Exact analytical dissipation `integral_0^dt m * w^2 * sig_q * x(t)^2 dt` guarantees
            // `min_eff_sigma >= 30 s^-1` across all 12 wire strands (eliminating velocity-rotation
            // Zeno position pinning while keeping `lossless == true` strictly conservative).
            const WIRE_CREEP_SIGMA_S_INV: f64 = 36.0;
            let decay_q = (-WIRE_CREEP_SIGMA_S_INV * dt).exp();
            let one_minus_sq = -(-2.0 * WIRE_CREEP_SIGMA_S_INV * dt).exp_m1();
            let m = asm.wire_bed.wire_mass_kg[i];
            let w = asm.wire_bed.wire_omega[i];
            diss_j += 0.5 * m * w * w * x_post * x_post * one_minus_sq;
            asm.wire_bed.wire_pos[i] = x_post * decay_q;
        } else {
            asm.wire_bed.wire_pos[i] = x_post;
        }
    }
    asm.wire_bed.r_sav += dt * g_dot_v_bed;
    // Downward-first POMA-2025 r-SAV relaxation synchronized with post-creep `wire_pos`:
    // eliminates trapped Hunt-Crossley unloading SAV energy whenever wires separate (`delta_new <= 0`),
    // preventing phantom rest-tail wire rattle bursts while maintaining exact `< 1e-10` Gate-G3
    // energy balance and exact Gate-G2 lossless conservation (`lossless == true` is a strict no-op).
    let mut v_now = 0.0_f64;
    for i in 0..SNARE_WIRE_POINTS {
        let w_res_new = asm
            .resonant
            .bank
            .current_port_displacement(&asm.wire_accesses[i]);
        sc.w_res_cached[i] = w_res_new;
        let d_new = asm.wire_bed.wire_pos[i] - w_res_new - asm.wire_bed.clearance_m[i];
        if d_new > 0.0 {
            let p = asm.wire_bed.exponent_p[i];
            v_now += (asm.wire_bed.stiffness_k[i] / (p + 1.0)) * d_new.powf(p + 1.0);
        }
    }
    sc.w_res_valid = true;
    let rsav_diss = relax_contact_rsav(
        &mut asm.wire_bed.r_sav,
        v_now,
        asm.wire_bed.shift_c0,
        0.5 * diss_j + extra_upward_budget_j.max(0.0),
        lossless,
    );
    diss_j + rsav_diss
}

fn step_wire_coils_and_dissipation(
    asm: &mut SnareAssembly,
    sc: &mut SnareStepScratch,
    params: &SnarePhysicalParams,
    sr: f64,
) -> (f64, f64) {
    let coil_diss = asm.wire_coil_bank.step_exact_simd_with_dissipation(None);
    let sr_scale = (48_000.0 / sr).sqrt();
    // Inhomogeneous passive brass end-plate / adjacent-strand momentum sharing across the 12
    // snare wires (`0.08..0.16 rad` at 48 kHz -> inharmonic eigenfrequencies 450–1,150 Hz, strictly
    // below the 1.6–2.5 kHz snare crack band while breaking synchronous 210 Hz pulse-train combs
    // and conserving exact `||p||^2`).
    let mut pw_arr = [0.0_f64; SNARE_WIRE_POINTS];
    for i in 0..SNARE_WIRE_POINTS {
        pw_arr[i] = asm.wire_bed.wire_mass_kg[i].sqrt() * asm.wire_bed.wire_vel[i];
    }
    let sr_lin = 48_000.0 / sr;
    for i in 0..SNARE_WIRE_POINTS {
        let j = (i + 1) % SNARE_WIRE_POINTS;
        let frac = ((i as f64 + 0.5) * 0.618_033_988).fract();
        let plate_ang = ((0.08 + 0.08 * frac) * sr_lin).clamp(0.0, 0.25);
        let (sp_s, sp_c) = plate_ang.sin_cos();
        let (a, b) = DiracJunction::givens_2way(sp_c, sp_s, pw_arr[i], pw_arr[j]);
        pw_arr[i] = a;
        pw_arr[j] = b;
    }
    // Contiguous-SIMD broadband orthogonal subspace Givens wave-port per snare strand:
    // couples each wire's impact momentum instantaneously and symmetrically across its full
    // 560 Hz - 16.5 kHz helical steel coil slice (`||u_i||_2 == 1` over active modes -> exact
    // Gate-G2/G3 conservation with zero sequential bias and zero non-contiguous scalar bottleneck).
    let ang_wire = (params.snare_coil_couple_angle * sr_scale).clamp(0.0, std::f64::consts::FRAC_PI_4);
    let (sw_s, sw_c) = ang_wire.sin_cos();
    let level = asm.wire_coil_bank.simd_level();
    let mut wire_drive_tap = 0.0_f64;
    for i in 0..SNARE_WIRE_POINTS {
        let sqrt_m = asm.wire_bed.wire_mass_kg[i].sqrt();
        let mut pw = pw_arr[i];
        wire_drive_tap += if i % 2 == 0 { pw } else { -pw };
        if asm.wire_strand_active[i] {
            let s0 = asm.wire_block_offsets[i];
            let s1 = asm.wire_block_offsets[i + 1];
            let u_slice = &asm.wire_subspace_u[s0..s1];
            let p_slice = &mut asm.wire_coil_bank.p[s0..s1];
            let v_sub = simd::dot_f64(level, u_slice, p_slice);
            let (pw_next, v_next) = DiracJunction::givens_2way(sw_c, sw_s, pw, v_sub);
            let dv = v_next - v_sub;
            if dv != 0.0 {
                simd::axpy_f64(level, dv, u_slice, p_slice);
            }
            pw = pw_next;
        }
        asm.wire_bed.wire_vel[i] = pw / sqrt_m;
    }
    sc.dirac_counters.dirac_junction_solves += (2 * SNARE_WIRE_POINTS) as u64;
    (coil_diss, wire_drive_tap)
}

fn mix_stereo_radiation(
    asm: &mut SnareAssembly,
    params: &SnarePhysicalParams,
    shell_rad: f64,
    vent_accel: f64,
    fdn_l: f64,
    fdn_r: f64,
) -> (f64, f64) {
    let rad_batter = asm.batter.radiate_pressure();
    let rad_resonant = asm.resonant.radiate_pressure();
    let rad_wire_v = simd::dot_f64(
        asm.wire_coil_bank.simd_level(),
        &asm.wire_rad_w,
        &asm.wire_coil_bank.p,
    );
    let rad_wire = asm.wire_rad_b0 * (rad_wire_v - asm.wire_rad_prev_v)
        + asm.wire_rad_a1 * asm.wire_rad_prev_p;
    asm.wire_rad_prev_v = rad_wire_v;
    asm.wire_rad_prev_p = rad_wire;
    // Physical monopole acoustic radiation pressure p_rad = -(rho_0 / 4*pi*r) * dU/dt from 8mm shell vent
    // (`u_h_mid = u_h0 - h*y_h*p_cav_mid`, so outward air-puff acceleration is `-vent_accel`; 62 Hz
    // viscous jet inertia LP captures authentic 25-80 Hz Helmholtz chest puff with zero DC).
    let rad_vent = -vent_accel * 1.55e-3;
    // Close concert mic blend: direct top batter head + shell-diffracted bottom head + maple shell + vent.
    let body = (BODY_BATTER_WEIGHT * rad_batter + BODY_RESONANT_WEIGHT * rad_resonant)
        + BODY_SHELL_WEIGHT * shell_rad
        + rad_vent;
    let wire = params.snare_coil_rad_gain * rad_wire * WIRE_RAD_WEIGHT;
    let dry_l = DRY_RAD_SCALE * (body + 1.015 * wire);
    let dry_r = DRY_RAD_SCALE * (body + 0.985 * wire);
    // Note: when body_mic_distance == 0.0, SubspaceFdnCoupler outputs (0.0, 0.0) identically!
    (dry_l + fdn_l, dry_r + fdn_r)
}

/// Computes exact stored total Hamiltonian across every snare drum subsystem.
pub(crate) fn compute_snare_energy_ledger(
    asm: &SnareAssembly,
    last_dissipated_j: f64,
) -> EnergyLedger {
    let (batter_lin, batter_sav) = asm.batter.energy_parts_j();
    let (res_lin, _) = asm.resonant.energy_parts_j();
    let shell_lin = asm.shell_wall.energy_j();
    let wire_coil_lin = asm.wire_coil_bank.hamiltonian_energy_j();

    let v_plates = asm.batter.bank.current_port_displacement(&asm.batter.area_acc)
        + asm
            .resonant
            .bank
            .current_port_displacement(&asm.resonant.area_acc)
        + asm
            .shell_wall
            .bank
            .current_port_displacement(&asm.shell_wall.area_acc);
    let cavity_lin = asm.cavity.energy_j(v_plates);

    let (stick_kin, stick_sav) = asm.stick.energy_parts_j();
    let bed_sav = 0.5 * asm.wire_bed.r_sav * asm.wire_bed.r_sav;
    let bed_wire_lin = (asm.wire_bed.hamiltonian_energy_j() - bed_sav).max(0.0);

    EnergyLedger {
        linear_j: batter_lin + res_lin + shell_lin + wire_coil_lin + cavity_lin + stick_kin
            + bed_wire_lin,
        nonlinear_j: batter_sav + stick_sav + bed_sav,
        wave_j: asm.hall.energy_j(),
        dissipated_j: last_dissipated_j.max(0.0),
        external_work_j: 0.0,
    }
}
