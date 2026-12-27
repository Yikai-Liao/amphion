//! Unified simultaneous `PLIM-SAV-PH` midpoint step and energy ledger for [`super::SnareDrum`].

use super::assembly::{
    CAVITY_MODES, HALL_FDN_CHANNELS, SNARE_WIRE_POINTS, SnareAssembly, WIRE_COIL_MODES,
};
use super::schur::solve_simultaneous_ports;
use super::spec::SnarePhysicalParams;
use crate::math::simd;
use crate::phs::{
    DiracJunction, EnergyLedger, MAX_SCHUR_PORTS, ModalBank, ModalNonlinearity, PassiveSubsystem,
    PrimitiveUsageCounters, SchurPortWorkspace,
};

const IDENTITY_16: [usize; HALL_FDN_CHANNELS] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Scratch workspace owned by [`super::SnareDrum`] so stepping allocates zero bytes.
#[derive(Clone, Debug)]
pub(crate) struct SnareStepScratch {
    pub ws: SchurPortWorkspace,
    pub g_berger: Box<[f64]>,
    pub dirac_counters: PrimitiveUsageCounters,
    pub prev_u_h: f64,
    pub vent_lp: f64,
    pub rad_hp_in: [f64; 2],
    pub rad_hp_out: [f64; 2],
    pub air_lp: [f64; 2],
    pub air_lp2: [f64; 2],
}

impl SnareStepScratch {
    pub fn new(batter_padded_len: usize) -> Self {
        Self {
            ws: SchurPortWorkspace::new(MAX_SCHUR_PORTS),
            g_berger: vec![0.0_f64; batter_padded_len].into_boxed_slice(),
            dirac_counters: PrimitiveUsageCounters::default(),
            prev_u_h: 0.0,
            vent_lp: 0.0,
            rad_hp_in: [0.0; 2],
            rad_hp_out: [0.0; 2],
            air_lp: [0.0; 2],
            air_lp2: [0.0; 2],
        }
    }
}

pub(crate) struct WirePred {
    pub v_w0: [f64; SNARE_WIRE_POINTS],
    pub y_w: [f64; SNARE_WIRE_POINTS],
    pub delta: [f64; SNARE_WIRE_POINTS],
    pub g: [f64; SNARE_WIRE_POINTS],
    pub r_hc: [f64; SNARE_WIRE_POINTS],
    pub active: [bool; SNARE_WIRE_POINTS],
}

pub(crate) struct StickPred {
    pub delta: f64,
    pub g: f64,
    pub r_hc: f64,
    pub active: bool,
}

/// Advances [`SnareAssembly`] by one exact `PLIM-SAV-PH` frame and returns `(out_l, out_r, diss_j)`.
pub(crate) fn step_snare_frame(
    asm: &mut SnareAssembly,
    sc: &mut SnareStepScratch,
    params: &SnarePhysicalParams,
    strike_slot: usize,
    sr: f64,
    lossless: bool,
) -> (f64, f64, f64) {
    let dt = 1.0 / sr;
    let h = 0.5 * dt;

    let v_b_n = asm.batter_bank.current_port_displacement(&asm.batter_area_acc);
    let v_r_n = asm.resonant_bank.current_port_displacement(&asm.resonant_area_acc);
    let p_cav_n = asm.cavity_port.k_air * (asm.cavity_port.q_h - (v_b_n + v_r_n));
    let w_stick_n = asm
        .batter_bank
        .current_port_displacement(&asm.strike_accesses[strike_slot]);
    let mut w_res_n = [0.0_f64; SNARE_WIRE_POINTS];
    for i in 0..SNARE_WIRE_POINTS {
        w_res_n[i] = asm.resonant_bank.current_port_displacement(&asm.wire_accesses[i]);
    }
    let r_berger_n = copy_berger_gradient(&mut asm.batter_bank, &mut sc.g_berger);

    asm.batter_bank.predict_midpoint_simd(dt);
    asm.resonant_bank.predict_midpoint_simd(dt);

    let r_h_eff = if lossless { 0.0 } else { asm.cavity_port.r_h };
    let d_h = 1.0 + h * (r_h_eff / asm.cavity_port.mass_h);
    let y_h = 1.0 / (asm.cavity_port.mass_h * d_h);
    let u_h0 = asm.cavity_port.p_h * y_h;

    let mut stick_p = predict_stick(asm, strike_slot, w_stick_n, h, lossless);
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

    apply_modal_and_cavity_updates(
        asm,
        sc,
        strike_slot,
        p_cav_mid,
        r_berger_n,
        r_berger_mid,
        u_h0,
        y_h,
        &stick_p,
        f_stick,
        &wire_p,
        &f_wires,
        dt,
    );
    apply_exciter_updates(asm, strike_slot, &stick_p, f_stick, &wire_p, &f_wires, dt, lossless);

    let modal_diss = asm.batter_bank.midpoint_dissipation_j(dt)
        + asm.resonant_bank.midpoint_dissipation_j(dt);
    if !lossless {
        asm.batter_bank.apply_rsav_relaxation(0.5 * modal_diss);
    }

    let u_h_mid = u_h0 - h * y_h * p_cav_mid;
    let raw_vent_accel = (u_h_mid - sc.prev_u_h) * sr;
    sc.prev_u_h = u_h_mid;
    // Physical 12mm shell-vent radiation inertia cutoff (~900 Hz) eliminates raw 1-sample
    // finite-difference spikes while preserving full cylindrical air-vent thump.
    let vent_a = (1.0 - (-std::f64::consts::TAU * 900.0 / sr).exp()).clamp(0.02, 1.0);
    sc.vent_lp += vent_a * (raw_vent_accel - sc.vent_lp);

    step_cavity_and_wire_banks(asm, sc, params, sr);
    let (fdn_l, fdn_r) = step_hall_fdn_exchange(asm);
    let (raw_l, raw_r) = mix_stereo_radiation(asm, params, sc.vent_lp, fdn_l, fdn_r);
    // Physical open-baffle far-field acoustic radiation transfer H_rad(s) = s / (s + w_rad)
    // (f_rad = 148 Hz for 14" open snare shell) cascaded with 2nd-order stage air-absorption (7.8 kHz).
    let hp_a = (-std::f64::consts::TAU * 148.0 / sr).exp();
    let hp_l = hp_a * (sc.rad_hp_out[0] + raw_l - sc.rad_hp_in[0]);
    let hp_r = hp_a * (sc.rad_hp_out[1] + raw_r - sc.rad_hp_in[1]);
    sc.rad_hp_in = [raw_l, raw_r];
    sc.rad_hp_out = [hp_l, hp_r];
    let lp_a = (1.0 - (-std::f64::consts::TAU * 9_500.0 / sr).exp()).clamp(0.05, 1.0);
    sc.air_lp[0] += lp_a * (hp_l - sc.air_lp[0]);
    sc.air_lp[1] += lp_a * (hp_r - sc.air_lp[1]);
    sc.air_lp2[0] += lp_a * (sc.air_lp[0] - sc.air_lp2[0]);
    sc.air_lp2[1] += lp_a * (sc.air_lp[1] - sc.air_lp2[1]);
    (sc.air_lp2[0], sc.air_lp2[1], modal_diss)
}

fn copy_berger_gradient(bank: &mut ModalBank, out: &mut [f64]) -> f64 {
    if let Some((_, g, r_sav)) = bank.eval_sav_gradient() {
        let n = out.len().min(g.len());
        out[..n].copy_from_slice(&g[..n]);
        r_sav
    } else {
        out.fill(0.0);
        0.0
    }
}

fn predict_stick(
    asm: &SnareAssembly,
    strike_slot: usize,
    w_stick_n: f64,
    h: f64,
    lossless: bool,
) -> StickPred {
    let v_s0 = asm
        .batter_bank
        .gather_port_velocity(&asm.strike_accesses[strike_slot]);
    let delta = (asm.stick.pos_m + h * asm.stick.vel_m_s) - (w_stick_n + h * v_s0);
    if !asm.stick.active || delta <= 0.0 {
        return StickPred {
            delta,
            g: 0.0,
            r_hc: 0.0,
            active: false,
        };
    }
    let v_p = asm.stick.potential(delta);
    let dv = asm.stick.stiffness_k * delta.powf(asm.stick.exponent_p);
    let g = dv / (2.0 * (v_p + asm.stick.shift_c0)).sqrt();
    let r_hc = if lossless {
        0.0
    } else {
        asm.stick.damping_eta * dv
    };
    StickPred {
        delta,
        g,
        r_hc,
        active: true,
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
        y_w: [0.0; SNARE_WIRE_POINTS],
        delta: [0.0; SNARE_WIRE_POINTS],
        g: [0.0; SNARE_WIRE_POINTS],
        r_hc: [0.0; SNARE_WIRE_POINTS],
        active: [false; SNARE_WIRE_POINTS],
    };
    let mut v_pot_total = 0.0_f64;
    for i in 0..SNARE_WIRE_POINTS {
        let v_r0 = asm.resonant_bank.gather_port_velocity(&asm.wire_accesses[i]);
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
fn apply_modal_and_cavity_updates(
    asm: &mut SnareAssembly,
    sc: &SnareStepScratch,
    strike_slot: usize,
    p_cav_mid: f64,
    r_berger_n: f64,
    r_berger_mid: f64,
    u_h0: f64,
    y_h: f64,
    stick_p: &StickPred,
    f_stick: f64,
    wire_p: &WirePred,
    f_wires: &[f64; SNARE_WIRE_POINTS],
    dt: f64,
) {
    let h = 0.5 * dt;
    asm.batter_bank
        .scatter_midpoint_simd(&asm.batter_area_acc, p_cav_mid, dt);
    simd::scatter_midpoint_f64(
        asm.batter_bank.simd_level(),
        dt,
        -r_berger_mid,
        &asm.batter_bank.omega_prewarped,
        &asm.batter_bank.inv_mid_denom,
        &sc.g_berger,
        &mut asm.batter_bank.q_mid,
        &mut asm.batter_bank.p_mid,
    );
    if stick_p.active {
        asm.batter_bank
            .scatter_midpoint_simd(&asm.strike_accesses[strike_slot], f_stick, dt);
    }
    if let Some(ModalNonlinearity::QuarticStretching { r_sav, .. }) =
        &mut asm.batter_bank.nonlinear
    {
        *r_sav = 2.0 * r_berger_mid - r_berger_n;
    }
    asm.batter_bank.sav_steps_executed += 1;
    asm.batter_bank.reflect_state_simd();

    asm.resonant_bank
        .scatter_midpoint_simd(&asm.resonant_area_acc, p_cav_mid, dt);
    for i in 0..SNARE_WIRE_POINTS {
        if wire_p.active[i] {
            asm.resonant_bank
                .scatter_midpoint_simd(&asm.wire_accesses[i], f_wires[i], dt);
        }
    }
    asm.resonant_bank.reflect_state_simd();

    let u_h_mid = u_h0 - h * y_h * p_cav_mid;
    asm.cavity_port.p_h = 2.0 * asm.cavity_port.mass_h * u_h_mid - asm.cavity_port.p_h;
    asm.cavity_port.q_h += dt * u_h_mid;
    asm.cavity_port.steps_executed += 1;
}

#[allow(clippy::too_many_arguments)]
fn apply_exciter_updates(
    asm: &mut SnareAssembly,
    strike_slot: usize,
    stick_p: &StickPred,
    f_stick: f64,
    wire_p: &WirePred,
    f_wires: &[f64; SNARE_WIRE_POINTS],
    dt: f64,
    lossless: bool,
) {
    let h = 0.5 * dt;
    asm.stick.steps_executed += 1;
    if asm.stick.active {
        let inv_m = 1.0 / asm.stick.mass_kg;
        if stick_p.active {
            let v_s_mid = asm
                .batter_bank
                .gather_port_velocity(&asm.strike_accesses[strike_slot]);
            let v_h_mid = asm.stick.vel_m_s - h * inv_m * f_stick;
            asm.stick.r_sav += dt * stick_p.g * (v_h_mid - v_s_mid);
        }
        let v_h_new = asm.stick.vel_m_s - dt * inv_m * f_stick;
        asm.stick.pos_m += h * (v_h_new + asm.stick.vel_m_s);
        asm.stick.vel_m_s = v_h_new;
        if !lossless && asm.stick.pos_m < -0.015 && asm.stick.vel_m_s < 0.0 {
            asm.stick.active = false;
            asm.stick.vel_m_s = 0.0;
        }
    }

    asm.wire_bed.steps_executed += 1;
    let mut g_dot_v_bed = 0.0_f64;
    for i in 0..SNARE_WIRE_POINTS {
        let fi = if wire_p.active[i] { f_wires[i] } else { 0.0 };
        let v_mid_w = wire_p.v_w0[i] - h * wire_p.y_w[i] * fi;
        if wire_p.active[i] {
            let v_r_mid = asm.resonant_bank.gather_port_velocity(&asm.wire_accesses[i]);
            g_dot_v_bed += wire_p.g[i] * (v_mid_w - v_r_mid);
        }
        let w_mid_w = asm.wire_bed.wire_pos[i] + h * v_mid_w;
        asm.wire_bed.wire_pos[i] = 2.0 * w_mid_w - asm.wire_bed.wire_pos[i];
        asm.wire_bed.wire_vel[i] = 2.0 * v_mid_w - asm.wire_bed.wire_vel[i];
    }
    asm.wire_bed.r_sav += dt * g_dot_v_bed;
}

fn step_cavity_and_wire_banks(
    asm: &mut SnareAssembly,
    sc: &mut SnareStepScratch,
    params: &SnarePhysicalParams,
    sr: f64,
) {
    asm.cavity_bank.step_exact_simd(None);
    let ang_cav = (params.cavity_cross_mode_couple * (48_000.0 / sr)).clamp(0.0, 0.45);
    let (sc_s, sc_c) = ang_cav.sin_cos();
    for j in 0..CAVITY_MODES {
        let bk = asm.cavity_pair_b[j];
        let rk = asm.cavity_pair_r[j];
        let (pb, pc1) =
            DiracJunction::givens_2way(sc_c, sc_s, asm.batter_bank.p[bk], asm.cavity_bank.p[j]);
        let (pr, pc2) = DiracJunction::givens_2way(sc_c, -sc_s, asm.resonant_bank.p[rk], pc1);
        asm.batter_bank.p[bk] = pb;
        asm.resonant_bank.p[rk] = pr;
        asm.cavity_bank.p[j] = pc2;
    }
    sc.dirac_counters.dirac_junction_solves += CAVITY_MODES as u64;

    asm.wire_coil_bank.step_exact_simd(None);
    let ang_wire = (params.snare_coil_couple_angle * (48_000.0 / sr).sqrt()).clamp(0.0, 0.55);
    let (sw_s, sw_c) = ang_wire.sin_cos();
    for i in 0..SNARE_WIRE_POINTS {
        let sqrt_m = asm.wire_bed.wire_mass_kg[i].sqrt();
        let mut pw = sqrt_m * asm.wire_bed.wire_vel[i];
        // Cyclic coprime starting offset across the 12 snare wires eliminates endpoint bias so
        // every octave of coiled-steel wire modes (1.65..13.0 kHz) receives uniform collision
        // energy without a mid-band dip.
        let modes_per_wire = WIRE_COIL_MODES / SNARE_WIRE_POINTS;
        let start = (i * 7) % modes_per_wire;
        for step_k in 0..modes_per_wire {
            let k_ord = (start + step_k) % modes_per_wire;
            let m_idx = (i + k_ord * SNARE_WIRE_POINTS).min(WIRE_COIL_MODES - 1);
            let (pw_next, pm_next) =
                DiracJunction::givens_2way(sw_c, sw_s, pw, asm.wire_coil_bank.p[m_idx]);
            pw = pw_next;
            asm.wire_coil_bank.p[m_idx] = pm_next;
        }
        // Also couple the 8 tail wire modes (504..512) cleanly across wires 0..8
        if i < (WIRE_COIL_MODES % SNARE_WIRE_POINTS) {
            let m_tail = modes_per_wire * SNARE_WIRE_POINTS + i;
            let (pw_next, pm_next) =
                DiracJunction::givens_2way(sw_c, sw_s, pw, asm.wire_coil_bank.p[m_tail]);
            pw = pw_next;
            asm.wire_coil_bank.p[m_tail] = pm_next;
        }
        asm.wire_bed.wire_vel[i] = pw / sqrt_m;
    }
    sc.dirac_counters.dirac_junction_solves += SNARE_WIRE_POINTS as u64;
}

fn step_hall_fdn_exchange(asm: &mut SnareAssembly) -> (f64, f64) {
    let mut port_p = [0.0_f64; HALL_FDN_CHANNELS];
    for (c, &m) in asm.fdn_batter_modes.iter().enumerate() {
        port_p[c] = asm.batter_bank.p[m];
    }
    for (c, &m) in asm.fdn_resonant_modes.iter().enumerate() {
        port_p[4 + c] = asm.resonant_bank.p[m];
    }
    for (c, &m) in asm.fdn_wire_modes.iter().enumerate() {
        port_p[8 + c] = asm.wire_coil_bank.p[m];
    }
    let (fl, fr) = asm.hall_fdn.step_coupled_modal(&mut port_p, &IDENTITY_16);
    for (c, &m) in asm.fdn_batter_modes.iter().enumerate() {
        asm.batter_bank.p[m] = port_p[c];
    }
    for (c, &m) in asm.fdn_resonant_modes.iter().enumerate() {
        asm.resonant_bank.p[m] = port_p[4 + c];
    }
    for (c, &m) in asm.fdn_wire_modes.iter().enumerate() {
        asm.wire_coil_bank.p[m] = port_p[8 + c];
    }
    (fl, fr)
}

fn mix_stereo_radiation(
    asm: &SnareAssembly,
    params: &SnarePhysicalParams,
    vent_accel: f64,
    fdn_l: f64,
    fdn_r: f64,
) -> (f64, f64) {
    let level = asm.batter_bank.simd_level();
    let rad_batter = simd::dot_f64(level, &asm.batter_rad_w, &asm.batter_bank.p);
    let rad_resonant = simd::dot_f64(level, &asm.resonant_rad_w, &asm.resonant_bank.p);
    let rad_wire = simd::dot_f64(level, &asm.wire_rad_w, &asm.wire_coil_bank.p);
    // Physical monopole acoustic radiation pressure p_rad = (rho_0 / 4*pi*r) * dU/dt from 12mm vent.
    let rad_vent = vent_accel * 0.9e-3;
    let body = 0.56 * (rad_batter - 0.50 * rad_resonant) + rad_vent;
    let wire = params.snare_coil_rad_gain * rad_wire * 0.48;
    let dry_l = 0.028 * (body + 1.015 * wire);
    let dry_r = 0.028 * (body + 0.985 * wire);
    let wet = params.hall_fdn_mix * 1.45;
    (dry_l + wet * fdn_l, dry_r + wet * fdn_r)
}

/// Computes exact stored total Hamiltonian across every snare drum subsystem.
pub(crate) fn compute_snare_energy_ledger(
    asm: &SnareAssembly,
    last_dissipated_j: f64,
) -> EnergyLedger {
    let batter_sav = asm.batter_bank.sav_energy_j();
    let batter_lin = (asm.batter_bank.hamiltonian_energy_j() - batter_sav).max(0.0);
    let res_lin = asm.resonant_bank.hamiltonian_energy_j();
    let cav_modes_lin = asm.cavity_bank.hamiltonian_energy_j();
    let wire_coil_lin = asm.wire_coil_bank.hamiltonian_energy_j();

    let v_plates = asm.batter_bank.current_port_displacement(&asm.batter_area_acc)
        + asm
            .resonant_bank
            .current_port_displacement(&asm.resonant_area_acc);
    let cav_port_e = asm.cavity_port.kinetic_energy_j()
        + asm.cavity_port.coupled_potential_energy_j(v_plates);

    let stick_kin = 0.5 * asm.stick.mass_kg * asm.stick.vel_m_s * asm.stick.vel_m_s;
    let stick_sav = 0.5 * asm.stick.r_sav * asm.stick.r_sav;
    let bed_sav = 0.5 * asm.wire_bed.r_sav * asm.wire_bed.r_sav;
    let bed_wire_lin = (asm.wire_bed.hamiltonian_energy_j() - bed_sav).max(0.0);

    EnergyLedger {
        linear_j: batter_lin
            + res_lin
            + cav_modes_lin
            + wire_coil_lin
            + cav_port_e
            + stick_kin
            + bed_wire_lin,
        nonlinear_j: batter_sav + stick_sav + bed_sav,
        wave_j: asm.hall_fdn.hamiltonian_energy_j(),
        dissipated_j: last_dissipated_j.max(0.0),
        external_work_j: 0.0,
    }
}
