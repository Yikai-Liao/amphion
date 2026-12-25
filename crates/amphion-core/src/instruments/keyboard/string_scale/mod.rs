//! 88-key trichord/bichord/monochord scale, Railsback tuning, sympathetic harp,
//! longitudinal precursors, and hammer/damper physical kinematics.

mod kinematics;

use super::piano_spec::{
    ACTION_SAMPLES, LONG_MODES, MAX_PARTIALS, NUM_KEYS, PianoPhysicalSpec, SB_MODES, SYMP_OSC,
};
use super::soundboard_fem::SoundboardModel;
use crate::phs::exciter::CROWN_QUAD_PTS;
use crate::phs::{ModalBank, ModalBankSpec, ModalDiscretization};
pub use kinematics::build_hammer_shank_matrix;
use kinematics::{
    KeyGeometry, KeyKinematics, build_action_pulse, compute_key_geometry, compute_key_kinematics,
    compute_polarizations, populate_partials, rebuild_contact_compliance,
};

/// Precomputed per-key physical string, hammer, damper, longitudinal, and bridge parameters.
#[derive(Clone, Debug)]
pub struct KeyScale {
    /// Speaking string length (`m`).
    pub length_m: f64,
    /// Single-string modal mass `0.5 * mu * L` (`kg`).
    pub m_single_kg: f64,
    /// Square root of `m_single_kg`.
    pub sqrt_m_single: f64,
    /// Kirchhoff-Carrier SAV scaling `sqrt(EA * L)`.
    pub sav_sqrt_eal: f64,
    /// Per-sample SAV passive decay factor `exp(-2 * b1_air * dt)`.
    pub sav_loss_decay: f64,
    /// Base air-damping rate `b1_air` (`s^-1`).
    pub b1_air: f64,
    /// Number of polarization/unison modal slots (`2` for monochord, `3` for bi/trichord).
    pub n_slots: usize,
    /// Number of physical strings (`1`, `2`, or `3`).
    pub n_physical_strings: usize,
    /// Hammer head effective mass (`kg`).
    pub hammer_head_kg: f64,
    /// Hammer shank effective mass (`kg`).
    pub hammer_shank_kg: f64,
    /// Hammer shank bending stiffness (`N / m`).
    pub shank_k_n_m: f64,
    /// Hammer shank viscous damping (`N*s / m`).
    pub shank_c_ns_m: f64,
    /// Reference wool-felt force at `felt_u_ref_m` (`N`).
    pub felt_f_ref_n: f64,
    /// Reference wool-felt compression (`m`).
    pub felt_u_ref_m: f64,
    /// Wool-felt power-law exponent `p`.
    pub felt_p: f64,
    /// Whether this key has a felt damper (`ki <= last_damped_key`).
    pub has_damper: bool,
    /// Nonlinear damper felt stiffness `K_d`.
    pub damper_k: f64,
    /// Nonlinear damper power exponent `alpha`.
    pub damper_alpha: f64,
    /// Nonlinear damper viscous dissipation scale `C_d`.
    pub damper_c: f64,
    /// Static damper preload compression (`m`).
    pub damper_preload_m: f64,
    /// Keybed wood action impulse gain (`N`).
    pub action_wood_gain: f64,
    /// Zero-mean keybed action knock waveform.
    pub action_pulse: [f64; ACTION_SAMPLES],
    /// Active keybed action pulse length in samples.
    pub action_len: usize,
    /// Active partial count below Nyquist / `max_part_freq_hz`.
    pub n_partials: usize,
    /// String inharmonicity coefficient `B`.
    pub inharm_b: f64,
    /// Vertical polarization weights across slots (`sum_m pol_gamma[m]^2 == n_slots`).
    pub pol_gamma: [f64; 3],
    /// Orthogonal horizontal polarization weights across slots (`sum_m pol_horiz[m]^2 == 1`).
    pub pol_horiz: [f64; 3],
    /// Whether horizontal bridge rocking polarization is active for this key.
    pub has_horiz_pol: bool,
    /// Nominal hammer strike mask across slots.
    pub base_strike_profile: [f64; 3],
    /// Unison slot frequency multipliers `[det_0, det_1, det_2]`.
    pub det_mult: [f64; 3],
    /// Positive quadrature weights across the 7-point curved wool crown.
    pub crown_weights: [f64; CROWN_QUAD_PTS],
    /// Parabolic crown profile gap offsets (`m`).
    pub crown_profile_m: [f64; CROWN_QUAD_PTS],
    /// Mode shapes `phi_k(x_q)` at the 7 crown quadrature points.
    pub part_shape_hq: [[f64; MAX_PARTIALS]; CROWN_QUAD_PTS],
    /// Dissipative `7x7` string contact compliance matrix at `sub_dt`.
    pub contact_comp_g: [[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
    /// Lossless `7x7` string contact compliance matrix at `sub_dt`.
    pub contact_comp_g_lossless: [[f64; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
    /// Dissipative 2-DOF hammer-shank free transition matrix and force compliances.
    pub hs_dissip: HammerShankStepMatrix,
    /// Lossless 2-DOF hammer-shank free transition matrix and force compliances.
    pub hs_lossless: HammerShankStepMatrix,
    /// Dissipative contact midpoint denominator inverse `1 / (2 + 0.5*sub_dt^2*w^2 + 2*sub_dt*sig)`.
    pub contact_part_inv_d: [f64; MAX_PARTIALS],
    /// Lossless contact midpoint denominator inverse `1 / (2 + 0.5*sub_dt^2*w^2)`.
    pub contact_part_inv_d_lossless: [f64; MAX_PARTIALS],
    /// Partial frequencies (`Hz`).
    pub part_freqs_hz: [f64; MAX_PARTIALS],
    /// Partial angular frequencies `omega_k` (`rad / s`).
    pub part_omega0: [f64; MAX_PARTIALS],
    /// Partial total amplitude decay rates `sigma_k` (`s^-1`).
    pub part_sigma: [f64; MAX_PARTIALS],
    /// Mass-normalized damper displacement projection `phi_d / (w * sqrt(m))`.
    pub damper_disp_proj: [f64; MAX_PARTIALS],
    /// Mass-normalized damper velocity projection `phi_d / sqrt(m)`.
    pub damper_vel_norm: [f64; MAX_PARTIALS],
    /// Cumulative inverse effective damper inertia `sum_{k<n} phi_d^2 / m`.
    pub damper_inv_m_cum: [f64; MAX_PARTIALS + 1],
    /// Mass-normalized bridge coupling `g_bk / sqrt(m)`.
    pub bridge_phi_norm: [f64; MAX_PARTIALS],
    /// Cumulative vertical bridge inverse inertia `n_slots * sum g_bk^2 / m`.
    pub bridge_inv_m_cum: [f64; MAX_PARTIALS + 1],
    /// Cumulative horizontal bridge inverse inertia `sum g_bk^2 / m`.
    pub bridge_inv_m_horiz_cum: [f64; MAX_PARTIALS + 1],
    /// Core soundboard vertical inverse effective mass at this key's bridge point.
    pub bridge_sb_inv_mass: f64,
    /// Core soundboard horizontal inverse effective mass at this key's bridge point.
    pub bridge_sb_horiz_inv_mass: f64,
    /// Mass-normalized bridge-pin microslip coupling `g_pin_k / sqrt(m)`.
    pub pin_phi_norm: [f64; MAX_PARTIALS],
    /// Cumulative bridge-pin inverse inertia `n_slots * sum g_pin_k^2 / m`.
    pub pin_inv_m_cum: [f64; MAX_PARTIALS + 1],
    /// Bridge-pin microslip dissipation rate (`s^-1`).
    pub pin_dissipation_rate: f64,
    /// Geometric slope factor `k * pi / (n_phys * L)`.
    pub slope_k: [f64; MAX_PARTIALS],
    /// Longitudinal-transverse coupling prefactor.
    pub long_tl_base: f64,
    /// Longitudinal mode fundamental frequency (`Hz`).
    pub long_f1_hz: f64,
    /// Longitudinal-to-bridge coupling gains `[LONG_MODES]`.
    pub long_bridge_kappa: [f64; LONG_MODES],
    /// Core soundboard vertical mode shapes `[SB_MODES]`.
    pub sb_coupling: [f64; SB_MODES],
    /// Core soundboard horizontal rocking mode shapes `[SB_MODES]`.
    pub sb_coupling_h: [f64; SB_MODES],
}

/// Precomputed 2-DOF hammer-shank trapezoidal step matrix and head force sensitivities.
#[derive(Clone, Copy, Debug, Default)]
pub struct HammerShankStepMatrix {
    /// Free state-transition `4x4` matrix on `[head_u, head_v, shank_u, shank_v]`.
    pub mat: [[f64; 4]; 4],
    /// Head displacement sensitivity to crown contact force (`m / N`).
    pub c_uh: f64,
    /// Head velocity sensitivity to crown contact force (`(m/s) / N`).
    pub c_vh: f64,
    /// Shank displacement sensitivity to crown contact force (`m / N`).
    pub c_us: f64,
    /// Shank velocity sensitivity to crown contact force (`(m/s) / N`).
    pub c_vs: f64,
}

/// 352-oscillator sympathetic and duplex harp built on an `ExactZoh` [`ModalBank`].
#[derive(Clone, Debug)]
pub struct SympatheticHarp {
    /// 352 sympathetic/duplex oscillators stepped via `ModalBank::step_exact_simd`.
    pub bank: ModalBank,
    /// Owning key index (`0..88`) for each oscillator.
    pub key: [usize; SYMP_OSC],
    /// Resonant soundboard window start index (`m0`).
    pub m0: [usize; SYMP_OSC],
    /// Resonant soundboard window end index (`m1`).
    pub m1: [usize; SYMP_OSC],
    /// Soundboard inverse effective mass summed over `[m0..m1]`.
    pub sb_inv_mass: [f64; SYMP_OSC],
    /// Open duplex coupling gain.
    pub open_gain: [f64; SYMP_OSC],
    /// Residual damped coupling gain.
    pub damped_gain: [f64; SYMP_OSC],
    /// Full sustain-pedal coupling gain.
    pub pedal_gain: [f64; SYMP_OSC],
}

struct SympHarpAccum {
    freqs: Vec<f64>,
    sigmas: Vec<f64>,
    key: [usize; SYMP_OSC],
    m0: [usize; SYMP_OSC],
    m1: [usize; SYMP_OSC],
    sb_inv_mass: [f64; SYMP_OSC],
    open_gain: [f64; SYMP_OSC],
    damped_gain: [f64; SYMP_OSC],
    pedal_gain: [f64; SYMP_OSC],
}

impl SympHarpAccum {
    fn new() -> Self {
        Self {
            freqs: vec![0.0; SYMP_OSC],
            sigmas: vec![0.0; SYMP_OSC],
            key: [0; SYMP_OSC],
            m0: [0; SYMP_OSC],
            m1: [0; SYMP_OSC],
            sb_inv_mass: [0.0; SYMP_OSC],
            open_gain: [0.0; SYMP_OSC],
            damped_gain: [0.0; SYMP_OSC],
            pedal_gain: [0.0; SYMP_OSC],
        }
    }

    fn fill_key(
        &mut self,
        ki: usize,
        g: &KeyGeometry,
        spec: &PianoPhysicalSpec,
        sb: &SoundboardModel,
        sr: f64,
    ) {
        let kt = ki as f64 / 87.0;
        let mults = [
            0.99952,
            1.00054,
            2.0 * (1.0 + 4.0 * g.inharm_b).sqrt(),
            3.0 * (1.0 + 9.0 * g.inharm_b).sqrt(),
        ];
        let weights = [0.72, 0.72, 0.56, 0.44];
        for h in 0..4 {
            let oi = ki * 4 + h;
            let fh = (g.f0_target * mults[h]).clamp(27.5, 0.43 * sr);
            self.freqs[oi] = fh;
            self.sigmas[oi] = g.b1_air + 0.85 + 1.85 * kt + 0.25 * h as f64;
            self.key[oi] = ki;
            let center = sb.freqs_hz.partition_point(|&fm| fm < fh).min(SB_MODES - 1);
            let m0 = center.saturating_sub(24).min(SB_MODES.saturating_sub(48));
            let m1 = (m0 + 48).min(SB_MODES);
            self.m0[oi] = m0;
            self.m1[oi] = m1;
            self.sb_inv_mass[oi] = sb.key_phi[ki][m0..m1].iter().map(|v| v * v).sum();
            let w = weights[h];
            if ki > spec.dampers.last_damped_key {
                self.open_gain[oi] = w * spec.dampers.symp_pedal_full_gain;
                self.damped_gain[oi] = w * spec.dampers.symp_pedal_full_gain;
                self.pedal_gain[oi] = w * spec.dampers.symp_pedal_full_gain;
            } else {
                self.open_gain[oi] = w * spec.dampers.symp_duplex_open_gain;
                self.damped_gain[oi] = w * spec.dampers.symp_damped_residual_gain;
                self.pedal_gain[oi] = w * spec.dampers.symp_pedal_full_gain;
            }
        }
    }

    fn finish(self, sr: f64) -> Result<SympatheticHarp, &'static str> {
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: self.freqs,
                sigma_s_inv: self.sigmas,
                inv_mass: vec![1.0; SYMP_OSC],
                discretization: ModalDiscretization::ExactZoh,
                nonlinear: None,
            },
            sr,
        )?;
        Ok(SympatheticHarp {
            bank,
            key: self.key,
            m0: self.m0,
            m1: self.m1,
            sb_inv_mass: self.sb_inv_mass,
            open_gain: self.open_gain,
            damped_gain: self.damped_gain,
            pedal_gain: self.pedal_gain,
        })
    }
}

/// Builds all 88 [`KeyScale`] entries and the 352-oscillator [`SympatheticHarp`].
pub fn build_keyboard_scale(
    spec: &PianoPhysicalSpec,
    sb: &SoundboardModel,
    sr: f64,
) -> Result<(Vec<KeyScale>, SympatheticHarp), &'static str> {
    let mut scales = Vec::with_capacity(NUM_KEYS);
    let mut symp = SympHarpAccum::new();
    for ki in 0..NUM_KEYS {
        let geom = compute_key_geometry(ki, spec);
        scales.push(build_single_key_scale(ki, &geom, spec, sb, sr));
        symp.fill_key(ki, &geom, spec, sb, sr);
    }
    Ok((scales, symp.finish(sr)?))
}

impl KeyScale {
    /// Re-discretizes sample-rate-dependent contact, SAV, and action tables at `sr`.
    pub fn rediscretize(&mut self, ki: usize, spec: &PianoPhysicalSpec, sr: f64) {
        let dt = 1.0 / sr;
        let kt = ki as f64 / 87.0;
        self.sav_loss_decay = (-2.0 * self.b1_air * dt).exp();
        let (pulse, action_len) = build_action_pulse(kt, spec, sr);
        self.action_pulse = pulse;
        self.action_len = action_len;
        let sub_dt = dt / spec.solver.hammer_substeps.max(2) as f64;
        self.hs_dissip = build_hammer_shank_matrix(
            self.hammer_head_kg,
            self.hammer_shank_kg,
            self.shank_k_n_m,
            self.shank_c_ns_m,
            sub_dt,
        );
        self.hs_lossless = build_hammer_shank_matrix(
            self.hammer_head_kg,
            self.hammer_shank_kg,
            self.shank_k_n_m,
            0.0,
            sub_dt,
        );
        rebuild_contact_compliance(self, sub_dt);
    }
}

fn build_single_key_scale(
    ki: usize,
    g: &KeyGeometry,
    spec: &PianoPhysicalSpec,
    sb: &SoundboardModel,
    sr: f64,
) -> KeyScale {
    let dt = 1.0 / sr;
    let sub_dt = dt / spec.solver.hammer_substeps.max(2) as f64;
    let kin = compute_key_kinematics(ki, g, spec, sr);
    let mut sc = init_key_scale_skeleton(ki, g, spec, sb, dt);
    apply_kinematics_to_scale(&mut sc, &kin, sub_dt);
    populate_partials(&mut sc, ki as f64 / 87.0, g, spec, sr, &kin.crown_u);
    rebuild_contact_compliance(&mut sc, sub_dt);
    sc
}

fn init_key_scale_skeleton(
    ki: usize,
    g: &KeyGeometry,
    spec: &PianoPhysicalSpec,
    sb: &SoundboardModel,
    dt: f64,
) -> KeyScale {
    let sb_coupling = sb.key_phi[ki];
    let sb_coupling_h = sb.key_phi_h[ki];
    let bridge_sb_inv_mass: f64 = sb_coupling.iter().map(|v| v * v).sum();
    let bridge_sb_horiz_inv_mass: f64 = sb_coupling_h.iter().map(|v| v * v).sum();
    let (pol_gamma, base_strike_profile, pol_horiz, has_horiz_pol) =
        compute_polarizations(g.n_physical, g.n_slots, bridge_sb_horiz_inv_mass);
    let zero_hs = HammerShankStepMatrix::default();
    KeyScale {
        length_m: g.length_m,
        m_single_kg: g.m_single_kg,
        sqrt_m_single: g.m_single_kg.sqrt(),
        sav_sqrt_eal: (g.ea_core_n * g.length_m).sqrt(),
        sav_loss_decay: (-2.0 * g.b1_air * dt).exp(),
        b1_air: g.b1_air,
        n_slots: g.n_slots,
        n_physical_strings: g.n_physical,
        hammer_head_kg: 0.0,
        hammer_shank_kg: 0.0,
        shank_k_n_m: 0.0,
        shank_c_ns_m: 0.0,
        felt_f_ref_n: 0.0,
        felt_u_ref_m: 0.0,
        felt_p: 0.0,
        has_damper: ki <= spec.dampers.last_damped_key,
        damper_k: 0.0,
        damper_alpha: 0.0,
        damper_c: 0.0,
        damper_preload_m: 0.0,
        action_wood_gain: 0.0,
        action_pulse: [0.0; ACTION_SAMPLES],
        action_len: 0,
        n_partials: 0,
        inharm_b: g.inharm_b,
        pol_gamma,
        pol_horiz,
        has_horiz_pol,
        base_strike_profile,
        det_mult: g.det_mult,
        crown_weights: [0.0; CROWN_QUAD_PTS],
        crown_profile_m: [0.0; CROWN_QUAD_PTS],
        part_shape_hq: [[0.0; MAX_PARTIALS]; CROWN_QUAD_PTS],
        contact_comp_g: [[0.0; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
        contact_comp_g_lossless: [[0.0; CROWN_QUAD_PTS]; CROWN_QUAD_PTS],
        hs_dissip: zero_hs,
        hs_lossless: zero_hs,
        contact_part_inv_d: [0.0; MAX_PARTIALS],
        contact_part_inv_d_lossless: [0.0; MAX_PARTIALS],
        part_freqs_hz: [0.0; MAX_PARTIALS],
        part_omega0: [0.0; MAX_PARTIALS],
        part_sigma: [0.0; MAX_PARTIALS],
        damper_disp_proj: [0.0; MAX_PARTIALS],
        damper_vel_norm: [0.0; MAX_PARTIALS],
        damper_inv_m_cum: [0.0; MAX_PARTIALS + 1],
        bridge_phi_norm: [0.0; MAX_PARTIALS],
        bridge_inv_m_cum: [0.0; MAX_PARTIALS + 1],
        bridge_inv_m_horiz_cum: [0.0; MAX_PARTIALS + 1],
        bridge_sb_inv_mass,
        bridge_sb_horiz_inv_mass,
        pin_phi_norm: [0.0; MAX_PARTIALS],
        pin_inv_m_cum: [0.0; MAX_PARTIALS + 1],
        pin_dissipation_rate: spec.strings.pin_microslip_dissipation_s,
        slope_k: [0.0; MAX_PARTIALS],
        long_tl_base: 0.0,
        long_f1_hz: 0.0,
        long_bridge_kappa: [0.0; LONG_MODES],
        sb_coupling,
        sb_coupling_h,
    }
}

fn apply_kinematics_to_scale(sc: &mut KeyScale, kin: &KeyKinematics, sub_dt: f64) {
    sc.hammer_head_kg = kin.hammer_head_kg;
    sc.hammer_shank_kg = kin.hammer_shank_kg;
    sc.shank_k_n_m = kin.shank_k_n_m;
    sc.shank_c_ns_m = kin.shank_c_ns_m;
    sc.felt_f_ref_n = kin.felt_f_ref_n;
    sc.felt_u_ref_m = kin.felt_u_ref_m;
    sc.felt_p = kin.felt_p;
    sc.damper_k = kin.damper_k;
    sc.damper_alpha = kin.damper_alpha;
    sc.damper_c = kin.damper_c;
    sc.damper_preload_m = kin.damper_preload_m;
    sc.action_wood_gain = kin.action_wood_gain;
    sc.action_pulse = kin.action_pulse;
    sc.action_len = kin.action_len;
    sc.crown_weights = kin.crown_weights;
    sc.crown_profile_m = kin.crown_profile_m;
    sc.long_tl_base = kin.long_tl_base;
    sc.long_f1_hz = kin.long_f1_hz;
    sc.long_bridge_kappa = kin.long_bridge_kappa;
    sc.hs_dissip = build_hammer_shank_matrix(
        kin.hammer_head_kg,
        kin.hammer_shank_kg,
        kin.shank_k_n_m,
        kin.shank_c_ns_m,
        sub_dt,
    );
    sc.hs_lossless = build_hammer_shank_matrix(
        kin.hammer_head_kg,
        kin.hammer_shank_kg,
        kin.shank_k_n_m,
        0.0,
        sub_dt,
    );
}
