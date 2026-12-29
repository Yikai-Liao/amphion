//! Shared keyboard string scale, stiff multi-choir kinematics, and [`SympatheticHarp`].
//!
//! # Information Hiding & Invariants
//! - **Hides**: Stiff Euler-Bernoulli string partial scaling (`B = pi^3 E d^4 / (64 T L^2)`),
//!   Railsback/equal-temperament layouts, Gram-Schmidt dual-polarization bridge vectors,
//!   7-pt wool-crown contact compliance matrices (struck pianos), quill pluck aperture &
//!   resistive cloth damper projections (plucked keyboards), and `SympatheticHarp` conservative
//!   Cayley coupling.
//! - **Contract**: Keeps struck ([`KeyScale`]) and plucked ([`PluckedKeyScale`]) data strictly
//!   separated with zero cross-instrument dead fields while sharing [`SympatheticHarp`] and
//!   continuum partial builders.

mod kinematics;

use super::piano_spec::{
    ACTION_SAMPLES, LONG_MODES, MAX_PARTIALS, NUM_KEYS, PianoPhysicalSpec, SYMP_OSC,
};
use super::soundboard_fem::SoundboardModel;
use crate::phs::exciter::CROWN_QUAD_PTS;
use crate::math::simd;
use crate::phs::{
    DiracJunction, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PrimitiveUsageCounters,
};
pub use kinematics::build_hammer_shank_matrix;
use kinematics::{
    KeyGeometry, KeyKinematics, build_action_pulse, compute_key_geometry, compute_key_kinematics,
    compute_polarizations, populate_partials, populate_plucked_choir_partials,
    rebuild_contact_compliance,
};

/// Continuous SI physical specification for one plucked choir string on a keyboard key.
#[derive(Clone, Copy, Debug)]
pub struct PluckedChoirSpec {
    /// Fundamental frequency (`Hz`).
    pub f0_hz: f64,
    /// Speaking string length (`m`).
    pub length_m: f64,
    /// String tension (`N`).
    pub tension_n: f64,
    /// Wire Young's modulus (`Pa`).
    pub young_pa: f64,
    /// Wire volumetric mass density (`kg / m^3`).
    pub density_kg_m3: f64,
    /// Base viscous air-damping decay rate (`s^-1`).
    pub air_loss_s_inv: f64,
    /// Metal thermoelastic internal friction loss factor.
    pub thermoelastic_eta: f64,
    /// Fourth-order bending viscoelastic relaxation time (`s`).
    pub bending_visco_tau_s: f64,
    /// Bridge-pin shear loss rate at 1 kHz (`s^-1`).
    pub bridge_pin_shear_1khz_s: f64,
    /// Effective bridge termination footprint fraction along string.
    pub bridge_term_frac: f64,
    /// Bridge coupling gain multiplier (`1.0` = exact `Z_char = sqrt(T * mu)`).
    pub bridge_coupling_scale: f64,
    /// Horizontal-vs-vertical polarization frequency detuning (`cents`).
    pub pol_detune_cents: f64,
    /// Horizontal polarization decay ratio relative to vertical (`< 1.0` yields two-stage decay).
    pub horiz_decay_ratio: f64,
    /// Pluck position ratio `x_p / L` along speaking length.
    pub pluck_beta: f64,
    /// Physical plectrum tip contact aperture width (`m`).
    pub pluck_tip_width_m: f64,
    /// Compliant quill/delrin plectrum tip bending stiffness (`N / m`).
    pub pluck_stiffness_k: f64,
    /// Compliant plectrum viscoelastic contact damping (`N * s / m`).
    pub pluck_damping_c: f64,
    /// Plectrum tangential slip-off threshold force (`N`).
    pub pluck_slip_force_n: f64,
    /// Pluck angle relative to soundboard normal (`rad`, `0` = pure normal, `pi/2` = parallel).
    pub pluck_angle_rad: f64,
    /// Jack-felt cloth damper contact position ratio `x_d / L`.
    pub damper_pos_ratio: f64,
    /// Jack-felt cloth damper flag contact width (`m`).
    pub damper_pad_width_m: f64,
    /// Resistive jack-felt damper impedance (`N * s / m`).
    pub damper_resistance_ns_m: f64,
    /// Physical jack stagger delay relative to primary choir (`s`).
    pub stagger_s: f64,
}

/// Complete per-key continuous SI specification for a plucked keyboard instrument.
#[derive(Clone, Copy, Debug)]
pub struct PluckedKeySpec {
    /// Primary 8' choir string physics.
    pub main_choir: PluckedChoirSpec,
    /// Optional secondary 4' octave choir string physics.
    pub octave_choir: Option<PluckedChoirSpec>,
    /// Bridge cant angle mixing vertical and horizontal polarizations (`rad`).
    pub bridge_cant_rad: f64,
    /// Maximum partial frequency (`Hz`).
    pub max_part_freq_hz: f64,
    /// Kirchhoff-Carrier SAV axial stretching scale (`1.0` = nominal `sqrt(EA * L)`).
    pub sav_scale: f64,
}

/// Precomputed physical parameters for one dual-polarization plucked string choir (`8'` or `4'`).
#[derive(Clone, Debug)]
pub struct PluckedChoirScale {
    /// Speaking string length (`m`).
    pub length_m: f64,
    /// Single-string modal mass `0.5 * mu * L` (`kg`).
    pub m_single_kg: f64,
    /// Square root of `m_single_kg`.
    pub sqrt_m_single: f64,
    /// Active partial count below Nyquist / `max_part_freq_hz`.
    pub n_partials: usize,
    /// Physical Euler-Bernoulli string inharmonicity coefficient `B`.
    pub inharm_b: f64,
    /// Polarization frequency multipliers `[vert, horiz]`.
    pub det_mult: [f64; 2],
    /// Horizontal polarization decay ratio relative to vertical.
    pub horiz_decay_ratio: f64,
    /// Partial frequencies (`Hz`).
    pub part_freqs_hz: [f64; MAX_PARTIALS],
    /// Partial angular frequencies (`rad / s`).
    pub part_omega0: [f64; MAX_PARTIALS],
    /// Reciprocal angular frequencies `1 / omega_k` (`s / rad`, avoids per-sample divisions).
    pub part_inv_omega0: [f64; MAX_PARTIALS],
    /// Partial total amplitude decay rates (`s^-1`).
    pub part_sigma: [f64; MAX_PARTIALS],
    /// Mass-normalized bridge coupling `g_bk / sqrt(m)`.
    pub bridge_phi_norm: [f64; MAX_PARTIALS],
    /// Mass-normalized 3-point Gauss-Legendre distributed cloth damper projections `phi_d / sqrt(m)`.
    pub damper_vel_norm: [[f64; MAX_PARTIALS]; 3],
    /// Geometric slope factor `k * pi / L` (used by Kirchhoff-Carrier SAV).
    pub slope_k: [f64; MAX_PARTIALS],
    /// Pluck position ratio `x_p / L`.
    pub pluck_beta: f64,
    /// Physical plectrum tip contact width (`m`).
    pub pluck_tip_width_m: f64,
    /// Compliant plectrum stiffness (`N / m`).
    pub pluck_stiffness_k: f64,
    /// Compliant plectrum damping (`N * s / m`).
    pub pluck_damping_c: f64,
    /// Plectrum slip-off force threshold (`N`).
    pub pluck_slip_force_n: f64,
    /// Pluck angle relative to soundboard normal (`rad`).
    pub pluck_angle_rad: f64,
    /// Resistive jack-felt damper impedance (`N * s / m`).
    pub damper_resistance_ns_m: f64,
    /// Physical jack stagger delay relative to primary choir (`s`).
    pub stagger_s: f64,
}

/// Lean precomputed per-key physical scale for a plucked keyboard instrument (`Harpsichord`, etc.).
#[derive(Clone, Debug)]
pub struct PluckedKeyScale {
    /// Primary 8' dual-polarization choir.
    pub main: PluckedChoirScale,
    /// Optional secondary 4' octave dual-polarization choir.
    pub octave: Option<Box<PluckedChoirScale>>,
    /// Kirchhoff-Carrier SAV scaling `sqrt(EA * L) * sav_scale`.
    pub sav_sqrt_eal: f64,
    /// Per-sample SAV passive decay factor `exp(-2 * b1_air * dt)`.
    pub sav_loss_decay: f64,
    /// Base air-damping rate `b1_air` (`s^-1`).
    pub b1_air: f64,
    /// Vertical bridge-coupling polarization vector `[cos(cant), sin(cant), 0]`.
    pub pol_gamma: [f64; 3],
    /// Orthogonal horizontal rocking polarization vector `[-sin(cant), cos(cant), 0]`.
    pub pol_horiz: [f64; 3],
    /// Whether horizontal bridge rocking coupling is active on the primary bridge.
    pub has_horiz_pol: bool,
    /// Soundboard vertical mode shapes at the primary (`8'`) bridge `[board_modes]`.
    pub sb_coupling: Box<[f64]>,
    /// Soundboard horizontal rocking mode shapes at the primary (`8'`) bridge `[board_modes]`.
    pub sb_coupling_h: Box<[f64]>,
    /// Precomputed vertical inverse effective mass on the primary bridge.
    pub sb_inv_mass: f64,
    /// Precomputed horizontal inverse effective mass on the primary bridge.
    pub sb_inv_mass_h: f64,
    /// Whether horizontal bridge rocking coupling is active on the secondary (`4'`) bridge.
    pub has_horiz_pol_oct: bool,
    /// Soundboard vertical mode shapes at the secondary (`4'`) bridge `[board_modes]`.
    pub sb_coupling_oct: Box<[f64]>,
    /// Soundboard horizontal rocking mode shapes at the secondary (`4'`) bridge `[board_modes]`.
    pub sb_coupling_oct_h: Box<[f64]>,
    /// Precomputed vertical inverse effective mass on the secondary (`4'`) bridge.
    pub sb_inv_mass_oct: f64,
    /// Precomputed horizontal inverse effective mass on the secondary (`4'`) bridge.
    pub sb_inv_mass_oct_h: f64,
}

impl PluckedKeyScale {
    /// Re-discretizes sample-rate-dependent SAV decay factor at `sr`.
    #[inline]
    pub fn rediscretize(&mut self, sr: f64) {
        self.sav_loss_decay = (-2.0 * self.b1_air / sr).exp();
    }
}

/// Precomputed per-key physical string, hammer, damper, longitudinal, and bridge parameters
/// for struck grand-piano keys.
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
    /// Reciprocal angular frequencies `1 / omega_k` (`s / rad`).
    pub part_inv_omega0: [f64; MAX_PARTIALS],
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
    /// Core soundboard vertical mode shapes `[board_modes]`.
    pub sb_coupling: Box<[f64]>,
    /// Core soundboard horizontal rocking mode shapes `[board_modes]`.
    pub sb_coupling_h: Box<[f64]>,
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

/// Sympathetic and duplex string harp built on an `ExactZoh` [`ModalBank`].
///
/// Couples conservatively to any keyboard soundboard [`ModalBank`] via [`DiracJunction`]
/// across arbitrary key counts (`88 * 4 = 352` for piano, `61 * 2 = 122` for harpsichord).
#[derive(Clone, Debug)]
pub struct SympatheticHarp {
    /// Logical oscillator count (`num_keys * harmonics_per_key`).
    pub n_osc: usize,
    /// Harmonics allocated per key (`4` for piano, `2` for harpsichord).
    pub harmonics_per_key: usize,
    /// Sympathetic/duplex oscillators stepped via [`ModalBank`].
    pub bank: ModalBank,
    /// Owning key index (`0..num_keys`) for each oscillator.
    pub key: Box<[usize]>,
    /// Resonant soundboard window start index (`m0`).
    pub m0: Box<[usize]>,
    /// Resonant soundboard window end index (`m1`).
    pub m1: Box<[usize]>,
    /// Soundboard inverse effective mass summed over `[m0..m1]`.
    pub sb_inv_mass: Box<[f64]>,
    /// Open duplex coupling gain.
    pub open_gain: Box<[f64]>,
    /// Residual damped coupling gain.
    pub damped_gain: Box<[f64]>,
    /// Full lifted/pedal sympathetic coupling gain.
    pub pedal_gain: Box<[f64]>,
    diss_qq: Box<[f64]>,
    diss_qv: Box<[f64]>,
    diss_vv: Box<[f64]>,
}

impl SympatheticHarp {
    /// Re-discretizes the sympathetic modal bank and refreshes exact analytical dissipation tables.
    pub fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        self.bank.prepare(sr)?;
        self.refresh_diss_tables(sr);
        Ok(())
    }

    /// Precomputes exact analytical unforced `ExactZoh` integral coefficients
    /// `int_0^dt 2 * m * sigma * v(t)^2 dt = c_qq * q^2 + c_qv * q * v + c_vv * v^2`.
    fn refresh_diss_tables(&mut self, sr: f64) {
        let dt = 1.0 / sr;
        for k in 0..self.n_osc {
            let w0 = self.bank.omega_prewarped[k];
            let sig = self.bank.sigma_eff[k];
            if w0 <= 0.0 || sig <= 0.0 || sig >= w0 - 1e-12 {
                self.diss_qq[k] = 0.0;
                self.diss_qv[k] = 0.0;
                self.diss_vv[k] = 0.0;
                continue;
            }
            let m = 1.0 / self.bank.inv_mass[k];
            let wd = (w0 * w0 - sig * sig).sqrt();
            let alpha = -(w0 * w0) / wd;
            let beta = -sig / wd;
            let e2 = (-2.0 * sig * dt).exp();
            let one_m_e2 = -(-2.0 * sig * dt).exp_m1();
            let (s_wd, c_wd) = (wd * dt).sin_cos();
            let sin2 = 2.0 * s_wd * c_wd;
            let one_m_e2_cos2 = one_m_e2 + e2 * (2.0 * s_wd * s_wd);
            let inv_w02 = 1.0 / (w0 * w0);
            let k1 = 0.5 * one_m_e2;
            let k2 = 0.5 * sig * inv_w02 * (sig * one_m_e2_cos2 + wd * e2 * sin2);
            let k3 = sig * inv_w02 * (wd * one_m_e2_cos2 - sig * e2 * sin2);
            let km = k1 - k2;
            self.diss_qq[k] = m * km * alpha * alpha;
            self.diss_qv[k] = m * (2.0 * km * alpha * beta + k3 * alpha);
            self.diss_vv[k] = m * ((k1 + k2) + km * beta * beta + k3 * beta);
        }
    }

    /// Advances all sympathetic oscillators and exchanges energy conservatively with `board`.
    ///
    /// When `compute_diss` is `true` and lossless audit is off, returns exact physical analytical
    /// dissipation `int_0^dt 2 * m * sigma * v(t)^2 dt >= 0` using precomputed quadratic forms
    /// (zero per-sample transcendentals); the [`DiracJunction`] exchange preserves `E_symp + E_board`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_coupled<'a>(
        &mut self,
        board: &mut ModalBank,
        board_all_active: bool,
        compute_diss: bool,
        key_phi: impl Fn(usize) -> &'a [f64],
        key_lift: impl Fn(usize) -> f64,
        symp_lift: f64,
        symp_scale: f64,
        dt: f64,
        counters: &mut PrimitiveUsageCounters,
    ) -> f64 {
        let diss = if compute_diss && !self.bank.lossless_audit {
            let mut sum = 0.0_f64;
            for k in 0..self.n_osc {
                let q = self.bank.q[k];
                let v = self.bank.p[k];
                let d = self.diss_qq[k] * q * q + self.diss_qv[k] * q * v + self.diss_vv[k] * v * v;
                sum += d.max(0.0);
            }
            sum
        } else {
            0.0
        };
        self.bank.step_exact_simd(None);
        let hpk = self.harmonics_per_key.max(1);
        let n_board = board.active_modes.min(board.padded_len);
        let simd_level = board.simd_level();
        for oi in 0..self.n_osc {
            if self.bank.omega_prewarped[oi] <= 0.0 {
                continue;
            }
            let ki = self.key[oi];
            let sb_phi = key_phi(ki);
            let v_symp0 = self.bank.p[oi];
            let lift = key_lift(ki);
            let base = if hpk >= 4 && oi % hpk == hpk - 1 {
                self.open_gain[oi]
            } else {
                self.damped_gain[oi]
            };
            let kappa = (base + (self.pedal_gain[oi] - base) * lift.max(symp_lift)) * symp_scale;
            if kappa <= 0.0 {
                continue;
            }
            let (m0, m1) = (self.m0[oi], self.m1[oi].min(sb_phi.len()));
            let (b_symp, vb) = if board_all_active && m1 <= n_board {
                (
                    self.sb_inv_mass[oi],
                    simd::dot_f64(simd_level, &sb_phi[m0..m1], &board.p[m0..m1]),
                )
            } else {
                let mut bs = 0.0_f64;
                let mut v = 0.0_f64;
                for m in m0..m1 {
                    if board.omega_prewarped[m] > 0.0 {
                        let c = sb_phi[m];
                        bs += c * c;
                        v += c * board.p[m];
                    }
                }
                (bs, v)
            };
            if b_symp <= 1.0e-16 {
                continue;
            }
            let (react_n, vb_mid) = DiracJunction::cayley_2way_counted(
                counters,
                kappa * kappa,
                b_symp,
                kappa * v_symp0,
                vb,
                dt,
            );
            self.bank.p[oi] = v_symp0 - dt * kappa * vb_mid;
            let dt_r = dt * react_n;
            if board_all_active && m1 <= n_board {
                super::voice::choir::axpy_f64(
                    simd_level,
                    dt_r,
                    &sb_phi[m0..m1],
                    &mut board.p[m0..m1],
                );
            } else {
                for m in m0..m1 {
                    if board.omega_prewarped[m] > 0.0 {
                        board.p[m] += dt_r * sb_phi[m];
                    }
                }
            }
        }
        diss
    }
}

struct SympHarpAccum {
    n_osc: usize,
    harmonics_per_key: usize,
    freqs: Vec<f64>,
    sigmas: Vec<f64>,
    key: Vec<usize>,
    m0: Vec<usize>,
    m1: Vec<usize>,
    sb_inv_mass: Vec<f64>,
    open_gain: Vec<f64>,
    damped_gain: Vec<f64>,
    pedal_gain: Vec<f64>,
}

impl SympHarpAccum {
    fn new(num_keys: usize, harmonics_per_key: usize) -> Self {
        let n_osc = num_keys * harmonics_per_key;
        Self {
            n_osc,
            harmonics_per_key,
            freqs: vec![0.0; n_osc],
            sigmas: vec![0.0; n_osc],
            key: vec![0; n_osc],
            m0: vec![0; n_osc],
            m1: vec![0; n_osc],
            sb_inv_mass: vec![0.0; n_osc],
            open_gain: vec![0.0; n_osc],
            damped_gain: vec![0.0; n_osc],
            pedal_gain: vec![0.0; n_osc],
        }
    }

    fn fill_piano_key(
        &mut self,
        ki: usize,
        g: &KeyGeometry,
        spec: &PianoPhysicalSpec,
        sb: &SoundboardModel,
        sr: f64,
    ) {
        let n_sb = sb.n_modes;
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
            let center = sb.freqs_hz.partition_point(|&fm| fm < fh).min(n_sb - 1);
            let m0 = center.saturating_sub(24).min(n_sb.saturating_sub(48));
            let m1 = (m0 + 48).min(n_sb);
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

    #[allow(clippy::too_many_arguments)]
    fn fill_plucked_key(
        &mut self,
        ki: usize,
        num_keys: usize,
        f0_hz: f64,
        inharm_b: f64,
        b1_air: f64,
        board_freqs_hz: &[f64],
        key_phi: &[f64],
        symp_gains: (f64, f64, f64),
        sr: f64,
    ) {
        let n_sb = board_freqs_hz.len();
        let kt = ki as f64 / num_keys.saturating_sub(1).max(1) as f64;
        let mults = [1.0, 2.0 * (1.0 + 4.0 * inharm_b).sqrt()];
        let weights = [0.75, 0.55];
        let win = 32.min(n_sb);
        for h in 0..2 {
            let oi = ki * 2 + h;
            let fh = (f0_hz * mults[h]).clamp(32.0, 0.43 * sr);
            self.freqs[oi] = fh;
            self.sigmas[oi] = b1_air + 0.95 + 1.40 * kt + 0.35 * h as f64;
            self.key[oi] = ki;
            let center = board_freqs_hz
                .partition_point(|&fm| fm < fh)
                .min(n_sb.saturating_sub(1));
            let m0 = center.saturating_sub(win / 2).min(n_sb.saturating_sub(win));
            let m1 = (m0 + win).min(n_sb);
            self.m0[oi] = m0;
            self.m1[oi] = m1;
            self.sb_inv_mass[oi] = key_phi[m0..m1].iter().map(|v| v * v).sum();
            let w = weights[h];
            self.open_gain[oi] = w * symp_gains.0;
            self.damped_gain[oi] = w * symp_gains.1;
            self.pedal_gain[oi] = w * symp_gains.2;
        }
    }

    fn finish(self, sr: f64) -> Result<SympatheticHarp, &'static str> {
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: self.freqs,
                sigma_s_inv: self.sigmas,
                inv_mass: vec![1.0; self.n_osc],
                discretization: ModalDiscretization::ExactZoh,
                nonlinear: None,
            },
            sr,
        )?;
        let mut harp = SympatheticHarp {
            n_osc: self.n_osc,
            harmonics_per_key: self.harmonics_per_key,
            bank,
            key: self.key.into_boxed_slice(),
            m0: self.m0.into_boxed_slice(),
            m1: self.m1.into_boxed_slice(),
            sb_inv_mass: self.sb_inv_mass.into_boxed_slice(),
            open_gain: self.open_gain.into_boxed_slice(),
            damped_gain: self.damped_gain.into_boxed_slice(),
            pedal_gain: self.pedal_gain.into_boxed_slice(),
            diss_qq: vec![0.0_f64; self.n_osc].into_boxed_slice(),
            diss_qv: vec![0.0_f64; self.n_osc].into_boxed_slice(),
            diss_vv: vec![0.0_f64; self.n_osc].into_boxed_slice(),
        };
        harp.refresh_diss_tables(sr);
        Ok(harp)
    }
}

/// Builds all 88 [`KeyScale`] entries and the 352-oscillator [`SympatheticHarp`] for `ConcertPiano`.
pub fn build_keyboard_scale(
    spec: &PianoPhysicalSpec,
    sb: &SoundboardModel,
    sr: f64,
) -> Result<(Vec<KeyScale>, SympatheticHarp), &'static str> {
    let mut scales = Vec::with_capacity(NUM_KEYS);
    let mut symp = SympHarpAccum::new(NUM_KEYS, SYMP_OSC / NUM_KEYS);
    for ki in 0..NUM_KEYS {
        let geom = compute_key_geometry(ki, spec);
        scales.push(build_single_key_scale(ki, &geom, spec, sb, sr));
        symp.fill_piano_key(ki, &geom, spec, sb, sr);
    }
    Ok((scales, symp.finish(sr)?))
}

/// Builds plucked keyboard [`PluckedKeyScale`] entries (with optional 4' octave choirs and
/// optional separate 4' bridge eigenvectors when `key_phi.len() == 2 * key_specs.len()`) and
/// a conservatively coupled [`SympatheticHarp`] from continuous SI [`PluckedKeySpec`]s.
pub fn build_plucked_keyboard_scale(
    key_specs: &[PluckedKeySpec],
    board_freqs_hz: &[f64],
    key_phi: &[Box<[f64]>],
    key_phi_h: &[Box<[f64]>],
    symp_gains: (f64, f64, f64),
    sr: f64,
) -> Result<(Vec<PluckedKeyScale>, SympatheticHarp), &'static str> {
    let num_keys = key_specs.len();
    let has_dual_bridge = key_phi.len() == 2 * num_keys && key_phi_h.len() == 2 * num_keys;
    let valid_len =
        (key_phi.len() == num_keys && key_phi_h.len() == num_keys) || has_dual_bridge;
    if num_keys == 0 || !valid_len {
        return Err("plucked keyboard scale requires matching non-empty keys and bridge shapes");
    }
    let dt = 1.0 / sr;
    let mut scales = Vec::with_capacity(num_keys);
    let mut symp = SympHarpAccum::new(num_keys, 2);
    for (ki, ks) in key_specs.iter().enumerate() {
        let mc = &ks.main_choir;
        let oct_idx = if has_dual_bridge { num_keys + ki } else { ki };
        let sc = build_single_plucked_key_scale(
            ks,
            &key_phi[ki],
            &key_phi_h[ki],
            &key_phi[oct_idx],
            &key_phi_h[oct_idx],
            dt,
            sr,
        );
        symp.fill_plucked_key(
            ki,
            num_keys,
            mc.f0_hz,
            sc.main.inharm_b,
            mc.air_loss_s_inv,
            board_freqs_hz,
            &key_phi[ki],
            symp_gains,
            sr,
        );
        scales.push(sc);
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

fn build_plucked_choir_scale(
    spec: &PluckedChoirSpec,
    max_part_freq_hz: f64,
    sr: f64,
    compute_slopes: bool,
) -> (PluckedChoirScale, f64) {
    let mu_kg_m = spec.tension_n / (4.0 * spec.length_m * spec.length_m * spec.f0_hz * spec.f0_hz);
    let m_single_kg = 0.5 * mu_kg_m * spec.length_m;
    let area_m2 = mu_kg_m / spec.density_kg_m3;
    let diam_m = (4.0 * area_m2 / std::f64::consts::PI).sqrt();
    let inharm_b = (std::f64::consts::PI.powi(3) * spec.young_pa * diam_m.powi(4))
        / (64.0 * spec.tension_n * spec.length_m * spec.length_m);
    let ea_n = spec.young_pa * area_m2;
    let d_fac = (spec.pol_detune_cents / 1200.0) * 2.0_f64.ln();
    let mut dummy_b_cum = [0.0_f64; MAX_PARTIALS + 1];
    let mut dummy_d_cum = [0.0_f64; MAX_PARTIALS + 1];
    let mut choir = PluckedChoirScale {
        length_m: spec.length_m,
        m_single_kg,
        sqrt_m_single: m_single_kg.sqrt(),
        n_partials: 0,
        inharm_b,
        det_mult: [1.0, 1.0 + d_fac],
        horiz_decay_ratio: spec.horiz_decay_ratio,
        part_freqs_hz: [0.0; MAX_PARTIALS],
        part_omega0: [0.0; MAX_PARTIALS],
        part_inv_omega0: [0.0; MAX_PARTIALS],
        part_sigma: [0.0; MAX_PARTIALS],
        bridge_phi_norm: [0.0; MAX_PARTIALS],
        damper_vel_norm: [[0.0; MAX_PARTIALS]; 3],
        slope_k: [0.0; MAX_PARTIALS],
        pluck_beta: spec.pluck_beta,
        pluck_tip_width_m: spec.pluck_tip_width_m,
        pluck_stiffness_k: spec.pluck_stiffness_k,
        pluck_damping_c: spec.pluck_damping_c,
        pluck_slip_force_n: spec.pluck_slip_force_n,
        pluck_angle_rad: spec.pluck_angle_rad,
        damper_resistance_ns_m: spec.damper_resistance_ns_m,
        stagger_s: spec.stagger_s,
    };
    populate_plucked_choir_partials(
        spec,
        mu_kg_m,
        m_single_kg,
        inharm_b,
        max_part_freq_hz,
        sr,
        &mut choir.part_freqs_hz,
        &mut choir.part_omega0,
        &mut choir.part_sigma,
        &mut choir.bridge_phi_norm,
        &mut dummy_b_cum,
        &mut choir.damper_vel_norm,
        &mut dummy_d_cum,
        compute_slopes.then_some(&mut choir.slope_k),
        &mut choir.n_partials,
    );
    for k in 0..choir.n_partials {
        choir.part_inv_omega0[k] = 1.0 / choir.part_omega0[k];
    }
    (choir, ea_n)
}

fn build_single_plucked_key_scale(
    ks: &PluckedKeySpec,
    sb_v: &[f64],
    sb_h: &[f64],
    sb_oct_v: &[f64],
    sb_oct_h: &[f64],
    dt: f64,
    sr: f64,
) -> PluckedKeyScale {
    let (main, ea_n) = build_plucked_choir_scale(&ks.main_choir, ks.max_part_freq_hz, sr, true);
    let octave = ks.octave_choir.as_ref().map(|oc| {
        let (choir, _) = build_plucked_choir_scale(oc, ks.max_part_freq_hz, sr, false);
        Box::new(choir)
    });
    let (s_cant, c_cant) = ks.bridge_cant_rad.sin_cos();
    let sb_inv_mass: f64 = sb_v.iter().map(|v| v * v).sum();
    let sb_inv_mass_h: f64 = sb_h.iter().map(|v| v * v).sum();
    let sb_inv_mass_oct: f64 = sb_oct_v.iter().map(|v| v * v).sum();
    let sb_inv_mass_oct_h: f64 = sb_oct_h.iter().map(|v| v * v).sum();
    PluckedKeyScale {
        main,
        octave,
        sav_sqrt_eal: (ea_n * ks.main_choir.length_m).sqrt() * ks.sav_scale,
        sav_loss_decay: (-2.0 * ks.main_choir.air_loss_s_inv * dt).exp(),
        b1_air: ks.main_choir.air_loss_s_inv,
        pol_gamma: [c_cant, s_cant, 0.0],
        pol_horiz: [-s_cant, c_cant, 0.0],
        has_horiz_pol: sb_inv_mass_h > 1.0e-12,
        sb_coupling: sb_v.to_vec().into_boxed_slice(),
        sb_coupling_h: sb_h.to_vec().into_boxed_slice(),
        sb_inv_mass,
        sb_inv_mass_h,
        has_horiz_pol_oct: sb_inv_mass_oct_h > 1.0e-12,
        sb_coupling_oct: sb_oct_v.to_vec().into_boxed_slice(),
        sb_coupling_oct_h: sb_oct_h.to_vec().into_boxed_slice(),
        sb_inv_mass_oct,
        sb_inv_mass_oct_h,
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
    for k in 0..sc.n_partials {
        sc.part_inv_omega0[k] = 1.0 / sc.part_omega0[k];
    }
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
    let sb_coupling = sb.key_phi[ki].clone();
    let sb_coupling_h = sb.key_phi_h[ki].clone();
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
        part_inv_omega0: [0.0; MAX_PARTIALS],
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
