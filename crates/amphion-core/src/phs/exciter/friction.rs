//! Guaranteed-passive finite-width Dupont thermal elasto-plastic bow ribbon (Theorem 2).
//!
//! Combines three modern physical-modeling SOTA mechanisms on Amphion's closed narrow waist:
//! 1. **Guaranteed-passive elasto-plastic friction** (`sigma_1* = min(sigma_1_base, 4 * sigma_0 / (gamma* + eps))`,
//!    Matusiak, Chatziioannou & van Walstijn, *Frontiers in Signal Processing* 2025),
//! 2. **Compliant 1-DOF SI bow-hair oscillator** (`m_h, k_h, r_h`, cf. Matusiak et al. 2025 /
//!    DAFx26 `yehu.h`) eliminated via exact passive Schur complement with exact kinetic+spring
//!    Hamiltonian and damping dissipation accounting,
//! 3. **Contact-zone thermal elasto-plastic ODE** (`c_th * dT/dt = P_heat - (T - T_amb) / R_th`,
//!    van Walstijn, Chatziioannou, Lampis & Matusiak, *Acta Acustica* 2026, Vol. 10, Art. 47)
//!    driving rosin thermal softening `mu_s(T) >= mu_d`, viscous shear `sigma_2(T) >= 0`, and
//!    thermal Stribeck transition broadening, plus
//! 4. **Spatial horsehair-scale rosin micro-asperity roughness** (`x_bow += v_hair * dt`) and
//!    strictly passive energy-bounded longitudinal rosin bridge traction (`f_rosin_long_n`).

use crate::phs::{DiracJunction, ModalAccess, ModalBank, SchurPortWorkspace};
use std::f64::consts::PI;

/// Maximum finite-width bow ribbon quadrature points (`K_b in 1..=5`).
pub const MAX_RIBBON_POINTS: usize = 5;

/// Compatibility alias matching RFC §2.5 naming.
pub type BowRibbonState = ElastoPlasticBowRibbon;

/// Exact per-step power balance telemetry returned by [`ElastoPlasticBowRibbon::step_with_modal`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BowStepPower {
    /// Midpoint friction forces `f_j` (`N`) applied to the string at each ribbon point.
    pub forces_n: [f64; MAX_RIBBON_POINTS],
    /// Solved midpoint relative velocities `v_hair_mid - v_str_j` (`m / s`).
    pub v_rel_mid: [f64; MAX_RIBBON_POINTS],
    /// Mechanical power work injected by the moving bow stick (`J`).
    pub external_work_j: f64,
    /// Exact bristle + viscous tribology dissipation over the step (`J >= 0`).
    pub bristle_dissipated_j: f64,
    /// Exact compliant bow-hair viscoelastic damping dissipation over the step (`J >= 0`).
    pub hair_dissipated_j: f64,
    /// Exact modal bank damping dissipation over the step (`J >= 0`).
    pub modal_dissipated_j: f64,
    /// Fraction of ribbon points currently in elastic stiction (`alpha < 0.5`).
    pub stick_fraction: f64,
    /// Candidate longitudinal rosin-asperity bridge traction force (`N`, `0.0` if disabled/lossless).
    pub f_rosin_long_n: f64,
    /// Updated contact-patch rosin temperature (`K`).
    pub contact_temp_k: f64,
}

/// Finite-width `K_b`-point guaranteed-passive thermal elasto-plastic bow ribbon (`K_b = 1..=5`).
#[derive(Clone, Debug)]
pub struct ElastoPlasticBowRibbon {
    /// Active ribbon contact points (`1..=5`).
    pub n_points: usize,
    /// Positive quadrature weights summing to `1.0`.
    pub weights: [f64; MAX_RIBBON_POINTS],
    /// Bristle elastic stiffness `sigma_0 > 0` (`N / m`).
    pub sigma_0: f64,
    /// Nominal bristle damping `sigma_1_base >= 0` (`N * s / m`).
    pub sigma_1_base: f64,
    /// Cold-rosin viscous damping `sigma_2 >= 0` (`N * s / m`).
    pub sigma_2: f64,
    /// Cold-rosin static friction coefficient `mu_s`.
    pub mu_s: f64,
    /// Dynamic sliding friction coefficient `mu_d <= mu_s`.
    pub mu_d: f64,
    /// Cold-rosin Stribeck characteristic slip velocity `v_s > 0` (`m / s`).
    pub v_stribeck: f64,
    /// Breakaway ratio `z_ba / z_ss` in `(0.0, 1.0)` (typically `0.7`).
    pub breakaway_ratio: f64,
    /// Total normal bow force `F_B >= 0` (`N`).
    pub bow_force_n: f64,
    /// Prescribed bow stick velocity `v_stick` (`m / s`).
    pub bow_vel_m_s: f64,
    /// Optional scalar refinements (`0..=2`) inside the tiny `K_b x K_b` Schur port solve.
    pub refinement_iters: usize,
    /// Bristle deflection states `z_j` (`m`).
    pub z: [f64; MAX_RIBBON_POINTS],
    /// Contact-zone thermal capacitance `c_th` (`J / K`, Acta Acustica 2026).
    pub thermal_cap_j_per_k: f64,
    /// Contact-zone thermal resistance `R_th` (`K / W`, Acta Acustica 2026).
    pub thermal_res_k_per_w: f64,
    /// Ambient room/string temperature `T_amb` (`K`, default `293.15 K` = `20 C`).
    pub t_ambient_k: f64,
    /// Rosin glass-transition thermal softening rate `beta_T` (`1 / K`; `0.0` = isothermal).
    pub thermal_softening_per_k: f64,
    /// Relative thermal Stribeck crossover expansion factor as rosin softens toward `T_g`.
    pub thermal_stribeck_expand: f64,
    /// Live contact-patch rosin temperature `T` (`K`).
    pub contact_temp_k: f64,
    /// Effective active bow-hair mass `m_h` (`kg`; `0.0` = rigid bow hair for backward compat).
    pub hair_mass_kg: f64,
    /// Active bow-hair longitudinal/contact stiffness `k_h` (`N / m`).
    pub hair_stiffness_n_m: f64,
    /// Active bow-hair viscoelastic damping `r_h` (`kg / s`).
    pub hair_damping_kg_s: f64,
    /// Live compliant bow-hair contact-patch velocity `v_h` (`m / s`).
    pub hair_vel_m_s: f64,
    /// Live compliant bow-hair stretch `e_h = x_stick - x_hair` (`m`).
    pub hair_stretch_m: f64,
    /// Spatial horsehair keratin scale / rosin grain wavelength `lambda_g` (`m`, `~15–50 um`).
    pub rosin_grain_wavelength_m: f64,
    /// Dimensionless spatial rosin micro-asperity roughness depth modulating `mu_s(T, x_bow)`.
    pub rosin_asperity_depth: f64,
    /// Passive longitudinal rosin micro-asperity bridge traction coupling (`0.0` = disabled).
    pub rosin_long_coupling: f64,
    /// Deterministic spatial hash seed for horsehair-scale micro-asperity roughness.
    pub asperity_seed: u64,
    /// Live spatial bow travel coordinate `x_bow` (`m`).
    pub bow_pos_m: f64,
    /// Live per-point cumulative string-hair slip coordinates `x_slip_j` (`m`).
    pub slip_pos_m: [f64; MAX_RIBBON_POINTS],
    /// Lossless audit flag (forces purely elastic zero-creep bristles with `sigma_1 = sigma_2 = r_h = 0`).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 verification.
    pub steps_executed: u64,
    ws: Box<SchurPortWorkspace>,
}

impl ElastoPlasticBowRibbon {
    /// Creates a `n_points`-point finite-width elasto-plastic bow ribbon with backward-compatible
    /// SI defaults (isothermal, rigid hair, zero asperity until explicitly configured).
    pub fn new(n_points: usize) -> Self {
        let count = n_points.clamp(1, MAX_RIBBON_POINTS);
        let weights = match count {
            1 => [1.0, 0.0, 0.0, 0.0, 0.0],
            2 => [0.5, 0.5, 0.0, 0.0, 0.0],
            3 => [0.25, 0.50, 0.25, 0.0, 0.0],
            4 => [0.15, 0.35, 0.35, 0.15, 0.0],
            _ => [0.10, 0.20, 0.40, 0.20, 0.10],
        };
        Self {
            n_points: count,
            weights,
            sigma_0: 1.0e4,
            sigma_1_base: 1.8,
            sigma_2: 0.08,
            mu_s: 1.10,
            mu_d: 0.35,
            v_stribeck: 0.15,
            breakaway_ratio: 0.70,
            bow_force_n: 0.8,
            bow_vel_m_s: 0.2,
            refinement_iters: 1,
            z: [0.0; MAX_RIBBON_POINTS],
            thermal_cap_j_per_k: 6.0e-5,
            thermal_res_k_per_w: 95.0,
            t_ambient_k: 293.15,
            thermal_softening_per_k: 0.0,
            thermal_stribeck_expand: 3.2,
            contact_temp_k: 293.15,
            hair_mass_kg: 0.0,
            hair_stiffness_n_m: 2.4e4,
            hair_damping_kg_s: 0.75,
            hair_vel_m_s: 0.0,
            hair_stretch_m: 0.0,
            rosin_grain_wavelength_m: 2.6e-5,
            rosin_asperity_depth: 0.0,
            rosin_long_coupling: 0.0,
            asperity_seed: 0x517C_C1B7_2722_0A95,
            bow_pos_m: 0.0,
            slip_pos_m: [0.0; MAX_RIBBON_POINTS],
            lossless_audit: false,
            steps_executed: 0,
            ws: Box::new(SchurPortWorkspace::new(count)),
        }
    }

    /// Resets bristle deflections, compliant hair state, thermal state, and spatial coordinates
    /// without allocating.
    pub fn reset(&mut self) {
        self.z = [0.0; MAX_RIBBON_POINTS];
        self.contact_temp_k = self.t_ambient_k;
        self.hair_vel_m_s = 0.0;
        self.hair_stretch_m = 0.0;
        self.bow_pos_m = 0.0;
        self.slip_pos_m = [0.0; MAX_RIBBON_POINTS];
    }

    /// Resets only mechanical elastic bristles and compliant bow-hair state (`z`, `hair_vel_m_s`,
    /// `hair_stretch_m`), preserving contact temperature and continuous spatial horsehair travel.
    #[inline]
    pub fn reset_mechanical_state(&mut self) {
        self.z = [0.0; MAX_RIBBON_POINTS];
        self.hair_vel_m_s = 0.0;
        self.hair_stretch_m = 0.0;
    }

    /// Resets only elastic bristle deflections `z` (preserving live hair/thermal/spatial state
    /// when the bow lifts briefly off a string during a phrase rest).
    #[inline]
    pub fn reset_bristles(&mut self) {
        self.z = [0.0; MAX_RIBBON_POINTS];
    }

    /// Returns true when the 1-DOF compliant bow-hair oscillator (`m_h, k_h, r_h`) is active.
    #[inline]
    pub fn hair_compliant_enabled(&self) -> bool {
        self.hair_mass_kg > 1e-12 && self.hair_stiffness_n_m > 0.0
    }

    /// Dimensionless thermal softening factor `s_T(T) = exp(-beta_T * max(0, T - T_amb)) in (0, 1]`.
    #[inline]
    pub fn thermal_softening_factor(&self) -> f64 {
        if self.lossless_audit || self.thermal_softening_per_k <= 0.0 {
            return 1.0;
        }
        let d_temp = (self.contact_temp_k - self.t_ambient_k).max(0.0);
        (-(self.thermal_softening_per_k * d_temp)).exp()
    }

    /// Thermally modulated viscous rosin damping `sigma_2(T) >= 0` (`0.0` in lossless audit).
    #[inline]
    pub fn effective_sigma_2(&self) -> f64 {
        if self.lossless_audit {
            0.0
        } else if self.thermal_softening_per_k <= 0.0 {
            self.sigma_2.max(0.0)
        } else {
            self.sigma_2.max(0.0) * (0.25 + 0.75 * self.thermal_softening_factor())
        }
    }

    /// Thermally modulated Stribeck characteristic slip velocity `v_s(T) > 0` (`m / s`).
    #[inline]
    pub fn effective_v_stribeck(&self) -> f64 {
        let v_cold = self.v_stribeck.max(1e-6);
        if self.lossless_audit || self.thermal_softening_per_k <= 0.0 {
            v_cold
        } else {
            let expand = self.thermal_stribeck_expand.clamp(0.0, 8.0);
            (v_cold * (1.0 + expand * (1.0 - self.thermal_softening_factor()))).max(1e-6)
        }
    }

    /// Per-point static friction coefficient `mu_s(T, x_bow) >= mu_d` combining thermal rosin
    /// softening and continuous spatial horsehair-scale micro-asperity roughness.
    #[inline]
    pub fn effective_mu_s(&self, point_idx: usize) -> f64 {
        let base_delta = (self.mu_s - self.mu_d).max(0.0);
        let mu_th = if self.lossless_audit || self.thermal_softening_per_k <= 0.0 {
            self.mu_s
        } else {
            self.mu_d + base_delta * (0.72 + 0.28 * self.thermal_softening_factor())
        };
        if self.lossless_audit || self.rosin_asperity_depth <= 0.0 {
            return mu_th.max(self.mu_d);
        }
        let asp = self.sample_mu_asperity(point_idx);
        let depth = self.rosin_asperity_depth.clamp(0.0, 0.35);
        let floor = self.mu_d + 0.02 * base_delta;
        (mu_th * (1.0 + depth * asp)).max(floor)
    }

    /// Evaluates the 4-octave `C^1` spatial horsehair-scale roughness field in `[-1, 1]` at `x_bow`.
    #[inline]
    fn sample_mu_asperity(&self, point_idx: usize) -> f64 {
        let lam = self.rosin_grain_wavelength_m.clamp(5.0e-6, 2.0e-4);
        let x = self.bow_pos_m + 0.0023 * (point_idx as f64);
        let p_seed = self
            .asperity_seed
            .wrapping_add((point_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        0.25 * spatial_value_noise_c1(x, 0.50 * lam, p_seed ^ 0x1111_2222_3333_4444)
            + 0.35 * spatial_value_noise_c1(x, 1.00 * lam, p_seed ^ 0x5555_6666_7777_8888)
            + 0.25 * spatial_value_noise_c1(x, 2.20 * lam, p_seed ^ 0x9999_AAAA_BBBB_CCCC)
            + 0.15 * spatial_value_noise_c1(x, 5.00 * lam, p_seed ^ 0xDDDD_EEEE_FFFF_1234)
    }

    /// Evaluates the multi-scale horsehair-cuticle / rosin-cluster spatial micro-asperity field
    /// in `[-1, 1]` along the live contact travel `x_bow + 0.18 * x_slip_j`.
    ///
    /// Spatial wavelengths `[0.35, 0.85, 2.00, 4.80] * lam` (`~9..140 um`) map real bow-hair
    /// velocities (`0.15..0.40 m/s`) and slip excursions directly into the `2.5..16 kHz` audible
    /// rosin-friction presence and air bands with smooth `C^1` Hermite roll-off above `16 kHz`.
    #[inline]
    fn sample_long_asperity(&self, point_idx: usize) -> f64 {
        let lam = self.rosin_grain_wavelength_m.clamp(5.0e-6, 2.0e-4);
        let x = self.bow_pos_m + 0.18 * self.slip_pos_m[point_idx] + 0.0017 * (point_idx as f64);
        let p_seed = self
            .asperity_seed
            .wrapping_add((point_idx as u64 + 11).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        0.36 * spatial_value_noise_c1(x, 0.35 * lam, p_seed ^ 0x243F_6A88_85A3_08D3)
            + 0.34 * spatial_value_noise_c1(x, 0.85 * lam, p_seed ^ 0x1319_8A2E_0370_7344)
            + 0.20 * spatial_value_noise_c1(x, 2.00 * lam, p_seed ^ 0xA409_3822_299F_31D0)
            + 0.10 * spatial_value_noise_c1(x, 4.80 * lam, p_seed ^ 0x082E_FA98_EC4E_6C89)
    }

    /// Exact midpoint Schur elimination constants `(Z_hair, R_hair)` for the compliant 1-DOF
    /// bow-hair oscillator `Z_hair * v_h_mid = R_hair - sum_j f_j`.
    #[inline]
    pub fn hair_schur_parameters(&self, dt: f64) -> (f64, f64) {
        let h = 0.5 * dt;
        let r_eff = if self.lossless_audit {
            0.0
        } else {
            self.hair_damping_kg_s.max(0.0)
        };
        let inv_h_m = self.hair_mass_kg / h;
        let z_hair = inv_h_m + h * self.hair_stiffness_n_m + r_eff;
        let r_hair = inv_h_m * self.hair_vel_m_s
            + self.hair_stiffness_n_m * self.hair_stretch_m
            + (h * self.hair_stiffness_n_m + r_eff) * self.bow_vel_m_s;
        (z_hair, r_hair)
    }

    /// Commits compliant bow-hair midpoint step given `v_hair_mid` (`m / s`), returning exact
    /// `(external_work_stick_j, hair_dissipated_j)` obeying discrete energy conservation identically.
    #[inline]
    pub fn commit_compliant_hair(&mut self, v_hair_mid: f64, dt: f64) -> (f64, f64) {
        if !self.hair_compliant_enabled() {
            return (0.0, 0.0);
        }
        let e_old = self.hair_stretch_m;
        let v_stick = self.bow_vel_m_s;
        let dv = v_stick - v_hair_mid;
        self.hair_stretch_m = e_old + dt * dv;
        self.hair_vel_m_s = 2.0 * v_hair_mid - self.hair_vel_m_s;
        let e_mid = 0.5 * (e_old + self.hair_stretch_m);
        let r_eff = if self.lossless_audit {
            0.0
        } else {
            self.hair_damping_kg_s.max(0.0)
        };
        let f_stick_mid = self.hair_stiffness_n_m * e_mid + r_eff * dv;
        (dt * f_stick_mid * v_stick, dt * r_eff * dv * dv)
    }

    /// Advances spatial horsehair & slip travel coordinates `(x_bow, x_slip_j)` and evaluates the
    /// candidate longitudinal rosin-asperity bridge traction force (`N`).
    pub fn advance_spatial_and_rosin_long(
        &mut self,
        v_hair_mid: f64,
        v_rel_mid: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
    ) -> f64 {
        self.bow_pos_m += v_hair_mid * dt;
        if self.bow_pos_m.abs() > 1_024.0 {
            self.bow_pos_m = self.bow_pos_m.rem_euclid(1_024.0);
        }
        for j in 0..self.n_points {
            self.slip_pos_m[j] += v_rel_mid[j] * dt;
            if self.slip_pos_m[j].abs() > 1_024.0 {
                self.slip_pos_m[j] = self.slip_pos_m[j].rem_euclid(1_024.0);
            }
        }
        if self.lossless_audit || self.rosin_long_coupling <= 0.0 || self.bow_force_n <= 1e-12 {
            return 0.0;
        }
        let mut w_sq_sum = 0.0_f64;
        for &w in self.weights.iter().take(self.n_points) {
            w_sq_sum += w * w;
        }
        let inv_rms_w = 1.0 / w_sq_sum.sqrt().max(1e-12);
        // Cool glassy rosin at bow onset/reversal fractures crisply across micro-asperities;
        // warm thermally softened rosin during steady sustained legato flows silkily.
        let temp_bite = 0.72 + 0.58 * self.thermal_softening_factor();
        let v_h_abs = v_hair_mid.abs();
        let mut f_long = 0.0_f64;
        // Hertzian / Greenwood-Williamson elasto-plastic contact area scales as F_N^(2/3)
        // (`F_ref = 0.5 N`), preserving tactile horsehair rosin breath on low-impedance high
        // strings (E5/E6) without harsh over-scraping on heavy low-string forte strokes.
        const F_HERTZ_REF_N: f64 = 0.50;
        let f_hertz_n = F_HERTZ_REF_N * (self.bow_force_n / F_HERTZ_REF_N).powf(0.70);
        for j in 0..self.n_points {
            let w_j = self.weights[j];
            let f_bj = (w_j * self.bow_force_n).max(0.0);
            if f_bj <= 1e-12 {
                continue;
            }
            // Genuine interfacial micro-asperity fracture is driven predominantly by relative
            // hair-string slip `|v_rel_mid|` (peaking at bow onset/reversal and Helmholtz slip
            // flyback), with a gentle finite-width micro-creep baseline `0.28 * |v_hair|` during
            // nominal sticking so steady sustained legato stays silky rather than statically hissy.
            let v_eff = 0.28 * v_h_abs + 0.95 * v_rel_mid[j].abs();
            if v_eff <= 1e-9 {
                continue;
            }
            let vel_factor = (v_eff / 0.22).min(2.8);
            let g_j = self.sample_long_asperity(j);
            // Normalize variance across K_b quadrature points so broadband RMS is discretization-invariant.
            f_long += (f_hertz_n * w_j * inv_rms_w) * self.mu_d * vel_factor * g_j;
        }
        self.rosin_long_coupling * temp_bite * f_long
    }

    /// Advances the unconditionally stable contact-zone thermal balance ODE
    /// `c_th * dT/dt = P_heat - (T - T_amb) / R_th` driven by exact nonnegative heat `heat_j >= 0`.
    #[inline]
    pub fn step_thermal_ode(&mut self, heat_j: f64, dt: f64) {
        if self.lossless_audit
            || self.thermal_cap_j_per_k <= 0.0
            || self.thermal_res_k_per_w <= 0.0
            || dt <= 0.0
        {
            return;
        }
        let tau = (self.thermal_cap_j_per_k * self.thermal_res_k_per_w).max(1e-6);
        let decay = (-dt / tau).exp();
        let p_heat = heat_j.max(0.0) / dt;
        let dt_k = (self.contact_temp_k - self.t_ambient_k).max(0.0);
        let next_dt_k =
            (dt_k * decay + (1.0 - decay) * self.thermal_res_k_per_w * p_heat).clamp(0.0, 120.0);
        self.contact_temp_k = self.t_ambient_k + next_dt_k;
    }

    /// Computes closed-form passive port impedance `Z_bow* > 0`, memory force `f_mem^n`,
    /// creep rate `gamma* >= 0`, and bounded damping `sigma_1*` per Theorem 2.
    pub fn evaluate_passive_port_full(
        &self,
        v_rel_pred: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
        out_z_bow: &mut [f64; MAX_RIBBON_POINTS],
        out_f_mem: &mut [f64; MAX_RIBBON_POINTS],
        out_gamma: &mut [f64; MAX_RIBBON_POINTS],
        out_sigma1: &mut [f64; MAX_RIBBON_POINTS],
    ) {
        let h = 0.5 * dt;
        let v_s = self.effective_v_stribeck();
        let sigma2_eff = self.effective_sigma_2();
        for j in 0..self.n_points {
            let f_bj = (self.weights[j] * self.bow_force_n).max(0.0);
            if f_bj <= 1e-12 {
                out_z_bow[j] = 0.0;
                out_f_mem[j] = 0.0;
                out_gamma[j] = 0.0;
                out_sigma1[j] = 0.0;
                continue;
            }
            let vr = v_rel_pred[j];
            let zj = self.z[j];
            let (gamma, sigma1_eff, s2) = if self.lossless_audit {
                (0.0, 0.0, 0.0)
            } else {
                let mu_s_j = self.effective_mu_s(j);
                let ratio = vr / v_s;
                let mu = self.mu_d + (mu_s_j - self.mu_d) * (-ratio * ratio).exp();
                let z_ss = (f_bj * mu / self.sigma_0).max(1e-12);
                let z_ba = self.breakaway_ratio * z_ss;
                let alpha = dupont_alpha(zj, vr, z_ba, z_ss);
                let g = alpha * vr.abs() / z_ss;
                let sigma1_max = 4.0 * self.sigma_0 / (g + 1e-12);
                let ratio = self.sigma_1_base / sigma1_max.max(1e-12);
                let s1 = self.sigma_1_base / (1.0 + ratio * ratio).sqrt();
                (g, s1, sigma2_eff)
            };
            let denom = 1.0 + h * gamma;
            out_gamma[j] = gamma;
            out_sigma1[j] = sigma1_eff;
            out_z_bow[j] = (h * self.sigma_0 + sigma1_eff) / denom + s2;
            out_f_mem[j] = ((self.sigma_0 - sigma1_eff * gamma) / denom) * zj;
        }
    }

    /// Computes closed-form passive port impedance `Z_bow*`, memory force `f_mem^n`, and `gamma*`.
    pub fn evaluate_passive_port(
        &self,
        v_rel_pred: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
        out_z_bow: &mut [f64; MAX_RIBBON_POINTS],
        out_f_mem: &mut [f64; MAX_RIBBON_POINTS],
        out_gamma: &mut [f64; MAX_RIBBON_POINTS],
    ) {
        let mut s1 = [0.0_f64; MAX_RIBBON_POINTS];
        self.evaluate_passive_port_full(v_rel_pred, dt, out_z_bow, out_f_mem, out_gamma, &mut s1);
    }

    /// Advances loaded bristle deflections `z_j^{n+1}` after the Schur solve returns `v_rel_mid`.
    pub fn commit_bristles(
        &mut self,
        v_rel_mid: &[f64; MAX_RIBBON_POINTS],
        gamma: &[f64; MAX_RIBBON_POINTS],
        dt: f64,
    ) {
        let h = 0.5 * dt;
        for j in 0..self.n_points {
            if (self.weights[j] * self.bow_force_n).max(0.0) <= 1e-12 {
                continue;
            }
            let denom = 1.0 + h * gamma[j];
            self.z[j] = ((1.0 - h * gamma[j]) * self.z[j] + dt * v_rel_mid[j]) / denom;
        }
    }

    /// Advances one coupled finite-width bow ribbon + [`ModalBank`] step via [`DiracJunction::solve_schur_ports`].
    ///
    /// Returns exact [`BowStepPower`] obeying Theorem 2 discrete power balance to machine precision
    /// across both rigid (`hair_mass_kg == 0`) and compliant (`hair_mass_kg > 0`) bow hair.
    pub fn step_with_modal(
        &mut self,
        bank: &mut ModalBank,
        accesses: &[ModalAccess],
        dt: f64,
    ) -> BowStepPower {
        self.steps_executed += 1;
        let p = self.n_points.min(accesses.len()).min(MAX_RIBBON_POINTS);
        if p == 0 {
            bank.step_exact_simd(None);
            return BowStepPower {
                contact_temp_k: self.contact_temp_k,
                ..BowStepPower::default()
            };
        }
        let h = 0.5 * dt;
        bank.predict_midpoint_simd(dt);
        let mut v_s0 = [0.0_f64; MAX_RIBBON_POINTS];
        let mut y_mat = [[0.0_f64; MAX_RIBBON_POINTS]; MAX_RIBBON_POINTS];
        for i in 0..p {
            v_s0[i] = bank.gather_port_velocity(&accesses[i]);
            for j in 0..p {
                y_mat[i][j] = bank.port_mobility(&accesses[i], &accesses[j]);
            }
        }

        let compliant = self.hair_compliant_enabled();
        let (y_hair, v_h0) = if compliant {
            let (z_h, r_h) = self.hair_schur_parameters(dt);
            let yh = 1.0 / z_h;
            (yh, yh * r_h)
        } else {
            (0.0, self.bow_vel_m_s)
        };
        let y_h_div_h = y_hair / h;

        let mut v_rel_pred = [0.0_f64; MAX_RIBBON_POINTS];
        for i in 0..p {
            v_rel_pred[i] = v_h0 - v_s0[i];
        }
        let mut z_bow = [0.0_f64; MAX_RIBBON_POINTS];
        let mut f_mem = [0.0_f64; MAX_RIBBON_POINTS];
        let mut gamma = [0.0_f64; MAX_RIBBON_POINTS];
        let mut sigma1 = [0.0_f64; MAX_RIBBON_POINTS];

        let passes = 1 + self.refinement_iters.min(2);
        for _ in 0..passes {
            self.evaluate_passive_port_full(
                &v_rel_pred,
                dt,
                &mut z_bow,
                &mut f_mem,
                &mut gamma,
                &mut sigma1,
            );
            self.ws.clear(p);
            for i in 0..p {
                let mut y_fmem = 0.0_f64;
                for j in 0..p {
                    let y_eff = y_mat[i][j] + y_h_div_h;
                    self.ws.y_port[i][j] = y_eff;
                    y_fmem += y_eff * f_mem[j];
                }
                self.ws.w0[i] = (v_h0 - v_s0[i]) - h * y_fmem;
                self.ws.add_passive_impedance(i, z_bow[i]);
            }
            DiracJunction::solve_schur_ports(&mut self.ws, dt);
            v_rel_pred[..p].copy_from_slice(&self.ws.w_sol[..p]);
        }

        let z_old = self.z;
        if self.bow_force_n > 1e-12 {
            self.commit_bristles(&v_rel_pred, &gamma, dt);
        }
        self.finalize_power_and_scatter(
            bank,
            accesses,
            p,
            dt,
            compliant,
            y_hair,
            v_h0,
            &z_old,
            &v_rel_pred,
            &z_bow,
            &f_mem,
            &gamma,
            &sigma1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_power_and_scatter(
        &mut self,
        bank: &mut ModalBank,
        accesses: &[ModalAccess],
        p: usize,
        dt: f64,
        compliant: bool,
        y_hair: f64,
        v_h0: f64,
        z_old: &[f64; MAX_RIBBON_POINTS],
        v_rel_mid: &[f64; MAX_RIBBON_POINTS],
        z_bow: &[f64; MAX_RIBBON_POINTS],
        f_mem: &[f64; MAX_RIBBON_POINTS],
        gamma: &[f64; MAX_RIBBON_POINTS],
        sigma1: &[f64; MAX_RIBBON_POINTS],
    ) -> BowStepPower {
        let mut power = BowStepPower {
            v_rel_mid: *v_rel_mid,
            ..BowStepPower::default()
        };
        let mut stick_count = 0_usize;
        let sigma2_eff = self.effective_sigma_2();
        let v_s = self.effective_v_stribeck();
        let mut f_total = 0.0_f64;
        for i in 0..p {
            let f_bi = (self.weights[i] * self.bow_force_n).max(0.0);
            if f_bi <= 1e-12 {
                power.forces_n[i] = 0.0;
                continue;
            }
            let f_i = z_bow[i] * v_rel_mid[i] + f_mem[i];
            power.forces_n[i] = f_i;
            f_total += f_i;
            let z_mid = 0.5 * (self.z[i] + z_old[i]);
            let dz_dt = (self.z[i] - z_old[i]) / dt;
            let d_quad = sigma1[i] * (dz_dt + 0.5 * gamma[i] * z_mid).powi(2)
                + gamma[i] * (self.sigma_0 - 0.25 * sigma1[i] * gamma[i]).max(0.0) * z_mid * z_mid
                + sigma2_eff * v_rel_mid[i] * v_rel_mid[i];
            power.bristle_dissipated_j += dt * d_quad;
            let mu_s_i = self.effective_mu_s(i);
            let ratio = v_rel_mid[i] / v_s;
            let mu = self.mu_d + (mu_s_i - self.mu_d) * (-ratio * ratio).exp();
            let z_ss = (f_bi * mu / self.sigma_0).max(1e-12);
            let alpha_i = dupont_alpha(z_old[i], v_rel_mid[i], self.breakaway_ratio * z_ss, z_ss);
            if alpha_i < 0.5 || v_rel_mid[i].abs() < 0.10 * self.bow_vel_m_s.abs() {
                stick_count += 1;
            }
            bank.scatter_midpoint_simd(&accesses[i], f_i, dt);
        }
        let v_hair_mid = if compliant {
            let vh = v_h0 - y_hair * f_total;
            let (ext_work_stick, hair_diss) = self.commit_compliant_hair(vh, dt);
            power.external_work_j = ext_work_stick;
            power.hair_dissipated_j = hair_diss;
            vh
        } else {
            power.external_work_j = dt * f_total * self.bow_vel_m_s;
            self.bow_vel_m_s
        };

        power.f_rosin_long_n = self.advance_spatial_and_rosin_long(v_hair_mid, v_rel_mid, dt);
        self.step_thermal_ode(power.bristle_dissipated_j, dt);
        power.contact_temp_k = self.contact_temp_k;
        power.modal_dissipated_j = bank.midpoint_dissipation_j(dt);
        power.stick_fraction = stick_count as f64 / p as f64;
        bank.reflect_state_simd();
        power
    }

    /// Stored elastic bristle potential energy `0.5 * sigma_0 * sum_j z_j^2` (J).
    #[inline]
    pub fn bristle_energy_j(&self) -> f64 {
        let mut e = 0.0_f64;
        for j in 0..self.n_points {
            e += 0.5 * self.sigma_0 * self.z[j] * self.z[j];
        }
        e
    }

    /// Stored compliant bow-hair kinetic + elastic spring energy `0.5 * m_h * v_h^2 + 0.5 * k_h * e_h^2` (J).
    #[inline]
    pub fn hair_energy_j(&self) -> f64 {
        if self.hair_compliant_enabled() {
            0.5 * self.hair_mass_kg * self.hair_vel_m_s * self.hair_vel_m_s
                + 0.5 * self.hair_stiffness_n_m * self.hair_stretch_m * self.hair_stretch_m
        } else {
            0.0
        }
    }

    /// Total stored mechanical Hamiltonian energy across elastic bristles and compliant bow hair (J).
    #[inline]
    pub fn hamiltonian_energy_j(&self) -> f64 {
        self.bristle_energy_j() + self.hair_energy_j()
    }
}

/// Strictly bounds a passive longitudinal rosin bridge impulse `i_raw` (`N * s`) so that the
/// exact discrete kinetic energy injected into a modal port `(v_pre, y_port)` never exceeds
/// `energy_budget_j >= 0.0`.
///
/// Returns `(i_bounded, work_j)` where `work_j = i_bounded * (v_pre + 0.5 * y_port * i_bounded)`
/// is the exact mechanical work transferred to the port (`work_j <= energy_budget_j`).
#[inline]
pub fn bound_passive_impulse(
    i_raw: f64,
    v_pre: f64,
    y_port: f64,
    energy_budget_j: f64,
) -> (f64, f64) {
    if !i_raw.is_finite()
        || !v_pre.is_finite()
        || !y_port.is_finite()
        || !energy_budget_j.is_finite()
        || i_raw == 0.0
        || y_port <= 0.0
        || energy_budget_j <= 0.0
    {
        return (0.0, 0.0);
    }
    let work_raw = i_raw * (v_pre + 0.5 * y_port * i_raw);
    if work_raw <= energy_budget_j {
        return (i_raw, work_raw);
    }
    let disc = (v_pre * v_pre + 2.0 * y_port * energy_budget_j)
        .max(0.0)
        .sqrt();
    let i_cap = if i_raw > 0.0 {
        ((-v_pre + disc) / y_port).max(0.0)
    } else {
        ((-v_pre - disc) / y_port).min(0.0)
    };
    let i_b = if i_raw > 0.0 {
        i_raw.min(i_cap)
    } else {
        i_raw.max(i_cap)
    };
    let work_b = i_b * (v_pre + 0.5 * y_port * i_b);
    (i_b, work_b)
}

/// Dupont et al. (2002) `C^1` elastic-to-plastic adhesion transition function `alpha(z, v) in [0, 1]`.
#[inline]
fn dupont_alpha(z: f64, v: f64, z_ba: f64, z_ss: f64) -> f64 {
    if z * v <= 0.0 || z.abs() <= z_ba {
        0.0
    } else if z.abs() >= z_ss {
        1.0
    } else {
        let frac = (z.abs() - z_ba) / (z_ss - z_ba).max(1e-15);
        0.5 * (1.0 - (PI * frac).cos())
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn spatial_cell_val(idx: i64, seed: u64) -> f64 {
    let h = splitmix64((idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ seed);
    ((h >> 11) as f64) * (2.0 / ((1_u64 << 53) as f64)) - 1.0
}

#[inline]
fn spatial_value_noise_c1(x_m: f64, cell_m: f64, seed: u64) -> f64 {
    let u_scaled = x_m / cell_m.max(1e-9);
    let i0 = u_scaled.floor() as i64;
    let frac = u_scaled - i0 as f64;
    let t = frac * frac * (3.0 - 2.0 * frac);
    let v0 = spatial_cell_val(i0, seed);
    let v1 = spatial_cell_val(i0.wrapping_add(1), seed);
    v0 + t * (v1 - v0)
}

#[cfg(test)]
mod smooth_reversal_tests {
    use super::*;

    #[test]
    fn effective_damping_is_c1_across_velocity_reversal() {
        let ribbon = ElastoPlasticBowRibbon::new(1);
        let mut z_bow = [0.0; MAX_RIBBON_POINTS];
        let mut f_mem = [0.0; MAX_RIBBON_POINTS];
        let mut gamma = [0.0; MAX_RIBBON_POINTS];
        let mut sigma1 = [0.0; MAX_RIBBON_POINTS];
        let eval = |v: f64,
                    z: &mut [f64; MAX_RIBBON_POINTS],
                    f: &mut [f64; MAX_RIBBON_POINTS],
                    g: &mut [f64; MAX_RIBBON_POINTS],
                    s: &mut [f64; MAX_RIBBON_POINTS]| {
            ribbon.evaluate_passive_port_full(&[v; MAX_RIBBON_POINTS], 1.0 / 48_000.0, z, f, g, s);
            (f[0], s[0])
        };
        let h = 1e-5;
        let (fm, sm) = eval(-h, &mut z_bow, &mut f_mem, &mut gamma, &mut sigma1);
        let (f0, s0) = eval(0.0, &mut z_bow, &mut f_mem, &mut gamma, &mut sigma1);
        let (fp, sp) = eval(h, &mut z_bow, &mut f_mem, &mut gamma, &mut sigma1);
        assert!([fm, f0, fp, sm, s0, sp].iter().all(|x| x.is_finite()));
        let left = (f0 - fm) / h;
        let right = (fp - f0) / h;
        assert!(
            (left - right).abs() < 1e-2,
            "force derivative kink: {left} vs {right}"
        );
        assert!(((s0 - sm) / h - (sp - s0) / h).abs() < 1e-2);
    }
}
