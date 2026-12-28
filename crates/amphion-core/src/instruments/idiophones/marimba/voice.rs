//! Single rosewood bar + soft yarn `MalletContactSav` + bidirectional Dirac-coupled
//! quarter-wave `HelmholtzCavityPort` voice for [`super::Marimba`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Exact simultaneous 2-port Schur coupling (`mallet` + `tube`) during
//!   yarn contact (`delta_pred > 0`) and fast-path [`DiracJunction::step_pneumatic_cavity_port`]
//!   during free singing sustain.
//! - **Contract**: Zero heap allocations on re-tuning (`strike_note`) and stepping;
//!   exact `< 1e-12` lossless Hamiltonian conservation and `<= 1e-12` per-step
//!   dissipative monotonicity across both contact and free-ringing regimes.

use super::bar_modes::{
    BarNoteDesign, MARIMBA_MODES_PER_BAR, default_tube_port, design_bar_note,
};
use super::params::MarimbaParams;
use crate::phs::{
    DiracJunction, HelmholtzCavityPort, MalletContactSav, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, SchurPortWorkspace,
    van_walstijn_contact_guard,
};

const MARIMBA_MALLET_SHIFT_C0: f64 = 1.0e-12;

/// One polyphonic free-ringing rosewood bar + tuned quarter-wave resonator tube.
#[derive(Clone, Debug)]
pub(crate) struct MarimbaVoice {
    pub active: bool,
    pub note: u8,
    pub age_frames: u64,
    pub bar: ModalBank,
    pub mallet_access: ModalAccess,
    pub tube_access: ModalAccess,
    pub mallet: MalletContactSav,
    pub tube: HelmholtzCavityPort,
    pub ws: SchurPortWorkspace,
    pub design: BarNoteDesign,
    pub lossless_audit: bool,
}

impl MarimbaVoice {
    /// Pre-allocates one idle rosewood bar voice at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64, params: &MarimbaParams) -> Result<Self, &'static str> {
        let design = design_bar_note(48, params, 0.44, 0.5, 1.0, 1.0, 0.7);
        let bar = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: design.freq_hz.to_vec(),
                sigma_s_inv: design.sigma_s_inv.to_vec(),
                inv_mass: vec![1.0; MARIMBA_MODES_PER_BAR],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let mallet_access = ModalAccess::from_shapes(&design.phi_mallet, &bar);
        let tube_access = ModalAccess::from_shapes(&design.phi_tube, &bar);
        let mut mallet = MalletContactSav::new(
            params.mallet_mass_kg,
            params.mallet_stiffness_k,
            params.mallet_exponent_p,
            params.mallet_damping_eta,
        );
        mallet.shift_c0 = MARIMBA_MALLET_SHIFT_C0;
        mallet.reset();
        let tube = default_tube_port(params);
        Ok(Self {
            active: false,
            note: 48,
            age_frames: 0,
            bar,
            mallet_access,
            tube_access,
            mallet,
            tube,
            ws: SchurPortWorkspace::new(2),
            design,
            lossless_audit: false,
        })
    }

    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.bar.prepare(sample_rate_hz)?;
        self.tube.prepare(sample_rate_hz)?;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.age_frames = 0;
        self.bar.reset();
        self.mallet.reset();
        self.tube.reset();
    }

    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.bar.set_lossless_audit(enabled);
        self.mallet.lossless_audit = enabled;
        self.tube.set_lossless_audit(enabled);
    }

    /// Reconfigures this voice in place (zero allocations!) and strikes `note` with yarn mallet.
    #[allow(clippy::too_many_arguments)]
    pub fn strike_note(
        &mut self,
        note: u8,
        velocity: f64,
        params: &MarimbaParams,
        sample_rate_hz: f64,
        pitch_ratio: f64,
        strike_pos: f64,
        inharm_macro: f64,
        decay_scale: f64,
        bright_scale: f64,
        stereo_width: f64,
        hardness: f64,
        friction: f64,
    ) {
        self.bar.reset();
        self.tube.reset();
        let design = design_bar_note(
            note,
            params,
            strike_pos,
            inharm_macro,
            decay_scale,
            bright_scale,
            stereo_width,
        );
        self.design = design;
        self.note = note;
        self.active = true;
        self.age_frames = 0;

        let n = MARIMBA_MODES_PER_BAR.min(self.bar.padded_len);
        for k in 0..n {
            self.bar.freq_hz[k] = design.freq_hz[k];
            self.bar.sigma_s_inv[k] = design.sigma_s_inv[k];
            self.mallet_access.phi[k] = design.phi_mallet[k];
            self.tube_access.phi[k] = design.phi_tube[k];
        }
        self.mallet_access.eff_inv_mass = self.mallet_access.phi.iter().map(|&v| v * v).sum();
        self.tube_access.eff_inv_mass = self.tube_access.phi.iter().map(|&v| v * v).sum();
        self.bar.pitch_ratio = pitch_ratio.clamp(0.0625, 16.0);
        let _ = self.bar.prepare(sample_rate_hz);

        self.tube.mass_h = design.tube_mass_h;
        self.tube.k_air = design.tube_k_air;
        self.tube.r_h = design.tube_r_h;
        self.tube.lossless_audit = self.lossless_audit;

        self.mallet.mass_kg = params.mallet_mass_kg;
        self.mallet.stiffness_k = params.mallet_stiffness_k * hardness * hardness;
        self.mallet.exponent_p = params.mallet_exponent_p;
        self.mallet.damping_eta = params.mallet_damping_eta * friction;
        self.mallet.lossless_audit = self.lossless_audit;

        let v_curved = velocity.clamp(0.01, 1.0).powf(params.velocity_curve);
        let v_strike = 3.25 * v_curved;
        let w_curr = self.bar.current_port_displacement(&self.mallet_access);
        self.mallet
            .strike_surface(w_curr - 0.0005, v_strike, w_curr);
    }

    /// Advances one sample (`dt = 1 / sr`) and returns `(out_l, out_r)`.
    pub fn step(&mut self, dt: f64) -> (f64, f64) {
        if !self.active {
            return (0.0, 0.0);
        }
        self.age_frames += 1;
        let p_cav_mid = self.step_coupled_physics(dt);

        // Passive subnormal flush every 32 frames eliminates x86-64 denormal CPU stalls!
        if !self.lossless_audit && self.age_frames % 32 == 0 {
            let n = MARIMBA_MODES_PER_BAR.min(self.bar.padded_len);
            for k in 0..n {
                if self.bar.q[k].abs() < 1.0e-22 {
                    self.bar.q[k] = 0.0;
                }
                if self.bar.p[k].abs() < 1.0e-22 {
                    self.bar.p[k] = 0.0;
                }
            }
            if self.age_frames > 16_000 && !self.mallet.active && self.total_energy_j() < 1.0e-18 {
                self.bar.reset();
                self.tube.reset();
                self.active = false;
                return (0.0, 0.0);
            }
        }

        let mut bar_sig = 0.0_f64;
        let n = MARIMBA_MODES_PER_BAR.min(self.bar.padded_len);
        for k in 0..n {
            bar_sig += self.bar.p[k] * self.design.rad_bar[k];
        }
        let tube_sig = p_cav_mid * self.design.tube_rad_scale;
        let mono = bar_sig + tube_sig;
        (mono * self.design.pan_l, mono * self.design.pan_r)
    }

    fn step_coupled_physics(&mut self, dt: f64) -> f64 {
        let h = 0.5 * dt;
        let near_bar = self.mallet.active && (self.mallet.pos_m > -0.02 || self.mallet.vel_m_s > 0.0);
        if !near_bar {
            return DiracJunction::step_pneumatic_cavity_port(
                &mut self.tube,
                &mut self.bar,
                &self.tube_access,
                None,
                dt,
            );
        }

        let w_m_n = self.bar.current_port_displacement(&self.mallet_access);
        let w_t_n = self.bar.current_port_displacement(&self.tube_access);
        self.bar.predict_midpoint_simd(dt);
        let v_m0 = self.bar.gather_port_velocity(&self.mallet_access);
        let delta_pred = (self.mallet.pos_m + h * self.mallet.vel_m_s) - (w_m_n + h * v_m0);

        if delta_pred <= 0.0 {
            self.mallet.pos_m += dt * self.mallet.vel_m_s;
            if self.mallet.pos_m <= -0.02 && self.mallet.vel_m_s <= 0.0 {
                self.mallet.active = false;
            }
            return DiracJunction::step_pneumatic_cavity_port(
                &mut self.tube,
                &mut self.bar,
                &self.tube_access,
                None,
                dt,
            );
        }

        self.step_simultaneous_mallet_and_tube(dt, delta_pred, v_m0, w_t_n)
    }

    fn step_simultaneous_mallet_and_tube(
        &mut self,
        dt: f64,
        delta_pred: f64,
        v_m0: f64,
        w_t_n: f64,
    ) -> f64 {
        let h = 0.5 * dt;
        let v_t0 = self.bar.gather_port_velocity(&self.tube_access);
        let y_mm = self.bar.port_mobility(&self.mallet_access, &self.mallet_access);
        let y_mt = self.bar.port_mobility(&self.mallet_access, &self.tube_access);
        let y_tt = self.bar.port_mobility(&self.tube_access, &self.tube_access);

        let v_p = self.mallet.potential(delta_pred);
        let dv = self.mallet.stiffness_k * delta_pred.powf(self.mallet.exponent_p);
        let g_h = dv / (2.0 * (v_p + self.mallet.shift_c0)).max(1e-30).sqrt();
        let r_hc = if self.lossless_audit {
            0.0
        } else {
            self.mallet.damping_eta * dv
        };
        let b_m = h * g_h * g_h + r_hc;
        let inv_m = 1.0 / self.mallet.mass_kg;

        let r_eff = if self.lossless_audit { 0.0 } else { self.tube.r_h };
        let d_h = 1.0 + h * (r_eff / self.tube.mass_h);
        let y_h = 1.0 / (self.tube.mass_h * d_h);
        let u_h_0 = self.tube.p_h * y_h;
        let p_c0 = self.tube.k_air * (self.tube.q_h - w_t_n);
        let f_m0 = g_h * self.mallet.r_sav;

        // Exact 2-port Schur solve coupling yarn mallet + pneumatic quarter-wave tube!
        self.ws.clear(2);
        self.ws.w0[0] = (self.mallet.vel_m_s - h * inv_m * f_m0)
            - (v_m0 + h * (y_mm * f_m0 + y_mt * p_c0));
        self.ws.w0[1] =
            (u_h_0 - h * y_h * p_c0) - (v_t0 + h * (y_mt * f_m0 + y_tt * p_c0));
        self.ws.y_port[0][0] = inv_m + y_mm;
        self.ws.y_port[0][1] = y_mt;
        self.ws.y_port[1][0] = y_mt;
        self.ws.y_port[1][1] = y_h + y_tt;
        self.ws.k_port[0][0] = -b_m;
        self.ws.k_port[1][1] = -h * self.tube.k_air;
        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        let w_rel = self.ws.w_sol[0];
        let w_cav = self.ws.w_sol[1];
        let r_h_mid = self.mallet.r_sav + h * g_h * w_rel;
        let f_m = f_m0 + b_m * w_rel;
        let p_c = p_c0 + h * self.tube.k_air * w_cav;

        if !self.lossless_audit
            && (!van_walstijn_contact_guard(
                delta_pred,
                self.mallet.r_sav,
                r_h_mid,
                self.mallet.shift_c0,
            ) || f_m < 0.0)
        {
            self.mallet.pos_m += dt * self.mallet.vel_m_s;
            return DiracJunction::step_pneumatic_cavity_port(
                &mut self.tube,
                &mut self.bar,
                &self.tube_access,
                None,
                dt,
            );
        }

        self.mallet.steps_executed += 1;
        self.mallet.r_sav += dt * g_h * w_rel;
        let v_h_new = self.mallet.vel_m_s - dt * inv_m * f_m;
        self.mallet.pos_m += 0.5 * dt * (v_h_new + self.mallet.vel_m_s);
        self.mallet.vel_m_s = v_h_new;

        self.bar.scatter_midpoint_simd(&self.mallet_access, f_m, dt);
        self.bar.scatter_midpoint_simd(&self.tube_access, p_c, dt);
        self.bar.reflect_state_simd();

        let u_h_mid = u_h_0 - h * y_h * p_c;
        self.tube.p_h = 2.0 * self.tube.mass_h * u_h_mid - self.tube.p_h;
        self.tube.q_h += dt * u_h_mid;
        self.tube.steps_executed += 1;
        p_c
    }

    /// Exact stored `(linear_j, nonlinear_j)` for this voice (including coupled pneumatic energy).
    pub fn energy_split_j(&self) -> (f64, f64) {
        if !self.active {
            return (0.0, 0.0);
        }
        let v_plate = self.bar.current_port_displacement(&self.tube_access);
        let tube_e =
            self.tube.kinetic_energy_j() + self.tube.coupled_potential_energy_j(v_plate);
        let mallet_kin = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s;
        let mallet_sav = 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        (self.bar.hamiltonian_energy_j() + tube_e + mallet_kin, mallet_sav)
    }

    /// Total stored Hamiltonian energy of this voice (J).
    #[inline]
    pub fn total_energy_j(&self) -> f64 {
        let (lin, nl) = self.energy_split_j();
        lin + nl
    }

    /// Gate G9 primitive execution counters accumulated by this voice.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.bar.usage_counters();
        c.merge(self.tube.usage_counters());
        c.merge(self.ws.usage_counters());
        c.exciter_steps += self.mallet.steps_executed;
        c
    }
}
