//! Single air-loaded copper timpani kettle (`ModalBank` + Berger SAV +
//! `HelmholtzCavityPort` + `MalletContactSav` + 3D retarded `ModalRayleighArray`).

use super::kettle_math::{
    air_added_mass_ratio, air_loaded_factor, build_kettle_membrane, build_kettle_modes,
    build_kettle_rayleigh, build_kettle_strikes, find_alpha_11, midi_to_hz, solve_kettle_schur,
};
use super::spec::{KettleGeometry, TimpaniPhysicalParams};
use crate::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, build_piston_area_access, update_piston_area_access, update_point_access,
};
use crate::math::simd;
use crate::phs::radiation::ModalRayleighArray;
use crate::phs::{
    HelmholtzCavityPort, MalletContactSav, ModalAccess, ModalBank, ModalNonlinearity,
    PassiveSubsystem, PrimitiveUsageCounters, SchurPortWorkspace,
};
use std::f64::consts::PI;

/// Number of circular Bessel modes per copper timpani kettle (`80` dense + `80` upper calfskin).
pub const KETTLE_MODES: usize = 160;
/// Number of pre-allocated alternating mallet strike spots around `r_0 ~ 0.74 R`.
pub const KETTLE_STRIKE_SLOTS: usize = 6;
/// Nominal Mylar timpani head Berger modulus numerator calibrated to orchestral 5..12c glide.
pub(crate) const BERGER_EH_TERM: f64 = 7.5e3;
/// Condenser microphone sensitivity normalizing SI Pascals at 1.55 m ORTF into digital headroom
/// (~133 dB SPL peak full-scale for concert orchestral timpani `ff`).
const TIMPANI_MIC_SENS_INV_PA: f64 = 1.0 / 88.0;
const MAX_SR_HZ: f64 = 192_000.0;

/// Complete physical model of one orchestral copper timpani kettle.
#[derive(Clone, Debug)]
pub(crate) struct CopperKettle {
    pub geom: KettleGeometry,
    kettle_idx: usize,
    pub modes: Box<[CircularMembraneMode]>,
    pub membrane: ModalBank,
    pub cavity: HelmholtzCavityPort,
    pub mallet: MalletContactSav,
    pub area_acc: ModalAccess,
    pub strike_accesses: Box<[ModalAccess]>,
    rayleigh: ModalRayleighArray,
    pub ws: SchurPortWorkspace,
    pub g_berger: Box<[f64]>,
    q_dyn_scratch: Box<[f64]>,
    pub base_f11_hz: f64,
    pub current_note: u8,
    pub pitch_ratio_note: f64,
    pub strike_count: usize,
    pub active_strike_slot: usize,
    pub pending_ext_work_j: f64,
    sr: f64,
}

impl CopperKettle {
    /// Constructs one copper kettle tuned to `geom.default_midi`.
    pub fn new(
        geom: KettleGeometry,
        kettle_idx: usize,
        params: &TimpaniPhysicalParams,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let modes = build_kettle_modes(geom);
        let base_f11_hz = midi_to_hz(geom.default_midi);
        let membrane = build_kettle_membrane(&modes, geom, base_f11_hz, params, sample_rate_hz)?;
        let vent_area = PI * 0.005_f64 * 0.005_f64;
        let mut cavity = HelmholtzCavityPort::from_geometry(
            geom.volume_m3,
            vent_area,
            0.018,
            params.kettle_vent_resistance,
        );
        cavity.k_air *= params.kettle_cavity_stiff_scale;
        let mallet = MalletContactSav::new(
            params.mallet_mass_kg,
            params.mallet_stiffness_k,
            params.mallet_exponent_p,
            params.mallet_damping_eta,
        );
        let area_acc =
            build_piston_area_access(&modes, &membrane.inv_mass, membrane.padded_len, -1.0);
        let strike_accesses = build_kettle_strikes(&modes, &membrane, params);
        let rayleigh = build_kettle_rayleigh(
            geom,
            kettle_idx,
            &modes,
            &membrane,
            sample_rate_hz,
            sample_rate_hz.max(MAX_SR_HZ),
        )?;
        let padded = membrane.padded_len;
        Ok(Self {
            geom,
            kettle_idx,
            modes: modes.into_boxed_slice(),
            membrane,
            cavity,
            mallet,
            area_acc,
            strike_accesses,
            rayleigh,
            ws: SchurPortWorkspace::new(3),
            g_berger: vec![0.0_f64; padded].into_boxed_slice(),
            q_dyn_scratch: vec![0.0_f64; KETTLE_MODES].into_boxed_slice(),
            base_f11_hz,
            current_note: geom.default_midi,
            pitch_ratio_note: 1.0,
            strike_count: 0,
            active_strike_slot: 0,
            pending_ext_work_j: 0.0,
            sr: sample_rate_hz,
        })
    }

    /// Rebuilds the 3D retarded [`ModalRayleighArray`] after cold-path parameter updates.
    pub fn rebuild_rayleigh(&mut self) -> Result<(), &'static str> {
        self.rayleigh = build_kettle_rayleigh(
            self.geom,
            self.kettle_idx,
            &self.modes,
            &self.membrane,
            self.sr,
            self.sr.max(MAX_SR_HZ),
        )?;
        Ok(())
    }

    /// Updates all physical kettle parameters in place without heap allocation.
    pub fn update_params_in_place(
        &mut self,
        params: &TimpaniPhysicalParams,
        sample_rate_hz: f64,
        decay_mult: f64,
        bright_shift: f64,
        hard_scale: f64,
        bend_ratio: f64,
    ) -> Result<(), &'static str> {
        let sr_changed = (sample_rate_hz - self.sr).abs() > 1e-6;
        self.sr = sample_rate_hz;
        let alpha11 = find_alpha_11(&self.modes);
        let loaded_11 = air_loaded_factor(
            alpha11,
            1,
            params.membrane_air_mass_coeff,
            params.membrane_air_mass_exp,
            params.membrane_flex_stiffness,
        );
        // Apply physical brightness macro as viscoelastic HF damping slope modulation
        // (preserving pure 3D retarded Rayleigh acoustic radiation without post-EQ filters).
        let eff_sigma_exp = (params.membrane_sigma_freq_exp - 0.55 * bright_shift).clamp(0.15, 2.2);
        for (k, m) in self.modes.iter().enumerate() {
            let mu_air = air_added_mass_ratio(
                m.alpha,
                m.m,
                params.membrane_air_mass_coeff,
                params.membrane_air_mass_exp,
            );
            self.membrane.inv_mass[k] = 1.0 / (m.modal_mass_kg * (1.0 + mu_air));
            let f_ratio = air_loaded_factor(
                m.alpha,
                m.m,
                params.membrane_air_mass_coeff,
                params.membrane_air_mass_exp,
                params.membrane_flex_stiffness,
            ) / loaded_11;
            let f = (self.base_f11_hz * f_ratio * m.split_mult).min(11_800.0);
            self.membrane.freq_hz[k] = f;
            let norm_f = (f / self.base_f11_hz).max(0.5);
            let size_damp = (self.base_f11_hz / 123.47).powf(0.28);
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
                * decay_mult
                * mono_mult
                * norm_f.powf(eff_sigma_exp);
            self.membrane.sigma_s_inv[k] = sig.clamp(0.50, 260.0);
        }
        if let Some(ModalNonlinearity::QuarticStretching { alpha, .. }) =
            &mut self.membrane.nonlinear
        {
            let alpha_nom = BERGER_EH_TERM / (PI * self.geom.radius_m * self.geom.radius_m);
            *alpha = alpha_nom * params.membrane_berger_scale;
        }
        self.membrane
            .set_pitch_ratio(self.pitch_ratio_note * bend_ratio);
        self.membrane.prepare(sample_rate_hz)?;
        self.membrane.sync_sav_from_state();

        let k_nom =
            crate::phs::RHO_AIR * crate::phs::C_AIR * crate::phs::C_AIR / self.geom.volume_m3;
        self.cavity.k_air = k_nom * params.kettle_cavity_stiff_scale;
        self.cavity.r_h = params.kettle_vent_resistance;
        self.cavity.prepare(sample_rate_hz)?;

        self.mallet.mass_kg = params.mallet_mass_kg;
        self.mallet.stiffness_k = (params.mallet_stiffness_k * hard_scale).clamp(1e4, 2.0e8);
        self.mallet.exponent_p = params.mallet_exponent_p;
        self.mallet.damping_eta = params.mallet_damping_eta;

        update_piston_area_access(&mut self.area_acc, &self.modes, &self.membrane.inv_mass, -1.0);
        let r_offs = [-0.032, 0.025, -0.018, 0.035, -0.022, 0.015];
        let thetas = [0.0, 0.24, -0.21, 0.15, -0.12, 0.30];
        for s in 0..KETTLE_STRIKE_SLOTS {
            let r = (params.mallet_strike_radius_frac + r_offs[s]).clamp(0.45, 0.88);
            update_point_access(
                &mut self.strike_accesses[s],
                &self.modes,
                &self.membrane.inv_mass,
                r,
                thetas[s],
                1.0,
            );
        }
        if sr_changed {
            self.rayleigh.prepare(sample_rate_hz)?;
        }
        Ok(())
    }

    /// Launches the felt mallet against this kettle (retuning pedal tension if `note` changed).
    pub fn strike(&mut self, note: u8, velocity: f64, bend_ratio: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        if note != self.current_note {
            self.current_note = note;
            self.pitch_ratio_note = midi_to_hz(note) / self.base_f11_hz;
            let e_mem_before = self.membrane.hamiltonian_energy_j();
            self.membrane
                .set_pitch_ratio(self.pitch_ratio_note * bend_ratio);
            self.membrane.sync_sav_from_state();
            self.pending_ext_work_j += self.membrane.hamiltonian_energy_j() - e_mem_before;
        }
        let slot = self.strike_count % KETTLE_STRIKE_SLOTS;
        self.strike_count = self.strike_count.wrapping_add(1);
        self.active_strike_slot = slot;

        let vel = velocity.clamp(0.0, 1.0);
        let v_mallet = 0.28 + 5.0 * vel.powf(1.26);
        let e_m_before = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s
            + 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        let w_curr = self
            .membrane
            .current_port_displacement(&self.strike_accesses[slot]);
        self.mallet.strike_surface(w_curr - 2.0e-5, v_mallet, w_curr);
        let e_m_after = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s
            + 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        self.pending_ext_work_j += e_m_after - e_m_before;
    }

    /// Advances this kettle by one simultaneous `P <= 3` `PLIM-SAV-PH` Schur step,
    /// returning `((rad_l, rad_r), analytical_dissipated_j)` from 3D retarded ORTF radiation.
    pub fn step_frame(
        &mut self,
        params: &TimpaniPhysicalParams,
        dt: f64,
        lossless: bool,
    ) -> ((f64, f64), f64) {
        let h = 0.5 * dt;
        let slot = self.active_strike_slot;

        let v_plate_n = self.membrane.current_port_displacement(&self.area_acc);
        let p_cav_n = self.cavity.k_air * (self.cavity.q_h - v_plate_n);
        let w_s_n = self
            .membrane
            .current_port_displacement(&self.strike_accesses[slot]);
        let r_berger_n = if let Some((_, g, r_sav)) = self.membrane.eval_sav_gradient() {
            let n = self.g_berger.len().min(g.len());
            self.g_berger[..n].copy_from_slice(&g[..n]);
            r_sav
        } else {
            self.g_berger.fill(0.0);
            0.0
        };

        self.membrane.predict_midpoint_simd(dt);

        let r_h_eff = if lossless { 0.0 } else { self.cavity.r_h };
        let d_h = 1.0 + h * (r_h_eff / self.cavity.mass_h);
        let y_h = 1.0 / (self.cavity.mass_h * d_h);
        let u_h0 = self.cavity.p_h * y_h;

        let v_s0 = self.membrane.gather_port_velocity(&self.strike_accesses[slot]);
        let delta_pred = (self.mallet.pos_m + h * self.mallet.vel_m_s) - (w_s_n + h * v_s0);
        let mut m_active = self.mallet.active && delta_pred > 0.0;
        let (mut g_m, mut r_hc_m) = if m_active {
            let vp = self.mallet.potential(delta_pred);
            let dv = self.mallet.stiffness_k * delta_pred.powf(self.mallet.exponent_p);
            let gm = dv / (2.0 * (vp + self.mallet.shift_c0)).sqrt();
            let rhc = if lossless {
                0.0
            } else {
                self.mallet.damping_eta * dv
            };
            (gm, rhc)
        } else {
            (0.0, 0.0)
        };

        let (p_cav_mid, r_berger_mid, f_mallet) = solve_kettle_schur(
            &self.membrane,
            &self.cavity,
            &self.mallet,
            &self.area_acc,
            &self.strike_accesses[slot],
            &self.g_berger,
            &mut self.ws,
            p_cav_n,
            r_berger_n,
            u_h0,
            y_h,
            delta_pred,
            &mut m_active,
            &mut g_m,
            &mut r_hc_m,
            dt,
            lossless,
        );

        let diss_j = self.commit_step(
            slot,
            p_cav_mid,
            r_berger_n,
            r_berger_mid,
            u_h0,
            y_h,
            m_active,
            g_m,
            r_hc_m,
            f_mallet,
            dt,
            lossless,
        );

        let u_h_mid = u_h0 - h * y_h * p_cav_mid;
        let aperture_flows = [-u_h_mid * params.radiation_cavity_mix];
        // Include exact midpoint external forcing (cavity pressure, Berger tension, mallet)
        // in Newton's 2nd law `dp/dt = -omega_k q_mid - 2 sigma_k p_mid + F_k` via
        // `q_dyn = q_mid - F_k / omega_k`, eliminating spurious DC offset without any HPF.
        for k in 0..KETTLE_MODES {
            let w_k = self.membrane.omega_prewarped[k];
            if w_k > 0.0 {
                let f_k = p_cav_mid * self.area_acc.phi[k]
                    - r_berger_mid * self.g_berger[k]
                    + f_mallet * self.strike_accesses[slot].phi[k];
                self.q_dyn_scratch[k] = self.membrane.q_mid[k] - f_k / w_k;
            } else {
                self.q_dyn_scratch[k] = 0.0;
            }
        }
        let (pl_pa, pr_pa) = self.rayleigh.step_stereo(
            &self.q_dyn_scratch,
            &self.membrane.p_mid[..KETTLE_MODES],
            &aperture_flows,
        );
        (
            (
                pl_pa * TIMPANI_MIC_SENS_INV_PA,
                pr_pa * TIMPANI_MIC_SENS_INV_PA,
            ),
            diss_j,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_step(
        &mut self,
        slot: usize,
        p_cav_mid: f64,
        r_berger_n: f64,
        r_berger_mid: f64,
        u_h0: f64,
        y_h: f64,
        m_active: bool,
        g_m: f64,
        r_hc_m: f64,
        f_mallet: f64,
        dt: f64,
        lossless: bool,
    ) -> f64 {
        let h = 0.5 * dt;
        self.membrane
            .scatter_midpoint_simd(&self.area_acc, p_cav_mid, dt);
        simd::scatter_midpoint_f64(
            self.membrane.simd_level(),
            dt,
            -r_berger_mid,
            &self.membrane.omega_prewarped,
            &self.membrane.inv_mid_denom,
            &self.g_berger,
            &mut self.membrane.q_mid,
            &mut self.membrane.p_mid,
        );
        if m_active {
            self.membrane
                .scatter_midpoint_simd(&self.strike_accesses[slot], f_mallet, dt);
        }
        if let Some(ModalNonlinearity::QuarticStretching { r_sav, .. }) =
            &mut self.membrane.nonlinear
        {
            *r_sav = 2.0 * r_berger_mid - r_berger_n;
        }
        self.membrane.sav_steps_executed += 1;
        self.membrane.reflect_state_simd();

        let mut total_diss = 0.0_f64;
        if !lossless {
            let modal_diss = self.membrane.midpoint_dissipation_j(dt);
            let sav_before = self.membrane.sav_energy_j();
            self.membrane.apply_rsav_relaxation(0.5 * modal_diss);
            let rsav_diss = sav_before - self.membrane.sav_energy_j();
            total_diss += modal_diss + rsav_diss;
        }

        let u_h_mid = u_h0 - h * y_h * p_cav_mid;
        self.cavity.p_h = 2.0 * self.cavity.mass_h * u_h_mid - self.cavity.p_h;
        self.cavity.q_h += dt * u_h_mid;
        self.cavity.steps_executed += 1;
        if !lossless {
            total_diss += self.cavity.neck_dissipation_j(u_h_mid, dt);
        }

        self.mallet.steps_executed += 1;
        if self.mallet.active {
            let inv_m = 1.0 / self.mallet.mass_kg;
            if m_active {
                let v_s_mid = self.membrane.gather_port_velocity(&self.strike_accesses[slot]);
                let v_m_mid = self.mallet.vel_m_s - h * inv_m * f_mallet;
                let w_rel = v_m_mid - v_s_mid;
                self.mallet.r_sav += dt * g_m * w_rel;
                if !lossless {
                    total_diss += dt * r_hc_m * w_rel * w_rel;
                }
            }
            let v_new = self.mallet.vel_m_s - dt * inv_m * f_mallet;
            self.mallet.pos_m += h * (v_new + self.mallet.vel_m_s);
            self.mallet.vel_m_s = v_new;
            if !lossless && self.mallet.pos_m < -0.025 && self.mallet.vel_m_s < 0.0 {
                total_diss += 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s
                    + 0.5 * self.mallet.r_sav * self.mallet.r_sav;
                self.mallet.active = false;
                self.mallet.vel_m_s = 0.0;
                self.mallet.r_sav = 0.0;
            }
        }
        total_diss
    }

    /// Returns `(linear_j, nonlinear_j)` stored inside this copper kettle.
    pub fn energy_parts_j(&self) -> (f64, f64) {
        let sav_b = self.membrane.sav_energy_j();
        let mem_lin = (self.membrane.hamiltonian_energy_j() - sav_b).max(0.0);
        let v_plate = self.membrane.current_port_displacement(&self.area_acc);
        let cav_e = self.cavity.kinetic_energy_j() + self.cavity.coupled_potential_energy_j(v_plate);
        let mal_kin = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s;
        let mal_sav = 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        (mem_lin + cav_e + mal_kin, sav_b + mal_sav)
    }

    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.membrane.usage_counters();
        c.merge(self.cavity.usage_counters());
        c.merge(self.ws.usage_counters());
        c.exciter_steps += self.mallet.steps_executed;
        c
    }

    pub fn reset(&mut self) {
        self.membrane.reset();
        self.cavity.reset();
        self.mallet.reset();
        self.rayleigh.reset();
        self.strike_count = 0;
        self.active_strike_slot = 0;
        self.pending_ext_work_j = 0.0;
    }

    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.membrane.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.mallet.lossless_audit = enabled;
    }
}
