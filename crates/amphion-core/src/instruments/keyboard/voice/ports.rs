//! Free-vibration passive port couplings for [`KeyVoice`]: Kirchhoff-Carrier SAV tension
//! modulation, bridge-pin microslip, nonlinear felt damper contact, and longitudinal precursors.

use super::super::piano_spec::{LONG_MODES, MAX_PARTIALS, PianoPhysicalSpec};
use super::super::string_scale::KeyScale;
use super::{KeyVoice, PianoMacroMods};
use crate::phs::{DiracJunction, ModalBank, PrimitiveUsageCounters};

impl KeyVoice {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_free(
        &mut self,
        ki: usize,
        sc: &KeyScale,
        spec: &PianoPhysicalSpec,
        core_board: &mut ModalBank,
        dt: f64,
        lossless: bool,
        mods: &PianoMacroMods,
        counters: &mut PrimitiveUsageCounters,
    ) -> (f64, f64) {
        for slot in &mut self.slots {
            slot.step_exact_simd(None);
        }
        let n_act = self.active_partials;
        let (sl1, highest_live, max_q) =
            self.step_sav_cayley(sc, n_act, dt, lossless, mods.sav_scale, counters);
        let check_damper = sc.has_damper && self.damper_gap_m < 0.0024 && n_act > 0;
        let (wd, vd) = if check_damper {
            self.gather_damper_state(sc, n_act)
        } else {
            ([0.0; 3], [0.0; 3])
        };
        let (mut net_fv, net_fh) = if n_act > 0 {
            let (fv, fh) = self.couple_bridge_ports(sc, core_board, n_act, dt, counters);
            self.step_pin_microslip(sc, n_act, dt, lossless, mods.hyst_scale, counters);
            (fv, fh)
        } else {
            (0.0, 0.0)
        };
        if check_damper {
            self.step_damper_contact(sc, n_act, dt, &wd, &vd);
        } else {
            self.psi_damper = [0.0; 3];
        }
        self.active_partials = highest_live;
        if ki <= spec.strings.long_precursor_top_key && spec.strings.long_coupling_gain > 0.0 {
            net_fv += self.step_longitudinal(sc, core_board, sl1, dt, counters);
        }
        if (highest_live == 0 || max_q < 1.0e-7) && !self.key_down {
            self.active = false;
        }
        (net_fv, net_fh)
    }

    fn gather_damper_state(&self, sc: &KeyScale, n_act: usize) -> ([f64; 3], [f64; 3]) {
        let (mut wd, mut vd) = ([0.0_f64; 3], [0.0_f64; 3]);
        for m in 0..sc.n_slots {
            let (mut w_m, mut v_m) = (0.0_f64, 0.0_f64);
            for k in 0..n_act {
                w_m += sc.damper_disp_proj[k] * self.slots[m].q[k];
                v_m += sc.damper_vel_norm[k] * self.slots[m].p[k];
            }
            wd[m] = w_m;
            vd[m] = v_m;
        }
        (wd, vd)
    }

    fn step_sav_cayley(
        &mut self,
        sc: &KeyScale,
        n_act: usize,
        dt: f64,
        lossless: bool,
        sav_scale: f64,
        counters: &mut PrimitiveUsageCounters,
    ) -> (f64, usize, f64) {
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        let pref = 0.5 * sc.sav_sqrt_eal * sav_scale * inv_sqrt_m;
        let mut b_vec = [0.0_f64; MAX_PARTIALS];
        let (mut a_sav, mut f_sav0, mut sl1, mut highest_live, mut max_q) =
            (0.0, 0.0, 0.0, 0usize, 0.0_f64);
        for k in 0..n_act {
            let inv_w_sm = inv_sqrt_m / sc.part_omega0[k];
            let (mut q_proj, mut p_proj, mut amp) = (0.0, 0.0, 0.0_f64);
            for m in 0..sc.n_slots {
                let (q, p) = (self.slots[m].q[k], self.slots[m].p[k]);
                q_proj += sc.pol_gamma[m] * q;
                p_proj += sc.pol_gamma[m] * p;
                amp = amp.max((q.abs() + p.abs()) * inv_w_sm);
            }
            if lossless || amp > 1.0e-7 {
                highest_live = k + 1;
            }
            max_q = max_q.max(amp);
            let q_disp = q_proj * inv_w_sm;
            let sk = sc.slope_k[k];
            if k == 0 {
                sl1 = sk * q_disp;
            }
            let bk = pref * (sk * sk) * q_disp;
            b_vec[k] = bk;
            a_sav += sc.n_slots as f64 * bk * bk;
            f_sav0 += bk * p_proj;
        }
        if n_act > 0 {
            let (_, psi_bar) =
                DiracJunction::cayley_2way_counted(counters, a_sav, 1.0, f_sav0, self.psi_sav, dt);
            let psi_plus = 2.0 * psi_bar - self.psi_sav;
            self.psi_sav = if lossless {
                psi_plus
            } else {
                psi_plus * sc.sav_loss_decay
            };
            for k in 0..n_act {
                let dp = dt * psi_bar * b_vec[k];
                for m in 0..sc.n_slots {
                    self.slots[m].p[k] -= sc.pol_gamma[m] * dp;
                }
            }
        }
        (sl1, highest_live, max_q)
    }

    fn step_pin_microslip(
        &mut self,
        sc: &KeyScale,
        n_act: usize,
        dt: f64,
        lossless: bool,
        hyst_scale: f64,
        counters: &mut PrimitiveUsageCounters,
    ) {
        let a_pin = sc.pin_inv_m_cum[n_act];
        if a_pin <= 1.0e-16 {
            return;
        }
        let mut f_pin0 = 0.0_f64;
        for k in 0..n_act {
            let vp: f64 = (0..sc.n_slots)
                .map(|m| sc.pol_gamma[m] * self.slots[m].p[k])
                .sum();
            f_pin0 += sc.pin_phi_norm[k] * vp;
        }
        let (fp_mid, s_mid) =
            DiracJunction::cayley_2way_counted(counters, a_pin, 1.0, f_pin0, self.pin_bristle, dt);
        for k in 0..n_act {
            let dp = dt * s_mid * sc.pin_phi_norm[k];
            for m in 0..sc.n_slots {
                self.slots[m].p[k] -= sc.pol_gamma[m] * dp;
            }
        }
        let s_next = self.pin_bristle + dt * fp_mid;
        self.pin_bristle = if lossless {
            s_next
        } else {
            s_next
                / (1.0
                    + dt * sc.pin_dissipation_rate * hyst_scale * (1.0 + 2500.0 * s_next * s_next))
        };
    }

    fn step_damper_contact(
        &mut self,
        sc: &KeyScale,
        n_act: usize,
        dt: f64,
        wd: &[f64; 3],
        vd: &[f64; 3],
    ) {
        let gd = self.damper_gap_m;
        let delta0 = (-gd).max(0.0);
        let f0_static = if delta0 > 0.0 {
            sc.damper_k * delta0.powf(sc.damper_alpha)
        } else {
            0.0
        };
        let w_inv_m = sc.damper_inv_m_cum[n_act];
        let eq_pref = (0.5 * sc.damper_k * (sc.damper_alpha + 1.0)).sqrt();
        let psi_pref = (2.0 * sc.damper_k / (sc.damper_alpha + 1.0)).sqrt();
        for m in 0..sc.n_slots {
            let eta_d = (wd[m] - gd).max(0.0);
            if eta_d > 0.0 || delta0 > 0.0 {
                let g_q = if eta_d > 1.0e-11 {
                    eq_pref * eta_d.powf(0.5 * (sc.damper_alpha - 1.0))
                } else {
                    0.0
                };
                let r_d = if eta_d > 1.0e-11 {
                    sc.damper_c * eta_d.powf(0.65)
                } else {
                    0.0
                };
                let diss = 0.5 * dt * g_q * g_q + r_d;
                let f_dm = ((g_q * self.psi_damper[m] - f0_static) + diss * vd[m])
                    / (1.0 + 0.5 * dt * w_inv_m * diss);
                for k in 0..n_act {
                    self.slots[m].p[k] -= dt * f_dm * sc.damper_vel_norm[k];
                }
                let wd_est = wd[m] + 0.5 * dt * (2.0 * vd[m] - dt * w_inv_m * f_dm);
                let eta_next = (wd_est - gd).max(0.0);
                self.psi_damper[m] = if eta_next > 0.0 {
                    psi_pref * eta_next.powf(0.5 * (sc.damper_alpha + 1.0))
                } else {
                    0.0
                };
            } else {
                self.psi_damper[m] = 0.0;
            }
        }
    }

    fn step_longitudinal(
        &mut self,
        sc: &KeyScale,
        core_board: &mut ModalBank,
        sl1: f64,
        dt: f64,
        counters: &mut PrimitiveUsageCounters,
    ) -> f64 {
        let Some(ref mut lb) = self.long_bank else {
            return 0.0;
        };
        lb.step_exact_simd(None);
        let (nf_slots, b_sb, inv_sqrt_m) = (
            sc.n_slots as f64,
            sc.bridge_sb_inv_mass,
            1.0 / sc.sqrt_m_single,
        );
        let mut net_fv = 0.0_f64;
        for m in 0..LONG_MODES {
            if lb.omega_prewarped[m] <= 0.0 {
                continue;
            }
            let mut vl = lb.p[m];
            let kt = if m % 2 == 0 && self.active_partials >= 2 {
                1
            } else {
                0
            };
            if kt < self.active_partials && sl1.abs() > 1.0e-12 {
                let g_tl =
                    (if m % 2 == 0 { 1.0 } else { 0.5 }) * sc.long_tl_base * sl1 / (m + 1) as f64;
                let g_norm = g_tl * inv_sqrt_m;
                let vp: f64 = (0..sc.n_slots)
                    .map(|ms| sc.pol_gamma[ms] * self.slots[ms].p[kt])
                    .sum();
                let (lam_mid, vl_mid) = DiracJunction::cayley_2way_counted(
                    counters,
                    nf_slots * g_norm * g_norm,
                    1.0,
                    g_norm * vp,
                    vl,
                    dt,
                );
                for ms in 0..sc.n_slots {
                    self.slots[ms].p[kt] -= sc.pol_gamma[ms] * dt * g_norm * vl_mid;
                }
                vl += dt * lam_mid;
            }
            let kap_l = sc.long_bridge_kappa[m];
            if kap_l != 0.0 {
                let v_sb: f64 = sc
                    .sb_coupling
                    .iter()
                    .zip(&core_board.p[..sc.sb_coupling.len()])
                    .map(|(a, b)| a * b)
                    .sum();
                let (fl_mid, vsb_mid) = DiracJunction::cayley_2way_counted(
                    counters,
                    kap_l * kap_l,
                    b_sb,
                    kap_l * vl,
                    v_sb,
                    dt,
                );
                net_fv += fl_mid;
                vl -= dt * kap_l * vsb_mid;
                for (p_b, &c) in core_board.p.iter_mut().zip(&sc.sb_coupling) {
                    *p_b += dt * c * fl_mid;
                }
            }
            lb.p[m] = vl;
        }
        net_fv
    }
}
