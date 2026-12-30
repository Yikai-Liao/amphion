//! Exact `f64` CPU reference solvers mirroring the CubeCL GPU kernels algebraically.
//!
//! # Design & Information Hiding
//! - **Hides**: `f64` reference stepping for both [`ModalBodyCpuRef`] (mirroring
//!   [`crate::modal_body::amphion_modal_body_fdn_kernel`]) and [`AiryFvkCpuRef`]
//!   (mirroring [`crate::airy_fvk::amphion_airy_fvk_shell_kernel`]).
//! - **Contract**: Serves strictly as the deterministic offline `f64` cross-backend
//!   Gate-G5 parity oracle (never instantiated as a duplicate runtime CPU resonator mirror).
//! - **Failure**: Constructors return `Err(&'static str)` if configuration or tables fail
//!   validation; stepping methods are infallible and allocation-free.

use crate::airy_fvk::spec::{
    AIRY_RSAV_FRAME_STRIDE, AiryShellConfig, AiryShellDiagnostics, AiryShellTables,
    CompiledAiryTables,
};
use crate::modal_body::{ModalBodyConfig, ModalBodyTables, apply_unitary_mixer_f64};

/// Exact `f64` CPU reference solver matching `amphion_modal_body_fdn_kernel`.
#[derive(Clone, Debug)]
pub struct ModalBodyCpuRef {
    config: ModalBodyConfig,
    tables: ModalBodyTables,
    has_port3: bool,
    fdn_lp_alpha: f64,
    room_mix_start: f64,
    room_mix_end: f64,
    /// Modal energy displacements `q[upper_modes]`.
    pub upper_q: Box<[f64]>,
    /// Modal energy velocities `p[upper_modes]`.
    pub upper_p: Box<[f64]>,
    /// Contiguous FDN delay lines `[fdn_channels * fdn_stride]`.
    pub fdn_buf: Box<[f64]>,
    /// Ring pointers `[fdn_channels]`.
    pub fdn_ptrs: Box<[usize]>,
    /// Passive 1-pole FDN LP filter state `[fdn_channels]`.
    pub fdn_lp_state: Box<[f64]>,
}

impl ModalBodyCpuRef {
    /// Constructs a zeroed `f64` reference engine from validated configuration and tables.
    pub fn new(config: ModalBodyConfig, tables: ModalBodyTables) -> Result<Self, &'static str> {
        tables.validate(&config)?;
        let (um, fc, fs) = (
            config.upper_modes as usize,
            config.fdn_channels as usize,
            config.fdn_stride as usize,
        );
        let has_port3 = tables.has_port3(um);
        let fdn_lp_alpha = tables.fdn_lp_alpha(fc);
        Ok(Self {
            config,
            tables,
            has_port3,
            fdn_lp_alpha,
            room_mix_start: 1.0,
            room_mix_end: 1.0,
            upper_q: vec![0.0_f64; um].into_boxed_slice(),
            upper_p: vec![0.0_f64; um].into_boxed_slice(),
            fdn_buf: vec![0.0_f64; fc * fs].into_boxed_slice(),
            fdn_ptrs: vec![0usize; fc].into_boxed_slice(),
            fdn_lp_state: vec![0.0_f64; fc].into_boxed_slice(),
        })
    }

    /// Configures the per-block smooth passive FDN room-mix ramp `[start, end]` in `[0.0, 2.0]`
    /// (default `(1.0, 1.0)` = nominal calibrated mix, `(0.0, 0.0)` = true dry bypass with FDN flush).
    pub fn set_room_mix_ramp(&mut self, start: f64, end: f64) {
        self.room_mix_start = start.clamp(0.0, 2.0);
        self.room_mix_end = end.clamp(0.0, 2.0);
    }

    /// Resets dynamic state without allocating.
    pub fn reset(&mut self) {
        self.upper_q.fill(0.0);
        self.upper_p.fill(0.0);
        self.fdn_buf.fill(0.0);
        self.fdn_ptrs.fill(0);
        self.fdn_lp_state.fill(0.0);
    }

    /// Steps `frames` audio samples into `out_l`/`out_r` without heap allocation.
    pub fn process_block(
        &mut self,
        frames: usize,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let (um, cm, fc, fs) = (
            self.config.upper_modes as usize,
            self.config.core_modes as usize,
            self.config.fdn_channels as usize,
            self.config.fdn_stride as usize,
        );
        let lossless = self.config.lossless;
        let has_port3 = self.has_port3;
        let drive_stride = if has_port3 { 5 } else { 4 };
        let use_lp = !lossless && self.fdn_lp_alpha < 0.999_999;
        let (up, cr, fp) = (
            &self.tables.upper_params_soa,
            &self.tables.core_rad_soa,
            &self.tables.fdn_params_soa,
        );
        let mut wm = [0.0_f64; 64];

        let rm_is_unity = self.room_mix_start == 1.0 && self.room_mix_end == 1.0;
        let inv_frames = 1.0 / (frames.max(1) as f64);

        for f in 0..frames {
            let db = f * drive_stride;
            let (fv, fh) = (f64::from(drive[db]), f64::from(drive[db + 1]));
            let fl = if has_port3 {
                f64::from(drive[db + 4])
            } else {
                0.0
            };
            let (mut pl, mut pr) = if lossless {
                (0.0, 0.0)
            } else {
                (f64::from(drive[db + 2]), f64::from(drive[db + 3]))
            };

            for m in 0..um {
                let (dm1, sn) = (up[m], up[um + m]);
                let dc = if lossless { 1.0 } else { up[2 * um + m] };
                let (q0, p0) = (self.upper_q[m], self.upper_p[m]);
                let q_rot = q0 + (dm1 * q0 + sn * p0);
                let p_rot = p0 + (dm1 * p0 - sn * q0);
                if lossless {
                    self.upper_q[m] = q_rot;
                    self.upper_p[m] = p_rot;
                } else {
                    self.upper_q[m] = dc * q_rot;
                    let mut p_next = dc * p_rot + fv * up[3 * um + m] + fh * up[4 * um + m];
                    if has_port3 {
                        p_next += fl * up[7 * um + m];
                    }
                    self.upper_p[m] = p_next;
                }
            }

            if fc > 0 {
                for c in 0..fc {
                    let mut sample = self.fdn_buf[c * fs + self.fdn_ptrs[c]];
                    if use_lp {
                        self.fdn_lp_state[c] +=
                            self.fdn_lp_alpha * (sample - self.fdn_lp_state[c]);
                        sample = self.fdn_lp_state[c];
                    }
                    wm[c] = sample;
                }
                apply_unitary_mixer_f64(
                    &mut wm[..fc],
                    self.config.mixer_kind,
                    fp[5 * fc],
                    fp[5 * fc + 1],
                );
                let mix = if lossless || rm_is_unity {
                    1.0
                } else {
                    self.room_mix_start
                        + (self.room_mix_end - self.room_mix_start) * ((f + 1) as f64) * inv_frames
                };
                for c in 0..fc {
                    let vb = self.upper_p[c];
                    let (fcos, fsin) = (fp[c], fp[fc + c]);
                    let fgain = if lossless { 1.0 } else { fp[2 * fc + c] };
                    if lossless || rm_is_unity {
                        self.upper_p[c] = fcos * vb + fsin * wm[c];
                        self.fdn_buf[c * fs + self.fdn_ptrs[c]] =
                            fgain * (fcos * wm[c] - fsin * vb);
                        if !lossless {
                            pl += wm[c] * fp[3 * fc + c];
                            pr += wm[c] * fp[4 * fc + c];
                        }
                    } else if mix <= 1e-6 {
                        self.fdn_buf[c * fs + self.fdn_ptrs[c]] = 0.0;
                        self.fdn_lp_state[c] = 0.0;
                    } else {
                        let angle_mix = mix.min(1.5);
                        let sin_cap = std::f64::consts::FRAC_1_SQRT_2;
                        let eff_sin = (fsin * angle_mix).clamp(-sin_cap, sin_cap);
                        let eff_cos = (1.0 - eff_sin * eff_sin).max(0.0).sqrt();
                        self.upper_p[c] = eff_cos * vb + eff_sin * wm[c];
                        self.fdn_buf[c * fs + self.fdn_ptrs[c]] =
                            fgain * (eff_cos * wm[c] - eff_sin * vb);
                        pl += wm[c] * fp[3 * fc + c] * mix;
                        pr += wm[c] * fp[4 * fc + c] * mix;
                    }
                    self.fdn_ptrs[c] += 1;
                    if self.fdn_ptrs[c] >= self.tables.fdn_lens[c] as usize {
                        self.fdn_ptrs[c] = 0;
                    }
                }
            }

            if !lossless {
                for m in 0..um {
                    pl += self.upper_p[m] * up[5 * um + m];
                    pr += self.upper_p[m] * up[6 * um + m];
                }
                for c in 0..cm {
                    let (qb, vb) = (f64::from(core_q[f * cm + c]), f64::from(core_v[f * cm + c]));
                    pl += vb * cr[c] + qb * cr[cm + c];
                    pr += vb * cr[2 * cm + c] + qb * cr[3 * cm + c];
                }
            }
            out_l[f] = pl as f32;
            out_r[f] = pr as f32;
        }

        if fc > 0 && !lossless && self.room_mix_end <= 1e-6 {
            for c in 0..fc {
                let len = self.tables.fdn_lens[c] as usize;
                self.fdn_buf[c * fs..c * fs + len].fill(0.0);
                self.fdn_lp_state[c] = 0.0;
            }
        }
    }

    /// Exact stored Hamiltonian energy (J) across modal bank, FDN delay lines, and 1-pole LP state.
    pub fn energy_j(&self) -> f64 {
        let mut e: f64 = self
            .upper_q
            .iter()
            .zip(&self.upper_p)
            .map(|(&q, &p)| 0.5 * (q * q + p * p))
            .sum();
        let fs = self.config.fdn_stride as usize;
        for (c, &len) in self.tables.fdn_lens.iter().enumerate() {
            for i in 0..(len as usize) {
                e += 0.5 * self.fdn_buf[c * fs + i].powi(2);
            }
        }
        if !self.config.lossless && (1e-12..0.999_999).contains(&self.fdn_lp_alpha) {
            let lp_w = 0.5 * (1.0 - self.fdn_lp_alpha) / self.fdn_lp_alpha;
            for &lp in self.fdn_lp_state.iter() {
                e += lp_w * lp * lp;
            }
        }
        e
    }
}

/// Exact `f64` CPU reference solver matching `amphion_airy_fvk_shell_kernel`.
pub struct AiryFvkCpuRef {
    config: AiryShellConfig,
    compiled: CompiledAiryTables,
    /// Flexural modal displacements `q` `[n_modes]`.
    pub q: Vec<f64>,
    /// Flexural modal velocities `v` `[n_modes]`.
    pub v: Vec<f64>,
    /// Mallet displacement `z_H` (m).
    pub z_h: f64,
    /// Mallet velocity `v_H` (m/s).
    pub v_h: f64,
    /// Shell SAV scalar `r_s`.
    pub r_s: f64,
    /// Mallet SAV scalar `r_H`.
    pub r_h: f64,
}

impl AiryFvkCpuRef {
    /// Creates a CPU `f64` reference solver matching the compiled GPU tables.
    pub fn new(config: AiryShellConfig, tables: &AiryShellTables) -> Result<Self, &'static str> {
        let compiled = tables.compile(&config)?;
        let nm = config.n_modes as usize;
        Ok(Self {
            q: vec![0.0; nm],
            v: vec![0.0; nm],
            z_h: -0.01,
            v_h: 0.0,
            r_s: (2.0 * f64::from(config.c0_shell)).sqrt(),
            r_h: (2.0 * f64::from(config.c0_mallet)).sqrt(),
            config,
            compiled,
        })
    }

    /// Seeds initial modal & mallet state with exact SAV initialization.
    pub fn seed_state(&mut self, q: &[f32], v: &[f32], z_h: f32, v_h: f32) {
        let nm = self.config.n_modes as usize;
        for i in 0..nm {
            self.q[i] = f64::from(q[i]);
            self.v[i] = f64::from(v[i]);
        }
        self.z_h = f64::from(z_h);
        self.v_h = f64::from(v_h);
        let v_s = self.eval_shell_potential(&self.q, None);
        let wh: f64 = (0..nm)
            .map(|i| f64::from(self.compiled.mode_params_soa[2 * nm + i]) * self.q[i])
            .sum();
        let delta = (self.z_h - wh).max(0.0);
        let a = f64::from(self.config.mallet_exponent);
        let v_h_pot = if delta > 0.0 {
            f64::from(self.config.mallet_stiffness) * delta.powf(a + 1.0) / (a + 1.0)
        } else {
            0.0
        };
        self.r_s = (2.0 * (v_s + f64::from(self.config.c0_shell))).sqrt();
        self.r_h = (2.0 * (v_h_pot + f64::from(self.config.c0_mallet))).sqrt();
    }

    /// Steps one block of `frames * oversample` substeps in `f64`.
    pub fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32]) -> AiryShellDiagnostics {
        let (nm, na) = (self.config.n_modes as usize, self.config.n_airy as usize);
        let (dt, c0_s, c0_h) = (
            f64::from(self.config.dt_substep),
            f64::from(self.config.c0_shell),
            f64::from(self.config.c0_mallet),
        );
        let (half_dt, qdt2, inv_mh) = (
            0.5 * dt,
            0.25 * dt * dt,
            1.0 / f64::from(self.config.mallet_mass),
        );
        let (k_h, alpha_h) = (
            f64::from(self.config.mallet_stiffness),
            f64::from(self.config.mallet_exponent),
        );
        let eta_h = if self.config.lossless {
            0.0
        } else {
            f64::from(self.config.mallet_damping_eta)
        };
        let (mut q_star, mut mu_eta, mut g_s, mut y0, mut inv_d) = (
            vec![0.0; nm],
            vec![0.0; na],
            vec![0.0; nm],
            vec![0.0; nm],
            vec![0.0; nm],
        );
        let os = self.config.oversample as usize;
        let mut d_frame_accum = 0.0_f64;

        for step in 0..(self.config.frames as usize * os) {
            let mut wh_star = 0.0;
            for i in 0..nm {
                q_star[i] = self.q[i] + half_dt * self.v[i];
                wh_star += f64::from(self.compiled.mode_params_soa[2 * nm + i]) * q_star[i];
            }
            let v_shell = self.eval_shell_potential(&q_star, Some(&mut mu_eta));
            let inv_sqrt_s = 1.0 / (2.0 * (v_shell + c0_s)).max(1e-30).sqrt();
            let delta_star = (self.z_h + half_dt * self.v_h) - wh_star;
            let (g_h, r_hc) = if delta_star > 0.0 {
                let dv = k_h * delta_star.powf(alpha_h);
                let vh = dv * delta_star / (alpha_h + 1.0);
                (dv / (2.0 * (vh + c0_h)).max(1e-30).sqrt(), eta_h * dv)
            } else {
                (0.0, 0.0)
            };
            let bh = half_dt * g_h * g_h + r_hc;
            let v_h0 = self.v_h - half_dt * inv_mh * g_h * self.r_h;
            let (mut s_gg, mut s_gp, mut s_pp, mut s_gy, mut s_py) = (0.0, 0.0, 0.0, 0.0, 0.0);

            for m in 0..nm {
                let mut dv = 0.0;
                for idx in
                    (self.compiled.adj_ptr[m] as usize)..(self.compiled.adj_ptr[m + 1] as usize)
                {
                    dv += f64::from(self.compiled.adj_weight[idx])
                        * mu_eta[self.compiled.adj_airy[idx] as usize]
                        * q_star[self.compiled.adj_partner[idx] as usize];
                }
                for idx in (self.compiled.adj_curv_ptr[m] as usize)
                    ..(self.compiled.adj_curv_ptr[m + 1] as usize)
                {
                    dv += f64::from(self.compiled.adj_curv_weight[idx])
                        * mu_eta[self.compiled.adj_curv_airy[idx] as usize];
                }
                g_s[m] = dv * inv_sqrt_s;
                let om = f64::from(self.compiled.mode_params_soa[m]);
                let sig = if self.config.lossless {
                    0.0
                } else {
                    f64::from(self.compiled.mode_params_soa[nm + m])
                };
                let phi = f64::from(self.compiled.mode_params_soa[2 * nm + m]);
                inv_d[m] = 1.0 / (1.0 + dt * sig + (half_dt * om).powi(2));
                y0[m] = inv_d[m]
                    * (self.v[m] - half_dt * om * om * self.q[m] - half_dt * g_s[m] * self.r_s
                        + half_dt * phi * g_h * self.r_h);
                s_gg += inv_d[m] * g_s[m] * g_s[m];
                s_gp += inv_d[m] * g_s[m] * phi;
                s_pp += inv_d[m] * phi * phi;
                s_gy += g_s[m] * y0[m];
                s_py += phi * y0[m];
            }

            let (m00, m01, m10, m11) = (
                1.0 + qdt2 * s_gg,
                -half_dt * bh * s_gp,
                -qdt2 * s_gp,
                1.0 + half_dt * bh * (inv_mh + s_pp),
            );
            let det = m00 * m11 - m01 * m10;
            let alpha_s = (m11 * s_gy - m01 * (v_h0 - s_py)) / det;
            let alpha_h_sol = (m00 * (v_h0 - s_py) - m10 * s_gy) / det;
            let vh_mid = v_h0 - half_dt * inv_mh * bh * alpha_h_sol;
            self.z_h += dt * vh_mid;
            self.v_h = 2.0 * vh_mid - self.v_h;
            self.r_s += dt * alpha_s;
            self.r_h += dt * g_h * alpha_h_sol;

            let (mut fl, mut fr, mut d_mod, mut wh_next) = (0.0, 0.0, 0.0, 0.0);
            for m in 0..nm {
                let sig = if self.config.lossless {
                    0.0
                } else {
                    f64::from(self.compiled.mode_params_soa[nm + m])
                };
                let phi = f64::from(self.compiled.mode_params_soa[2 * nm + m]);
                let v_mid = y0[m] - qdt2 * inv_d[m] * g_s[m] * alpha_s
                    + half_dt * inv_d[m] * bh * phi * alpha_h_sol;
                self.q[m] += dt * v_mid;
                self.v[m] = 2.0 * v_mid - self.v[m];
                fl += v_mid * f64::from(self.compiled.mode_params_soa[3 * nm + m]);
                fr += v_mid * f64::from(self.compiled.mode_params_soa[4 * nm + m]);
                d_mod += 2.0 * dt * sig * v_mid * v_mid;
                wh_next += phi * self.q[m];
            }
            let is_frame_end = (step + 1) % os == 0;
            let is_rsav_step = (step + 1) % (os * AIRY_RSAV_FRAME_STRIDE as usize) == 0;
            if is_frame_end {
                let fi = (step + 1) / os - 1;
                out_l[fi] = fl as f32;
                out_r[fi] = fr as f32;
            }
            if !self.config.lossless {
                d_frame_accum += (d_mod + dt * r_hc * alpha_h_sol * alpha_h_sol).max(0.0);
                if is_rsav_step {
                    let d_total = d_frame_accum;
                    d_frame_accum = 0.0;
                    let dn = self.z_h - wh_next;
                    let vhn = if dn > 0.0 {
                        k_h * dn.powf(alpha_h + 1.0) / (alpha_h + 1.0)
                    } else {
                        0.0
                    };
                    let rh_new = (2.0 * (vhn + c0_h))
                        .max(1e-30)
                        .sqrt()
                        .min((self.r_h * self.r_h + d_total).max(1e-30).sqrt());
                    let used_h = (0.5 * (rh_new * rh_new - self.r_h * self.r_h)).max(0.0);
                    self.r_h = rh_new;
                    let vsn = self.eval_shell_potential(&self.q, None);
                    let rem = (d_total - used_h).max(0.0);
                    self.r_s = (2.0 * (vsn + c0_s))
                        .max(1e-30)
                        .sqrt()
                        .min((self.r_s * self.r_s + 2.0 * rem).max(1e-30).sqrt());
                }
            }
        }
        self.diagnostics()
    }

    fn eval_shell_potential(&self, q: &[f64], mut out_mu_eta: Option<&mut [f64]>) -> f64 {
        let mut v_shell = 0.0;
        for (p, &mu) in self.compiled.mu_p.iter().enumerate() {
            let mut eta = 0.0;
            for idx in (self.compiled.row_ptr[p] as usize)..(self.compiled.row_ptr[p + 1] as usize)
            {
                eta += f64::from(self.compiled.gamma_val[idx])
                    * q[self.compiled.col_j[idx] as usize]
                    * q[self.compiled.col_k[idx] as usize];
            }
            for idx in
                (self.compiled.curv_ptr[p] as usize)..(self.compiled.curv_ptr[p + 1] as usize)
            {
                eta += f64::from(self.compiled.curv_val[idx])
                    * q[self.compiled.curv_mode[idx] as usize];
            }
            let me = f64::from(mu) * eta;
            if let Some(buf) = out_mu_eta.as_deref_mut() {
                buf[p] = me;
            }
            v_shell += 0.25 * me * eta;
        }
        v_shell
    }

    /// Returns exact discrete Hamiltonian energy diagnostics of the current `f64` state.
    pub fn diagnostics(&self) -> AiryShellDiagnostics {
        let nm = self.config.n_modes as usize;
        let mut e_lin = 0.5 * f64::from(self.config.mallet_mass) * self.v_h * self.v_h;
        for i in 0..nm {
            let oq = f64::from(self.compiled.mode_params_soa[i]) * self.q[i];
            e_lin += 0.5 * (oq * oq + self.v[i] * self.v[i]);
        }
        let (e_rs, e_rh) = (0.5 * self.r_s * self.r_s, 0.5 * self.r_h * self.r_h);
        AiryShellDiagnostics {
            energy_total_j: e_lin + e_rs + e_rh,
            energy_linear_j: e_lin,
            energy_shell_sav_j: e_rs,
            energy_mallet_sav_j: e_rh,
            mallet_pos_m: self.z_h as f32,
            mallet_vel_mps: self.v_h as f32,
            gpu_duration_ns: 0,
        }
    }
}
