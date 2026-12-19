//! Nonlinear shallow-shell bronze gong grounded in Olivier Doare's ModalDish (2026).

use crate::MacroParams;
use crate::solver::circular_roots;
use std::f64::consts::{PI, TAU};

pub(crate) const GONG_MODES: usize = 64;
const BANDS: usize = 8;
const CASC_WINDOW: usize = 3;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Gong {
    pub casc_inj_w: [f32; GONG_MODES],
    pub active_modes: usize,
    pub env_coef: f64,
    pub gamma_slew: f64,
    pub deplete_per_step: f64,
    pub attack_coef: [f64; BANDS],
    pub release_coef: f64,
    pub env_stretch: f64,
    pub gamma: f64,
    pub prev_band_vel: [f64; BANDS],
    pub gate_env: [f64; BANDS],
    pub mallet_phase: f64,
    pub mallet_inc: f64,
    pub mallet_amp: f64,
    pub mallet_active: bool,
}

impl Default for Gong {
    fn default() -> Self {
        Self {
            casc_inj_w: [0.0; GONG_MODES],
            active_modes: 0,
            env_coef: 0.0,
            gamma_slew: 0.0,
            deplete_per_step: 0.0,
            attack_coef: [0.0; BANDS],
            release_coef: 0.0,
            env_stretch: 0.0,
            gamma: 0.0,
            prev_band_vel: [0.0; BANDS],
            gate_env: [0.0; BANDS],
            mallet_phase: 0.0,
            mallet_inc: 0.0,
            mallet_amp: 0.0,
            mallet_active: false,
        }
    }
}

fn det_phase_cos(index: usize) -> f64 {
    let mut z =
        0x5eed_ca5c_ade1_u64.wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
    (TAU * u).cos()
}

impl Gong {
    #[allow(clippy::too_many_arguments)]
    pub fn configure(
        &mut self,
        note: u8,
        bend: f64,
        step_rate: f64,
        params: MacroParams,
        omega: &mut [f64; GONG_MODES],
        nu_out: &mut [f64; GONG_MODES],
        zeta_out: &mut [f64; GONG_MODES],
        hit_weight: &mut [f64; GONG_MODES],
        casc_src_w: &mut [f64; GONG_MODES],
        radiation: &mut [f64; GONG_MODES],
    ) {
        let f1 = 82.0 * 2.0_f64.powf((f64::from(note) - 43.0 + bend * 2.0) / 24.0);
        let roots = circular_roots();
        let stiffness = 0.21 + 0.09 * params.resonator_inharmonicity;
        let decay_scale = 0.45 + 1.15 * params.resonator_decay_time;
        let zeta_v = 2.1e-4 / decay_scale;
        let zeta_m = 1.4e-5 / decay_scale;
        let position = 0.22 + 0.36 * params.exciter_position;
        let max_hz = (step_rate * 0.44).min(14_000.0);

        self.env_coef = -(-1.0 / (0.020 * step_rate)).exp_m1();
        self.gamma_slew = -(-1.0 / (0.002_988 * step_rate)).exp_m1();
        self.deplete_per_step = -(-1.0 / (0.0694 * step_rate)).exp_m1();
        for b in 0..BANDS {
            let tau_att = 0.032 * (b.max(1) as f64);
            self.attack_coef[b] = -(-1.0 / (tau_att * step_rate)).exp_m1();
        }
        self.release_coef = -(-1.0 / (0.420 * step_rate)).exp_m1();

        let footprint_alpha = 0.22 - 0.14 * params.exciter_hardness;
        self.active_modes = 0;
        for k in 0..GONG_MODES {
            let r = roots[k] / roots[0];
            let nu = 1.0 + stiffness * (r * r - 1.0) + 0.035 * (r - 1.0);
            let freq = f1 * nu;
            if !freq.is_finite() || freq >= max_hz {
                omega[k] = 0.0;
                nu_out[k] = 1.0;
                zeta_out[k] = 0.0;
                hit_weight[k] = 0.0;
                casc_src_w[k] = 0.0;
                self.casc_inj_w[k] = 0.0;
                radiation[k] = 0.0;
                continue;
            }
            self.active_modes = k + 1;
            nu_out[k] = nu;
            omega[k] = TAU * freq;
            let zeta = (zeta_v / nu + zeta_m * nu).clamp(1.5e-5, 0.25);
            zeta_out[k] = zeta;

            let spatial = ((k as f64 + 1.0) * PI * position).sin() * 0.75
                + ((k as f64 * 1.7 + 0.5) * PI * position).cos() * 0.25;
            let mallet_patch = (-(footprint_alpha * (nu - 1.0)).powi(2)).exp();
            hit_weight[k] = spatial * mallet_patch;
            let inj_gain = (zeta / 0.01).sqrt().clamp(1.0 / 32.0, 2.0);
            self.casc_inj_w[k] = if k >= GONG_MODES / BANDS {
                (1.414_213_56 * inj_gain * det_phase_cos(k)) as f32
            } else {
                0.0
            };
            let rad_exp = 0.58 - 0.28 * params.resonator_brightness;
            radiation[k] = 0.34 / nu.powf(rad_exp);
        }

        let per_band = GONG_MODES / BANDS;
        for b in 0..BANDS {
            let start = b * per_band;
            let end = (start + per_band).min(self.active_modes);
            let mut norm = 0.0;
            for k in start..end {
                norm += 1.0 / nu_out[k].max(1e-6);
            }
            let scale = if norm > 0.0 { 3.0 / norm } else { 0.0 };
            for k in start..end {
                casc_src_w[k] = scale / nu_out[k].max(1.0);
            }
        }
    }

    pub fn launch(&mut self, velocity: f64, step_rate: f64, params: MacroParams) {
        let contact_sec = (0.0086 - 0.0042 * params.exciter_hardness) * (1.12 - 0.24 * velocity);
        let samples = (contact_sec * step_rate).max(4.0);
        self.mallet_phase = 0.0;
        self.mallet_inc = 1.0 / samples;
        self.mallet_amp = 42.0 * velocity.powf(0.85);
        self.mallet_active = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f64,
        params: MacroParams,
        q: &mut [f64; GONG_MODES],
        p: &mut [f64; GONG_MODES],
        omega: &[f64; GONG_MODES],
        nu: &[f64; GONG_MODES],
        zeta: &[f64; GONG_MODES],
        hit_weight: &[f64; GONG_MODES],
        casc_src_w: &[f64; GONG_MODES],
        radiation: &[f64; GONG_MODES],
    ) -> f64 {
        if self.active_modes == 0 {
            return 0.0;
        }
        let nonlin = params.body_nonlinearity;
        let per_band = GONG_MODES / BANDS;

        let pulse = if self.mallet_active {
            let f = self.mallet_amp * (PI * self.mallet_phase).sin();
            self.mallet_phase += self.mallet_inc;
            if self.mallet_phase >= 1.0 {
                self.mallet_active = false;
            }
            f
        } else {
            0.0
        };

        let target_gamma = (220.0 * nonlin * self.env_stretch).clamp(0.0, 1.6);
        self.gamma += self.gamma_slew * (target_gamma - self.gamma);

        let mut cascade_fb = [0.0; BANDS];
        if nonlin > 0.0 {
            let drive = 4.5 + 5.5 * nonlin;
            for b in 1..BANDS {
                let low = b.saturating_sub(CASC_WINDOW);
                let mut src = 0.0;
                for c in low..b {
                    src += self.prev_band_vel[c];
                }
                let t = (drive * src).tanh();
                let carrier = t * t * t;
                let target_gate = (10.0 * carrier.abs()).min(1.0);
                let coef = if target_gate > self.gate_env[b] {
                    self.attack_coef[b]
                } else {
                    self.release_coef
                };
                self.gate_env[b] += coef * (target_gate - self.gate_env[b]);
                cascade_fb[b] = nonlin * 680.0 * self.gate_env[b] * carrier;
            }
        } else {
            self.gate_env = [0.0; BANDS];
        }

        let mut band_decay = [1.0; BANDS];
        if nonlin > 0.0 {
            for b in 0..BANDS {
                let mut act = 0.0;
                let mut count = 0usize;
                for t in (b + 1)..BANDS.min(b + 1 + CASC_WINDOW) {
                    act += self.gate_env[t];
                    count += 1;
                }
                if count > 0 {
                    let drop = 0.55 * nonlin * self.deplete_per_step * (act / count as f64);
                    band_decay[b] = (1.0 - drop).clamp(0.92, 1.0);
                }
            }
        }

        let mut energy_before_deplete = 0.0;
        let mut energy_after_deplete = 0.0;
        for k in 0..self.active_modes {
            let b = (k / per_band).min(BANDS - 1);
            energy_before_deplete += 0.5 * (q[k] * q[k] + p[k] * p[k]);
            q[k] *= band_decay[b];
            p[k] *= band_decay[b];
            energy_after_deplete += 0.5 * (q[k] * q[k] + p[k] * p[k]);
        }
        let depleted_budget = (energy_before_deplete - energy_after_deplete).max(0.0);

        let mut dp = [0.0; GONG_MODES];
        if nonlin > 0.0 && depleted_budget > 0.0 {
            let mut raw_after = 0.0;
            let mut base_target = 0.0;
            for k in per_band..self.active_modes {
                let b = (k / per_band).min(BANDS - 1);
                let imp = f64::from(self.casc_inj_w[k]) * cascade_fb[b] * dt;
                dp[k] = imp;
                base_target += 0.5 * p[k] * p[k];
                let np = p[k] + imp;
                raw_after += 0.5 * np * np;
            }
            let added = raw_after - base_target;
            if added > 0.92 * depleted_budget && added > 1e-24 {
                let mut lin = 0.0;
                let mut quad = 0.0;
                for k in per_band..self.active_modes {
                    lin += p[k] * dp[k];
                    quad += 0.5 * dp[k] * dp[k];
                }
                let cap = 0.92 * depleted_budget;
                let s = if quad > 1e-30 {
                    let disc = (lin * lin + 4.0 * quad * cap).max(0.0).sqrt();
                    ((-lin + disc) / (2.0 * quad)).clamp(0.0, 1.0)
                } else if lin > 1e-30 {
                    (cap / lin).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for val in &mut dp[per_band..self.active_modes] {
                    *val *= s;
                }
            }
        }

        let mut stretch = 0.0;
        let mut band_vel = [0.0; BANDS];
        let mut out = 0.0;
        for k in 0..self.active_modes {
            let w0 = omega[k];
            if w0 == 0.0 {
                continue;
            }
            let b = (k / per_band).min(BANDS - 1);
            p[k] += (pulse * hit_weight[k]) * dt + dp[k];
            let glide = (1.0 + self.gamma / (1.0 + 0.18 * (nu[k] - 1.0))).sqrt();
            let angle = w0 * glide * dt;
            let damp = (-zeta[k] * w0 * dt).exp();
            let (s, c) = angle.sin_cos();
            let nq = (c * q[k] + s * p[k]) * damp;
            let np = (c * p[k] - s * q[k]) * damp;
            q[k] = nq;
            p[k] = np;
            stretch += (nq * nq) / nu[k];
            band_vel[b] += casc_src_w[k] * np;
            out += np * radiation[k];
        }
        self.prev_band_vel = band_vel;
        self.env_stretch += self.env_coef * (stretch - self.env_stretch);
        out
    }
}
