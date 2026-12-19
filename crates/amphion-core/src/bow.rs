//! Bowed stiff-string modal solver grounded in Russo, Ducceschi & Bilbao
//! (IEEE/ACM TASLP, Nemus-Project/EfficientBowedString) with Desvages SI cello strings.

use crate::MacroParams;
use std::f64::consts::{PI, TAU};

pub(crate) const BOW_MODES: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bow {
    pub mu: f64,
    pub force: f64,
    pub velocity: f64,
    pub target_force: f64,
    pub target_velocity: f64,
    pub pressure_scale: f64,
    pub age: f64,
    pub sticks: u64,
    pub steps: u64,
}

impl Default for Bow {
    fn default() -> Self {
        Self {
            mu: 0.006,
            force: 0.0,
            velocity: 0.0,
            target_force: 0.0,
            target_velocity: 0.0,
            pressure_scale: 1.0,
            age: 0.0,
            sticks: 0,
            steps: 0,
        }
    }
}

impl Bow {
    #[allow(clippy::too_many_arguments)]
    pub fn configure(
        &mut self,
        fundamental: f64,
        step_rate: f64,
        params: MacroParams,
        omega: &mut [f64; BOW_MODES],
        sigma: &mut [f64; BOW_MODES],
        shape: &mut [f64; BOW_MODES],
        output: &mut [f64; BOW_MODES],
    ) {
        // Desvages PhD / EfficientBowedString Global.h SI cello strings (C2, G2, D3, A3).
        let strings = [
            (65.406_391, 7.20e-4, 1.3017e4, 172.74, 22.4e9),
            (97.998_859, 6.05e-4, 5.3570e3, 112.67, 8.6e9),
            (146.832_384, 4.40e-4, 4.1104e3, 102.60, 25.0e9),
            (220.000_000, 3.75e-4, 3.7575e3, 153.00, 25.0e9),
        ];
        let (_, r, rho, tension, young_base) = strings
            .iter()
            .rev()
            .find(|s| fundamental >= s.0 * 0.96)
            .copied()
            .unwrap_or(strings[0]);
        let young = young_base * (0.5 + 1.0 * params.resonator_inharmonicity);
        let mu = rho * PI * r * r;
        self.mu = mu;
        let ei = young * PI * r.powi(4) / 4.0;

        let w1 = TAU * fundamental;
        let a = ei / mu;
        let b = tension / mu;
        let k2 = 2.0 * w1 * w1 / (b + (b * b + 4.0 * a * w1 * w1).sqrt()).max(1e-18);
        let length = (PI / k2.sqrt()).clamp(0.08, 1.20);
        let position = 0.085 + 0.085 * params.exciter_position;
        let loss_scale = 1.0 / (0.55 + 0.90 * params.resonator_decay_time);
        let bright_tilt = 1.08 - 0.32 * params.resonator_brightness;
        let max_hz = (step_rate * 0.44).min(16_000.0);

        for i in 0..BOW_MODES {
            let n = (i + 1) as f64;
            let k = n * PI / length;
            let w = (b * k * k + a * k.powi(4)).sqrt();
            if !w.is_finite() || w >= TAU * max_hz {
                omega[i] = 0.0;
                sigma[i] = 0.0;
                shape[i] = 0.0;
                output[i] = 0.0;
                continue;
            }
            omega[i] = 2.0 * step_rate * (w / (2.0 * step_rate)).tan();
            let norm = (2.0 / (mu * length)).sqrt();
            shape[i] = norm * (n * PI * position).sin();
            // Bridge force coupling (-1)^n without comb notches that cancel H2,
            // plus gentle wooden bridge admittance rolloff so H1..H6 form a warm sawtooth.
            let bridge_sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            output[i] = 0.19 * norm * bridge_sign / n.powf(bright_tilt);
            let sigma_air = 2.0 * 1.225 * 1.619e-5 / (rho * r * r)
                + 2.0 * 1.225 * (2.0_f64 * 1.619e-5).sqrt() * w.sqrt() / (rho * r);
            let sigma_int = w / 18_000.0
                + 0.003 * young * rho * PI * PI * r.powi(6) * w.powi(3) / (4.0 * tension * tension);
            sigma[i] = (sigma_air + sigma_int) * loss_scale;
        }
    }

    pub fn launch(&mut self, velocity: f64, params: MacroParams) {
        let accel = (9.5 + 13.0 * params.exciter_friction) * (0.35 + 0.65 * velocity.powf(0.72));
        self.target_force = self.mu * accel;
        self.target_velocity =
            (0.085 + 0.175 * velocity.powf(0.68)) * (0.90 + 0.20 * params.exciter_hardness);
        self.pressure_scale = 1.0;
        self.sticks = 0;
        self.steps = 0;
    }

    pub fn stick_duty(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.sticks as f64 / self.steps as f64
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f64,
        held: bool,
        q: &mut [f64; BOW_MODES],
        p: &mut [f64; BOW_MODES],
        omega: &[f64; BOW_MODES],
        sigma: &[f64; BOW_MODES],
        shape: &[f64; BOW_MODES],
        output: &[f64; BOW_MODES],
    ) -> f64 {
        let ramp = -(-dt / if held { 0.016 } else { 0.045 }).exp_m1();
        let goal_force = if held {
            self.target_force * self.pressure_scale
        } else {
            0.0
        };
        let goal_vel = if held { self.target_velocity } else { 0.0 };
        self.force += (goal_force - self.force) * ramp;
        self.velocity += (goal_vel - self.velocity) * ramp;

        let mut v = 0.0;
        for i in 0..BOW_MODES {
            if omega[i] > 0.0 {
                v += shape[i] * p[i];
            }
        }
        let eta = v - self.velocity;
        if held && self.force > 1e-6 {
            self.steps += 1;
            self.sticks += u64::from(eta.abs() < 0.035);
        }

        let gaussian = 200.0_f64.sqrt() * (-100.0 * eta * eta + 0.5).exp();
        let d = gaussian
            + if eta.abs() < 1e-9 {
                30.0 / PI
            } else {
                0.6 * (eta / 0.02).atan() / (PI * eta)
            };
        let lambda =
            gaussian * (1.0 - 200.0 * eta * eta) + 30.0 / (PI * (2_500.0 * eta * eta + 1.0));

        let vibrato = 2.0_f64.powf(
            (3.0 / 1_200.0) * (TAU * 5.2 * self.age).sin() * (self.age / 0.280).clamp(0.0, 1.0),
        );

        let mut zq = [0.0; BOW_MODES];
        let mut zp = [0.0; BOW_MODES];
        let mut yq = [0.0; BOW_MODES];
        let mut yp = [0.0; BOW_MODES];
        let (mut vt1, mut vt2) = (0.0, 0.0);
        for i in 0..BOW_MODES {
            if omega[i] == 0.0 {
                continue;
            }
            let h = 0.5 * dt * omega[i] * vibrato;
            let loss = 0.5 * dt * sigma[i];
            let inv = 1.0 / (1.0 + loss + h * h);
            let bq = q[i] + h * p[i];
            let bp = -h * q[i]
                + (1.0 - loss) * p[i]
                + 0.5 * dt * self.force * (lambda - 2.0 * d) * shape[i] * v
                + dt * self.force * d * shape[i] * self.velocity;
            zp[i] = inv * (0.5 * dt * self.force * lambda * shape[i]);
            zq[i] = h * zp[i];
            yp[i] = inv * (bp - h * bq);
            yq[i] = bq + h * yp[i];
            vt1 += shape[i] * zp[i];
            vt2 += shape[i] * yp[i];
        }
        let denom = if (1.0 + vt1).abs() > 1e-9 {
            1.0 + vt1
        } else {
            1e-9
        };
        let correction = vt2 / denom;
        let mut out = 0.0;
        for i in 0..BOW_MODES {
            if omega[i] == 0.0 {
                continue;
            }
            q[i] = yq[i] - zq[i] * correction;
            p[i] = yp[i] - zp[i] * correction;
            out += p[i] * output[i];
        }
        self.age += dt;
        out
    }
}
