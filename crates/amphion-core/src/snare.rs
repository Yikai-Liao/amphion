//! Snare drum membrane and body-coupled wire bed grounded in DrumFoundary (2026)
//! and JaxDiffModal (DAFx 2025 circular Bessel membrane).

use crate::MacroParams;
use crate::solver::circular_roots;
use std::f64::consts::{PI, TAU};

pub(crate) const SNARE_MODES: usize = 64;
const WIRE_STRANDS: usize = 6;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Snare {
    pub active_modes: usize,
    pub stick_phase: f64,
    pub stick_inc: f64,
    pub stick_amp: f64,
    pub stick_active: bool,
    pub glide_oct: f64,
    pub glide_decay: f64,
    pub wire_env: f64,
    pub wire_decay: f64,
    pub snap_env: f64,
    pub snap_decay: f64,
    pub rng_state: u32,
    pub strike_seq: u32,
    pub wire_phases: [f64; WIRE_STRANDS],
    pub wire_inc: [f64; WIRE_STRANDS],
    pub hp_state: f64,
    pub hp_prev: f64,
    pub hp_alpha: f64,
    pub lp_state: f64,
    pub lp_base_hz: f64,
}

impl Default for Snare {
    fn default() -> Self {
        Self {
            active_modes: 0,
            stick_phase: 0.0,
            stick_inc: 0.0,
            stick_amp: 0.0,
            stick_active: false,
            glide_oct: 0.0,
            glide_decay: 0.999,
            wire_env: 0.0,
            wire_decay: 0.999,
            snap_env: 0.0,
            snap_decay: 0.99,
            rng_state: 0x68e3_1da4,
            strike_seq: 0,
            wire_phases: [0.0; WIRE_STRANDS],
            wire_inc: [0.0; WIRE_STRANDS],
            hp_state: 0.0,
            hp_prev: 0.0,
            hp_alpha: 0.95,
            lp_state: 0.0,
            lp_base_hz: 6_500.0,
        }
    }
}

impl Snare {
    fn next_bipolar(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = if x == 0 { 0x9e37_79b9 } else { x };
        (self.rng_state as f64) * (2.0 / 4_294_967_295.0) - 1.0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn configure(
        &mut self,
        note: u8,
        bend: f64,
        step_rate: f64,
        params: MacroParams,
        omega: &mut [f64; SNARE_MODES],
        decay_rate: &mut [f64; SNARE_MODES],
        hit_weight: &mut [f64; SNARE_MODES],
        radiation: &mut [f64; SNARE_MODES],
    ) {
        let f1 = 185.0 * 2.0_f64.powf((f64::from(note) - 38.0 + bend * 2.0) / 28.0);
        let roots = circular_roots();
        let t60_0 = 0.095 + 0.090 * params.resonator_decay_time;
        let tilt = 1.75 - 1.15 * params.exciter_hardness;
        let position = 0.30 + 0.35 * params.exciter_position;
        let max_hz = (step_rate * 0.44).min(12_000.0);

        self.glide_decay = (-1.0 / (0.0055 * step_rate)).exp();
        let t60_wire =
            (0.105 + 0.085 * params.resonator_decay_time) * (1.12 - 0.30 * params.exciter_friction);
        self.wire_decay = (-6.907_755_278_982_137 / (t60_wire * step_rate)).exp();
        self.snap_decay = (-1.0 / (0.009 * step_rate)).exp();

        let hp_cut = 520.0_f64.min(step_rate * 0.35);
        self.hp_alpha = (-TAU * hp_cut / step_rate).exp();
        self.lp_base_hz = (4_200.0 + 4_800.0 * params.resonator_brightness).min(step_rate * 0.43);

        let wire_ratios = [1.0, 1.47, 2.09, 2.83, 3.67, 4.71];
        let wire_base = 1_380.0 * (0.85 + 0.35 * params.exciter_friction);
        for (idx, ratio) in wire_ratios.into_iter().enumerate() {
            self.wire_inc[idx] = ((wire_base * ratio) / step_rate).min(0.42);
        }

        self.active_modes = 0;
        let mut power = 0.0;
        for k in 0..SNARE_MODES {
            let nu = roots[k] / roots[0];
            let freq = f1 * nu * (1.0 + 0.025 * params.resonator_inharmonicity * (nu - 1.0));
            if !freq.is_finite() || freq >= max_hz {
                omega[k] = 0.0;
                decay_rate[k] = 0.0;
                hit_weight[k] = 0.0;
                radiation[k] = 0.0;
                continue;
            }
            self.active_modes = k + 1;
            omega[k] = TAU * freq;
            let t60_k = t60_0 / (1.0 + 0.45 * (nu - 1.0));
            decay_rate[k] = 6.907_755_278_982_137 / t60_k;
            let w = nu.powf(-tilt) * ((k as f64 + 1.0) * PI * position).sin();
            hit_weight[k] = w;
            power += w * w;
            radiation[k] = 0.62 / nu.powf(0.45 - 0.20 * params.resonator_brightness);
        }
        let norm = 1.0 / power.sqrt().max(1e-6);
        for val in &mut hit_weight[..self.active_modes] {
            *val *= norm;
        }
    }

    pub fn launch(&mut self, note: u8, velocity: f64, step_rate: f64, params: MacroParams) {
        self.strike_seq = self.strike_seq.wrapping_add(1);
        self.rng_state = 0x68e3_1da4_u32
            ^ ((u32::from(note) + 17).wrapping_mul(0x9e37_79b9))
            ^ self.strike_seq.wrapping_mul(0x85eb_ca6b);
        if self.rng_state == 0 {
            self.rng_state = 0x2545_f491;
        }
        for idx in 0..WIRE_STRANDS {
            self.wire_phases[idx] = (self.next_bipolar() + 1.0) * 0.5;
        }
        let contact_sec = 0.001_35 - 0.000_80 * params.exciter_hardness;
        self.stick_phase = 0.0;
        self.stick_inc = 1.0 / (contact_sec * step_rate).max(2.0);
        self.stick_amp = 250.0 * velocity.powf(0.78);
        self.stick_active = true;
        self.glide_oct = (0.06 + 0.20 * params.exciter_hardness) * velocity;
        self.wire_env = velocity.powf(0.75);
        self.snap_env = velocity.powf(0.70);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f64,
        step_rate: f64,
        params: MacroParams,
        q: &mut [f64; SNARE_MODES],
        p: &mut [f64; SNARE_MODES],
        omega: &[f64; SNARE_MODES],
        decay_rate: &[f64; SNARE_MODES],
        hit_weight: &[f64; SNARE_MODES],
        radiation: &[f64; SNARE_MODES],
    ) -> f64 {
        if self.active_modes == 0 {
            return 0.0;
        }
        let stick = if self.stick_active {
            let f = self.stick_amp * (PI * self.stick_phase).sin();
            self.stick_phase += self.stick_inc;
            if self.stick_phase >= 1.0 {
                self.stick_active = false;
            }
            f
        } else {
            0.0
        };

        let pitch_mult = 2.0_f64.powf(self.glide_oct);
        self.glide_oct *= self.glide_decay;

        let mut head_out = 0.0;
        let mut head_vel_low = 0.0;
        let mut head_disp_low = 0.0;
        for k in 0..self.active_modes {
            let w0 = omega[k];
            if w0 == 0.0 {
                continue;
            }
            p[k] += stick * hit_weight[k] * dt;
            let angle = (w0 * pitch_mult * dt).min(PI * 0.88);
            let damp = (-decay_rate[k] * dt).exp();
            let (s, c) = angle.sin_cos();
            let nq = (c * q[k] + s * p[k]) * damp;
            let np = (c * p[k] - s * q[k]) * damp;
            q[k] = nq;
            p[k] = np;
            head_out += np * radiation[k];
            if k < 6 {
                head_vel_low += np * hit_weight[k];
                head_disp_low += (nq / w0) * hit_weight[k];
            }
        }

        self.wire_env *= self.wire_decay;
        self.snap_env *= self.snap_decay;
        let unilateral =
            ((-head_disp_low * 3_500.0).max(0.0)).tanh() + 0.65 * (head_vel_low.abs() * 1.8).tanh();
        let wire_gate = self.wire_env * (0.28 + 0.92 * unilateral) + 0.85 * self.snap_env;

        let mut coiled = 0.0;
        for idx in 0..WIRE_STRANDS {
            let ph = (self.wire_phases[idx] + self.wire_inc[idx]).fract();
            self.wire_phases[idx] = ph;
            coiled += (TAU * ph).sin() + 0.35 * (2.0 * TAU * ph).sin();
        }
        let white = self.next_bipolar();
        let raw_wire = (0.78 * white + 0.14 * coiled) * wire_gate;

        let hp = self.hp_alpha * (self.hp_state + raw_wire - self.hp_prev);
        self.hp_prev = raw_wire;
        self.hp_state = hp;
        let lp_hz =
            (self.lp_base_hz * (0.45 + 0.55 * wire_gate.min(1.0))).clamp(1_400.0, step_rate * 0.44);
        let lp_alpha = -(-TAU * lp_hz / step_rate).exp_m1();
        self.lp_state += lp_alpha * (hp - self.lp_state);
        let wire_gain = 0.26 * (0.45 + 0.75 * params.exciter_friction);
        let wire_out = self.lp_state * wire_gain;

        let damp_back = (-0.8 * params.exciter_friction * wire_gate * dt).exp();
        for val in &mut p[..self.active_modes.min(8)] {
            *val *= damp_back;
        }

        head_out + wire_out
    }

    pub fn active(&self) -> bool {
        self.stick_active || self.wire_env > 1e-5 || self.snap_env > 1e-5
    }
}
