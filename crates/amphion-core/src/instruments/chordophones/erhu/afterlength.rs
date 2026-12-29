//! Two tail-string spans coupled to an independent felt footprint on the skin.
//!
//! Each string has a piecewise-linear transverse displacement with a free node at
//! the pad and a fixed end at the bottom anchor. The free-node mass is the integral
//! of mu times the squared hat function. The short moving span's endpoint inertia
//! is absorbed in the measured bridge mass (diagonal modal approximation).
//! Port 13 measures the skin under the pad. Ports 14 and 15 are the tail velocities.
//! Damping acts on the velocity *difference*. A bridge at rest can be excited by
//! a moving pad, and an in-phase motion at the two contact surfaces loses no energy.
use super::felt::{Footprint, Layer};
use super::params::{A4_HZ, D4_HZ, ErhuPhysicalSpec};
use crate::phs::SchurPortWorkspace;

// Working geometry for the model. The 5 mm groove spacing is documented in
// https://www.huain.com/article/erhu/2022/1111/1423.html . Tail length and pad
// footprint are estimates for this build, not measured from a video.
pub(super) const GROOVE_HALF_M: f64 = 0.0025;
pub(super) const ROCK_LEVER_M: f64 = 0.007;
pub(super) const PAD_FROM_BRIDGE_M: f64 = 0.020;
pub(super) const TAIL_LENGTH_M: f64 = 0.060;

#[derive(Clone, Copy, Debug)]
pub(super) struct Tail {
    pub port: usize,
    rocking: f64,
    mass: f64,
    k_top: f64,
    k_bottom: f64,
    upper_delta: f64,
    lower_delta: f64,
    velocity: f64,
    pub felt: Layer,
}
impl Tail {
    pub fn new(s: usize, spec: &ErhuPhysicalSpec) -> Self {
        let patch = Footprint::new(spec);
        let y = patch.as_ref().map_or(PAD_FROM_BRIDGE_M, |p| p.distance);
        let tension = [spec.tension_d4_n, spec.tension_a4_n][s];
        let speed = 2.0 * spec.string_length_m * [D4_HZ, A4_HZ][s];
        let mu = tension / (speed * speed);
        Self {
            port: 14 + s,
            rocking: if s == 0 {
                GROOVE_HALF_M / ROCK_LEVER_M
            } else {
                -GROOVE_HALF_M / ROCK_LEVER_M
            },
            mass: mu * TAIL_LENGTH_M / 3.0,
            k_top: tension / y,
            k_bottom: tension / (TAIL_LENGTH_M - y),
            upper_delta: 0.0,
            lower_delta: 0.0,
            velocity: 0.0,
            felt: Layer::from_patch(patch.as_ref()),
        }
    }
    pub fn reset(&mut self) {
        self.velocity = 0.0;
        self.felt.clear();
        self.upper_delta = 0.0;
        self.lower_delta = 0.0;
    }
    pub fn energy(&self) -> f64 {
        0.5 * (self.mass * self.velocity.powi(2)
            + self.k_top * self.upper_delta.powi(2)
            + self.k_bottom * self.lower_delta.powi(2))
            + self.felt.energy()
    }
    pub fn predict(&self, w: &mut [f64], y: &mut [[f64; 16]], h: f64) {
        let force = self.k_top * self.upper_delta;
        w[5] -= h * y[5][5] * force;
        w[6] -= h * y[6][6] * self.rocking * force;
        w[self.port] = self.velocity + h * (force - self.k_bottom * self.lower_delta) / self.mass;
        y[self.port][self.port] = self.mass.recip();
    }
    pub fn couple(&self, ws: &mut SchurPortWorkspace, h: f64, damping: f64) {
        // A spring spanning three generalized coordinates contributes -h k b b^T.
        let b = [(5, 1.0), (6, self.rocking), (self.port, -1.0)];
        for (i, bi) in b {
            for (j, bj) in b {
                ws.k_port[i][j] -= h * self.k_top * bi * bj;
            }
        }
        ws.add_passive_impedance(self.port, h * self.k_bottom);
        if self.felt.active() {
            self.felt.couple(ws, self.port);
        } else {
            ws.add_symmetric_pair_impedance(self.port, 13, damping);
        }
    }
    pub fn commit(&mut self, w: &[f64], dt: f64, damping: f64) -> f64 {
        let u = w[self.port];
        self.upper_delta += dt * (w[5] + self.rocking * w[6] - u);
        self.lower_delta += dt * u;
        self.velocity = 2.0 * u - self.velocity;
        if self.felt.active() {
            self.felt.advance(u, w[13], dt, damping)
        } else {
            dt * damping * (u - w[13]).powi(2)
        }
    }
}
