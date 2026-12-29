//! Retarded Rayleigh integral across the vibrating face with a separate rear aperture.
//! Geometry is frozen during a note. Each spatial cell projects *modal velocity* at
//! its own travel time. We differentiate volume flow to obtain pressure at the mic.
//! No impulse recording, fitted audio filter or timbre-dependent phase rectification.
use super::{geometry::FLAT_M, practice_room::PracticeRoom};
use super::{
    geometry::{HexModeDesc, SKIN_AREA_M2, SKIN_EQ_RADIUS_M, SOUNDBOX_LENGTH_M, modal_fields},
    params::ErhuPhysicalSpec,
};
use super::{
    params::SKIN_MODES,
    wood::{self, PanelMode},
};
use crate::math::simd::dot_f64;
use crate::phs::ModalBank;
use fearless_simd::Level;
use std::f64::consts::TAU;

const AIR_RHO: f64 = 1.204;
const C: f64 = 343.2;
const RINGS: usize = 24;
const SECTORS: usize = 48;
const RING_SIZE: usize = 128;

#[derive(Clone, Debug)]
pub(super) struct Receiver {
    taps: Box<[f64]>,
    gains: Box<[f64]>,
    outlet: f64,
    fields: Box<[HexModeDesc]>,
    front_slots: usize,
    stride: usize,
    cursor: usize,
    ring: [f64; RING_SIZE],
    last_flow: f64,
    back_delay: usize,
    back_coeff: [f64; 2],
    rate: f64,
    pub(super) room: PracticeRoom,
    pub(super) angle: f64,
    pub(super) radius_m: f64,
    pub(super) elevation_m: f64,
    simd: Level,
}
impl Receiver {
    pub fn new(bank: &ModalBank, spec: &ErhuPhysicalSpec, rate: f64) -> Self {
        let stride = bank.padded_len;
        let mut data = Self {
            angle: 27.0,
            radius_m: 0.45,
            elevation_m: 0.075,
            room: PracticeRoom::new(),
            gains: vec![1.0; stride].into_boxed_slice(),
            outlet: 0.,
            fields: modal_fields(spec),
            front_slots: 0,
            taps: vec![0.; RING_SIZE * stride].into_boxed_slice(),
            stride,
            cursor: 0,
            ring: [0.; RING_SIZE],
            last_flow: 0.,
            back_delay: 0,
            back_coeff: [0.; 2],
            rate,
            simd: Level::new(),
        };
        data.prepare(bank, spec, rate);
        data
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
        self.room.reset();
        self.ring.fill(0.);
        self.last_flow = 0.;
        self.outlet = 0.;
    }
    /// All memory for the travel-time projection is reserved in new().
    pub fn prepare(&mut self, bank: &ModalBank, spec: &ErhuPhysicalSpec, rate: f64) {
        self.reset();
        self.rate = rate;
        self.taps.fill(0.);
        // A single close mic, off axis so the rocking modes have finite directivity.
        let a = self.angle.to_radians();
        let (mx, my, mz) = (
            self.radius_m * a.sin(),
            self.elevation_m,
            self.radius_m * a.cos(),
        );
        self.room.prepare([mx, my, mz], rate);
        let outer_radius = 2. * FLAT_M / 3.0_f64.sqrt();
        let r0 = ((mx.hypot(my) - outer_radius).max(0.).powi(2) + mz * mz).sqrt();
        let back = (mx * mx + my * my + (mz + SOUNDBOX_LENGTH_M).powi(2)).sqrt();
        let delay = ((back - r0) * rate / C).min((RING_SIZE - 2) as f64);
        self.back_delay = delay.floor() as usize;
        // The opposite side of the face displaces an opposite volume. The outlet
        // is approximately unbaffled, including the parallel radiation resistance.
        let rear = -AIR_RHO * spec.rad_window_weight / (2.0 * TAU * back);
        self.back_coeff = [(1.0 - delay.fract()) * rear, delay.fract() * rear];
        let dtheta = TAU / SECTORS as f64;
        self.front_slots = 0;
        for i in 0..wood::COUNT {
            let wall = PanelMode::from_index(i, spec.panel_thickness_m);
            let m = SKIN_MODES + i;
            wall.radiate([mx, my, mz], |dist, shape_area| {
                let delay = ((dist - r0) * rate / C).clamp(0., (RING_SIZE - 2) as f64);
                let d = delay.floor() as usize;
                self.front_slots = self.front_slots.max(d + 2);
                let v =
                    self.gains[m] * shape_area * AIR_RHO * bank.inv_mass[m].sqrt() / (TAU * dist);
                self.taps[d * self.stride + m] += v * (1. - delay.fract());
                self.taps[(d + 1) * self.stride + m] += v * delay.fract();
            });
        }
        for i in 0..RINGS {
            let u = (i as f64 + 0.5) / RINGS as f64;
            let area = 2.0 * u * SKIN_AREA_M2 / ((RINGS * SECTORS) as f64);
            for j in 0..SECTORS {
                let az = (j as f64 + 0.5) * dtheta;
                // Area-preserving quadrature over the actual six-sided rim.
                // Retain the circular Ritz functions as an equivalent basis.
                let flat_angle = az.rem_euclid(TAU / 6.) - TAU / 12.;
                let edge = FLAT_M / flat_angle.cos();
                let r = edge * u;
                let cell_area = area * (edge / SKIN_EQ_RADIUS_M).powi(2);
                let dist =
                    ((mx - r * az.cos()).powi(2) + (my - r * az.sin()).powi(2) + mz * mz).sqrt();
                let delay = ((dist - r0) * rate / C).clamp(0., (RING_SIZE - 2) as f64);
                let slot = delay.floor() as usize;
                let w = AIR_RHO * cell_area / (TAU * dist);
                self.front_slots = self.front_slots.max(slot + 2);
                for (m, field) in self.fields.iter().enumerate() {
                    let v = self.gains[m]
                        * field.at(u, az)
                        * w
                        * bank.inv_mass[m].sqrt()
                        * if field.axisymmetric() {
                            1.0
                        } else {
                            spec.rad_dipole_weight
                        };
                    self.taps[slot * self.stride + m] += v * (1. - delay.fract());
                    self.taps[(slot + 1) * self.stride + m] += v * delay.fract();
                }
            }
        }
    }
    pub(super) fn set_gain(&mut self, m: usize, gain: f64) {
        self.gains[m] = gain;
    }
    pub(super) fn snapshot<'a>(&'a self, bank: &'a ModalBank, gain: f64) -> super::Observation<'a> {
        super::Observation {
            frequencies_hz: &bank.freq_hz,
            velocities: &bank.p,
            rear_flow: self.outlet,
            front_taps: &self.taps[..self.stride * self.front_slots],
            rear_delay: self.back_delay,
            rear_coeff: self.back_coeff,
            pascal_gain: gain,
            rate_hz: self.rate,
        }
    }

    pub fn pressure(&mut self, p: &[f64], rear_outflow: f64) -> f64 {
        self.outlet = rear_outflow;
        let mask = RING_SIZE - 1;
        for (d, weights) in self
            .taps
            .chunks_exact(self.stride)
            .take(self.front_slots)
            .enumerate()
        {
            self.ring[(self.cursor + d) & mask] += dot_f64(self.simd, weights, p);
        }
        for (j, c) in self.back_coeff.iter().enumerate() {
            self.ring[(self.cursor + self.back_delay + j) & mask] += c * rear_outflow;
        }
        let flow = self.ring[self.cursor];
        self.ring[self.cursor] = 0.;
        self.cursor = (self.cursor + 1) & mask;
        let pressure = (flow - self.last_flow) * self.rate;
        self.last_flow = flow;
        pressure
    }
}
