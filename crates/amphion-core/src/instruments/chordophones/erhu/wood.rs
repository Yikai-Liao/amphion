//! Low-order *collective* flexure of six joined hardwood walls.
//!
//! For each opposed pair, assume a simply supported orthotropic plate
//! with its long grain parallel to the tube. Variation in the axial support
//! from the rod and base is represented by a shorter effective span on
//! the two horizontal panels. All shapes are dimensionless, with the same
//! signed area in pressure work and the cavity's total volume coordinate.
//! The pressure acting on the walls is a lumped front-pressure approximation.
//! An immobilized wall has zero pressure participation and zero radiation.
//!
//! This is not a measurement of a particular rosewood blank. The elastic
//! constants and joint loss are assumed parameters, held fixed across notes.
use super::geometry::SOUNDBOX_LENGTH_M;
use std::f64::consts::{PI, TAU};

pub(super) const COUNT: usize = 8;
const W: f64 = 0.0508;
const DENSITY: f64 = 875.;
const E_GRAIN: f64 = 14.5e9;
const E_CROSS: f64 = 1.20e9;
const SHEAR: f64 = 1.65e9;
const POISSON: f64 = 0.30;
const TWIST: f64 = POISSON * E_CROSS + 2. * SHEAR;

#[derive(Clone, Copy, Debug)]
pub(super) struct PanelMode {
    pub freq_hz: f64,
    pub mass_kg: f64,
    pub area_m2: f64,
    pub axial: usize,
    pub across: usize,
    pub length: f64,
    pub polar: bool,
    pub t: f64,
}
impl PanelMode {
    pub fn from_index(i: usize, t: f64) -> Self {
        // Two panels crossed by the neck, four side panels. Only odd
        // bending orders have net volume displacement at uniform pressure.
        let polar = i % 2 == 1;
        let count = if polar { 2.0 } else { 4.0 };
        let (across, axial) = [(1, 1), (1, 3), (3, 1), (1, 5)][i / 2];
        let length = SOUNDBOX_LENGTH_M - if polar { 0.018 } else { 0. };
        let kx = PI * across as f64 / W;
        let kz = PI * axial as f64 / length;
        let th = t.clamp(0.0035, 0.008);
        let bend =
            E_CROSS * kx.powi(4) + 2. * TWIST * kx.powi(2) * kz.powi(2) + E_GRAIN * kz.powi(4);
        let omega =
            th * (bend / (12. * DENSITY * (1. - POISSON.powi(2) * E_CROSS / E_GRAIN))).sqrt();
        let mass_kg = 0.25 * count * DENSITY * W * length * th;
        let area_m2 = if t > 0. {
            4. * count * W * length / (PI * PI * (across * axial) as f64)
        } else {
            0.
        };
        Self {
            freq_hz: omega / TAU,
            mass_kg,
            area_m2,
            axial,
            across,
            length,
            polar,
            t,
        }
    }
    /// Retarded surface quadrature. Only the directly visible projected
    /// area reaches the microphone here. Diffraction is not resolved.
    pub fn radiate(&self, mic: [f64; 3], mut on_point: impl FnMut(f64, f64)) {
        if self.t == 0. {
            return;
        }
        let [mx, my, mz] = mic;
        let apothem = 0.5 * 3.0_f64.sqrt() * W + self.t;
        let (nx, nz) = (10, 20);
        for panel in 0..6 {
            if self.polar != (panel % 3 == 0) {
                continue;
            }
            let angle = 0.5 * PI + panel as f64 * TAU / 6.;
            let (sn, cs) = angle.sin_cos();
            let separation = mx * cs + my * sn - apothem;
            if separation <= 0. {
                continue;
            }
            for a in 0..nx {
                let x = (a as f64 + 0.5) / nx as f64;
                let dx = mx - apothem * cs + W * (x - 0.5) * sn;
                let dy = my - apothem * sn - W * (x - 0.5) * cs;
                for b in 0..nz {
                    let z = (b as f64 + 0.5) / nz as f64;
                    let dz = mz + 0.5 * SOUNDBOX_LENGTH_M + (z - 0.5) * self.length;
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let shape =
                        (PI * x * self.across as f64).sin() * (PI * z * self.axial as f64).sin();
                    let da = W * self.length / (nx * nz) as f64;
                    on_point(dist, da * shape * separation / dist);
                }
            }
        }
    }
}
