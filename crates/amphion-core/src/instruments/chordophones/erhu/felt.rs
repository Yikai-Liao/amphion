//! A loaded, folded damper below the bridge. See the session notes for the
//! videos, size estimates and assumed material ranges. Coordinates in metres.
use super::{
    afterlength::{GROOVE_HALF_M, ROCK_LEVER_M, TAIL_LENGTH_M},
    geometry::{FLAT_M, SKIN_EQ_RADIUS_M},
    params::ErhuPhysicalSpec,
};
use crate::phs::SchurPortWorkspace;

pub(super) fn validate(spec: &ErhuPhysicalSpec) -> Result<(), &'static str> {
    let Some([w, l, g, rho, young]) = spec.felt_layout else {
        return Ok(());
    };
    let radius = spec.bridge_dimensions_m.map_or(ROCK_LEVER_M, |b| b[0]);
    let y = radius + g + l;
    let edge = y - spec.bridge_offset_ratio.clamp(0.02, 0.45) * SKIN_EQ_RADIUS_M;
    if !(0.012..=0.041).contains(&w)
        || !(0.012..=0.036).contains(&l)
        || !(0.0..=0.008).contains(&g)
        || y >= TAIL_LENGTH_M
        || edge >= FLAT_M
        || (0.5 * w).hypot(edge) >= SKIN_EQ_RADIUS_M
        || !((rho == 0. && young == 0.)
            || ((40.0..=500.).contains(&rho) && (2e4..=1.2e6).contains(&young)))
    {
        return Err("invalid erhu felt pad dimensions or material");
    }
    Ok(())
}

/// Symmetric normal pressure beneath two string lines. A vertical line force
/// spreads through thickness t as t^3 / ((x-x0)^2+t^2)^2 (Flamant half-space
/// estimate). Truncate at the actual cloth edges and renormalize. The string
/// load is uniform longitudinally in this low-order, preloaded approximation.
/// A single generalized velocity shared by both tails omits relative tilt.
pub(super) struct Footprint {
    samples: Vec<[f64; 3]>,
    pub distance: f64,
    mass: f64,
    stiffness: f64,
}
impl Footprint {
    pub fn new(spec: &ErhuPhysicalSpec) -> Option<Self> {
        let [w, l, g, rho, young] = spec.felt_layout?;
        let [radius, height, _] =
            spec.bridge_dimensions_m
                .unwrap_or([ROCK_LEVER_M, 0.0085, 0.0015]);
        const NX: usize = 32;
        const NY: usize = 16;
        let cell = w * l / (NX * NY) as f64;
        let mut samples = Vec::with_capacity(NX * NY);
        let (mut norm, mut centre, mut vol, mut spring) = (0., 0., 0., 0.);
        for j in 0..NY {
            let y = radius + g + l * ((j as f64 + 0.5) / NY as f64);
            let t = height * (1. - y / TAIL_LENGTH_M);
            // Each transverse section is normalized separately. The load from
            // the two strings is additive before evaluating effective width.
            let row: [f64; NX] = core::array::from_fn(|i| {
                let x = w * ((i as f64 + 0.5) / NX as f64 - 0.5);
                let stress = |d: f64| (1. + (d / t).powi(2)).powi(-2);
                stress(x - GROOVE_HALF_M) + stress(x + GROOVE_HALF_M)
            });
            let sum = row.iter().sum::<f64>();
            let area = cell * sum * sum / row.iter().map(|v| v * v).sum::<f64>();
            // Effective width = (integral p)^2 / integral p^2. Perfectly
            // uniform compression therefore recovers the geometrical area.
            vol += area * t;
            spring += area / t;
            for (i, v) in row.iter().enumerate() {
                let x = w * ((i as f64 + 0.5) / NX as f64 - 0.5);
                let wt = v / sum;
                norm += wt;
                centre += y * wt;
                samples.push([x, y, wt]);
            }
        }
        for q in &mut samples {
            q[2] /= norm;
        }
        Some(Self {
            samples,
            distance: centre / norm,
            mass: rho * vol,
            stiffness: young * spring,
        })
    }
    pub fn project(&self, shape: impl Fn(f64, f64) -> f64) -> f64 {
        self.samples.iter().map(|&[x, y, w]| w * shape(x, y)).sum()
    }
}

/// One half of the loaded footprint per string, with a centre mass between
/// two half-thickness Kelvin-Voigt layers. Both use the same skin velocity.
/// Static compliance, moving mass and the measured full-area loss coefficient
/// are split equally between the strings. At zero material values, callers
/// retain only the differential dashpot used for the contact-only experiment.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Layer {
    mass: f64,
    k: f64, // stiffness of a half-thickness equal-area layer for one string
    v: f64,
    upper: f64,
    lower: f64,
    free: f64,
    fraction: f64,
    pair: f64,
    ground: f64,
    pub force_string: f64,
    pub force_skin: f64,
}
impl Layer {
    pub fn from_patch(patch: Option<&Footprint>) -> Self {
        match patch {
            Some(p) => Self {
                mass: 0.5 * p.mass,
                k: p.stiffness,
                ..Self::default()
            },
            None => Self::default(),
        }
    }
    pub fn active(&self) -> bool {
        self.mass > 0.
    }
    pub fn clear(&mut self) {
        *self = Self {
            mass: self.mass,
            k: self.k,
            ..Self::default()
        };
    }
    pub fn energy(&self) -> f64 {
        0.5 * (self.mass * self.v * self.v
            + self.k * (self.upper * self.upper + self.lower * self.lower))
    }
    pub fn prepare(&mut self, h: f64, damping: f64) {
        let z = 2. * damping + h * self.k;
        let den = self.mass + 2. * h * z;
        // Midpoint velocity of the interior after static condensation
        // v_m = free + fraction * (v_tail + v_face).
        self.free = (self.mass * self.v + h * self.k * (self.upper - self.lower)) / den;
        self.fraction = h * z / den;
        self.pair = z * self.fraction;
        self.ground = z * (self.mass / den);
        self.force_string = z * self.free - self.k * self.upper;
        self.force_skin = z * self.free + self.k * self.lower;
    }
    pub fn couple(&self, ws: &mut SchurPortWorkspace, port: usize) {
        // Positive diagonal contribution is the condensed interior inertia,
        // not a loss. Dissipation is accounted for only inside advance().
        ws.add_symmetric_pair_impedance(port, 13, self.pair);
        ws.add_passive_impedance(port, self.ground);
        ws.add_passive_impedance(13, self.ground);
    }
    pub fn advance(&mut self, tail: f64, skin: f64, dt: f64, damping: f64) -> f64 {
        let mid = self.free + self.fraction * (tail + skin);
        let (a, b) = (tail - mid, mid - skin);
        self.v = 2. * mid - self.v;
        self.upper += dt * a;
        self.lower += dt * b;
        2. * dt * damping * (a * a + b * b)
    }
}
