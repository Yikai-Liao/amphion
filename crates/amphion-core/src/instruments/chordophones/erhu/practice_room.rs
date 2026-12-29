//! Six first-order image sources of a small practice room.
//!
//! Direct pressure is the retarded surface integral. For reflections only,
//! approximate the source as compact and keep its measured direction fixed.
//! The room and surface absorption are illustrative listening conditions.
//! No sampled IR. The distance to the direct mic is subtracted from the flight time.
use super::geometry::MAX_ERHU_SR_HZ;
const C: f64 = 343.2;
const RHO: f64 = 1.204;
const WIDTH: f64 = 4.6;
const HEIGHT: f64 = 2.8;
const DEPTH: f64 = 3.8;
const SIZE: usize = 4096;
#[derive(Copy, Clone, Debug, Default)]
struct Tap {
    offset: usize,
    a: f64,
    b: f64,
}
#[derive(Clone, Debug)]
pub(super) struct PracticeRoom {
    echoes: [[Tap; 6]; 2],
    samples: Box<[f64]>,
    cursor: usize,
    pub diffuse_scale: f64,
}
impl PracticeRoom {
    pub fn new() -> Self {
        Self {
            echoes: [[Tap::default(); 6]; 2],
            samples: vec![0.; SIZE].into_boxed_slice(),
            cursor: 0,
            diffuse_scale: 0.,
        }
    }
    pub fn reset(&mut self) {
        self.samples.fill(0.);
        self.cursor = 0;
    }
    pub fn prepare(&mut self, mic: [f64; 3], sr: f64) {
        self.reset();
        let [x, y, z] = mic;
        let r = (x * x + y * y + z * z).sqrt();
        // Source height 0.72 m, off-centre in both horizontal directions.
        let planes = [
            (-3.8, 0., 0., 0.56),
            (2. * WIDTH - 3.8, 0., 0., 0.66),
            (0., -1.44, 0., 0.65),
            (0., 2. * HEIGHT - 1.44, 0., 0.44),
            (0., 0., -2.76, 0.71),
            (0., 0., 2. * DEPTH - 2.76, 0.55),
        ];
        let norm = x.hypot(z);
        for (ear, b) in [-0.082, 0.082].into_iter().enumerate() {
            let ex = x + b * z / norm;
            let ez = z - b * x / norm;
            for (j, &(px, py, pz, material)) in planes.iter().enumerate() {
                let d = ((ex - px).powi(2) + (y - py).powi(2) + (ez - pz).powi(2)).sqrt();
                let delay = ((d - r) * sr / C).clamp(1., (SIZE - 2) as f64);
                let g = material * r / d;
                self.echoes[ear][j] = Tap {
                    offset: delay.floor() as usize,
                    a: g * (1. - delay.fract()),
                    b: g * delay.fract(),
                };
            }
        }
        // Convert the orthogonal late field's energy-normalised travelling
        // coordinates to an RMS pressure for a diffuse field, p² = rho c² E/V.
        let sum_delay_s = 0.210; // 16 prime-spaced paths totalling about 0.21 s
        self.diffuse_scale = (2. * RHO * C * C * sum_delay_s * sr.min(MAX_ERHU_SR_HZ)
            / (WIDTH * DEPTH * HEIGHT))
            .sqrt();
    }
    pub fn reflected(&mut self, pressure: f64) -> [f64; 2] {
        self.samples[self.cursor] = pressure;
        let mut pair = [0., 0.];
        for (s, taps) in pair.iter_mut().zip(self.echoes.iter()) {
            for t in taps {
                let i = (self.cursor + SIZE - t.offset) & (SIZE - 1);
                *s += t.a * self.samples[i] + t.b * self.samples[(i + SIZE - 1) & (SIZE - 1)];
            }
        }
        self.cursor = (self.cursor + 1) & (SIZE - 1);
        pair
    }
}
