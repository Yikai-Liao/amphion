//! Shared Layer-2.5 plucked-chordophone multiphysics substrate powering
//! [`super::Guzheng`], [`super::Pipa`], and shared string/bridge/radiation primitives
//! for [`super::ClassicalGuitar`], strictly built on Amphion's closed 4-primitive
//! Port-Hamiltonian narrow waist (`crate::phs::*`).
//!
//! # Information Hiding & Invariants
//! - **Hides**: 2-polarization stiff-string `ModalBank` setup with Risse-Hélie-Bilbao (DAFx25)
//!   drift-regulated `QuarticStretching` SAV, live real-time viscoelastic `PluckExciter` draw &
//!   passive preparation planting, deterministic `C^1` keratin/tortoiseshell micro-asperity,
//!   Cauchy-Schwarz clear-skip `UnilateralBarrierBedSav` fret barriers, stack-resident
//!   conservative `DiracJunction::solve_schur_ports` bridge-slope coupling, unified open-Helmholtz
//!   vs sealed-air-spring soundbox physics (`PluckedResonator`), strict pure-SI bounded parameter
//!   validation (`BoundedParams`), and causal Kinsler & Frey 3D spherical-wave Rayleigh radiation.
//! - **Contract**: Zero heap allocations in RT audio stepping (`step_local`, `couple_*`,
//!   `step_frame_f64`, `process_stereo`); exact Theorem 1 lossless conservation (`< 1e-10`)
//!   and Theorem 2 analytical power balance (zero back-solving of `external_work_j`).

/// Unified orthotropic soundboard resonator (open Helmholtz or sealed pneumatic air spring).
pub mod body;
/// Complete real-time engine orchestrating strings, bridge zones, soundbox, and Rayleigh radiation.
pub mod engine;
/// Strict pure-SI bounded parameter validation and compact indexed storage.
pub mod params;
/// Conservative multi-string-to-soundboard bridge-slope Schur coupler (`P <= MAX_SCHUR_PORTS`).
pub mod schur;
/// Pure-SI 2-polarization stiff plucked string with DAFx25 SAV, live `PluckExciter`, and fret barrier.
pub mod string;

pub use body::{
    ContinuumParams, PluckedBodyProfile, PluckedBodyTuning, PluckedCavityKind,
    PluckedContinuumZone, PluckedLowModeSpec, PluckedResonator, build_studio_fdn,
    fill_fdn_radiation_weights, populate_plate_continuum,
};
pub use engine::{
    PluckedBridgeCoupling, PluckedEngine, PluckedEngineConfig, PluckedMacroMods,
    plucked_macro_mods,
};
pub use params::{BoundedParams, default_param_array, parse_bounded_preset, validate_param_slice};
pub use schur::PluckedSchurBridge;
pub use string::{PluckTriggerParams, PluckedString, PluckedStringParams, PluckedStringSpec};

use std::f64::consts::TAU;

/// Causal finite-distance 3D spherical-wave Rayleigh acoustic radiation filter
/// (`H(s) = (s + c_air / r_mic) / (s + c_air / a_eff)`) cascaded with a finite-baffle DC zero
/// (Kinsler & Frey Ch. 7), discretized via exact bilinear (Tustin) transform.
#[derive(Clone, Copy, Debug)]
pub struct RayleighNearfieldFilter {
    b0: f64,
    b1: f64,
    a1: f64,
    prev_x_l: f64,
    prev_x_r: f64,
    prev_y_l: f64,
    prev_y_r: f64,
    dc_alpha: f64,
    dc_l: f64,
    dc_r: f64,
    dc2_l: f64,
    dc2_r: f64,
    dc_hz: f64,
    baffle_2nd_order: bool,
}

impl RayleighNearfieldFilter {
    /// Creates a new filter for radiator radius `plate_radius_m`, mic range `mic_distance_m`
    /// (`f64::INFINITY` selects true acoustic pressure differentiation `hr = 0`),
    /// finite-baffle DC cutoff `dc_hz`, and sample rate `sr_hz`.
    pub fn new(plate_radius_m: f64, mic_distance_m: f64, dc_hz: f64, sr_hz: f64) -> Self {
        let mut f = Self {
            b0: 1.0,
            b1: 0.0,
            a1: 0.0,
            prev_x_l: 0.0,
            prev_x_r: 0.0,
            prev_y_l: 0.0,
            prev_y_r: 0.0,
            dc_alpha: 0.0,
            dc_l: 0.0,
            dc_r: 0.0,
            dc2_l: 0.0,
            dc2_r: 0.0,
            dc_hz: dc_hz.clamp(15.0, 600.0),
            baffle_2nd_order: false,
        };
        f.configure(plate_radius_m, mic_distance_m, sr_hz);
        f
    }

    /// Selects the cascaded finite-baffle highpass order (`1` default, `>= 2` adds a 2nd pole
    /// for small sealed bodies such as Pipa so low frequencies roll off at +18 dB/oct with `hr = 0`).
    #[inline]
    pub fn with_baffle_order(mut self, order: u8) -> Self {
        self.baffle_2nd_order = order >= 2;
        self
    }

    /// Finite-baffle highpass cutoff frequency (`Hz`).
    #[inline]
    pub fn dc_hz(&self) -> f64 {
        self.dc_hz
    }

    /// Finite-baffle highpass order (`1` or `2`).
    #[inline]
    pub fn baffle_order(&self) -> u8 {
        if self.baffle_2nd_order { 2 } else { 1 }
    }

    /// Recomputes Tustin radiation and DC-zero coefficients without allocating.
    #[inline]
    pub fn configure(&mut self, plate_radius_m: f64, mic_distance_m: f64, sr_hz: f64) {
        const C_AIR: f64 = 343.2;
        let dt = 1.0 / sr_hz.max(1.0);
        let a_eff = plate_radius_m.clamp(0.06, 0.45);
        let ha = 0.5 * (C_AIR / a_eff) * dt;
        let hr = if mic_distance_m.is_infinite() && mic_distance_m > 0.0 {
            0.0
        } else {
            0.5 * (C_AIR / mic_distance_m.clamp(0.18, 2.5)) * dt
        };
        let inv = 1.0 / (1.0 + ha);
        self.b0 = (1.0 + hr) * inv;
        self.b1 = (hr - 1.0) * inv;
        self.a1 = (1.0 - ha) * inv;
        self.dc_alpha = 1.0 - (-TAU * self.dc_hz * dt).exp();
    }

    /// Clears all filter delay states.
    #[inline]
    pub fn reset(&mut self) {
        self.prev_x_l = 0.0;
        self.prev_x_r = 0.0;
        self.prev_y_l = 0.0;
        self.prev_y_r = 0.0;
        self.dc_l = 0.0;
        self.dc_r = 0.0;
        self.dc2_l = 0.0;
        self.dc2_r = 0.0;
    }

    /// Processes one stereo radiation sample `(rad_l, rad_r)` into acoustic pressure `(p_l, p_r)`.
    #[inline]
    pub fn process_stereo(&mut self, rad_l: f64, rad_r: f64) -> (f64, f64) {
        let y_l = self.b0 * rad_l + self.b1 * self.prev_x_l + self.a1 * self.prev_y_l;
        let y_r = self.b0 * rad_r + self.b1 * self.prev_x_r + self.a1 * self.prev_y_r;
        self.prev_x_l = rad_l;
        self.prev_x_r = rad_r;
        self.prev_y_l = y_l;
        self.prev_y_r = y_r;
        self.dc_l += self.dc_alpha * (y_l - self.dc_l);
        self.dc_r += self.dc_alpha * (y_r - self.dc_r);
        let hp1_l = y_l - self.dc_l;
        let hp1_r = y_r - self.dc_r;
        if self.baffle_2nd_order {
            self.dc2_l += self.dc_alpha * (hp1_l - self.dc2_l);
            self.dc2_r += self.dc_alpha * (hp1_r - self.dc2_r);
            (hp1_l - self.dc2_l, hp1_r - self.dc2_r)
        } else {
            (hp1_l, hp1_r)
        }
    }

    /// Exact finite-distance 3D spherical-wave Rayleigh radiation efficiency magnitude
    /// `|(j w + c_air / r_mic) / (j w + c_air / a_eff)|` (Kinsler & Frey Ch. 7).
    #[inline]
    pub fn nearfield_efficiency(freq_hz: f64, plate_radius_m: f64, mic_distance_m: f64) -> f64 {
        const C_AIR: f64 = 343.2;
        let w = TAU * freq_hz.max(0.0);
        let w_a = C_AIR / plate_radius_m.clamp(0.06, 0.45);
        let w_r = if mic_distance_m.is_infinite() && mic_distance_m > 0.0 {
            0.0
        } else {
            C_AIR / mic_distance_m.clamp(0.18, 2.5)
        };
        ((w * w + w_r * w_r) / (w * w + w_a * w_a)).sqrt()
    }

    /// Combined finite-distance Rayleigh near-field efficiency and cascaded finite-baffle
    /// highpass transfer magnitude (`baffle_order` clamped to `1..=2`).
    #[inline]
    pub fn transfer_magnitude(
        freq_hz: f64,
        plate_radius_m: f64,
        mic_distance_m: f64,
        dc_hz: f64,
        baffle_order: u8,
    ) -> f64 {
        let f = freq_hz.max(0.0);
        Self::nearfield_efficiency(f, plate_radius_m, mic_distance_m)
            * (f / f.hypot(dc_hz.max(1.0))).powi(i32::from(baffle_order.clamp(1, 2)))
    }
}

/// Deterministic 3-octave `C^1` cubic-Hermite spatial micro-asperity profile in `[-1, 1]`
/// modeling keratin/tortoiseshell pick contact across nylon-wound steel or extruded strings.
#[inline]
pub fn spatial_nail_asperity(u: f64) -> f64 {
    fn hash_signed(i: i64) -> f64 {
        let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x >> 11) as f64) * (2.0 / ((1_u64 << 53) as f64)) - 1.0
    }
    fn oct(x: f64, seed: i64) -> f64 {
        let i0 = x.floor() as i64;
        let t = x - (i0 as f64);
        let s = t * t * (3.0 - 2.0 * t);
        let a = hash_signed(i0.wrapping_add(seed));
        let b = hash_signed(i0.wrapping_add(1).wrapping_add(seed));
        a + (b - a) * s
    }
    0.55 * oct(u, 17) + 0.30 * oct(2.03 * u, 9_137) + 0.15 * oct(4.11 * u, 41_893)
}
