//! Multiphysics membranophone instruments built strictly on `crate::phs::*`.
//!
//! - [`SnareDrum`]: Dual-head (batter + resonant) circular Bessel `ModalBank`s with
//!   Berger `QuarticStretching` SAV, bidirectional enclosed cylindrical air cavity
//!   (`HelmholtzCavityPort` + cylindrical cavity modes), wooden stick `MalletContactSav`,
//!   12-point unilateral snare-wire bed (`UnilateralBarrierBedSav`) coupled to dense
//!   helical steel wire-coil modes, and a unitary `Fwht16` recital hall FDN.
//! - [`Timpani`]: 4-kettle orchestral copper kettledrums (`G2, B2, C#3, E3` + continuous
//!   pedal glissando via `ModalBank::set_pitch_ratio`), Rhaouti air-loaded harmonic circular
//!   membranes (`1.00 : 1.50 : 1.99 : 2.46 : 2.92`) with Berger `QuarticStretching` SAV,
//!   bidirectional hemispherical kettle `HelmholtzCavityPort`, Hunt-Crossley felt mallets
//!   (`MalletContactSav`), and shared concert-hall `UnitaryFdnBank` cross-kettle resonance.

/// Shared membranophone family physics chassis (heads, shell wall, cavity, dual-layer stick, FDN, BPTT).
pub mod chassis;
/// Shared circular membrane Bessel basis, modal masses, and Rayleigh radiation helpers.
pub mod membrane_basis;
/// Dual-head concert snare drum with unilateral SAV snare-wire bed.
pub mod snare;
/// Four-kettle orchestral timpani with baffled kettle air loading and pedal glissando.
pub mod timpani;

pub use chassis::MembranophoneBpttBundle;
pub use snare::{SNARE_PARAM_SPECS, SnareDrum, SnarePhysicalParams};
pub use timpani::{TIMPANI_PARAM_SPECS, Timpani, TimpaniPhysicalParams};
