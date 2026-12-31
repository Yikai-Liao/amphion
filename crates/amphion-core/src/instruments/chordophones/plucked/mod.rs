//! Shared Layer-2.5 plucked-chordophone multiphysics substrate powering
//! [`super::Guzheng`], [`super::Pipa`], and shared string/bridge/radiation primitives
//! for [`super::ClassicalGuitar`], strictly built on Amphion's closed 4-primitive
//! Port-Hamiltonian narrow waist (`crate::phs::*`) and strictly feed-forward room acoustics
//! (`crate::room::FeedForwardRoom`).
//!
//! # Information Hiding & Invariants
//! - **Hides**: 2-polarization stiff-string `ModalBank` setup with coupled Kirchhoff-Carrier
//!   `CoupledQuarticSav` drift-regulated SAV, live real-time viscoelastic `PluckExciter` draw &
//!   passive preparation planting, Cauchy-Schwarz clear-skip `UnilateralBarrierBedSav` fret
//!   barriers, stack-resident conservative `DiracJunction::solve_schur_ports` bridge-slope
//!   coupling, energy-preserving mode-paired polarization exchange, unified open-Helmholtz vs
//!   sealed-air-spring soundbox physics (`PluckedResonator`), strict pure-SI bounded parameter
//!   validation (`BoundedParams`), 3D retarded Rayleigh-Sommerfeld multi-microphone radiation
//!   (`phs::radiation::ModalRayleighArray`), and strictly feed-forward room reverberation
//!   (`room::FeedForwardRoom`).
//! - **Contract**: Zero heap allocations in RT audio stepping (`step_local`, `couple_*`,
//!   `step_frame_f64`, `process_stereo`); exact Theorem 1 lossless conservation (`< 1e-10`)
//!   and Theorem 2 analytical power balance (zero back-solving of `external_work_j`).

/// Unified orthotropic soundboard resonator (open Helmholtz or sealed pneumatic air spring)
/// with 3D retarded `ModalRayleighArray` radiation and feed-forward `FeedForwardRoom`.
pub mod body;
/// Complete real-time engine orchestrating strings, bridge zones, soundbox, and 3D radiation.
pub mod engine;
/// Strict pure-SI bounded parameter validation and compact indexed storage.
pub mod params;
/// Conservative multi-string-to-soundboard bridge-slope Schur coupler (`P <= MAX_SCHUR_PORTS`).
pub mod schur;
/// Pure-SI 2-polarization stiff plucked string with KC-SAV, live `PluckExciter`, and fret barrier.
pub mod string;

pub use body::{
    ContinuumParams, PluckedBackModeSpec, PluckedBackPlateProfile, PluckedBodyProfile,
    PluckedBodyTuning, PluckedCavityKind, PluckedContinuumZone, PluckedCoupledBackPlateConfig,
    PluckedLowModeSpec, PluckedResonator, SoundboardShape, SoundboardSurface3D,
    build_arched_soundboard_3d, build_figure8_soundboard_3d, build_modal_shapes_3d,
    build_pear_soundboard_3d, build_studio_room, compute_modal_rad_magnitudes,
    ordered_plate_mode_pairs, populate_plate_continuum,
};
pub use engine::{
    PluckedBridgeCoupling, PluckedEngine, PluckedEngineConfig, PluckedMacroMods,
    plucked_macro_mods, recommended_string_modes,
};
pub use params::{BoundedParams, default_param_array, parse_bounded_preset, validate_param_slice};
pub use schur::PluckedSchurBridge;
pub use string::{
    PluckTriggerParams, PluckedString, PluckedStringParams, PluckedStringSpec,
    hertz_contact_stiffness,
};
