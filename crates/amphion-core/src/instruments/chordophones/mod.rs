//! Bowed and plucked chordophone multiphysics recipes built strictly on Amphion's
//! closed 4-primitive Port-Hamiltonian narrow waist (`crate::phs::*`).

/// Shared 4-string bowed chordophone substrate (`BowedCello`, `ConcertViolin`).
pub mod bowed;
/// Bowed 4-string concert cello (`BowedCello`).
pub mod cello;
/// Multiphysics Chinese Erhu (二胡) two-stringed python-skin spike fiddle (`Erhu`).
pub mod erhu;
/// Pure-data CubeCL GPU modal-body & unitary FDN table export for Gate G5 parity.
pub mod gpu_tables;
/// Plucked 6-string classical nylon guitar (`ClassicalGuitar`).
pub mod guitar;
/// Bowed 4-string Stradivarius concert violin (`ConcertViolin`).
pub mod violin;

pub use bowed::{BowedCorpus, BowedFamilyProfile, BowedPhysicalParams, BowedStringInstrument};
pub use cello::BowedCello;
pub use erhu::{Erhu, ErhuPhysicalSpec};
pub use gpu_tables::ChordophoneGpuBodyTables;
pub use guitar::ClassicalGuitar;
pub use violin::ConcertViolin;
