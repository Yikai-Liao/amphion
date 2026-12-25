//! Keyboard instrument family: 88-key Concert Grand Piano built on `amphion-core::phs`.
//!
//! Decomposes the calibrated Yamaha C5 multiphysics piano cleanly into:
//! - [`piano_spec`]: `serde` SI and canonical discrete specifications
//! - [`soundboard_fem`]: 2D curved-bight Mindlin-Reissner FEM and Patch-Sinc Rayleigh radiation
//! - [`string_scale`]: 88-key trichord/bichord/monochord scale, Railsback tuning, sympathetic harp
//! - [`piano`]: [`ConcertPiano`] orchestrator implementing [`crate::instruments::Instrument`]

/// 88-key [`ConcertPiano`] multiphysics orchestrator implementing [`crate::instruments::Instrument`].
pub mod piano;
/// Serde physical and canonical discrete specifications for [`ConcertPiano`].
pub mod piano_spec;
/// 2D curved-bight Reissner-Mindlin ribbed soundboard FEM and Patch-Sinc Rayleigh radiation.
pub mod soundboard_fem;
/// 88-key trichord/bichord/monochord string scale and 352-oscillator sympathetic harp.
pub mod string_scale;
mod upper_body;
mod voice;

pub use piano::{ConcertPiano, CoreBridgeDrive};
pub use piano_spec::{
    CALIB_DIM, CanonicalDiscreteSpec, FDN_CHANNELS, GpuVibroTablesF32, HIGH_DIM, LONG_MODES,
    MAX_PARTIALS, NUM_KEYS, PianoPhysicalSpec, SB_MODES, SR_HOST, STAGE1_DIM, SYMP_OSC,
    UPPER_GPU_MODES, VibroOperatorsF64,
};
pub use soundboard_fem::{SoundboardEigenDiagnostics, SoundboardModel};
pub use string_scale::{KeyScale, SympatheticHarp};
pub use upper_body::build_full_4096_tables;

use std::fs;
use std::path::Path;

const EMBEDDED_YAMAHA_C5_CANONICAL_JSON: &str =
    include_str!("../../../../../data/presets/piano_yamaha_c5_canonical.json");
const EMBEDDED_YAMAHA_C5_SI_JSON: &str =
    include_str!("../../../../../data/presets/piano_yamaha_c5_si.json");

/// Loads the calibrated Yamaha C5 canonical discrete preset (`post_eq_bypass = true`, zero nuisance).
pub fn load_yamaha_c5_canonical_spec() -> Result<CanonicalDiscreteSpec, &'static str> {
    CanonicalDiscreteSpec::from_json_str(EMBEDDED_YAMAHA_C5_CANONICAL_JSON)
}

/// Loads the baseline Yamaha C5 continuous SI physical specification preset.
pub fn load_yamaha_c5_si_spec() -> Result<PianoPhysicalSpec, &'static str> {
    PianoPhysicalSpec::from_json_str(EMBEDDED_YAMAHA_C5_SI_JSON, Some(1))
}

/// Loads a [`CanonicalDiscreteSpec`] JSON file from disk.
pub fn load_canonical_spec_from_path(path: &Path) -> Result<CanonicalDiscreteSpec, &'static str> {
    let txt = fs::read_to_string(path).map_err(|_| "failed to read canonical piano spec file")?;
    CanonicalDiscreteSpec::from_json_str(&txt)
}

/// Loads a [`PianoPhysicalSpec`] JSON file from disk.
pub fn load_si_spec_from_path(
    path: &Path,
    override_threads: Option<usize>,
) -> Result<PianoPhysicalSpec, &'static str> {
    let txt = fs::read_to_string(path).map_err(|_| "failed to read SI piano spec file")?;
    PianoPhysicalSpec::from_json_str(&txt, override_threads)
}
