//! Keyboard instrument family built on a shared Layer-2.5 Keyboard-String-Soundboard
//! Chassis over `amphion-core::phs`.
//!
//! Decomposes struck and plucked keyboard physics cleanly into:
//! - [`soundboard_fem`]: shared 2D curved-bight Reissner-Mindlin ribbed spruce FEM and Patch-Sinc Rayleigh radiation
//! - [`string_scale`]: shared stiff multi-choir string scaling, bridge/damper projections, and [`SympatheticHarp`]
//! - [`chassis`] / `voice` / `upper_body`: shared dual-polarization string-choir ports,
//!   [`PluckedKeyboardEngine`], and close-mic [`crate::phs::SubspaceFdnCoupler`] radiating body
//!   with true dry `room_mix == 0.0`
//! - [`piano`] / [`piano_spec`]: 88-key calibrated Yamaha C5 [`ConcertPiano`]
//! - [`harpsichord`]: 61-key French Baroque [`Harpsichord`] (`8'` / `8'+4'`)

/// Shared Layer-2.5 keyboard runtime orchestration (`DcBlockerStereo`, `PluckedKeyboardEngine`).
pub mod chassis;
/// 61-key French Baroque [`Harpsichord`] built declaratively over the keyboard chassis.
pub mod harpsichord;
/// 88-key [`ConcertPiano`] multiphysics orchestrator implementing [`crate::instruments::Instrument`].
pub mod piano;
/// Serde physical and canonical discrete specifications for [`ConcertPiano`].
pub mod piano_spec;
/// Shared 2D curved-bight Reissner-Mindlin ribbed soundboard FEM and Patch-Sinc Rayleigh radiation.
pub mod soundboard_fem;
/// Shared keyboard string scale (struck & plucked multi-choir) and [`SympatheticHarp`].
pub mod string_scale;
mod upper_body;
mod voice;

pub use chassis::{DcBlockerStereo, PluckedKeyboardConfig, PluckedKeyboardEngine};
pub use harpsichord::{
    HARPSICHORD_HIGHEST_MIDI, HARPSICHORD_LOWEST_MIDI, HARPSICHORD_NUM_KEYS,
    HARPSICHORD_PARAM_BOUNDS, HARPSICHORD_PARAM_COUNT, Harpsichord, HarpsichordDisposition,
    HarpsichordPhysicalParams,
};
pub use piano::{ConcertPiano, CoreBridgeDrive};
pub use piano_spec::{
    CALIB_DIM, CanonicalDiscreteSpec, FDN_CHANNELS, GpuVibroTablesF32, HIGH_DIM, LONG_MODES,
    MAX_PARTIALS, NUM_KEYS, PianoPhysicalSpec, SB_MODES, SR_HOST, STAGE1_DIM, SYMP_OSC,
    UPPER_GPU_MODES, VibroOperatorsF64,
};
pub use soundboard_fem::{
    BridgeKeyPoint, SoundboardEigenDiagnostics, SoundboardFemConfig, SoundboardModel,
};
pub use string_scale::{
    KeyScale, PluckedChoirScale, PluckedChoirSpec, PluckedKeyScale, PluckedKeySpec,
    SympatheticHarp,
};
pub use upper_body::{
    CoupledSoundboardBodyConfig, KeyboardSoundboardBody, build_full_4096_tables,
};
pub use voice::KeyboardMacroMods;

#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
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
#[cfg(not(target_arch = "wasm32"))]
pub fn load_canonical_spec_from_path(path: &Path) -> Result<CanonicalDiscreteSpec, &'static str> {
    let txt = fs::read_to_string(path).map_err(|_| "failed to read canonical piano spec file")?;
    CanonicalDiscreteSpec::from_json_str(&txt)
}

/// Loads a [`PianoPhysicalSpec`] JSON file from disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_si_spec_from_path(
    path: &Path,
    override_threads: Option<usize>,
) -> Result<PianoPhysicalSpec, &'static str> {
    let txt = fs::read_to_string(path).map_err(|_| "failed to read SI piano spec file")?;
    PianoPhysicalSpec::from_json_str(&txt, override_threads)
}
