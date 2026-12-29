//! Idiophone instrument family built strictly on `amphion-core::phs`.
//!
//! Provides physically grounded concert idiophones plus a reusable Layer 2.5
//! free-bar / quarter-wave resonator-tube chassis (`free_bar`), sharing zero
//! audio-thread allocations, exact discrete Hamiltonian conservation in lossless
//! audit mode, strict per-step dissipative monotonicity, and passive SI calibration:
//! - [`free_bar`]: Shared Euler-Bernoulli free-free bar eigenfunctions, finite-distance
//!   dipole radiation, dual-layer SI mallet + Dirac-coupled quarter-wave tube voice
//!   with physical re-strike, and orthogonal `SubspaceFdnCoupler` room bus.
//! - [`BronzeGong`] (`gong`): 28" orchestral tam-tam powered by a 256-mode
//!   axisymmetric shallow-shell Föppl–von Kármán `ModalBank`
//!   (`ModalNonlinearity::FactoredAiryShell`, `N_phi = 64`), plush fleece
//!   `MalletContactSav`, subtle concert-hall `UnitaryFdnBank`, and exact
//!   CubeCL `AiryFvkGpuEngine` table export.
//! - [`Marimba`] (`marimba`): 5-octave concert rosewood marimba (`C2–C7`) powered
//!   by 64 polyphonic arch-undercut Euler-Bernoulli/Timoshenko `FreeBarVoice`s
//!   (`1.00 : 4.00 : 10.0` flexural + torsional/surface-knock modes), dual-layer
//!   SI yarn+core `MalletContactSav`, bidirectional Dirac-coupled quarter-wave
//!   `HelmholtzCavityPort` resonator tubes, and close-mic studio `SubspaceFdnCoupler`.

/// Reusable Layer 2.5 free-bar / quarter-wave resonator-tube idiophone chassis.
pub mod free_bar;
/// 28" orchestral tam-tam (`BronzeGong`) on complete-square Factored Airy-FvK shallow shell.
pub mod gong;
/// 5-octave concert rosewood marimba (`Marimba`) with Dirac-coupled quarter-wave resonator tubes.
pub mod marimba;

pub use free_bar::{
    DualLayerMalletStrike, FREE_BAR_FDN_CHANNELS, FreeBarRoomBus, FreeBarStepOut, FreeBarVoice,
    FreeBarVoiceDesign, QuarterWaveTubeAcoustics, free_free_beam_mode_shape,
    mallet_patch_mode_shape, size_quarter_wave_tube, unbaffled_bar_dipole_rad_pa,
};
pub use gong::{
    BronzeGong, BronzeGongParams, GONG_AIRY_MODES, GONG_FDN_CHANNELS, GONG_MODES,
    GONG_STRUCK_MODES, GongAiryGpuExport,
};
pub use marimba::{
    MARIMBA_FDN_CHANNELS, MARIMBA_MODES_PER_BAR, MARIMBA_VOICES, Marimba, MarimbaParams,
    midi_note_to_hz,
};

use crate::instruments::{Instrument, PhysicalCalibrationPreset};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

const EMBEDDED_GONG_PRESET_JSON: &str =
    include_str!("../../../../../data/presets/gong_calibrated.json");
const EMBEDDED_MARIMBA_PRESET_JSON: &str =
    include_str!("../../../../../data/presets/marimba_calibrated.json");

/// Parses a JSON [`PhysicalCalibrationPreset`] string.
pub fn parse_calibration_preset(json: &str) -> Result<PhysicalCalibrationPreset, &'static str> {
    serde_json::from_str(json).map_err(|_| "failed to parse idiophone PhysicalCalibrationPreset")
}

/// Loads a [`PhysicalCalibrationPreset`] from a JSON file on disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_calibration_preset_from_path(
    path: &Path,
) -> Result<PhysicalCalibrationPreset, &'static str> {
    let txt = fs::read_to_string(path).map_err(|_| "failed to read idiophone preset file")?;
    parse_calibration_preset(&txt)
}

/// Loads the embedded calibrated preset for [`BronzeGong`].
pub fn load_gong_calibrated_preset() -> Result<PhysicalCalibrationPreset, &'static str> {
    parse_calibration_preset(EMBEDDED_GONG_PRESET_JSON)
}

/// Loads the embedded calibrated preset for [`Marimba`].
pub fn load_marimba_calibrated_preset() -> Result<PhysicalCalibrationPreset, &'static str> {
    parse_calibration_preset(EMBEDDED_MARIMBA_PRESET_JSON)
}

/// Applies a named [`PhysicalCalibrationPreset`] strictly onto any [`Instrument`]
/// (unconditionally rejects unknown keys, duplicate keys, non-finite values, and OOB values).
pub fn apply_calibration_preset(
    inst: &mut dyn Instrument,
    preset: &PhysicalCalibrationPreset,
) -> Result<(), &'static str> {
    let specs = inst.physical_param_specs();
    let mut theta = vec![0.0_f64; specs.len()];
    let mut seen = vec![false; specs.len()];
    inst.get_physical_params(&mut theta);
    for (name, val) in &preset.params {
        let Some(idx) = specs.iter().position(|s| s.name == name.as_str()) else {
            return Err("unknown calibration parameter in preset");
        };
        if seen[idx] {
            return Err("duplicate calibration parameter in preset");
        }
        if !specs[idx].is_valid(*val) {
            return Err("calibration parameter value is non-finite or out of bounds");
        }
        seen[idx] = true;
        theta[idx] = *val;
    }
    inst.apply_physical_params(&theta)
}
