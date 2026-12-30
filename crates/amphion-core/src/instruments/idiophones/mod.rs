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

use crate::instruments::{Instrument, PhysicalCalibrationPreset, PhysicalParamBound};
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

/// Validates that `theta` matches `specs.len()` and every value is finite and inside `[min, max]`.
///
/// Shared strict boundary helper for family `from_slice` decoders (can be hoisted alongside
/// [`crate::instruments::registry::apply_preset`] when `registry.rs` is edited next).
pub(crate) fn validate_bounded_params(
    theta: &[f64],
    specs: &[PhysicalParamBound],
    len_err: &'static str,
) -> Result<(), &'static str> {
    if theta.len() != specs.len() {
        return Err(len_err);
    }
    for (spec, &val) in specs.iter().zip(theta.iter()) {
        if !spec.is_valid(val) {
            return Err("calibration parameter value is non-finite or out of bounds");
        }
    }
    Ok(())
}

/// Atomically merges `preset.params` into `theta` (initialized with defaults or live values).
///
/// Unconditionally rejects length mismatch, unknown parameter keys, duplicate parameter keys,
/// non-finite values (`NaN`/`Inf`), and out-of-bounds values without mutating `theta` on error.
/// Instrument-slug verification lives in [`crate::instruments::registry::apply_preset`] once
/// caller presets carry canonical slugs.
pub(crate) fn merge_strict_preset_into_slice(
    preset: &PhysicalCalibrationPreset,
    specs: &[PhysicalParamBound],
    theta: &mut [f64],
) -> Result<(), &'static str> {
    if theta.len() != specs.len() {
        return Err("calibration parameter vector length mismatch");
    }
    let mut staged = theta.to_vec();
    let mut seen = vec![false; specs.len()];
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
        staged[idx] = *val;
    }
    theta.copy_from_slice(&staged);
    Ok(())
}

/// Applies a named [`PhysicalCalibrationPreset`] strictly onto any [`Instrument`]
/// (unconditionally rejects unknown keys, duplicate keys, non-finite values, and OOB values).
///
/// Thin forwarding wrapper retained for callers that have not yet migrated to
/// [`crate::instruments::apply_preset`].
pub fn apply_calibration_preset(
    inst: &mut dyn Instrument,
    preset: &PhysicalCalibrationPreset,
) -> Result<(), &'static str> {
    let specs = inst.physical_param_specs();
    let mut theta = vec![0.0_f64; specs.len()];
    inst.get_physical_params(&mut theta);
    merge_strict_preset_into_slice(preset, specs, &mut theta)?;
    inst.apply_physical_params(&theta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instruments::chordophones::bowed::{BOWED_PARAM_COUNT, BowedPhysicalParams};
    use crate::instruments::chordophones::violin::VIOLIN_PARAM_BOUNDS;
    use crate::instruments::membranophones::{
        SNARE_PARAM_SPECS, SnarePhysicalParams, TIMPANI_PARAM_SPECS, TimpaniPhysicalParams,
    };

    #[test]
    fn strict_from_slice_and_preset_reject_invalid_inputs() {
        // BronzeGong / Marimba: length mismatch, NaN, Inf, OOB.
        let mut g = [0.0_f64; gong::GONG_PARAM_COUNT];
        BronzeGongParams::default().write_to_slice(&mut g);
        assert!(BronzeGongParams::from_slice(&g).is_ok());
        assert!(BronzeGongParams::from_slice(&g[..g.len() - 1]).is_err());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, gong::GONG_PARAM_SPECS[0].min - 1.0] {
            let mut v = g;
            v[0] = bad;
            assert!(BronzeGongParams::from_slice(&v).is_err());
        }

        let mut m = [0.0_f64; marimba::MARIMBA_PARAM_COUNT];
        MarimbaParams::default().write_to_slice(&mut m);
        assert!(MarimbaParams::from_slice(&m).is_ok());
        assert!(MarimbaParams::from_slice(&m[..m.len() - 1]).is_err());
        for bad in [f64::NAN, f64::INFINITY, marimba::MARIMBA_PARAM_SPECS[0].max + 1.0] {
            let mut v = m;
            v[0] = bad;
            assert!(MarimbaParams::from_slice(&v).is_err());
        }

        // Bowed: NaN, OOB, unknown key, duplicate key, and cross-parameter invariants.
        let mut b = [0.0_f64; BOWED_PARAM_COUNT];
        BowedPhysicalParams::defaults_from_bounds(&VIOLIN_PARAM_BOUNDS).write_slice(&mut b);
        assert!(BowedPhysicalParams::from_slice_with_bounds(&b, &VIOLIN_PARAM_BOUNDS).is_ok());
        assert!(BowedPhysicalParams::from_slice_with_bounds(&b[..3], &VIOLIN_PARAM_BOUNDS).is_err());
        let mut b_oob = b;
        b_oob[0] = VIOLIN_PARAM_BOUNDS[0].max + 0.1;
        assert!(BowedPhysicalParams::from_slice_with_bounds(&b_oob, &VIOLIN_PARAM_BOUNDS).is_err());

        // Tight custom bounds allow testing cross-parameter violations without clamping.
        let mut custom_bounds = VIOLIN_PARAM_BOUNDS;
        custom_bounds[6].max = 1.2; // allow mu_d near mu_s
        custom_bounds[3].max = 0.3; // allow v_min near v_max
        let mut b_mu = b;
        b_mu[5] = 1.0;
        b_mu[6] = 0.90; // > mu_s - 0.15
        assert!(BowedPhysicalParams::from_slice_with_bounds(&b_mu, &custom_bounds).is_err());
        let mut b_vel = b;
        b_vel[2] = 0.30;
        b_vel[3] = 0.25; // > 0.70 * v_max
        assert!(BowedPhysicalParams::from_slice_with_bounds(&b_vel, &custom_bounds).is_err());

        let bowed_unknown = PhysicalCalibrationPreset {
            instrument: "violin".into(),
            params: vec![("no.such_key".into(), 1.0)],
            calibration_provenance: None,
        };
        assert!(BowedPhysicalParams::from_preset_with_bounds(&bowed_unknown, &VIOLIN_PARAM_BOUNDS).is_err());

        let k0 = VIOLIN_PARAM_BOUNDS[0].name.to_string();
        let bowed_dup = PhysicalCalibrationPreset {
            instrument: "violin".into(),
            params: vec![(k0.clone(), VIOLIN_PARAM_BOUNDS[0].default_value), (k0, VIOLIN_PARAM_BOUNDS[0].default_value)],
            calibration_provenance: None,
        };
        assert!(BowedPhysicalParams::from_preset_with_bounds(&bowed_dup, &VIOLIN_PARAM_BOUNDS).is_err());

        // Timpani & Snare: strict from_slice + from_preset rejections.
        let t_ok = TimpaniPhysicalParams::default().to_array();
        assert!(TimpaniPhysicalParams::from_slice(&t_ok).is_ok());
        assert!(TimpaniPhysicalParams::from_slice(&t_ok[..t_ok.len() - 1]).is_err());
        let mut t_bad = t_ok;
        t_bad[0] = TIMPANI_PARAM_SPECS[0].min - 0.5;
        assert!(TimpaniPhysicalParams::from_slice(&t_bad).is_err());
        let t_dup = PhysicalCalibrationPreset {
            instrument: "timpani".into(),
            params: vec![
                (TIMPANI_PARAM_SPECS[0].name.into(), TIMPANI_PARAM_SPECS[0].default_value),
                (TIMPANI_PARAM_SPECS[0].name.into(), TIMPANI_PARAM_SPECS[0].default_value),
            ],
            calibration_provenance: None,
        };
        assert!(TimpaniPhysicalParams::from_preset(&t_dup).is_err());
        let t_unk = PhysicalCalibrationPreset {
            instrument: "timpani".into(),
            params: vec![("bogus.key".into(), 1.0)],
            calibration_provenance: None,
        };
        assert!(TimpaniPhysicalParams::from_preset(&t_unk).is_err());

        let s_ok = SnarePhysicalParams::default().to_array();
        assert!(SnarePhysicalParams::from_slice(&s_ok).is_ok());
        let mut s_nan = s_ok;
        s_nan[0] = f64::NAN;
        assert!(SnarePhysicalParams::from_slice(&s_nan).is_err());
        let s_oob = PhysicalCalibrationPreset {
            instrument: "snare".into(),
            params: vec![(SNARE_PARAM_SPECS[0].name.into(), SNARE_PARAM_SPECS[0].max + 10.0)],
            calibration_provenance: None,
        };
        assert!(SnarePhysicalParams::from_preset(&s_oob).is_err());

        // Atomic preservation in merge_strict_preset_into_slice on mid-list failure.
        let mut staged = s_ok;
        let partial_bad = PhysicalCalibrationPreset {
            instrument: "snare".into(),
            params: vec![
                (SNARE_PARAM_SPECS[0].name.into(), SNARE_PARAM_SPECS[0].min),
                (SNARE_PARAM_SPECS[1].name.into(), f64::INFINITY),
            ],
            calibration_provenance: None,
        };
        assert!(merge_strict_preset_into_slice(&partial_bad, &SNARE_PARAM_SPECS, &mut staged).is_err());
        assert_eq!(staged, s_ok);

        // Forwarding wrapper apply_calibration_preset preserves strictness.
        let mut gong_inst = BronzeGong::new(48_000.0).expect("gong");
        let g_bad = PhysicalCalibrationPreset {
            instrument: "bronze_gong".into(),
            params: vec![(gong::GONG_PARAM_SPECS[0].name.into(), f64::NAN)],
            calibration_provenance: None,
        };
        assert!(apply_calibration_preset(&mut gong_inst, &g_bad).is_err());
    }
}
