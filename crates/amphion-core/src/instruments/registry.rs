//! Single-authority declarative registry and strict preset trust boundary for Layer-3 instruments.
//!
//! # Information Hiding & Invariants
//! - **Hides**: Mapping between stable canonical ASCII [`InstrumentId`] slugs, human-readable
//!   display names, [`InstrumentFamily`], single-fastest-backend [`WorkloadClass`], typed
//!   [`DefaultPresetSpec`], optional Stage-2 BPTT preset path, default `room_mix`, and concrete
//!   Layer-3 [`Instrument`] constructors.
//! - **Contract**:
//!   - [`InstrumentId::all`] and [`InstrumentId::descriptor`] are the **sole** workspace-wide
//!     authority for all registered Layer-3 instruments and their [`WorkloadClass`] (cleanly
//!     extensible for upcoming `Harpsichord` and aerophones without touching `phs/` or `Archetype`).
//!   - [`InstrumentId::from_slug`] is a strict 1-to-1 bijection over canonical `descriptor().slug`
//!     values (`from_slug(id.descriptor().slug) == Some(id)`); zero legacy alias backdoors live
//!     in `amphion-core`.
//!   - [`InstrumentId::create`] constructs a fresh instrument instance at `sample_rate_hz`
//!     (using pure default construction on `Marimba` and `BronzeGong` without hidden embedded
//!     preset overrides).
//!   - [`apply_preset`] is the single strictly-validating trust-boundary entry point: it
//!     unconditionally checks `preset.instrument == expected_id.slug()` (preventing cross-
//!     instrument corruption between instruments sharing parameter names such as Violin/Cello)
//!     and rejects unknown keys, duplicate keys, non-finite values (`NaN`/`Inf`), and
//!     out-of-bounds values atomically with a typed [`PresetError`], leaving `inst` unmodified.
//!   - [`validate_physical_param_bounds`] validates spec metadata integrity and verifies all
//!     live `get_physical_params` values lie strictly inside passive `[min, max]` bounds.
//! - **Failure**: Constructors validate `sample_rate_hz > 0 && is_finite()`; strict preset
//!   validation returns typed [`PresetError`] implementing `std::fmt::Display` and
//!   `std::error::Error`.

use crate::instruments::chordophones::{
    BowedCello, ClassicalGuitar, ConcertViolin, Erhu, Guzheng, Pipa,
};
use crate::instruments::idiophones::{BronzeGong, BronzeGongParams, Marimba, MarimbaParams};
use crate::instruments::keyboard::{ConcertPiano, Harpsichord};
use crate::instruments::membranophones::{SnareDrum, Timpani};
use crate::instruments::{Instrument, PhysicalCalibrationPreset, PhysicalParamBound};
use crate::params::DEFAULT_ROOM_MIX;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

/// Physical acoustic family grouping for registered Amphion instruments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InstrumentFamily {
    /// Struck or plucked stringed keyboards (`ConcertPiano`, `Harpsichord`).
    Keyboard,
    /// Bowed and plucked stringed chordophones (`ConcertViolin`, `BowedCello`, `Erhu`, `ClassicalGuitar`).
    Chordophone,
    /// Tensioned-membrane percussion (`SnareDrum`, `Timpani`).
    Membranophone,
    /// Self-sounding solid-body idiophones (`Marimba`, `BronzeGong`).
    Idiophone,
    /// Air-column wind and brass instruments (reserved for upcoming `Clarinet`, `ConcertFlute`, `Trumpet`).
    Aerophone,
}

/// Authoritative single-fastest-backend execution class for real-time DAW / GPU scheduling.
///
/// Reflects the physics-driven partition mandated by `AGENTS.md`:
/// - Tightly 2-way Schur-coupled `<= 256`-mode bodies and CPU-native percussion execute 100%
///   on CPU `fearless_simd` with zero duplicate runtime GPU body mirror.
/// - High-mode 1-way radiating upper bodies and autonomous nonlinear shells execute on
///   CubeCL GPU via `SharedGpuScheduler` with zero duplicate runtime CPU mirror.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorkloadClass {
    /// 100% CPU `fearless_simd` execution (sample-accurate 2-way Schur / polyphonic voices).
    CpuSimdNative,
    /// Hybrid CPU core/exciter + CubeCL GPU high-mode 1-way radiating upper body + unitary FDN.
    GpuSplitUpper,
    /// Autonomous CubeCL GPU nonlinear shell solver (e.g. Airy-FvK shallow shell).
    GpuAutonomousShell,
}

/// Typed specification of an instrument's default calibrated Stage-1 preset asset.
///
/// Prevents generic preset loaders from attempting to parse Piano's [`crate::instruments::keyboard::CanonicalDiscreteSpec`]
/// as a [`PhysicalCalibrationPreset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DefaultPresetSpec {
    /// No separate calibrated preset asset; pure SI defaults are canonical.
    None,
    /// Workspace-relative JSON path to a [`PhysicalCalibrationPreset`] applied via [`apply_preset`].
    Physical(&'static str),
    /// Workspace-relative JSON path to a ConcertPiano [`crate::instruments::keyboard::CanonicalDiscreteSpec`].
    CanonicalPiano(&'static str),
}

impl DefaultPresetSpec {
    /// Returns the workspace-relative asset path, if any.
    #[inline]
    pub const fn relpath(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Physical(path) | Self::CanonicalPiano(path) => Some(path),
        }
    }
}

/// Stable declarative identifier for every registered Layer-3 Amphion instrument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InstrumentId {
    /// 88-key Concert Grand Piano (Yamaha C5 multiphysics FEM + 3,536-mode upper body).
    ConcertPiano,
    /// 61-key French Baroque Concert Harpsichord (`8'`/`8'+4'` brass/iron wire + 256-mode FEM).
    Harpsichord,
    /// 4-string Stradivarius Concert Violin (2026 thermal rosin + arched spruce/maple corpus).
    ConcertViolin,
    /// 4-string Bowed Concert Cello.
    BowedCello,
    /// 2-string Chinese hexagonal python-skin Erhu.
    Erhu,
    /// 6-string Classical Nylon Guitar.
    ClassicalGuitar,
    /// 21-string Chinese Concert Guzheng (古筝).
    Guzheng,
    /// 4-string Chinese Concert Pipa (琵琶).
    Pipa,
    /// 14-inch dual-head Concert Snare Drum with 12-point unilateral snare-wire bed.
    SnareDrum,
    /// 4-kettle orchestral Copper Timpani with Rhaouti air loading and pedal glissando.
    Timpani,
    /// 5-octave Honduran Rosewood Concert Marimba with quarter-wave resonator tubes.
    Marimba,
    /// 28-inch B20 Orchestral Bronze Tam-Tam on Factored Airy-FvK shallow shell.
    BronzeGong,
}

/// Immutable metadata descriptor for one registered [`InstrumentId`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstrumentDescriptor {
    /// Strongly typed registry identifier.
    pub id: InstrumentId,
    /// Canonical stable ASCII snake_case slug (1-to-1 bijection with [`InstrumentId::from_slug`]).
    pub slug: &'static str,
    /// Human-readable title for VST3/CLAP/CLI UIs.
    pub display_name: &'static str,
    /// Acoustic instrument family.
    pub family: InstrumentFamily,
    /// Single-fastest-backend execution class (sole workspace authority).
    pub workload_class: WorkloadClass,
    /// Typed specification of the calibrated Stage-1 preset asset.
    pub default_preset: DefaultPresetSpec,
    /// Optional workspace-relative path to the calibrated Stage-2 [`crate::instruments::PassiveBodyBpttPreset`] JSON.
    pub default_bptt_relpath: Option<&'static str>,
    /// Default close-mic studio `room_mix` macro value in `[0.0, 1.0]` (`0.5` nominal studio presence).
    pub default_room_mix: f64,
}

const ALL_INSTRUMENTS: [InstrumentId; 12] = [
    InstrumentId::ConcertPiano,
    InstrumentId::Harpsichord,
    InstrumentId::ConcertViolin,
    InstrumentId::BowedCello,
    InstrumentId::Erhu,
    InstrumentId::ClassicalGuitar,
    InstrumentId::Guzheng,
    InstrumentId::Pipa,
    InstrumentId::SnareDrum,
    InstrumentId::Timpani,
    InstrumentId::Marimba,
    InstrumentId::BronzeGong,
];

const DESCRIPTORS: [InstrumentDescriptor; 12] = [
    InstrumentDescriptor {
        id: InstrumentId::ConcertPiano,
        slug: "concert_piano",
        display_name: "Concert Piano",
        family: InstrumentFamily::Keyboard,
        workload_class: WorkloadClass::GpuSplitUpper,
        default_preset: DefaultPresetSpec::CanonicalPiano(
            "data/presets/piano_yamaha_c5_canonical.json",
        ),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::Harpsichord,
        slug: "harpsichord",
        display_name: "Harpsichord",
        family: InstrumentFamily::Keyboard,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::None,
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::ConcertViolin,
        slug: "concert_violin",
        display_name: "Concert Violin",
        family: InstrumentFamily::Chordophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/violin_calibrated.json"),
        default_bptt_relpath: Some("data/presets/violin_bptt.json"),
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::BowedCello,
        slug: "bowed_cello",
        display_name: "Bowed Cello",
        family: InstrumentFamily::Chordophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/cello_calibrated.json"),
        default_bptt_relpath: Some("data/presets/cello_bptt.json"),
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::Erhu,
        slug: "erhu",
        display_name: "Erhu",
        family: InstrumentFamily::Chordophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/erhu_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::ClassicalGuitar,
        slug: "classical_guitar",
        display_name: "Classical Guitar",
        family: InstrumentFamily::Chordophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/guitar_calibrated.json"),
        default_bptt_relpath: Some("data/presets/guitar_bptt.json"),
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::Guzheng,
        slug: "guzheng",
        display_name: "Guzheng",
        family: InstrumentFamily::Chordophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/guzheng_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::Pipa,
        slug: "pipa",
        display_name: "Pipa",
        family: InstrumentFamily::Chordophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/pipa_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::SnareDrum,
        slug: "snare_drum",
        display_name: "Snare Drum",
        family: InstrumentFamily::Membranophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/snare_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::Timpani,
        slug: "timpani",
        display_name: "Timpani",
        family: InstrumentFamily::Membranophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/timpani_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::Marimba,
        slug: "marimba",
        display_name: "Marimba",
        family: InstrumentFamily::Idiophone,
        workload_class: WorkloadClass::CpuSimdNative,
        default_preset: DefaultPresetSpec::Physical("data/presets/marimba_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
    InstrumentDescriptor {
        id: InstrumentId::BronzeGong,
        slug: "bronze_gong",
        display_name: "Bronze Gong",
        family: InstrumentFamily::Idiophone,
        workload_class: WorkloadClass::GpuAutonomousShell,
        default_preset: DefaultPresetSpec::Physical("data/presets/gong_calibrated.json"),
        default_bptt_relpath: None,
        default_room_mix: DEFAULT_ROOM_MIX,
    },
];

impl InstrumentId {
    /// Returns the authoritative ordered slice of all registered Layer-3 instruments.
    #[inline]
    pub const fn all() -> &'static [Self] {
        &ALL_INSTRUMENTS
    }

    /// Returns the immutable metadata descriptor for this instrument.
    #[inline]
    pub const fn descriptor(self) -> &'static InstrumentDescriptor {
        match self {
            Self::ConcertPiano => &DESCRIPTORS[0],
            Self::Harpsichord => &DESCRIPTORS[1],
            Self::ConcertViolin => &DESCRIPTORS[2],
            Self::BowedCello => &DESCRIPTORS[3],
            Self::Erhu => &DESCRIPTORS[4],
            Self::ClassicalGuitar => &DESCRIPTORS[5],
            Self::Guzheng => &DESCRIPTORS[6],
            Self::Pipa => &DESCRIPTORS[7],
            Self::SnareDrum => &DESCRIPTORS[8],
            Self::Timpani => &DESCRIPTORS[9],
            Self::Marimba => &DESCRIPTORS[10],
            Self::BronzeGong => &DESCRIPTORS[11],
        }
    }

    /// Canonical stable ASCII slug for this instrument.
    #[inline]
    pub const fn slug(self) -> &'static str {
        self.descriptor().slug
    }

    /// Resolves a canonical ASCII slug (`descriptor().slug`) to its [`InstrumentId`].
    pub fn from_slug(slug: &str) -> Option<Self> {
        DESCRIPTORS
            .iter()
            .find(|desc| desc.slug == slug)
            .map(|desc| desc.id)
    }

    /// Constructs a fresh Layer-3 [`Instrument`] instance at `sample_rate_hz`.
    ///
    /// Uses pure default SI construction on `Marimba` and `BronzeGong` (zero hidden
    /// calibrated preset overrides); callers apply calibrated Stage-1 presets explicitly
    /// through [`apply_preset`].
    pub fn create(self, sample_rate_hz: f64) -> Result<Box<dyn Instrument>, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        match self {
            Self::ConcertPiano => Ok(Box::new(ConcertPiano::new(sample_rate_hz)?)),
            Self::Harpsichord => Ok(Box::new(Harpsichord::new(sample_rate_hz)?)),
            Self::ConcertViolin => Ok(Box::new(ConcertViolin::new(sample_rate_hz)?)),
            Self::BowedCello => Ok(Box::new(BowedCello::new(sample_rate_hz)?)),
            Self::Erhu => Ok(Box::new(Erhu::new(sample_rate_hz)?)),
            Self::ClassicalGuitar => Ok(Box::new(ClassicalGuitar::new(sample_rate_hz)?)),
            Self::Guzheng => Ok(Box::new(Guzheng::new(sample_rate_hz)?)),
            Self::Pipa => Ok(Box::new(Pipa::new(sample_rate_hz)?)),
            Self::SnareDrum => Ok(Box::new(SnareDrum::new(sample_rate_hz)?)),
            Self::Timpani => Ok(Box::new(Timpani::new(sample_rate_hz)?)),
            Self::Marimba => Ok(Box::new(Marimba::from_params(
                sample_rate_hz,
                MarimbaParams::default(),
            )?)),
            Self::BronzeGong => Ok(Box::new(BronzeGong::from_params(
                sample_rate_hz,
                BronzeGongParams::default(),
            )?)),
        }
    }
}

/// Typed validation or application failure returned unconditionally at the preset trust boundary.
#[derive(Clone, Debug, PartialEq)]
pub enum PresetError {
    /// Preset JSON text could not be parsed into [`PhysicalCalibrationPreset`].
    InvalidJson(String),
    /// Preset's `instrument` slug does not match the target [`InstrumentId::slug`].
    InstrumentMismatch {
        /// Expected canonical target instrument slug.
        expected: &'static str,
        /// Actual `preset.instrument` field found in the preset.
        actual: String,
    },
    /// Preset referenced a parameter key not present in `inst.physical_param_specs()`.
    UnknownParameter {
        /// Unrecognized parameter key name.
        name: String,
    },
    /// Preset specified the same parameter key more than once.
    DuplicateParameter {
        /// Repeated parameter key name.
        name: String,
    },
    /// Preset provided a `NaN`, `+inf`, or `-inf` value.
    NonFiniteValue {
        /// Parameter key name.
        name: String,
        /// Rejected non-finite value.
        value: f64,
    },
    /// Preset provided a finite value outside the parameter's passive `[min, max]` interval.
    OutOfBounds {
        /// Parameter key name.
        name: String,
        /// Rejected value.
        value: f64,
        /// Inclusive lower passive bound.
        min: f64,
        /// Inclusive upper passive bound.
        max: f64,
    },
    /// Target instrument rejected the validated parameter vector during `apply_physical_params`.
    ApplyFailed(&'static str),
}

impl fmt::Display for PresetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(msg) => write!(f, "invalid physical preset JSON: {msg}"),
            Self::InstrumentMismatch { expected, actual } => write!(
                f,
                "preset instrument mismatch: expected '{expected}', found '{actual}'"
            ),
            Self::UnknownParameter { name } => write!(f, "unknown physical parameter '{name}'"),
            Self::DuplicateParameter { name } => {
                write!(f, "duplicate physical parameter '{name}' in preset")
            }
            Self::NonFiniteValue { name, value } => {
                write!(f, "non-finite value ({value}) for physical parameter '{name}'")
            }
            Self::OutOfBounds {
                name,
                value,
                min,
                max,
            } => write!(
                f,
                "physical parameter '{name}' value {value} outside passive bounds [{min}, {max}]"
            ),
            Self::ApplyFailed(msg) => write!(f, "failed to apply physical parameters: {msg}"),
        }
    }
}

impl std::error::Error for PresetError {}

/// Parses a [`PhysicalCalibrationPreset`] purely from UTF-8 JSON (`wasm32`-clean, zero `std::fs`).
pub fn parse_preset_json(json: &str) -> Result<PhysicalCalibrationPreset, PresetError> {
    serde_json::from_str(json).map_err(|e| PresetError::InvalidJson(e.to_string()))
}

/// Parses a UTF-8 JSON [`PhysicalCalibrationPreset`] and applies it strictly to `inst`
/// (`wasm32`-clean, zero `std::fs`, atomic on failure).
pub fn parse_and_apply_preset(
    expected_id: InstrumentId,
    inst: &mut dyn Instrument,
    json: &str,
) -> Result<(), PresetError> {
    let preset = parse_preset_json(json)?;
    apply_preset(expected_id, inst, &preset)
}

/// Validates that `theta` matches `specs.len()` and every value is finite and inside `[min, max]`.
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

/// Atomically validates `preset.instrument == expected_slug` and merges `preset.params` into
/// `theta`, returning typed [`PresetError`] on any slug, key, duplicate, NaN/Inf, or bound error.
pub(crate) fn merge_strict_preset_into_slice(
    expected_slug: &'static str,
    preset: &PhysicalCalibrationPreset,
    specs: &[PhysicalParamBound],
    theta: &mut [f64],
) -> Result<(), PresetError> {
    if preset.instrument != expected_slug {
        return Err(PresetError::InstrumentMismatch {
            expected: expected_slug,
            actual: preset.instrument.clone(),
        });
    }
    if theta.len() != specs.len() {
        return Err(PresetError::ApplyFailed(
            "calibration parameter vector length mismatch",
        ));
    }
    let mut staged = theta.to_vec();
    let mut seen = vec![false; specs.len()];
    for (name, val) in &preset.params {
        let val = *val;
        let Some(idx) = specs.iter().position(|s| s.name == name.as_str()) else {
            return Err(PresetError::UnknownParameter { name: name.clone() });
        };
        if seen[idx] {
            return Err(PresetError::DuplicateParameter { name: name.clone() });
        }
        if !val.is_finite() {
            return Err(PresetError::NonFiniteValue {
                name: name.clone(),
                value: val,
            });
        }
        let spec = &specs[idx];
        if val < spec.min || val > spec.max {
            return Err(PresetError::OutOfBounds {
                name: name.clone(),
                value: val,
                min: spec.min,
                max: spec.max,
            });
        }
        seen[idx] = true;
        staged[idx] = val;
    }
    theta.copy_from_slice(&staged);
    Ok(())
}

/// Single strictly-validating trust-boundary entry point for applying a
/// [`PhysicalCalibrationPreset`] onto an [`Instrument`] identified by `expected_id`.
///
/// Unconditionally checks `preset.instrument == expected_id.slug()` (preventing cross-
/// instrument preset application when sibling instruments share parameter names) and
/// rejects unknown parameter keys, duplicate keys, non-finite values (`NaN`/`Inf`), and
/// out-of-bounds values with a typed [`PresetError`]. Validates all entries into a staging
/// vector before invoking `inst.apply_physical_params`, so any `Err` leaves `inst` unmodified.
pub fn apply_preset(
    expected_id: InstrumentId,
    inst: &mut dyn Instrument,
    preset: &PhysicalCalibrationPreset,
) -> Result<(), PresetError> {
    let specs = inst.physical_param_specs();
    let mut theta = vec![0.0_f64; specs.len()];
    inst.get_physical_params(&mut theta);
    merge_strict_preset_into_slice(expected_id.slug(), preset, specs, &mut theta)?;
    inst.apply_physical_params(&theta)
        .map_err(PresetError::ApplyFailed)
}

/// Structural defect detected in an instrument's physical parameter specification or live state.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamContractViolation {
    /// Spec has an empty or non-ASCII parameter name or empty unit string.
    MalformedSpecMetadata {
        /// Index in `physical_param_specs()`.
        index: usize,
        /// Parameter name reported by the spec.
        name: String,
    },
    /// Two entries in `physical_param_specs()` share the same parameter name.
    DuplicateSpecName {
        /// Duplicated parameter name.
        name: String,
    },
    /// Spec bounds are non-finite, inverted (`min > max`), invalid `log_scale` (`min <= 0`),
    /// or `default_value` lies outside `[min, max]`.
    InvalidSpecBounds {
        /// Parameter name.
        name: String,
        /// Declared lower bound.
        min: f64,
        /// Declared upper bound.
        max: f64,
        /// Declared nominal default value.
        default_value: f64,
    },
    /// Live value reported by `get_physical_params` is non-finite or outside `[min, max]`.
    LiveValueOutOfBounds {
        /// Parameter name.
        name: String,
        /// Live value read from the instrument.
        live_value: f64,
        /// Inclusive lower passive bound.
        min: f64,
        /// Inclusive upper passive bound.
        max: f64,
    },
}

/// Validates an instrument's `physical_param_specs()` metadata integrity and verifies that
/// every live value returned by `get_physical_params` is finite and within passive `[min, max]`.
pub fn validate_physical_param_bounds(
    inst: &dyn Instrument,
) -> Result<(), Vec<ParamContractViolation>> {
    let specs = inst.physical_param_specs();
    let mut violations = Vec::new();
    let mut names = BTreeSet::new();
    let mut live = vec![f64::NAN; specs.len()];
    inst.get_physical_params(&mut live);

    for (index, (spec, &val)) in specs.iter().zip(live.iter()).enumerate() {
        if spec.name.is_empty() || !spec.name.is_ascii() || spec.unit.is_empty() {
            violations.push(ParamContractViolation::MalformedSpecMetadata {
                index,
                name: spec.name.to_string(),
            });
        }
        if !names.insert(spec.name) {
            violations.push(ParamContractViolation::DuplicateSpecName {
                name: spec.name.to_string(),
            });
        }
        let bounds_ok = spec.min.is_finite()
            && spec.max.is_finite()
            && spec.default_value.is_finite()
            && spec.min <= spec.max
            && spec.default_value >= spec.min
            && spec.default_value <= spec.max
            && (!spec.log_scale || spec.min > 0.0);
        if !bounds_ok {
            violations.push(ParamContractViolation::InvalidSpecBounds {
                name: spec.name.to_string(),
                min: spec.min,
                max: spec.max,
                default_value: spec.default_value,
            });
        }
        if !spec.is_valid(val) {
            violations.push(ParamContractViolation::LiveValueOutOfBounds {
                name: spec.name.to_string(),
                live_value: val,
                min: spec.min,
                max: spec.max,
            });
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}
