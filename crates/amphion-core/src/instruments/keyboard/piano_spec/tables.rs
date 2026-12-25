//! Calibrated canonical discrete vibroacoustic tables, constants, and JSON preset codecs.

use super::PianoPhysicalSpec;
pub use super::calib::{apply_stage1_to_spec, build_vibro_operators, calibration_param_bounds};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Reference calibration sample rate in hertz.
pub const SR_HOST: f64 = 48_000.0;
/// Reference calibration sample period in seconds.
pub const DT_HOST: f64 = 1.0 / SR_HOST;
/// Maximum flexural partials per piano string slot.
pub const MAX_PARTIALS: usize = 160;
/// Rayleigh-Ritz basis count along the soundboard x-axis.
pub const RR_NX: usize = 28;
/// Rayleigh-Ritz basis count along the soundboard y-axis.
pub const RR_NY: usize = 20;
/// Total M-orthonormal Reissner-Mindlin core soundboard modes (`28 * 20 = 560`).
pub const SB_MODES: usize = RR_NX * RR_NY;
/// Total sympathetic and duplex harp oscillators (`88 * 4 = 352`).
pub const SYMP_OSC: usize = 352;
/// Unitary Fast Walsh-Hadamard FDN channel count.
pub const FDN_CHANNELS: usize = 64;
/// Longitudinal precursor modes per bass key.
pub const LONG_MODES: usize = 6;
/// Standard 88-key concert grand keyboard count (`A0..=C8`, MIDI `21..=108`).
pub const NUM_KEYS: usize = 88;
/// Maximum sample length of the zero-mean keybed action knock pulse.
pub const ACTION_SAMPLES: usize = 1536;
/// Calibrated upper orthotropic spruce mode count (`4,096 - 560 = 3,536`).
pub const UPPER_GPU_MODES: usize = 3536;
/// Number of calibrated upper spruce prototype families expanded into `UPPER_GPU_MODES`.
pub const BPTT_UPPER_PROTOS: usize = 192;
/// Stage-1 nonlinear macro SI calibration dimension.
pub const STAGE1_DIM: usize = 10;
/// Stage-2 passive vibroacoustic calibration dimension.
pub const HIGH_DIM: usize = 156;
/// Total physical calibration vector length (`STAGE1_DIM + HIGH_DIM = 166`).
pub const CALIB_DIM: usize = STAGE1_DIM + HIGH_DIM;
/// Recording nuisance vector dimension (strictly `[0.0; 12]` in exported presets).
pub const NUISANCE_DIM: usize = 12;

/// Prime-length 48 kHz FDN delay schedule for the 64-channel unitary FWHT network.
pub const FDN_DELAY_SAMPLES: [usize; FDN_CHANNELS] = [
    179, 193, 211, 229, 251, 271, 293, 317, 347, 373, 401, 431, 463, 499, 541, 577, 617, 659, 701,
    743, 787, 829, 877, 929, 977, 1031, 1087, 1151, 1213, 1277, 1327, 1399, 1459, 1523, 1583, 1637,
    1699, 1759, 1823, 1879, 1933, 1997, 2053, 2111, 2161, 2213, 2267, 2311, 2357, 2399, 2441, 2477,
    2521, 2557, 2593, 2633, 2663, 2689, 2719, 2749, 2777, 2803, 2833, 2861,
];

/// Double-precision passive vibroacoustic operator tables (`560` core + `192` upper protos + `64` FDN).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VibroOperatorsF64 {
    /// Passive spatial Rayleigh scale factors per core mode (`[560]`).
    pub core_rad_scale: Vec<f64>,
    /// Core left velocity radiation weights (`[560]`).
    pub core_rad_lv: Vec<f64>,
    /// Core left displacement radiation weights (`[560]`).
    pub core_rad_ld: Vec<f64>,
    /// Core right velocity radiation weights (`[560]`).
    pub core_rad_rv: Vec<f64>,
    /// Core right displacement radiation weights (`[560]`).
    pub core_rad_rd: Vec<f64>,
    /// Upper spruce prototype frequencies (`[192]`, `Hz`).
    pub proto_freqs_hz: Vec<f64>,
    /// Upper prototype RationalCayley cosine terms at 48 kHz (`[192]`).
    pub proto_cos: Vec<f64>,
    /// Upper prototype RationalCayley sine terms at 48 kHz (`[192]`).
    pub proto_sin: Vec<f64>,
    /// Upper prototype per-sample passive decays at 48 kHz (`[192]`).
    pub proto_decay: Vec<f64>,
    /// Upper prototype vertical bridge drive weights (`[192]`).
    pub proto_bw_v: Vec<f64>,
    /// Upper prototype horizontal bridge drive weights (`[192]`).
    pub proto_bw_h: Vec<f64>,
    /// Upper prototype left radiation weights (`[192]`).
    pub proto_rad_l: Vec<f64>,
    /// Upper prototype right radiation weights (`[192]`).
    pub proto_rad_r: Vec<f64>,
    /// Upper FDN delay lengths at 48 kHz (`[64]`, samples).
    pub fdn_lens: Vec<u32>,
    /// Upper FDN Givens wave-port cosines (`[64]`).
    pub fdn_cos: Vec<f64>,
    /// Upper FDN Givens wave-port sines (`[64]`).
    pub fdn_sin: Vec<f64>,
    /// Upper FDN per-delay passive reflection gains at 48 kHz (`[64]`).
    pub fdn_gain: Vec<f64>,
    /// Upper FDN left stereo radiation weights (`[64]`).
    pub fdn_rad_l: Vec<f64>,
    /// Upper FDN right stereo radiation weights (`[64]`).
    pub fdn_rad_r: Vec<f64>,
}

/// Packed single-precision GPU tables shared with `amphion-gpu` CubeCL kernels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuVibroTablesF32 {
    /// Packed `[3536 * 7]` upper modal parameters `[cos, sin, decay, bw_v, bw_h, rad_l, rad_r]`.
    pub upper_params: Vec<f32>,
    /// Packed `[560 * 4]` core Rayleigh radiation weights `[lv, ld, rv, rd]`.
    pub core_rad: Vec<f32>,
    /// Upper FDN channel delay lengths (`[64]`).
    pub fdn_lens: Vec<u32>,
    /// Packed `[64 * 5]` upper FDN parameters `[cos, sin, gain, rad_l, rad_r]`.
    pub fdn_params: Vec<f32>,
}

/// Complete calibrated discrete concert-grand preset (`post_eq_bypass = true`, zero nuisance).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanonicalDiscreteSpec {
    /// Schema version string.
    pub schema_version: String,
    /// Contract version string.
    pub contract_version: String,
    /// Contract verification hash.
    pub contract_sha256: String,
    /// Clean-room invariant: must remain `true` (zero static post-EQ).
    pub post_eq_bypass: bool,
    /// Recording nuisance vector (strictly all zeros in exported presets).
    pub exported_nuisance_c: Vec<f64>,
    /// Stage-1 calibrated macro SI vector (`10` values).
    pub stage1_macro_params: Vec<f64>,
    /// Stage-2 calibrated passive vibroacoustic vector (`156` values).
    pub theta_calibrated: Vec<f64>,
    /// Embedded physical SI specification JSON string.
    #[serde(default)]
    pub physical_spec_json: String,
    /// Double-precision passive vibroacoustic operator tables.
    pub ops_f64: VibroOperatorsF64,
    /// Synchronized single-precision GPU compute tables.
    pub gpu_f32: GpuVibroTablesF32,
    #[serde(flatten, skip_serializing)]
    extra: BTreeMap<String, serde_json::Value>,
}

impl CanonicalDiscreteSpec {
    /// Parses a calibrated canonical discrete JSON preset cleanly via `serde_json`.
    pub fn from_json_str(txt: &str) -> Result<Self, &'static str> {
        let mut spec: Self =
            serde_json::from_str(txt).map_err(|_| "invalid canonical discrete piano spec JSON")?;
        if spec.physical_spec_json.is_empty()
            && let Some(raw) = spec
                .extra
                .iter()
                .find(|(k, _)| k.ends_with("physical_spec_json"))
                .and_then(|(_, v)| v.as_str())
        {
            spec.physical_spec_json = raw.to_string();
        }
        spec.extra.clear();
        if spec.physical_spec_json.is_empty() {
            return Err("canonical discrete spec missing embedded physical spec JSON");
        }
        Ok(spec)
    }

    /// Decodes the embedded [`PianoPhysicalSpec`] from this canonical preset.
    pub fn decode_physical_spec(
        &self,
        override_threads: Option<usize>,
    ) -> Result<PianoPhysicalSpec, &'static str> {
        PianoPhysicalSpec::from_json_str(&self.physical_spec_json, override_threads)
    }
}
