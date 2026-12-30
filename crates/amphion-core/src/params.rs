//! The shared authority for normalized controls and host parameter identity.

use serde::{Deserialize, Serialize};

/// Computes the standard FNV-1a 32-bit hash of a UTF-8 parameter slug.
///
/// The byte-based, wrapping algorithm is const-evaluable and independent of
/// platform hash randomization. Hosts must persist these IDs unchanged.
pub const fn param_id(slug: &str) -> u32 {
    let bytes = slug.as_bytes();
    let mut hash = 0x811c_9dc5_u32;
    let mut index = 0;
    while index < bytes.len() {
        hash ^= bytes[index] as u32;
        hash = hash.wrapping_mul(0x0100_0193);
        index += 1;
    }
    hash
}

/// Stable host ID of the instrument selector (`"instrument.id"`).
pub const INSTRUMENT_PARAM_ID: u32 = param_id("instrument.id");

/// Stable host ID of the explicit room-FDN wet mix macro (`"body.room_mix"`).
pub const ROOM_MIX_PARAM_ID: u32 = param_id("body.room_mix");

/// Default close-mic studio presence value for `body.room_mix` in `[0.0, 1.0]`.
///
/// - `0.0`: strict true-dry zero-FDN decoupling (`sin_port == 0`, `(wet_l, wet_r) == (0.0, 0.0)`)
/// - `0.5`: nominal calibrated close-mic studio presence (default)
/// - `1.0`: full concert-room perspective
pub const DEFAULT_ROOM_MIX: f64 = 0.5;

/// Host-facing description of one normalized physical control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamMetadata {
    /// Stable ASCII identity used to derive the VST3 ParamID.
    pub slug: &'static str,
    /// Human-readable control title.
    pub title: &'static str,
    /// Display unit of the normalized value.
    pub unit: &'static str,
    /// Human-readable control group.
    pub group: &'static str,
    /// Initial normalized value.
    pub default_value: f64,
    /// Qualitative acoustic Jacobian direction as the control increases.
    pub jacobian_hint: &'static str,
}

impl ParamMetadata {
    /// Returns the stable host ID shared by CLI and plug-in integrations.
    pub const fn param_id(&self) -> u32 {
        param_id(self.slug)
    }
}

/// Twelve normalized controls in [`MacroParams`] serialization order.
///
/// Slugs and their FNV-1a hashes define the host parameter ABI across VST3, CLAP,
/// CLI, and Web WASM targets. Index `10` is `"body.room_mix"` (`default = 0.5`).
pub const PARAM_METADATA: [ParamMetadata; 12] = [
    ParamMetadata {
        slug: "exciter.hardness",
        title: "Exciter Hardness",
        unit: "normalized",
        group: "Exciter",
        default_value: 0.5,
        jacobian_hint: "Increasing hardness raises attack high-frequency energy.",
    },
    ParamMetadata {
        slug: "exciter.position",
        title: "Exciter Position",
        unit: "normalized",
        group: "Exciter",
        default_value: 0.5,
        jacobian_hint: "Moving toward the center strengthens odd-mode selectivity.",
    },
    ParamMetadata {
        slug: "exciter.friction",
        title: "Exciter Friction",
        unit: "normalized",
        group: "Exciter",
        default_value: 0.5,
        jacobian_hint: "Increasing friction raises sustained contact excitation.",
    },
    ParamMetadata {
        slug: "resonator.inharmonicity",
        title: "Inharmonicity",
        unit: "normalized",
        group: "Resonator",
        default_value: 0.5,
        jacobian_hint: "Increasing stiffness raises upper partial frequencies.",
    },
    ParamMetadata {
        slug: "resonator.decay_time",
        title: "Decay Time",
        unit: "normalized",
        group: "Resonator",
        default_value: 0.5,
        jacobian_hint: "Increasing decay time lowers modal damping.",
    },
    ParamMetadata {
        slug: "resonator.brightness",
        title: "Brightness",
        unit: "normalized",
        group: "Resonator",
        default_value: 0.5,
        jacobian_hint: "Increasing brightness raises upper-partial radiation.",
    },
    ParamMetadata {
        slug: "resonator.detune_stereo",
        title: "Stereo Detune",
        unit: "normalized",
        group: "Resonator",
        default_value: 0.5,
        jacobian_hint: "Increasing detune widens interchannel modal separation.",
    },
    ParamMetadata {
        slug: "body.coupling",
        title: "Body Coupling",
        unit: "normalized",
        group: "Body",
        default_value: 0.5,
        jacobian_hint: "Increasing coupling raises energy transfer to the body.",
    },
    ParamMetadata {
        slug: "body.size",
        title: "Body Size",
        unit: "normalized",
        group: "Body",
        default_value: 0.5,
        jacobian_hint: "Increasing size lowers body resonance frequencies.",
    },
    ParamMetadata {
        slug: "body.nonlinearity",
        title: "Body Nonlinearity",
        unit: "normalized",
        group: "Body",
        default_value: 0.5,
        jacobian_hint: "Increasing nonlinearity raises amplitude-dependent saturation.",
    },
    ParamMetadata {
        slug: "body.room_mix",
        title: "Room Mix",
        unit: "normalized",
        group: "Body",
        default_value: DEFAULT_ROOM_MIX,
        jacobian_hint: "0.0 enforces strict true-dry zero-FDN decoupling; 0.5 sets calibrated close-mic studio presence; 1.0 gives full room perspective.",
    },
    ParamMetadata {
        slug: "perf.damping_pedal",
        title: "Damping Pedal",
        unit: "normalized",
        group: "Performance",
        default_value: 0.0,
        jacobian_hint: "Depressing the pedal lowers release damping.",
    },
];

/// Twelve normalized controls for the physical instrument model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MacroParams {
    /// Exciter hardness from soft to hard.
    pub exciter_hardness: f64,
    /// Excitation position along the resonator.
    pub exciter_position: f64,
    /// Exciter friction from smooth to rough.
    pub exciter_friction: f64,
    /// Modal inharmonicity.
    pub resonator_inharmonicity: f64,
    /// Resonator decay-time control.
    pub resonator_decay_time: f64,
    /// Spectral brightness control.
    pub resonator_brightness: f64,
    /// Stereo detuning control.
    pub resonator_detune_stereo: f64,
    /// Coupling to the radiating body.
    pub body_coupling: f64,
    /// Body size control.
    pub body_size: f64,
    /// Nonlinear response control.
    pub body_nonlinearity: f64,
    /// Explicit room-FDN wet mix (`PARAM_METADATA[10]`, `"body.room_mix"`) in `[0.0, 1.0]`:
    /// `0.0` = strict true-dry zero-FDN decoupling, `0.5` = calibrated close-mic studio
    /// presence (default), `1.0` = full room perspective.
    pub room_mix: f64,
    /// Damper pedal from released at zero to depressed at one.
    pub perf_damping_pedal: f64,
}

impl Default for MacroParams {
    fn default() -> Self {
        Self::from_array(PARAM_METADATA.map(|metadata| metadata.default_value))
    }
}

impl MacroParams {
    /// Reports whether every control is finite and in its normalized domain.
    pub fn is_valid(&self) -> bool {
        self.as_array()
            .into_iter()
            .all(|value| (0.0..=1.0).contains(&value))
    }

    /// Clamps values to the unit interval, replacing NaNs with control defaults.
    ///
    /// Positive infinity becomes one and negative infinity becomes zero.
    pub fn sanitized(self) -> Self {
        let mut values = self.as_array();
        for (value, metadata) in values.iter_mut().zip(PARAM_METADATA) {
            *value = sanitize(*value, metadata.default_value);
        }
        Self::from_array(values)
    }

    /// Returns controls in metadata and serialization order.
    pub fn as_array(&self) -> [f64; 12] {
        [
            self.exciter_hardness,
            self.exciter_position,
            self.exciter_friction,
            self.resonator_inharmonicity,
            self.resonator_decay_time,
            self.resonator_brightness,
            self.resonator_detune_stereo,
            self.body_coupling,
            self.body_size,
            self.body_nonlinearity,
            self.room_mix,
            self.perf_damping_pedal,
        ]
    }

    /// Sets a normalized macro parameter by its FNV-1a [`param_id`], returning false if unknown.
    pub fn set_by_id(&mut self, id: u32, value: f64) -> bool {
        let Some(index) = PARAM_METADATA
            .iter()
            .position(|entry| entry.param_id() == id)
        else {
            return false;
        };
        let mut values = self.as_array();
        values[index] = sanitize(value, PARAM_METADATA[index].default_value);
        *self = Self::from_array(values);
        true
    }

    fn from_array(values: [f64; 12]) -> Self {
        Self {
            exciter_hardness: values[0],
            exciter_position: values[1],
            exciter_friction: values[2],
            resonator_inharmonicity: values[3],
            resonator_decay_time: values[4],
            resonator_brightness: values[5],
            resonator_detune_stereo: values[6],
            body_coupling: values[7],
            body_size: values[8],
            body_nonlinearity: values[9],
            room_mix: values[10],
            perf_damping_pedal: values[11],
        }
    }
}

pub(crate) fn sanitize(value: f64, default: f64) -> f64 {
    if value.is_nan() {
        default
    } else {
        value.clamp(0.0, 1.0)
    }
}
