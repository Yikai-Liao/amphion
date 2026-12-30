//! Unified multiphysics synthesis core for Amphion (`math/`, `phs/`, `instruments/`).
//!
//! All instruments assemble strictly over the closed 4-primitive Port-Hamiltonian narrow waist
//! ([`phs`]), register declaratively through [`instruments::InstrumentId`], and share the
//! canonical 12-parameter [`PARAM_METADATA`] / [`MacroParams`] host control surface.
//!
//! ```
//! use amphion_core::instruments::InstrumentId;
//! use amphion_core::MacroParams;
//!
//! let mut inst = InstrumentId::SnareDrum.create(48_000.0)?;
//! inst.set_macros(&MacroParams::default());
//! inst.note_on(38, 0.85);
//! let mut left = [0.0_f32; 128];
//! let mut right = [0.0_f32; 128];
//! inst.process_block(&mut left, &mut right);
//! assert!(left.iter().chain(&right).any(|&s| s.abs() > 0.0));
//! # Ok::<(), &'static str>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Declarative instrument recipe interface assembling the 4-primitive narrow waist.
pub mod instruments;
/// Pure numerical linear algebra, geometry, and adaptive SIMD kernels.
pub mod math;
mod params;
/// Closed 4-primitive Port-Hamiltonian narrow waist (`PLIM-SAV-PH`).
pub mod phs;
/// Strictly feed-forward geometric early reflections and multi-band room FDN (outside `phs/`).
pub mod room;

pub use params::{
    DEFAULT_ROOM_MIX, INSTRUMENT_PARAM_ID, MacroParams, PARAM_METADATA, ParamMetadata,
    ROOM_MIX_PARAM_ID, param_id,
};

/// Returns a JSON Schema document describing [`MacroParams`] and registered [`instruments::InstrumentId`] slugs.
pub fn macro_params_json_schema() -> serde_json::Value {
    let slugs: Vec<&'static str> = instruments::InstrumentId::all()
        .iter()
        .map(|id| id.slug())
        .collect();
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Amphion MacroParams",
        "type": "object",
        "required": ["instrument", "params"],
        "properties": {
            "instrument": {"enum": slugs},
            "params": {
                "type": "object",
                "required": [
                    "exciter_hardness", "exciter_position", "exciter_friction",
                    "resonator_inharmonicity", "resonator_decay_time",
                    "resonator_brightness", "resonator_detune_stereo",
                    "body_coupling", "body_size", "body_nonlinearity",
                    "room_mix", "perf_damping_pedal"
                ],
                "additionalProperties": false,
                "properties": {
                    "exciter_hardness": {"type": "number", "minimum": 0, "maximum": 1},
                    "exciter_position": {"type": "number", "minimum": 0, "maximum": 1},
                    "exciter_friction": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_inharmonicity": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_decay_time": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_brightness": {"type": "number", "minimum": 0, "maximum": 1},
                    "resonator_detune_stereo": {"type": "number", "minimum": 0, "maximum": 1},
                    "body_coupling": {"type": "number", "minimum": 0, "maximum": 1},
                    "body_size": {"type": "number", "minimum": 0, "maximum": 1},
                    "body_nonlinearity": {"type": "number", "minimum": 0, "maximum": 1},
                    "room_mix": {"type": "number", "minimum": 0, "maximum": 1},
                    "perf_damping_pedal": {"type": "number", "minimum": 0, "maximum": 1}
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_controls_validate_and_schema_lists_all_instruments() {
        let controls = MacroParams::default();
        assert!(controls.is_valid());
        let schema = macro_params_json_schema();
        let enum_vals = schema["properties"]["instrument"]["enum"]
            .as_array()
            .expect("instrument enum array");
        assert_eq!(enum_vals.len(), instruments::InstrumentId::all().len());
    }
}
