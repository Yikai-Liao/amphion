//! Shared strict pure-SI bounded parameter parsing and compact indexed storage for
//! plucked chordophones.
//!
//! # Contract & Failure Semantics
//! - Enforces a single strict trust boundary across presets and runtime parameter slices:
//!   rejects wrong instrument slugs, unknown keys, duplicate keys, length mismatches,
//!   non-finite values (`NaN`/`Inf`), and out-of-bounds values unconditionally.
//! - Zero silent clamping or legacy alias fallbacks.

use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Returns the nominal default SI parameter array declared by `bounds`.
pub fn default_param_array<const N: usize>(bounds: &[PhysicalParamBound; N]) -> [f64; N] {
    core::array::from_fn(|i| bounds[i].default_value)
}

/// Strictly validates `theta` against `bounds`, rejecting length mismatch, non-finite values,
/// and out-of-bounds values.
pub fn validate_param_slice<const N: usize>(
    theta: &[f64],
    bounds: &[PhysicalParamBound; N],
) -> Result<[f64; N], &'static str> {
    if theta.len() != N {
        return Err("physical parameter vector length mismatch");
    }
    if bounds.iter().zip(theta).any(|(b, &v)| !b.is_valid(v)) {
        return Err("physical parameter is non-finite or outside passive bounds");
    }
    Ok(core::array::from_fn(|i| theta[i]))
}

/// Strictly parses a [`PhysicalCalibrationPreset`] against `expected_slug` and `bounds`.
///
/// Omitted keys retain `bounds[i].default_value`. Wrong instrument slug, unrecognized keys,
/// duplicate keys, non-finite values, and out-of-bounds values all fail immediately.
pub fn parse_bounded_preset<const N: usize>(
    preset: &PhysicalCalibrationPreset,
    expected_slug: &str,
    bounds: &[PhysicalParamBound; N],
) -> Result<[f64; N], &'static str> {
    if preset.instrument != expected_slug {
        return Err("physical calibration preset instrument slug mismatch");
    }
    let mut theta = default_param_array(bounds);
    let mut seen = [false; N];
    for (name, val) in &preset.params {
        let idx = bounds
            .iter()
            .position(|b| b.name == name)
            .ok_or("unrecognized physical calibration parameter")?;
        if seen[idx] {
            return Err("duplicate physical calibration parameter");
        }
        seen[idx] = true;
        theta[idx] = *val;
    }
    validate_param_slice(&theta, bounds)
}

/// Compact validated pure-SI parameter storage backed by a single `[f64; N]` array.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundedParams<const N: usize>(pub [f64; N]);

impl<const N: usize> BoundedParams<N> {
    /// Builds default SI parameters from `bounds`.
    #[inline]
    pub fn defaults(bounds: &[PhysicalParamBound; N]) -> Self {
        Self(default_param_array(bounds))
    }

    /// Strictly validates and constructs from a slice matching `bounds`.
    #[inline]
    pub fn from_slice(
        theta: &[f64],
        bounds: &[PhysicalParamBound; N],
    ) -> Result<Self, &'static str> {
        Ok(Self(validate_param_slice(theta, bounds)?))
    }

    /// Strictly parses and validates a [`PhysicalCalibrationPreset`].
    #[inline]
    pub fn from_preset(
        preset: &PhysicalCalibrationPreset,
        expected_slug: &str,
        bounds: &[PhysicalParamBound; N],
    ) -> Result<Self, &'static str> {
        Ok(Self(parse_bounded_preset(preset, expected_slug, bounds)?))
    }

    /// Copies up to `out.len().min(N)` parameter values into `out`.
    #[inline]
    pub fn write_slice(&self, out: &mut [f64]) {
        let n = out.len().min(N);
        out[..n].copy_from_slice(&self.0[..n]);
    }

    /// Reads the parameter value at compile-time/domain index `idx`.
    #[inline]
    pub fn get(&self, idx: usize) -> f64 {
        self.0[idx]
    }
}
