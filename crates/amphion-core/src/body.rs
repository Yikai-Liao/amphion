//! Allocation-free modal body processing and the accelerator extension seam.

use crate::{Archetype, MAX_BLOCK_FRAMES, PatchState};
use fearless_simd::{Level, dispatch, f64x2, prelude::*};
use fearless_simd_macros::simd;
use std::f64::consts::TAU;

const BODY_MODES: usize = 256;

/// Physical and scheduling summary of one body-processing block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyBlockStats {
    /// Total body Hamiltonian energy in joules at the end of the block.
    pub hamiltonian_energy_j: f64,
    /// Accelerator shader duration in nanoseconds, or zero for CPU execution.
    pub shader_duration_ns: u64,
    /// Host wakeup duration in nanoseconds, or zero for CPU execution.
    pub wakeup_duration_ns: u64,
    /// Whether the returned audio was produced by an accelerator.
    pub used_gpu: bool,
    /// Whether the accelerator failed to deliver usable audio by its deadline.
    pub deadline_missed: bool,
}

/// Block-oriented body solver, owned exclusively by the audio engine.
///
/// Allocate device resources and maximum storage in the implementation's
/// constructor, before installing it in AmphionSynth. Preparation configures
/// that storage for the rate, capacity, and patch without heap operations or
/// blocking. Processing must overwrite both output slices without allocating, blocking,
/// or retaining slice references. Slices must have equal lengths no larger
/// than the prepared capacity. A missed deadline must be reported in the stats,
/// allowing AmphionSynth to select its continuously running CPU fallback.
/// Implementations must also report invalid accelerator output as a miss.
pub trait BodyCoProcessor: Send {
    /// Configures a finite positive rate, block capacity, and sanitized patch.
    ///
    /// Returns an error for unsupported configurations. This method must not
    /// allocate, deallocate, or block. Repeated preparation should preserve
    /// compatible modal state. Resource creation belongs in the implementation's
    /// constructor, before installation in the synth.
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        max_block_frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str>;

    /// Clears all dynamic body state without allocating or blocking.
    fn reset(&mut self);

    /// Renders a bridge-drive block into equally sized stereo output slices.
    ///
    /// This method must perform no heap allocation or deallocation. It may
    /// assert the slice-size contract established during preparation.
    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats;
}

/// Preallocated structure-of-arrays modal body with stereo AB radiation.
///
/// Each pair of unit-mass modal energy coordinates advances by an exact damped
/// rotation. This remains stable across supported rates. Spaced microphones
/// project monopole and signed dipole components with mode-dependent phase.
/// A 192-mode orthotropic spruce plate and 64 passive spatial air modes have
/// T60 values below 110 ms. Both banks use the same recurrence, mirrored in
/// amphion-gpu/src/shader.wgsl and checked by CPU/Vulkan parity tests.
/// All methods, including preparation, are allocation-free.
#[derive(Clone, Debug)]
pub struct SimdBodySolver {
    level: Level,
    max_block_frames: usize,
    q: [f64; BODY_MODES],
    p: [f64; BODY_MODES],
    cosine: [f64; BODY_MODES],
    sine: [f64; BODY_MODES],
    drive: [f64; BODY_MODES],
    left_q: [f64; BODY_MODES],
    left_p: [f64; BODY_MODES],
    right_q: [f64; BODY_MODES],
    right_p: [f64; BODY_MODES],
    direct_left: f64,
    direct_right: f64,
    nonlinearity: f64,
}

impl Default for SimdBodySolver {
    fn default() -> Self {
        Self {
            level: Level::new(),
            max_block_frames: 0,
            q: [0.0; BODY_MODES],
            p: [0.0; BODY_MODES],
            cosine: [0.0; BODY_MODES],
            sine: [0.0; BODY_MODES],
            drive: [0.0; BODY_MODES],
            left_q: [0.0; BODY_MODES],
            left_p: [0.0; BODY_MODES],
            right_q: [0.0; BODY_MODES],
            right_p: [0.0; BODY_MODES],
            direct_left: 0.0,
            direct_right: 0.0,
            nonlinearity: 0.0,
        }
    }
}

impl BodyCoProcessor for SimdBodySolver {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        max_block_frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        validate_configuration(sample_rate_hz, max_block_frames)?;
        let params = patch.params.sanitized();
        let material_scale = match patch.archetype {
            Archetype::ConcertPiano => 1.0,
            Archetype::BowedCello => 1.15,
            Archetype::BronzeGong => 0.9,
            Archetype::SnareMembrane => 1.3,
        } / (0.75 + 0.5 * params.body_size);
        let distance = 0.2 + params.body_mic_distance * 3.0;
        let width = params.resonator_detune_stereo * 0.3;
        let direct_gain = (0.42 + 0.28 * params.resonator_brightness) / (0.65 + 0.35 * distance);
        let direct_pan = 0.14 * width;
        self.max_block_frames = max_block_frames;
        self.nonlinearity = params.body_nonlinearity;
        self.direct_left = direct_gain * (1.0 + direct_pan);
        self.direct_right = direct_gain * (1.0 - direct_pan);
        for index in 0..BODY_MODES {
            let mode = index as f64 + 1.0;
            // Orthotropic Kirchhoff plate dispersion on a 16 by 12 grid.
            // The remaining 64 short-lived air modes diffuse stereo radiation.
            let air = index >= 192;
            let (x, y) = if air {
                (
                    ((index - 192) % 8 + 1) as f64,
                    ((index - 192) / 8 + 1) as f64,
                )
            } else {
                ((index % 16 + 1) as f64, (index / 16 + 1) as f64)
            };
            let raw_frequency = if air {
                200.0 * (x * x + 1.7 * y * y).sqrt()
            } else {
                55.0 * ((x.powi(4) + 0.18 * y.powi(4) + 0.35 * x * x * y * y) / 1.53).sqrt()
            };
            let frequency = (raw_frequency * material_scale)
                .min(12_000.0)
                .min(sample_rate_hz * 0.42);
            let angle = TAU * (frequency / sample_rate_hz);
            let t60 = if air {
                0.025 + 0.05 * params.body_mic_distance
            } else {
                0.035
                    + 0.075 * (0.6 + 0.4 * params.resonator_decay_time)
                        / (1.0 + frequency / 1_500.0)
            };
            let damping = (-6.907_755_278_982_137 / (t60 * sample_rate_hz)).exp();
            self.cosine[index] = angle.cos() * damping;
            self.sine[index] = angle.sin() * damping;
            let raw_drive_step = 120.0 / sample_rate_hz;
            let drive_step = if raw_drive_step.is_finite() {
                raw_drive_step.min(1.0)
            } else {
                1.0
            };
            let spatial_gain = if air {
                0.12 * params.body_mic_distance
            } else {
                1.0
            };
            self.drive[index] =
                spatial_gain * (0.08 + params.body_coupling * 0.95) / mode.sqrt() * drive_step;
            let direction = if index % 2 == 0 { 0.7 } else { -0.7 };
            let phase = TAU * frequency * width * direction / 343.0;
            let gain = 0.14 / (distance * mode.powf(0.95 - params.resonator_brightness * 0.55));
            let dipole = direction / (1.0 + distance);
            self.left_q[index] = gain * (1.0 + dipole) * phase.cos();
            self.right_q[index] = gain * (1.0 - dipole) * phase.cos();
            self.left_p[index] = gain * phase.sin();
            self.right_p[index] = -gain * phase.sin();
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.q.fill(0.0);
        self.p.fill(0.0);
    }

    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats {
        assert_eq!(bridge_drive.len(), out_left.len());
        assert_eq!(bridge_drive.len(), out_right.len());
        assert!(bridge_drive.len() <= self.max_block_frames);
        dispatch!(self.level, simd => render_body(simd, self, bridge_drive, out_left, out_right));
        let energy = self
            .q
            .iter()
            .zip(self.p)
            .map(|(q, p)| q * q + p * p)
            .sum::<f64>()
            * 0.5;
        BodyBlockStats {
            hamiltonian_energy_j: energy,
            ..BodyBlockStats::default()
        }
    }
}

#[simd]
fn render_body<S: Simd>(
    simd: S,
    body: &mut SimdBodySolver,
    bridge_drive: &[f32],
    out_left: &mut [f32],
    out_right: &mut [f32],
) {
    for ((input, left), right) in bridge_drive.iter().zip(out_left).zip(out_right) {
        let input = if input.is_finite() {
            f64::from(*input)
        } else {
            0.0
        };
        let force = input / (1.0 + body.nonlinearity * input.abs());
        let mut l = simd.splat_f64x2(0.0);
        let mut r = simd.splat_f64x2(0.0);
        for index in (0..BODY_MODES).step_by(2) {
            let q = f64x2::from_slice(simd, &body.q[index..index + 2]);
            let p = f64x2::from_slice(simd, &body.p[index..index + 2])
                + f64x2::from_slice(simd, &body.drive[index..index + 2]) * force;
            let cosine = f64x2::from_slice(simd, &body.cosine[index..index + 2]);
            let sine = f64x2::from_slice(simd, &body.sine[index..index + 2]);
            let next_q = cosine * q + sine * p;
            let next_p = cosine * p - sine * q;
            next_q.store_slice(&mut body.q[index..index + 2]);
            next_p.store_slice(&mut body.p[index..index + 2]);
            l = l
                + next_q * f64x2::from_slice(simd, &body.left_q[index..index + 2])
                + next_p * f64x2::from_slice(simd, &body.left_p[index..index + 2]);
            r = r
                + next_q * f64x2::from_slice(simd, &body.right_q[index..index + 2])
                + next_p * f64x2::from_slice(simd, &body.right_p[index..index + 2]);
        }
        *left = (body.direct_left * force + simd.reduce_sum_f64x2(l)) as f32;
        *right = (body.direct_right * force + simd.reduce_sum_f64x2(r)) as f32;
    }
}

pub(crate) fn validate_configuration(rate: f64, frames: usize) -> Result<(), &'static str> {
    if !rate.is_finite() || rate <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    if !(1..=MAX_BLOCK_FRAMES).contains(&frames) {
        return Err("block capacity must be between one and MAX_BLOCK_FRAMES");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_body_has_only_short_passive_wood_and_air_decays() {
        for archetype in [
            Archetype::ConcertPiano,
            Archetype::BowedCello,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ] {
            for distance in [0.0, 0.5, 1.0] {
                let mut patch = PatchState {
                    archetype,
                    params: Default::default(),
                };
                patch.params.body_mic_distance = distance;
                let mut body = SimdBodySolver::default();
                body.prepare(48_000.0, 256, &patch).unwrap();
                assert_eq!(body.q.len(), 256);
                for index in 0..BODY_MODES {
                    let damping = body.cosine[index].hypot(body.sine[index]);
                    let t60 = -6.907_755_278_982_137 / (48_000.0 * damping.ln());
                    if index < 192 {
                        assert!((0.035..=0.11).contains(&t60));
                    } else {
                        assert!(t60 < 0.09);
                    }
                }
                let mut input = [0.0; 256];
                input[0] = 1.0;
                let initial = body
                    .process_block(&input, &mut [0.0; 256], &mut [0.0; 256])
                    .hamiltonian_energy_j;
                let mut final_energy = initial;
                for _ in 0..24 {
                    final_energy = body
                        .process_block(&[0.0; 256], &mut [0.0; 256], &mut [0.0; 256])
                        .hamiltonian_energy_j;
                }
                assert!(final_energy < initial * 1e-6);
            }
        }
    }
}
