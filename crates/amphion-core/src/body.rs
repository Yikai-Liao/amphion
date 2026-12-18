//! Allocation-free modal body processing and the accelerator extension seam.

use crate::{Archetype, MAX_BLOCK_FRAMES, PatchState};
use fearless_simd::{Level, dispatch, f64x2, prelude::*};
use fearless_simd_macros::simd;
use std::f64::consts::TAU;

const BODY_MODES: usize = 32;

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
        let base_hz = match patch.archetype {
            Archetype::ConcertPiano => 95.0,
            Archetype::BowedCello => 165.0,
            Archetype::BronzeGong => 73.0,
            Archetype::SnareMembrane => 185.0,
        } / (0.5 + params.body_size * 1.5);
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
            let frequency = (base_hz * mode.powf(1.22)).min(sample_rate_hz * 0.42);
            let raw_angle = TAU * frequency / sample_rate_hz;
            let angle = if raw_angle.is_finite() {
                raw_angle
            } else {
                0.0
            };
            let raw_exp = -(1.0 + mode * 0.08)
                / ((0.15 + params.resonator_decay_time * 3.0) * sample_rate_hz);
            let damping = if raw_exp.is_finite() {
                raw_exp.exp().clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.cosine[index] = angle.cos() * damping;
            self.sine[index] = angle.sin() * damping;
            let raw_drive_step = 120.0 / sample_rate_hz;
            let drive_step = if raw_drive_step.is_finite() {
                raw_drive_step.min(1.0)
            } else {
                1.0
            };
            self.drive[index] = (0.08 + params.body_coupling * 0.95) / mode.sqrt() * drive_step;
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
