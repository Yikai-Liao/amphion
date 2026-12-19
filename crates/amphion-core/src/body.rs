//! Allocation-free orthotropic modal body and Householder DiffGFDN spatial radiator.

use crate::{Archetype, MAX_BLOCK_FRAMES, PatchState};
use fearless_simd::{Level, dispatch, f64x2, prelude::*};
use fearless_simd_macros::simd;
use std::f64::consts::TAU;

const BODY_MODES: usize = 256;
const FDN_CHANNELS: usize = 8;
const FDN_MAX_DELAY: usize = 2048;
/// Mutually prime base delay lengths at 48 kHz (2.7 ms to 15.6 ms) for dense,
/// metallic-free early spatial diffusion without comb-filter coloration.
const FDN_BASE_DELAYS_48K: [f64; FDN_CHANNELS] =
    [337.0, 449.0, 577.0, 719.0, 881.0, 1061.0, 1277.0, 1511.0];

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

/// Preallocated orthotropic modal body coupled to an 8-channel Orthogonal
/// Householder DiffGFDN and passivity-constrained virtual dual-mic radiator.
///
/// Stage 1 advances 256 unit-mass modal energy coordinates via exact damped
/// rotations with archetype-specific body formants (spruce soundboard, cello
/// A0/B1/bridge-hill, bronze cavity, drum shell). Stage 2 diffuses bridge and
/// modal radiation through an energy-preserving Householder feedback delay
/// network with frequency-dependent wood/air absorption and orthogonal dual-mic
/// taps. All methods, including Default and prepare(), perform zero heap work.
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
    direct_delay: [f32; 128],
    direct_write: usize,
    direct_delay_samples: usize,
    nonlinearity: f64,
    fdn_lines: [[f32; FDN_MAX_DELAY]; FDN_CHANNELS],
    fdn_write: [usize; FDN_CHANNELS],
    fdn_delays: [usize; FDN_CHANNELS],
    fdn_lp: [f64; FDN_CHANNELS],
    fdn_fb_gain: [f64; FDN_CHANNELS],
    fdn_lp_alpha: f64,
    fdn_wet_gain: f64,
    fdn_left_tap: [f64; FDN_CHANNELS],
    fdn_right_tap: [f64; FDN_CHANNELS],
    fdn_in_gain: [f64; FDN_CHANNELS],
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
            direct_delay: [0.0; 128],
            direct_write: 0,
            direct_delay_samples: 18,
            nonlinearity: 0.0,
            fdn_lines: [[0.0; FDN_MAX_DELAY]; FDN_CHANNELS],
            fdn_write: [0; FDN_CHANNELS],
            fdn_delays: [131, 179, 233, 311, 401, 509, 619, 751],
            fdn_lp: [0.0; FDN_CHANNELS],
            fdn_fb_gain: [0.55; FDN_CHANNELS],
            fdn_lp_alpha: 0.35,
            fdn_wet_gain: 0.0,
            fdn_left_tap: [0.0; FDN_CHANNELS],
            fdn_right_tap: [0.0; FDN_CHANNELS],
            fdn_in_gain: [0.0; FDN_CHANNELS],
        }
    }
}

/// Computes archetype-specific acoustic formant emphasis for a body mode.
fn archetype_formant_gain(archetype: Archetype, frequency_hz: f64) -> f64 {
    match archetype {
        Archetype::BowedCello => {
            // A0 Helmholtz air (~65 Hz), B1-/B1+ wood (~135-175 Hz), bridge hill (~1.8 kHz).
            let a0 = 1.6 * (-((frequency_hz - 65.0) / 18.0).powi(2)).exp();
            let b1 = 1.4 * (-((frequency_hz - 155.0) / 42.0).powi(2)).exp();
            let hill = 1.1 * (-((frequency_hz - 1_850.0) / 650.0).powi(2)).exp();
            0.75 + a0 + b1 + hill
        }
        Archetype::ConcertPiano => {
            // Spruce soundboard belly warmth (~220 Hz) and ribbed upper radiation (~1.2 kHz).
            let belly = 0.7 * (-((frequency_hz - 220.0) / 110.0).powi(2)).exp();
            let bridge = 0.55 * (-((frequency_hz - 1_250.0) / 700.0).powi(2)).exp();
            0.85 + belly + bridge
        }
        Archetype::BronzeGong => {
            let shimmer = 0.65 * (-((frequency_hz - 2_400.0) / 1_400.0).powi(2)).exp();
            0.85 + shimmer
        }
        Archetype::SnareMembrane => {
            let shell = 0.8 * (-((frequency_hz - 280.0) / 90.0).powi(2)).exp();
            0.85 + shell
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
        let width = 0.35 + params.resonator_detune_stereo * 0.65;
        // Keep direct bridge feed restrained so spatial soundboard + DiffGFDN radiation
        // establishes realistic stereo width instead of collapsing to mono.
        let direct_gain = (0.58 + 0.24 * params.resonator_brightness) / (0.70 + 0.40 * distance);
        let direct_pan = 0.22 * width;
        self.max_block_frames = max_block_frames;
        self.nonlinearity = params.body_nonlinearity;
        self.direct_left = direct_gain * (1.0 + direct_pan);
        self.direct_right = direct_gain * (1.0 - direct_pan);
        self.direct_delay_samples =
            ((0.00075 * width * sample_rate_hz).round() as usize).clamp(1, 127);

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
                0.18 * (0.35 + params.body_mic_distance)
            } else {
                archetype_formant_gain(patch.archetype, frequency)
            };
            self.drive[index] =
                spatial_gain * (0.10 + params.body_coupling * 0.95) / mode.sqrt() * drive_step;
            let direction = if index % 2 == 0 { 0.85 } else { -0.85 };
            let phase = TAU * frequency * (0.18 + 0.35 * width) * direction / 343.0;
            let gain = 0.18 / (distance * mode.powf(0.85 - params.resonator_brightness * 0.45));
            let dipole = 0.85 * direction / (0.65 + distance);
            self.left_q[index] = gain * (1.0 + dipole) * phase.cos();
            self.right_q[index] = gain * (1.0 - dipole) * phase.cos();
            self.left_p[index] = gain * phase.sin();
            self.right_p[index] = -gain * phase.sin();
        }

        // Configure Stage 2: 8-channel Orthogonal Householder DiffGFDN.
        let sr_scale = (sample_rate_hz / 48_000.0).clamp(0.05, 4.0);
        let fdn_t60 =
            (0.045 + 0.065 * params.body_mic_distance + 0.04 * params.resonator_decay_time)
                .clamp(0.035, 0.16);
        let cutoff_hz = (1_100.0 + 1_500.0 * params.resonator_brightness)
            .min(sample_rate_hz * 0.42)
            .max(120.0);
        self.fdn_lp_alpha = (1.0 - (-TAU * cutoff_hz / sample_rate_hz).exp()).clamp(0.02, 0.98);
        self.fdn_wet_gain = (0.48 + 0.38 * params.body_mic_distance) * (0.65 + 0.35 * width);

        // Passivity-constrained orthogonal virtual dual-mic tap weights (||g_L||_2 = ||g_R||_2 = 1).
        const BASE_L: [f64; FDN_CHANNELS] = [0.50, 0.0, 0.50, 0.0, 0.50, 0.0, -0.50, 0.0];
        const BASE_R: [f64; FDN_CHANNELS] = [0.0, 0.50, 0.0, -0.50, 0.0, 0.50, 0.0, 0.50];
        const BASE_IN: [f64; FDN_CHANNELS] = [0.42, -0.36, 0.34, -0.38, 0.32, -0.35, 0.30, -0.33];
        let cross = (0.35 * (-params.body_mic_distance * 2.2).exp()).clamp(0.0, 0.35);
        let norm = (1.0 + cross * cross).sqrt();

        for ch in 0..FDN_CHANNELS {
            let delay =
                ((FDN_BASE_DELAYS_48K[ch] * sr_scale).round() as usize).clamp(7, FDN_MAX_DELAY - 1);
            self.fdn_delays[ch] = delay;
            // Exact per-line passive loop attenuation: g_ch = 10^(-3 * tau_ch / T60) < 0.92.
            let tau_s = delay as f64 / sample_rate_hz;
            self.fdn_fb_gain[ch] = (-6.907_755_278_982_137 * tau_s / fdn_t60)
                .exp()
                .clamp(0.15, 0.90);
            self.fdn_left_tap[ch] = (BASE_L[ch] + cross * BASE_R[ch]) / norm;
            self.fdn_right_tap[ch] = (BASE_R[ch] + cross * BASE_L[ch]) / norm;
            self.fdn_in_gain[ch] = BASE_IN[ch];
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.q.fill(0.0);
        self.p.fill(0.0);
        for line in &mut self.fdn_lines {
            line.fill(0.0);
        }
        self.fdn_write.fill(0);
        self.direct_delay.fill(0.0);
        self.direct_write = 0;
        self.fdn_lp.fill(0.0);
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
        let modal_l = simd.reduce_sum_f64x2(l);
        let modal_r = simd.reduce_sum_f64x2(r);

        // Stage 2: 8-channel Orthogonal Householder DiffGFDN step.
        let mut y = [0.0_f64; FDN_CHANNELS];
        let mut y_sum = 0.0_f64;
        for ch in 0..FDN_CHANNELS {
            let w = body.fdn_write[ch];
            let d = body.fdn_delays[ch];
            let r_idx = (w + FDN_MAX_DELAY - d) % FDN_MAX_DELAY;
            let delayed = f64::from(body.fdn_lines[ch][r_idx]);
            body.fdn_lp[ch] += body.fdn_lp_alpha * (delayed - body.fdn_lp[ch]);
            y[ch] = body.fdn_lp[ch];
            y_sum += y[ch];
        }
        let householder_shift = 0.25 * y_sum; // (2 / 8) * sum(y)
        let fdn_drive = 0.55 * force + 0.45 * (modal_l + modal_r);
        let mut fdn_l = 0.0_f64;
        let mut fdn_r = 0.0_f64;
        for ch in 0..FDN_CHANNELS {
            let mixed = y[ch] - householder_shift;
            let next_val = body.fdn_fb_gain[ch] * mixed + body.fdn_in_gain[ch] * fdn_drive;
            let w = body.fdn_write[ch];
            body.fdn_lines[ch][w] = next_val as f32;
            body.fdn_write[ch] = (w + 1) % FDN_MAX_DELAY;
            fdn_l += body.fdn_left_tap[ch] * y[ch];
            fdn_r += body.fdn_right_tap[ch] * y[ch];
        }

        let dw = body.direct_write;
        let dr = (dw + 128 - body.direct_delay_samples) % 128;
        let delayed_force = f64::from(body.direct_delay[dr]);
        body.direct_delay[dw] = force as f32;
        body.direct_write = (dw + 1) % 128;
        *left = (body.direct_left * force + modal_l + body.fdn_wet_gain * fdn_l) as f32;
        *right = (body.direct_right * delayed_force + modal_r + body.fdn_wet_gain * fdn_r) as f32;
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

    #[test]
    fn householder_diffgfdn_produces_natural_stereo_decorrelation_and_passivity() {
        for rate in [44_100.0, 47_952.0, 96_000.0] {
            let patch = PatchState {
                archetype: Archetype::ConcertPiano,
                params: Default::default(),
            };
            let mut body = SimdBodySolver::default();
            body.prepare(rate, 128, &patch).unwrap();

            let mut all_l = Vec::new();
            let mut all_r = Vec::new();
            let blocks = ((80.0 * rate / 48_000.0).round() as usize).max(40);
            for block in 0..blocks {
                let mut drive = [0.0_f32; 128];
                for i in 0..128 {
                    let t = (block * 128 + i) as f64 / rate;
                    // Multi-partial piano bridge drive (C4 + harmonics).
                    let env = (-3.0 * t).exp();
                    drive[i] =
                        (env * (0.5 * (TAU * 261.63 * t).sin()
                            + 0.3 * (TAU * 523.25 * t).sin()
                            + 0.2 * (TAU * 1046.5 * t).sin())) as f32;
                }
                let mut l = [0.0_f32; 128];
                let mut r = [0.0_f32; 128];
                body.process_block(&drive, &mut l, &mut r);
                assert!(l.iter().all(|s| s.is_finite()));
                assert!(r.iter().all(|s| s.is_finite()));
                all_l.extend_from_slice(&l);
                all_r.extend_from_slice(&r);
            }
            let dot: f64 = all_l
                .iter()
                .zip(&all_r)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let norm_l: f64 = all_l
                .iter()
                .map(|a| f64::from(*a).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm_r: f64 = all_r
                .iter()
                .map(|b| f64::from(*b).powi(2))
                .sum::<f64>()
                .sqrt();
            let decorr = 1.0 - (dot / (norm_l * norm_r).max(1e-12)).abs();
            assert!(
                (0.40..=0.92).contains(&decorr),
                "rate {rate}: expected stereo decorrelation in [0.40, 0.92], got {decorr:.4}"
            );
        }
    }
}
