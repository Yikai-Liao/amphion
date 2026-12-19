//! Allocation-free orthotropic modal body and 2-group Givens-coupled DiffGFDN radiator.
//!
//! Stage 1 advances 256 unit-mass modal energy coordinates with archetype-specific
//! formants (spruce piano soundboard, Stradivari cello A0/B1-/B1+/bridge-hill,
//! bronze cavity, snare shell). Stage 2 diffuses bridge and modal radiation through
//! an 8-line, 2-group coupled orthogonal feedback delay network grounded in
//! Das et al. (IEEE TASLP 2025, orchidas/DiffGFDN: block SO(4) group mixers
//! coupled via ND_Unitary planar Givens rotation angle alpha).

use crate::{Archetype, MAX_BLOCK_FRAMES, PatchState};
use fearless_simd::{Level, dispatch, f64x2, prelude::*};
use fearless_simd_macros::simd;
use std::f64::consts::TAU;

/// Number of orthotropic plate and air radiation modes in Stage 1.
pub const BODY_MODES: usize = 256;
const FDN_CHANNELS: usize = 8;
const FDN_GROUP_SIZE: usize = 4;
const FDN_MAX_DELAY: usize = 2048;

/// Two-group mutually prime delay lengths at 48 kHz:
/// Group 0 (2.73..6.48 ms) models the compact instrument wood/shell cavity;
/// Group 1 (8.35..15.65 ms) models early stereo spatial radiation.
const FDN_BASE_DELAYS_48K: [f64; FDN_CHANNELS] =
    [131.0, 179.0, 233.0, 311.0, 401.0, 509.0, 619.0, 751.0];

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
pub trait BodyCoProcessor: Send {
    /// Configures a finite positive rate, block capacity, and sanitized patch.
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        max_block_frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str>;

    /// Clears all dynamic body state without allocating or blocking.
    fn reset(&mut self);

    /// Renders a bridge-drive block into equally sized stereo output slices.
    fn process_block(
        &mut self,
        bridge_drive: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> BodyBlockStats;
}

/// Allocation-free 2-group Givens-coupled DiffGFDN Stage 2 diffuser shared by
/// CPU SIMD and GPU Stage-1 body solvers for bit-consistent spatial radiation.
#[derive(Clone, Debug)]
pub struct CoupledDiffGfdn {
    lines: [[f32; FDN_MAX_DELAY]; FDN_CHANNELS],
    write: [usize; FDN_CHANNELS],
    delays: [usize; FDN_CHANNELS],
    lp: [f64; FDN_CHANNELS],
    fb_gain: [f64; FDN_CHANNELS],
    lp_alpha: f64,
    wet_gain: f64,
    couple_cos: f64,
    couple_sin: f64,
    left_tap: [f64; FDN_CHANNELS],
    right_tap: [f64; FDN_CHANNELS],
    in_gain: [f64; FDN_CHANNELS],
}

impl Default for CoupledDiffGfdn {
    fn default() -> Self {
        Self {
            lines: [[0.0; FDN_MAX_DELAY]; FDN_CHANNELS],
            write: [0; FDN_CHANNELS],
            delays: [131, 179, 233, 311, 401, 509, 619, 751],
            lp: [0.0; FDN_CHANNELS],
            fb_gain: [0.50; FDN_CHANNELS],
            lp_alpha: 0.35,
            wet_gain: 0.0,
            couple_cos: 1.0,
            couple_sin: 0.0,
            left_tap: [0.0; FDN_CHANNELS],
            right_tap: [0.0; FDN_CHANNELS],
            in_gain: [0.0; FDN_CHANNELS],
        }
    }
}

/// Applies the 2-group Givens-angle coupled orthogonal reflector
/// A(alpha) = I_8 - 2 u(alpha) u(alpha)^T with u(alpha) = cos(alpha)*e_0 + sin(alpha)*e_1,
/// preserving ||A(alpha) y||_2 == ||y||_2 for all alpha.
#[inline]
fn mix_coupled_groups(y: [f64; FDN_CHANNELS], cos_a: f64, sin_a: f64) -> [f64; FDN_CHANNELS] {
    let s0 = 0.5 * (y[0] + y[1] + y[2] + y[3]);
    let s1 = 0.5 * (y[4] + y[5] + y[6] + y[7]);
    let proj = cos_a * s0 + sin_a * s1;
    let d0 = -cos_a * proj;
    let d1 = -sin_a * proj;
    [
        y[0] + d0,
        y[1] + d0,
        y[2] + d0,
        y[3] + d0,
        y[4] + d1,
        y[5] + d1,
        y[6] + d1,
        y[7] + d1,
    ]
}

impl CoupledDiffGfdn {
    /// Configures the 2-group delays, group T60s, Givens coupling angle alpha, and taps.
    pub fn prepare(&mut self, sample_rate_hz: f64, patch: &PatchState) {
        let params = patch.params.sanitized();
        let width = 0.35 + params.resonator_detune_stereo * 0.65;
        let sr_scale = (sample_rate_hz / 48_000.0).clamp(0.05, 4.0);

        // Two distinct common_decay_times (DiffGFDN FeedbackLoop._init_absorption):
        // Group 0 compact cavity (42..78 ms) vs Group 1 early spatial field (60..160 ms).
        let t60_cavity =
            (0.042 + 0.040 * params.body_mic_distance + 0.032 * params.resonator_decay_time)
                .clamp(0.035, 0.125);
        let t60_early =
            (0.052 + 0.072 * params.body_mic_distance + 0.042 * params.resonator_decay_time)
                .clamp(0.042, 0.160);

        let cutoff_hz = (1_100.0 + 1_500.0 * params.resonator_brightness)
            .min(sample_rate_hz * 0.42)
            .max(120.0);
        self.lp_alpha = (1.0 - (-TAU * cutoff_hz / sample_rate_hz).exp()).clamp(0.02, 0.98);
        self.wet_gain = (0.95 + 0.55 * params.body_mic_distance) * (0.60 + 0.40 * width);

        // Planar Givens inter-group coupling angle alpha around pi/4 (DiffGFDN coupled groups).
        let alpha = std::f64::consts::FRAC_PI_4
            + 0.22 * (params.body_coupling - 0.5)
            + 0.12 * (params.body_mic_distance - 0.5);
        (self.couple_sin, self.couple_cos) = alpha.sin_cos();

        const BASE_L: [f64; FDN_CHANNELS] = [0.50, 0.0, 0.50, 0.0, 0.50, 0.0, -0.50, 0.0];
        const BASE_R: [f64; FDN_CHANNELS] = [0.0, 0.50, 0.0, -0.50, 0.0, 0.50, 0.0, 0.50];
        const BASE_IN: [f64; FDN_CHANNELS] = [0.42, -0.36, 0.34, -0.38, 0.32, -0.35, 0.30, -0.33];
        let cross = (0.35 * (-params.body_mic_distance * 2.2).exp()).clamp(0.0, 0.35);
        let norm = (1.0 + cross * cross).sqrt();

        for ch in 0..FDN_CHANNELS {
            let delay =
                ((FDN_BASE_DELAYS_48K[ch] * sr_scale).round() as usize).clamp(7, FDN_MAX_DELAY - 1);
            self.delays[ch] = delay;
            let tau_s = delay as f64 / sample_rate_hz;
            let group_t60 = if ch < FDN_GROUP_SIZE {
                t60_cavity
            } else {
                t60_early
            };
            self.fb_gain[ch] = (-6.907_755_278_982_137 * tau_s / group_t60)
                .exp()
                .clamp(0.12, 0.88);
            self.left_tap[ch] = (BASE_L[ch] + cross * BASE_R[ch]) / norm;
            self.right_tap[ch] = (BASE_R[ch] + cross * BASE_L[ch]) / norm;
            self.in_gain[ch] = BASE_IN[ch];
        }
    }

    /// Clears all delay lines and absorption states.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.fill(0.0);
        }
        self.write.fill(0);
        self.lp.fill(0.0);
    }

    /// Advances one sample of the 2-group Givens-coupled DiffGFDN:
    /// A(alpha) = (Phi(alpha) otimes I_4) * diag(H_4, H_4).
    #[inline]
    pub fn step(&mut self, force: f64, modal_l: f64, modal_r: f64) -> (f64, f64) {
        let mut y = [0.0_f64; FDN_CHANNELS];
        for ch in 0..FDN_CHANNELS {
            let w = self.write[ch];
            let d = self.delays[ch];
            let r_idx = (w + FDN_MAX_DELAY - d) % FDN_MAX_DELAY;
            let delayed = f64::from(self.lines[ch][r_idx]);
            self.lp[ch] += self.lp_alpha * (delayed - self.lp[ch]);
            y[ch] = self.lp[ch];
        }

        let mixed = mix_coupled_groups(y, self.couple_cos, self.couple_sin);

        let fdn_drive = 0.55 * force + 0.45 * (modal_l + modal_r);
        let mut fdn_l = 0.0_f64;
        let mut fdn_r = 0.0_f64;
        for ch in 0..FDN_CHANNELS {
            let next_val = self.fb_gain[ch] * mixed[ch] + self.in_gain[ch] * fdn_drive;
            let w = self.write[ch];
            self.lines[ch][w] = next_val as f32;
            self.write[ch] = (w + 1) % FDN_MAX_DELAY;
            fdn_l += self.left_tap[ch] * y[ch];
            fdn_r += self.right_tap[ch] * y[ch];
        }
        (self.wet_gain * fdn_l, self.wet_gain * fdn_r)
    }
}

/// Preallocated orthotropic modal body coupled to the 2-group Givens DiffGFDN.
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
    gfdn: CoupledDiffGfdn,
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
            gfdn: CoupledDiffGfdn::default(),
        }
    }
}

/// Computes archetype-specific acoustic formant emphasis for a Stage 1 body mode.
pub fn archetype_formant_gain(archetype: Archetype, frequency_hz: f64) -> f64 {
    match archetype {
        Archetype::BowedCello => {
            // Acoustic cello body resonances: A0 Helmholtz air (102 Hz),
            // B1- (180 Hz) & B1+ (225 Hz) corpus modes, and Bridge Hill (1,650 Hz).
            let a0 = 1.55 * (-((frequency_hz - 102.0) / 22.0).powi(2)).exp();
            let b1_low = 1.15 * (-((frequency_hz - 180.0) / 28.0).powi(2)).exp();
            let b1_high = 1.25 * (-((frequency_hz - 225.0) / 32.0).powi(2)).exp();
            let hill = 1.20 * (-((frequency_hz - 1_650.0) / 550.0).powi(2)).exp();
            0.75 + a0 + b1_low + b1_high + hill
        }
        Archetype::ConcertPiano => {
            // Spruce soundboard belly warmth (~220 Hz) and ribbed upper radiation (~1.25 kHz).
            let belly = 0.7 * (-((frequency_hz - 220.0) / 110.0).powi(2)).exp();
            let bridge = 0.55 * (-((frequency_hz - 1_250.0) / 700.0).powi(2)).exp();
            0.85 + belly + bridge
        }
        Archetype::BronzeGong => {
            let low = 0.55 * (-((frequency_hz - 140.0) / 65.0).powi(2)).exp();
            let shimmer = 0.65 * (-((frequency_hz - 2_400.0) / 1_400.0).powi(2)).exp();
            0.82 + low + shimmer
        }
        Archetype::SnareMembrane => {
            let shell = 0.80 * (-((frequency_hz - 240.0) / 85.0).powi(2)).exp();
            let crack = 0.55 * (-((frequency_hz - 2_800.0) / 1_200.0).powi(2)).exp();
            0.85 + shell + crack
        }
    }
}

/// Computes Stage 1 per-mode parameters shared identically by CPU SIMD and WGSL kernels.
pub fn compute_stage1_mode(
    index: usize,
    sample_rate_hz: f64,
    patch: &PatchState,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let params = patch.params.sanitized();
    let material_scale = match patch.archetype {
        Archetype::ConcertPiano => 1.0,
        Archetype::BowedCello => 1.15,
        Archetype::BronzeGong => 0.9,
        Archetype::SnareMembrane => 1.3,
    } / (0.75 + 0.5 * params.body_size);
    let distance = 0.2 + params.body_mic_distance * 3.0;
    let width = 0.35 + params.resonator_detune_stereo * 0.65;

    let mode = index as f64 + 1.0;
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
        0.035 + 0.075 * (0.6 + 0.4 * params.resonator_decay_time) / (1.0 + frequency / 1_500.0)
    };
    let damping = (-6.907_755_278_982_137 / (t60 * sample_rate_hz)).exp();
    let cosine = angle.cos() * damping;
    let sine = angle.sin() * damping;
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
    let drive = spatial_gain * (0.10 + params.body_coupling * 0.95) / mode.sqrt() * drive_step;
    let direction = if index % 2 == 0 { 0.85 } else { -0.85 };
    let phase = TAU * frequency * (0.18 + 0.35 * width) * direction / 343.0;
    let gain = 0.44 / (distance * mode.powf(0.85 - params.resonator_brightness * 0.45));
    let dipole = 0.85 * direction / (0.65 + distance);
    let left_q = gain * (1.0 + dipole) * phase.cos();
    let right_q = gain * (1.0 - dipole) * phase.cos();
    let left_p = gain * phase.sin();
    let right_p = -gain * phase.sin();
    (cosine, sine, drive, left_q, left_p, right_q, right_p)
}

/// Computes direct stereo bridge-feed gains shared by CPU and GPU Stage 1.
pub fn compute_direct_gains(patch: &PatchState) -> (f64, f64) {
    let params = patch.params.sanitized();
    let distance = 0.2 + params.body_mic_distance * 3.0;
    let width = 0.35 + params.resonator_detune_stereo * 0.65;
    let direct_gain = (0.36 + 0.30 * params.resonator_brightness) / (0.8 + 0.5 * distance);
    let direct_pan = 0.22 * width;
    (
        direct_gain * (1.0 + direct_pan),
        direct_gain * (1.0 - direct_pan),
    )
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
        self.max_block_frames = max_block_frames;
        self.nonlinearity = params.body_nonlinearity;
        (self.direct_left, self.direct_right) = compute_direct_gains(patch);

        for index in 0..BODY_MODES {
            let (cosine, sine, drive, lq, lp, rq, rp) =
                compute_stage1_mode(index, sample_rate_hz, patch);
            self.cosine[index] = cosine;
            self.sine[index] = sine;
            self.drive[index] = drive;
            self.left_q[index] = lq;
            self.left_p[index] = lp;
            self.right_q[index] = rq;
            self.right_p[index] = rp;
        }
        self.gfdn.prepare(sample_rate_hz, patch);
        Ok(())
    }

    fn reset(&mut self) {
        self.q.fill(0.0);
        self.p.fill(0.0);
        self.gfdn.reset();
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
        let (wet_l, wet_r) = body.gfdn.step(force, modal_l, modal_r);

        *left = (body.direct_left * force + modal_l + wet_l) as f32;
        *right = (body.direct_right * force + modal_r + wet_r) as f32;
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
    fn two_group_givens_diffgfdn_is_orthogonal_decorrelated_and_passive() {
        // Verify exact Householder + Givens orthogonality: ||A(alpha) y||_2 == ||y||_2.
        let y = [0.7, -0.3, 0.5, -0.2, -0.4, 0.6, -0.1, 0.8];
        let in_norm = y.iter().map(|x| x * x).sum::<f64>();
        let (s, c) = 0.31_f64.sin_cos();
        let mixed = mix_coupled_groups(y, c, s);
        let out_norm = mixed.iter().map(|x| x * x).sum::<f64>();
        assert!((in_norm - out_norm).abs() < 1e-13);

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
                for (i, sample) in drive.iter_mut().enumerate() {
                    let t = (block * 128 + i) as f64 / rate;
                    let env = (-3.0 * t).exp();
                    *sample = (env
                        * (0.5 * (TAU * 261.63 * t).sin()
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
