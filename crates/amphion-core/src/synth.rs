//! Standalone polyphonic synthesis facade and real-time voice ownership.

use crate::body::validate_configuration;
use crate::params::sanitize;
use crate::solver::{HertzContact, PhysicalConstants, PortHamiltonianSolver};
use crate::{
    BlockTelemetryFrame, BodyBlockStats, BodyCoProcessor, MAX_BLOCK_FRAMES, PatchState,
    PhysicsProbe, SimdBodySolver,
};
use std::f64::consts::{PI, TAU};

/// Fixed polyphony capacity, shared by all instrument archetypes.
pub const MAX_VOICES: usize = 32;
const VOICE_MODES: usize = 24;

const SNARE_RATIOS: [f64; VOICE_MODES] = [
    1.000, 1.593, 2.136, 2.295, 2.653, 2.917, 3.155, 3.500, 3.600, 3.652, 4.060, 4.154, 4.512,
    4.583, 4.889, 5.000, 5.356, 5.429, 5.592, 5.819, 6.050, 6.174, 6.269, 6.364,
];

const GONG_PAIRS: [(f64, f64); VOICE_MODES] = [
    (0.0, 1.0),
    (1.0, 1.0),
    (0.0, 2.0),
    (1.0, 2.0),
    (2.0, 1.0),
    (2.0, 2.0),
    (0.0, 3.0),
    (1.0, 3.0),
    (3.0, 1.0),
    (2.0, 3.0),
    (3.0, 2.0),
    (1.0, 4.0),
    (4.0, 1.0),
    (0.0, 4.0),
    (2.0, 4.0),
    (4.0, 2.0),
    (3.0, 3.0),
    (1.0, 5.0),
    (5.0, 1.0),
    (2.0, 5.0),
    (5.0, 2.0),
    (4.0, 3.0),
    (3.0, 4.0),
    (0.0, 5.0),
];

#[derive(Clone, Copy, Debug, Default)]
struct Voice {
    active: bool,
    key_down: bool,
    note: u8,
    q: [f64; VOICE_MODES],
    p: [f64; VOICE_MODES],
    cosine: [f64; VOICE_MODES],
    sine: [f64; VOICE_MODES],
    radiation: [f64; VOICE_MODES],
    bow_target_velocity: f64,
    bow_target_force: f64,
    bow_force: f64,
    bow_point: f64,
}

impl Voice {
    fn configure(&mut self, rate: f64, patch: &PatchState, bend: f64) {
        let params = patch.params;
        let fundamental = 440.0 * 2.0_f64.powf((f64::from(self.note) - 69.0 + bend * 2.0) / 12.0);
        let base_decay = 0.1 + params.resonator_decay_time * 8.0;
        for index in 0..VOICE_MODES {
            let (ratio, decay_scale, radiation_scale) = match patch.archetype {
                crate::Archetype::ConcertPiano | crate::Archetype::BowedCello => {
                    if index < 16 {
                        let partial = index as f64 + 1.0;
                        let dispersion = (0.00004
                            + 0.0018 * params.resonator_inharmonicity.powi(2))
                            * (fundamental / 261.63).powf(0.65);
                        (
                            partial * (1.0 + dispersion * partial * partial).sqrt(),
                            1.0,
                            1.0,
                        )
                    } else {
                        let partial = index as f64 - 15.0;
                        let anisotropy = 1.0
                            + (0.00025 + 0.0014 * params.resonator_detune_stereo)
                                * ((partial as usize % 2) as f64 * 2.0 - 1.0);
                        (partial * anisotropy, 3.4, 0.30)
                    }
                }
                crate::Archetype::BronzeGong => {
                    let (m, n) = GONG_PAIRS[index];
                    let radial = (m * (m + 1.0) + n * (n + 1.0)).sqrt();
                    (
                        radial / 2.0_f64.sqrt() + 0.32 + 0.012 * index as f64,
                        1.25,
                        1.0,
                    )
                }
                crate::Archetype::SnareMembrane => {
                    (SNARE_RATIOS[index], 0.8 + 0.018 * index as f64, 1.0)
                }
            };
            let frequency = fundamental * ratio;
            if !frequency.is_finite() || frequency >= rate * 0.45 {
                self.q[index] = 0.0;
                self.p[index] = 0.0;
                self.cosine[index] = 0.0;
                self.sine[index] = 0.0;
                self.radiation[index] = 0.0;
                continue;
            }
            let raw_angle = TAU * frequency / rate;
            let angle = if raw_angle.is_finite() {
                raw_angle
            } else {
                0.0
            };
            let loss = (1.0 + index as f64 * 0.03) / ((base_decay * decay_scale.max(0.1)) * rate);
            let damping = if loss.is_finite() {
                (-6.907_755_278_982_137 * loss).exp().clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.cosine[index] = angle.cos() * damping;
            self.sine[index] = angle.sin() * damping;
            let partial = if index < 16 {
                index as f64 + 1.0
            } else {
                index as f64 - 15.0
            };
            self.radiation[index] =
                radiation_scale * 0.16 / partial.powf(1.5 - params.resonator_brightness * 0.6);
        }
    }

    fn excite(&mut self, velocity: f64, patch: &PatchState) {
        let params = patch.params;
        let position = 0.05 + params.exciter_position * 0.45;
        let hardness = 0.35 + 1.65 * params.exciter_hardness.powf(0.72);
        let effective_stiffness = 0.8 + 5.0 * params.exciter_hardness.powf(1.35);
        let contact_time = 0.0012
            * velocity.max(f64::MIN_POSITIVE).powf(-0.43)
            * (1.3 - 0.35 * params.exciter_hardness);
        let compression_scale = contact_time * (0.7 + 0.5 * effective_stiffness);
        let contact = HertzContact {
            stiffness: effective_stiffness,
            exponent: 2.5,
            gap_m: 0.0,
        };
        let compression = velocity * compression_scale;
        let force = contact.secant_force(0.0, compression);
        let energy = contact.potential_energy(compression);
        let impact_gain = (1.0 + force + energy).recip();
        let brightness_exponent = 1.35 - 0.7 * params.exciter_hardness + 0.35 * velocity.powf(0.55);
        for index in 0..VOICE_MODES {
            if self.radiation[index] == 0.0 {
                continue;
            }
            let partial = if index < 16 {
                index as f64 + 1.0
            } else {
                index as f64 - 15.0
            };
            let shape = (PI * partial * position).sin();
            self.p[index] =
                velocity.powf(0.82) * (0.65 + 0.7 * params.exciter_friction) * impact_gain * shape
                    / partial.powf(brightness_exponent + hardness * 0.08);
        }
        if matches!(patch.archetype, crate::Archetype::BowedCello) {
            self.bow_target_velocity =
                0.06 + 0.34 * velocity.powf(0.72) * (0.7 + 0.6 * params.exciter_friction);
            self.bow_target_force = velocity.powf(0.8)
                * (0.03 + 0.14 * params.exciter_friction + 0.08 * params.exciter_hardness);
            self.bow_force = 0.02 * self.bow_target_force;
            self.bow_point = 0.07 + 0.18 * params.exciter_position;
        }
    }

    fn restrike(&mut self, velocity: f64, patch: &PatchState) {
        let params = patch.params;
        let position = 0.05 + params.exciter_position * 0.45;
        let local_displacement = self
            .q
            .iter()
            .enumerate()
            .map(|(index, q)| {
                let partial = index as f64 + 1.0;
                *q * (PI * partial * position).sin()
            })
            .sum::<f64>();
        let compression =
            velocity * (0.0006 + 0.0014 * params.exciter_hardness) - local_displacement;
        let contact = HertzContact {
            stiffness: 0.9 + 4.0 * params.exciter_hardness.powf(1.3),
            exponent: 2.5,
            gap_m: 0.0,
        };
        let force = contact.secant_force(0.0, compression);
        for index in 0..VOICE_MODES {
            if self.radiation[index] == 0.0 {
                continue;
            }
            let partial = index as f64 + 1.0;
            let shape = (PI * partial * position).sin();
            self.p[index] = (self.p[index] * 0.985 + 0.03 * force * shape / partial.sqrt())
                * (1.0 - 0.015 * params.exciter_friction);
        }
    }

    fn step(
        &mut self,
        release: f64,
        sympathetic_drive: f64,
        coupling_weight: f64,
        dt: f64,
        patch: &PatchState,
    ) -> f64 {
        let params = patch.params;
        let damping = if self.key_down { 1.0 } else { release };
        if matches!(patch.archetype, crate::Archetype::BowedCello)
            && dt.is_finite()
            && dt > 0.0
            && dt < 0.1
        {
            let target = if self.key_down {
                self.bow_target_force
            } else {
                0.0
            };
            let time_constant = if self.key_down { 0.022 } else { 0.035 };
            let alpha = 1.0 - (-dt / time_constant).exp();
            self.bow_force += (target - self.bow_force) * alpha;
            let string_velocity = self
                .p
                .iter()
                .enumerate()
                .map(|(index, p)| {
                    let partial = index as f64 + 1.0;
                    *p * (PI * partial * self.bow_point).sin()
                })
                .sum::<f64>();
            let slip = self.bow_target_velocity - string_velocity;
            let v_reg = 0.001 + 0.012 * (1.0 - params.exciter_friction);
            let v_str = 0.08 + 0.16 * params.exciter_friction;
            let ratio = slip / v_str;
            let mu_s = 0.55 + 0.45 * params.exciter_hardness;
            let mu_d = 0.25 + 0.35 * params.exciter_friction;
            let friction = self.bow_force
                * (slip / (slip * slip + v_reg * v_reg).sqrt())
                * (mu_d + (mu_s - mu_d) * (-ratio.powi(2)).exp());
            for index in 0..16 {
                if self.radiation[index] != 0.0 {
                    let partial = index as f64 + 1.0;
                    self.p[index] += friction * (PI * partial * self.bow_point).sin() * 0.08;
                }
            }
        }
        let lifted = self.key_down || params.perf_damping_pedal > 0.25;
        for index in 0..VOICE_MODES {
            if self.radiation[index] == 0.0 {
                continue;
            }
            let partial = if index < 16 {
                index as f64 + 1.0
            } else {
                index as f64 - 15.0
            };
            if lifted {
                let modal_weight = 0.2 / partial.powf(0.65);
                self.p[index] += sympathetic_drive * coupling_weight * modal_weight;
            }
            let q = self.q[index];
            let p = self.p[index];
            self.q[index] = (self.cosine[index] * q + self.sine[index] * p) * damping;
            self.p[index] = (self.cosine[index] * p - self.sine[index] * q) * damping;
        }
        self.q
            .iter()
            .zip(&self.radiation)
            .map(|(q, radiation)| q * radiation)
            .sum()
    }

    fn energy(&self) -> f64 {
        self.q
            .iter()
            .zip(self.p)
            .map(|(q, p)| q * q + p * p)
            .sum::<f64>()
            * 0.5
    }

    fn active_mode_count(&self) -> u32 {
        self.radiation.iter().filter(|gain| **gain != 0.0).count() as u32
    }
}

/// Standalone, fixed-capacity physical-model instrument.
///
/// The engine owns 32 voices and all block scratch storage. Rendering, MIDI
/// events, reset, and configuration perform no heap operations. Installed
/// coprocessors must honor the allocation-free BodyCoProcessor contract,
/// including preparation. A probe executes on the caller's thread and owns
/// its own real-time contract.
///
/// Output slices must have equal lengths no larger than the configured block
/// capacity. Empty blocks are valid. Invalid construction or sample-rate
/// configuration returns an error without changing the previous configuration.
/// Unknown parameter IDs and unsupported MIDI messages are ignored.
pub struct AmphionSynth {
    sample_rate_hz: f64,
    max_block_frames: usize,
    patch: PatchState,
    voices: [Voice; MAX_VOICES],
    pitch_bend: f64,
    body: SimdBodySolver,
    mechanics: PortHamiltonianSolver,
    coprocessor: Option<Box<dyn BodyCoProcessor>>,
    coprocessor_ready: bool,
    bridge: [f32; MAX_BLOCK_FRAMES],
    alternate_left: [f32; MAX_BLOCK_FRAMES],
    alternate_right: [f32; MAX_BLOCK_FRAMES],
    prev_bridge_signal: f64,
}

impl AmphionSynth {
    /// Creates a silent instrument, sanitizing the supplied patch.
    ///
    /// The sample rate must be finite and positive and block capacity must be
    /// between one and MAX_BLOCK_FRAMES. Construction performs no allocation.
    pub fn new(
        sample_rate_hz: f64,
        max_block_frames: usize,
        mut patch: PatchState,
    ) -> Result<Self, &'static str> {
        validate_configuration(sample_rate_hz, max_block_frames)?;
        patch.params = patch.params.sanitized();
        let mut body = SimdBodySolver::default();
        body.prepare(sample_rate_hz, max_block_frames, &patch)?;
        let mechanics = compile_mechanics(sample_rate_hz, &patch)?;
        Ok(Self {
            sample_rate_hz,
            max_block_frames,
            patch,
            voices: [Voice::default(); MAX_VOICES],
            pitch_bend: 0.0,
            body,
            mechanics,
            coprocessor: None,
            coprocessor_ready: false,
            bridge: [0.0; MAX_BLOCK_FRAMES],
            alternate_left: [0.0; MAX_BLOCK_FRAMES],
            alternate_right: [0.0; MAX_BLOCK_FRAMES],
            prev_bridge_signal: 0.0,
        })
    }

    /// Installs an optional body processor and returns the previous processor.
    ///
    /// Preparation happens immediately. An unsupported configuration selects
    /// the built-in fallback until preparation succeeds on a later change.
    /// Allocate the new processor's resources before calling this method.
    /// The returned box can be dropped off the audio thread. Removing a
    /// processor resumes the continuously running CPU body.
    pub fn set_body_coprocessor(
        &mut self,
        mut coprocessor: Option<Box<dyn BodyCoProcessor>>,
    ) -> Option<Box<dyn BodyCoProcessor>> {
        self.coprocessor_ready = coprocessor.as_mut().is_some_and(|body| {
            body.prepare(self.sample_rate_hz, self.max_block_frames, &self.patch)
                .is_ok()
        });
        std::mem::replace(&mut self.coprocessor, coprocessor)
    }

    /// Changes the sample rate while preserving voices and body state.
    ///
    /// A non-finite or non-positive rate is rejected without mutation.
    pub fn set_sample_rate(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        validate_configuration(sample_rate_hz, self.max_block_frames)?;
        self.sample_rate_hz = sample_rate_hz;
        self.configure();
        Ok(())
    }

    /// Applies a sanitized patch while preserving held notes and body state.
    pub fn set_patch(&mut self, mut patch: PatchState) {
        patch.params = patch.params.sanitized();
        self.patch = patch;
        self.configure();
    }

    /// Borrows the current sanitized patch without exposing mutable state.
    pub fn patch(&self) -> &PatchState {
        &self.patch
    }

    /// Sets a normalized macro by its stable ParamID, returning whether known.
    ///
    /// NaNs use the metadata default and other values clamp to the unit
    /// interval. The instrument archetype is selected through set_patch.
    pub fn set_macro_param(&mut self, id: u32, value: f64) -> bool {
        if !self.patch.params.set(id, value) {
            return false;
        }
        self.configure();
        true
    }

    /// Silences all voices and body state and centers pitch bend.
    ///
    /// The patch, pedal parameter, and installed processor are retained.
    pub fn reset(&mut self) {
        self.voices.fill(Voice::default());
        self.pitch_bend = 0.0;
        self.body.reset();
        self.mechanics.reset();
        if let Some(body) = self.coprocessor.as_mut() {
            body.reset();
        }
        self.bridge.fill(0.0);
        self.alternate_left.fill(0.0);
        self.alternate_right.fill(0.0);
        self.prev_bridge_signal = 0.0;
    }

    /// Starts a MIDI note with normalized velocity in the unit interval.
    ///
    /// Velocity zero releases the note. Non-finite velocity becomes zero.
    /// Notes above 127 are ignored. At capacity the quietest voice is stolen,
    /// with ties resolved by slot order.
    pub fn note_on(&mut self, note: u8, velocity: f64) {
        if note > 127 {
            return;
        }
        let velocity = if velocity.is_finite() {
            sanitize(velocity, 0.0)
        } else {
            0.0
        };
        if velocity == 0.0 {
            self.note_off(note);
            return;
        }
        if let Some(voice) = self
            .voices
            .iter_mut()
            .find(|voice| voice.active && voice.note == note)
        {
            voice.key_down = true;
            voice.configure(self.sample_rate_hz, &self.patch, self.pitch_bend);
            voice.restrike(velocity, &self.patch);
            if matches!(self.patch.archetype, crate::Archetype::BowedCello) {
                voice.bow_target_velocity = 0.06
                    + 0.34 * velocity.powf(0.72) * (0.7 + 0.6 * self.patch.params.exciter_friction);
                voice.bow_target_force = velocity.powf(0.8)
                    * (0.03
                        + 0.14 * self.patch.params.exciter_friction
                        + 0.08 * self.patch.params.exciter_hardness);
            }
            return;
        }
        let index = self
            .voices
            .iter()
            .position(|voice| !voice.active)
            .unwrap_or_else(|| {
                self.voices
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.energy().total_cmp(&b.energy()))
                    .map_or(0, |(index, _)| index)
            });
        let voice = &mut self.voices[index];
        *voice = Voice {
            active: true,
            key_down: true,
            note,
            ..Voice::default()
        };
        voice.configure(self.sample_rate_hz, &self.patch, self.pitch_bend);
        voice.excite(velocity, &self.patch);
    }

    /// Releases all held instances of a MIDI note, respecting pedal damping.
    pub fn note_off(&mut self, note: u8) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.key_down = false;
            }
        }
    }

    /// Handles MIDI CC64 sustain, CC120 all sound off, and CC123 all notes off.
    ///
    /// MIDI values clamp to 127. Unsupported controller numbers are ignored.
    pub fn control_change(&mut self, controller: u8, value: u8) {
        match controller {
            64 => {
                self.patch.params.perf_damping_pedal = f64::from(value.min(127)) / 127.0;
                self.configure();
            }
            120 => self.reset(),
            123 => {
                for voice in &mut self.voices {
                    voice.key_down = false;
                }
            }
            _ => {}
        }
    }

    /// Sets normalized pitch bend in [-1, 1], spanning two semitones each way.
    ///
    /// Non-finite input centers the bend. Existing voices retune immediately.
    pub fn set_pitch_bend(&mut self, bend: f64) {
        self.pitch_bend = if bend.is_finite() {
            bend.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        for voice in &mut self.voices {
            if voice.active {
                voice.configure(self.sample_rate_hz, &self.patch, self.pitch_bend);
            }
        }
    }

    /// Overwrites a stereo block and returns the same telemetry sent to probe.
    ///
    /// The engine and built-in body allocate and deallocate nothing here.
    /// Installed processors and probes must satisfy their real-time contracts.
    /// A late or non-finite accelerator block uses the warm CPU body instead.
    ///
    /// Panics if lengths differ or exceed the configured block capacity.
    pub fn process_block(
        &mut self,
        out_left: &mut [f32],
        out_right: &mut [f32],
        probe: &mut dyn PhysicsProbe,
    ) -> BlockTelemetryFrame {
        assert_eq!(out_left.len(), out_right.len());
        assert!(out_left.len() <= self.max_block_frames);
        let count = out_left.len();
        let release =
            (-60.0 * self.patch.params.pedal_impedance_scale() / self.sample_rate_hz).exp();
        let dt = 1.0 / self.sample_rate_hz;
        self.mechanics.reset_block_telemetry();
        let sympathetic_coeff = (0.012 + 0.08 * self.patch.params.body_coupling)
            * (0.5 + 0.5 * self.patch.params.resonator_decay_time);
        self.bridge[..count].fill(0.0);

        for sample_idx in 0..count {
            let sympathetic_drive = self.prev_bridge_signal * sympathetic_coeff;
            let mut voice_sum = 0.0_f64;
            for voice_index in 0..MAX_VOICES {
                if !self.voices[voice_index].active {
                    continue;
                }
                let receiver_note = self.voices[voice_index].note;
                let mut harmonic_weight = 0.0_f64;
                for source in &self.voices {
                    if source.active && source.key_down && source.note != receiver_note {
                        harmonic_weight = harmonic_weight
                            .max(harmonic_relationship_weight(receiver_note, source.note));
                    }
                }
                let voice = &mut self.voices[voice_index];
                voice_sum +=
                    voice.step(release, sympathetic_drive, harmonic_weight, dt, &self.patch);
            }
            let mut bridge_signal = voice_sum;
            if dt.is_finite() && dt > 0.0 && dt < 0.1 {
                self.mechanics.apply_force(voice_sum, dt);
                let _ = self.mechanics.step(dt, 1.0);
                let nonlinear_output = self.mechanics.displacement_projection();
                match self.patch.archetype {
                    crate::Archetype::BronzeGong => {
                        bridge_signal += nonlinear_output
                            * (0.004 + 0.025 * self.patch.params.body_nonlinearity);
                    }
                    crate::Archetype::SnareMembrane => {
                        let wire = HertzContact {
                            stiffness: 0.04 + 0.18 * self.patch.params.exciter_friction,
                            exponent: 2.5,
                            gap_m: 0.0001,
                        };
                        let wire_force = wire.secant_force(0.0, nonlinear_output);
                        let sticking = nonlinear_output > wire.gap_m && voice_sum.abs() < 0.08;
                        self.mechanics.record_contact_state(sticking);
                        bridge_signal +=
                            wire_force * (0.002 + 0.018 * self.patch.params.exciter_friction);
                    }
                    crate::Archetype::ConcertPiano | crate::Archetype::BowedCello => {}
                }
            }
            self.bridge[sample_idx] = bridge_signal as f32;
            self.prev_bridge_signal = bridge_signal;
            if !voice_sum.is_finite() {
                self.bridge[sample_idx] = 0.0;
                self.prev_bridge_signal = 0.0;
            }
        }
        for voice in &mut self.voices {
            if voice.active
                && !voice.key_down
                && self.patch.params.perf_damping_pedal <= 0.25
                && voice.energy() < 1e-12
            {
                *voice = Voice::default();
            }
        }

        let cpu_stats = self
            .body
            .process_block(&self.bridge[..count], out_left, out_right);
        let stats = self.process_body(count, out_left, out_right, cpu_stats);
        let (max_iterations, max_residual, contact_stick_duty) =
            self.mechanics.nonlinear_telemetry();
        let mut frame = BlockTelemetryFrame {
            gpu_shader_ns: stats.shader_duration_ns,
            gpu_wakeup_ns: stats.wakeup_duration_ns,
            simd_lane_width: 2,
            used_gpu: stats.used_gpu,
            deadline_missed: stats.deadline_missed,
            body_energy_j: stats.hamiltonian_energy_j,
            nonlinear_energy_j: self.mechanics.energy_j(),
            power_balance_residual_j: self.mechanics.energy_balance_residual_j(),
            max_nonlinear_iterations: max_iterations,
            max_nonlinear_residual: max_residual,
            contact_stick_duty,
            ..BlockTelemetryFrame::default()
        };
        for voice in &self.voices {
            if voice.active {
                frame.active_modes += voice.active_mode_count();
                for index in 0..VOICE_MODES {
                    frame.kinetic_energy_j += voice.p[index] * voice.p[index] * 0.5;
                    frame.linear_energy_j += voice.q[index] * voice.q[index] * 0.5;
                }
            }
        }
        frame.peak_output = out_left
            .iter()
            .chain(out_right.iter())
            .map(|sample| f64::from(sample.abs()))
            .fold(0.0, f64::max);
        probe.record(frame);
        frame
    }

    fn configure(&mut self) {
        self.body
            .prepare(self.sample_rate_hz, self.max_block_frames, &self.patch)
            .expect("validated built-in body configuration");
        self.mechanics = compile_mechanics(self.sample_rate_hz, &self.patch)
            .expect("validated built-in physical model configuration");
        for voice in &mut self.voices {
            if voice.active {
                voice.configure(self.sample_rate_hz, &self.patch, self.pitch_bend);
            }
        }
        self.coprocessor_ready = self.coprocessor.as_mut().is_some_and(|body| {
            body.prepare(self.sample_rate_hz, self.max_block_frames, &self.patch)
                .is_ok()
        });
    }

    fn process_body(
        &mut self,
        count: usize,
        out_left: &mut [f32],
        out_right: &mut [f32],
        cpu_stats: BodyBlockStats,
    ) -> BodyBlockStats {
        if !self.coprocessor_ready {
            return cpu_stats;
        }
        let Some(body) = self.coprocessor.as_mut() else {
            return cpu_stats;
        };
        let left = &mut self.alternate_left[..count];
        let right = &mut self.alternate_right[..count];
        left.fill(f32::NAN);
        right.fill(f32::NAN);
        let stats = body.process_block(&self.bridge[..count], left, right);
        let valid = !stats.deadline_missed
            && stats.hamiltonian_energy_j.is_finite()
            && stats.hamiltonian_energy_j >= 0.0
            && left
                .iter()
                .chain(right.iter())
                .all(|value| value.is_finite());
        if valid {
            out_left.copy_from_slice(left);
            out_right.copy_from_slice(right);
            stats
        } else {
            BodyBlockStats {
                shader_duration_ns: stats.shader_duration_ns,
                wakeup_duration_ns: stats.wakeup_duration_ns,
                deadline_missed: true,
                ..cpu_stats
            }
        }
    }
}

fn harmonic_relationship_weight(receiver_note: u8, source_note: u8) -> f64 {
    let ratio = 2.0_f64.powf((f64::from(receiver_note) - f64::from(source_note)) / 12.0);
    let harmonic = ratio.round().clamp(1.0, 16.0);
    let relative_error = (ratio - harmonic).abs() / harmonic;
    (-4_000.0 * relative_error * relative_error).exp()
}

fn compile_mechanics(
    sample_rate_hz: f64,
    patch: &PatchState,
) -> Result<PortHamiltonianSolver, &'static str> {
    let plate = matches!(
        patch.archetype,
        crate::Archetype::BronzeGong | crate::Archetype::SnareMembrane
    );
    let (length_x_m, length_y_m, thickness_m, density, tension, youngs_modulus) =
        match patch.archetype {
            crate::Archetype::ConcertPiano => (1.2, 0.02, 0.001, 7_850.0, 700.0, 2.0e11),
            crate::Archetype::BowedCello => (0.69, 0.02, 0.0008, 7_850.0, 160.0, 2.0e11),
            crate::Archetype::BronzeGong => (0.6, 0.6, 0.004, 8_800.0, 2_000.0, 1.1e11),
            crate::Archetype::SnareMembrane => (0.36, 0.36, 0.00012, 1_400.0, 1_800.0, 1.0e9),
        };
    PortHamiltonianSolver::compile(
        PhysicalConstants {
            length_x_m,
            length_y_m,
            diameter_or_thickness_m: thickness_m,
            density_kg_m3: density,
            tension_n_m: tension,
            youngs_modulus_pa: youngs_modulus,
            poisson_ratio: 0.3,
            loss_sigma0_s: 0.1 + patch.params.resonator_decay_time * 2.0,
            loss_sigma1_m2_s: 1e-7,
        },
        plate,
        sample_rate_hz,
        12,
    )
}
