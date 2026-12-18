//! Standalone polyphonic synthesis facade and real-time voice ownership.

use crate::body::validate_configuration;
use crate::params::sanitize;
use crate::solver::circular_roots;
use crate::{
    BlockTelemetryFrame, BodyBlockStats, BodyCoProcessor, MAX_BLOCK_FRAMES, PatchState,
    PhysicsProbe, SimdBodySolver,
};
use std::f64::consts::{PI, TAU};

/// Fixed polyphony capacity, shared by all instrument archetypes.
pub const MAX_VOICES: usize = 32;
const VOICE_MODES: usize = 64;

/// A modal energy coordinate has units sqrt(kg) m/s. Thus q / omega is
/// mass-weighted displacement, p is mass-weighted velocity, and (q²+p²)/2
/// is energy in joules. Contact shapes include inverse square-root mass.
#[derive(Clone, Copy, Debug)]
struct Voice {
    active: bool,
    key_down: bool,
    note: u8,
    q: [f64; VOICE_MODES],
    p: [f64; VOICE_MODES],
    cosine: [f64; VOICE_MODES],
    sine: [f64; VOICE_MODES],
    omega: [f64; VOICE_MODES],
    shape: [f64; VOICE_MODES],
    radiation: [f64; VOICE_MODES],
    bridge_shape: [f64; VOICE_MODES],
    hammer_active: bool,
    hammer_pos: f64,
    hammer_vel: f64,
    hammer_mass: f64,
    hammer_stiffness: f64,
    bow_target_velocity: f64,
    bow_target_force: f64,
    bow_velocity: f64,
    bow_force: f64,
    wire_pos: f64,
    wire_vel: f64,
    radiation_dc: f64,
    dc_alpha: f64,
    substeps: usize,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            key_down: false,
            note: 0,
            q: [0.0; VOICE_MODES],
            p: [0.0; VOICE_MODES],
            cosine: [0.0; VOICE_MODES],
            sine: [0.0; VOICE_MODES],
            omega: [0.0; VOICE_MODES],
            shape: [0.0; VOICE_MODES],
            radiation: [0.0; VOICE_MODES],
            bridge_shape: [0.0; VOICE_MODES],
            hammer_active: false,
            hammer_pos: 0.0,
            hammer_vel: 0.0,
            hammer_mass: 0.008,
            hammer_stiffness: 1e9,
            bow_target_velocity: 0.0,
            bow_target_force: 0.0,
            bow_velocity: 0.0,
            bow_force: 0.0,
            wire_pos: 0.0,
            wire_vel: 0.0,
            radiation_dc: 0.0,
            dc_alpha: 0.0,
            substeps: 1,
        }
    }
}

impl Voice {
    fn configure(&mut self, rate: f64, patch: &PatchState, bend: f64) {
        let params = patch.params;
        let fundamental = 440.0 * 2.0_f64.powf((f64::from(self.note) - 69.0 + bend * 2.0) / 12.0);
        self.substeps = (96_000.0 / rate).ceil().clamp(1.0, 64.0) as usize;
        let step_rate = rate * self.substeps as f64;
        // The bowed-string bridge pickup is AC-coupled. Its higher pole rejects
        // static and subsonic contact displacement below the cello register.
        self.dc_alpha = if patch.archetype == crate::Archetype::BowedCello {
            -(-TAU * 120.0 / rate).exp_m1()
        } else {
            0.0
        };
        let position = if patch.archetype == crate::Archetype::BowedCello {
            0.07 + 0.18 * params.exciter_position
        } else {
            0.06 + 0.20 * params.exciter_position
        };
        let roots = if matches!(
            patch.archetype,
            crate::Archetype::BronzeGong | crate::Archetype::SnareMembrane
        ) {
            circular_roots()
        } else {
            [0.0; VOICE_MODES]
        };
        for index in 0..VOICE_MODES {
            let mut partial = index as f64 + 1.0;
            let mut choir_gain = 1.0;
            let mut decay_scale = 1.0;
            let ratio = match patch.archetype {
                crate::Archetype::ConcertPiano | crate::Archetype::BowedCello => {
                    let dispersion = (0.00003 + 0.00032 * params.resonator_inharmonicity.powi(2))
                        * (fundamental / 261.63).powf(0.7);
                    if index >= 62 {
                        // Longitudinal wave speed puts these weak precursors well
                        // above the transverse fundamental in wound bass strings.
                        partial = 12.4 + 7.1 * (index - 62) as f64;
                        choir_gain = if patch.archetype == crate::Archetype::ConcertPiano {
                            0.035 * ((523.25 - fundamental) / 261.63).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        decay_scale = 0.12;
                        partial
                    } else {
                        let detune = if index >= 44 {
                            partial = ((index - 44) / 2 + 1) as f64;
                            let extra_string = (index - 44) % 2;
                            choir_gain = if patch.archetype == crate::Archetype::ConcertPiano {
                                0.4 * ((fundamental - 70.0) / 30.0).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            decay_scale = 3.0;
                            let cents = (0.18 + 0.27 * params.resonator_detune_stereo)
                                * if extra_string == 0 { -1.0 } else { 1.0 };
                            2.0_f64.powf(cents / 1200.0)
                        } else {
                            1.0
                        };
                        // Normalize stiffness so MIDI pitch refers to partial one.
                        partial
                            * ((1.0 + dispersion * partial * partial) / (1.0 + dispersion)).sqrt()
                            * detune
                    }
                }
                crate::Archetype::BronzeGong => {
                    partial = roots[index] / roots[0];
                    // Flexural circular-plate frequencies scale with wavenumber².
                    partial.powi(2)
                }
                crate::Archetype::SnareMembrane => {
                    partial = roots[index] / roots[0];
                    partial
                }
            };
            let frequency = fundamental * ratio;
            if !frequency.is_finite()
                || frequency >= (rate * 0.44).min(16_000.0)
                || choir_gain == 0.0
            {
                self.q[index] = 0.0;
                self.p[index] = 0.0;
                self.omega[index] = 0.0;
                self.shape[index] = 0.0;
                self.bridge_shape[index] = 0.0;
                self.radiation[index] = 0.0;
                continue;
            }
            let omega = TAU * frequency;
            let angle = omega / step_rate;
            let decay = (0.7 + params.resonator_decay_time * 7.0) * decay_scale
                / (1.0 + 0.018 * partial + 0.0008 * frequency);
            let damping = (-6.907_755_278_982_137 / (decay * step_rate)).exp();
            self.omega[index] = omega;
            self.cosine[index] = angle.cos() * damping;
            self.sine[index] = angle.sin() * damping;
            self.shape[index] = 5.0 * (PI * partial * position).sin() * choir_gain
                / (1.0 + 0.12 * partial * partial).sqrt();
            self.bridge_shape[index] = 0.2 * choir_gain / partial;
            let cello_formant = if patch.archetype == crate::Archetype::BowedCello {
                let hill =
                    |center: f64, width: f64| 1.0 / (1.0 + ((frequency - center) / width).powi(2));
                0.4 + 1.2 * hill(220.0, 90.0) + hill(480.0, 180.0) + 1.5 * hill(2_400.0, 700.0)
            } else {
                1.0
            };
            let radiation_exponent = match patch.archetype {
                crate::Archetype::BowedCello => 1.1 - 0.2 * params.resonator_brightness,
                crate::Archetype::BronzeGong | crate::Archetype::SnareMembrane => {
                    0.95 - 0.15 * params.resonator_brightness
                }
                crate::Archetype::ConcertPiano => 1.3 - 0.2 * params.resonator_brightness,
            };
            self.radiation[index] =
                1.4 * choir_gain * cello_formant / partial.powf(radiation_exponent);
        }
    }

    /// Launches the same SI contact for a new or already vibrating resonator.
    fn launch(&mut self, velocity: f64, patch: &PatchState) {
        let params = patch.params;
        if patch.archetype == crate::Archetype::BowedCello {
            self.bow_target_velocity = 0.03 + 0.12 * velocity.powf(0.72);
            self.bow_target_force = velocity.powf(0.8) * (1.0 + 4.0 * params.exciter_friction);
            // A fresh bow catch has a short, finite transient before the
            // friction loop settles into its sustained regime.
            self.bow_force = 0.0;
            self.bow_velocity = 0.0;
            let catch_impulse = 0.12 * velocity.powf(0.72);
            for index in 0..VOICE_MODES {
                self.p[index] += catch_impulse * self.shape[index];
            }
        } else {
            self.hammer_active = true;
            self.hammer_pos = if patch.archetype == crate::Archetype::SnareMembrane {
                self.contact_point().0 + 0.0005 * velocity
            } else {
                0.0
            };
            self.hammer_vel = if patch.archetype == crate::Archetype::SnareMembrane {
                8.0 * velocity.powf(0.72)
            } else {
                4.0 * velocity.powf(0.72)
            };
            self.hammer_mass = match patch.archetype {
                crate::Archetype::BronzeGong => 0.025,
                crate::Archetype::SnareMembrane => 0.004,
                _ => 0.008,
            };
            self.hammer_stiffness = 4e8 + 2.6e9 * params.exciter_hardness.powi(2);
        }
    }

    fn contact_point(&self) -> (f64, f64) {
        let mut displacement = 0.0;
        let mut velocity = 0.0;
        for index in 0..VOICE_MODES {
            if self.omega[index] > 0.0 {
                displacement += self.shape[index] * (self.q[index] / self.omega[index]);
                velocity += self.shape[index] * self.p[index];
            }
        }
        (displacement, velocity)
    }

    fn hammer_step(&mut self, dt: f64) {
        let (displacement, velocity) = self.contact_point();
        let compression = (self.hammer_pos - displacement).max(0.0);
        let hysteresis =
            (1.0 + 0.35 * (self.hammer_vel - velocity) / (self.hammer_vel.abs() + 0.2)).max(0.15);
        let force = self.hammer_stiffness * compression.powf(2.35) * hysteresis;
        let impulse = force * dt;
        self.hammer_vel -= impulse / self.hammer_mass;
        self.hammer_pos += self.hammer_vel * dt;
        for index in 0..VOICE_MODES {
            self.p[index] += impulse * self.shape[index];
        }
        if self.hammer_pos < -1e-6 && self.hammer_vel < 0.0 {
            self.hammer_active = false;
        }
    }

    fn bow_step(&mut self, dt: f64, patch: &PatchState) {
        let target_force = if self.key_down {
            self.bow_target_force
        } else {
            0.0
        };
        let target_velocity = if self.key_down {
            self.bow_target_velocity
        } else {
            0.0
        };
        let alpha = -(-dt / if self.key_down { 0.018 } else { 0.035 }).exp_m1();
        self.bow_force += (target_force - self.bow_force) * alpha;
        self.bow_velocity += (target_velocity - self.bow_velocity) * alpha;
        let (_, string_velocity) = self.contact_point();
        let slip = self.bow_velocity - string_velocity;
        let friction = patch.params.exciter_friction;
        let regularization = 0.002 + 0.008 * (1.0 - friction);
        let stribeck = 0.15 + 0.1 * friction;
        let coefficient = 0.2 + 0.7 * (-(slip / stribeck).powi(2)).exp();
        let force = self.bow_force * coefficient * slip / slip.hypot(regularization);
        for index in 0..VOICE_MODES {
            self.p[index] += force * dt * self.shape[index];
        }
    }

    /// Energy-preserving Berger coupling rotates the collective low-mode
    /// displacement into upper-mode velocity. Its small-step force is cubic
    /// in amplitude because the rotation rate is proportional to modal energy.
    fn plate_step(&mut self, dt: f64, nonlinearity: f64) {
        let low_count = self.omega[..4].iter().filter(|omega| **omega > 0.0).count();
        let high_count = self.omega[4..].iter().filter(|omega| **omega > 0.0).count();
        if low_count == 0 || high_count == 0 {
            return;
        }
        let low_scale = 1.0 / (low_count as f64).sqrt();
        let high_scale = 1.0 / (high_count as f64).sqrt();
        let low = self.q[..4].iter().sum::<f64>() * low_scale;
        let high = self.p[4..].iter().sum::<f64>() * high_scale;
        let energy = self.q[..4]
            .iter()
            .chain(&self.p[..4])
            .map(|x| x * x)
            .sum::<f64>()
            * 0.5;
        let angle = nonlinearity * 500_000.0 * energy * dt;
        let (sine, cosine) = angle.sin_cos();
        let next_low = cosine * low - sine * high;
        let next_high = sine * low + cosine * high;
        for (index, omega) in self.omega.iter().enumerate() {
            if *omega > 0.0 {
                if index < 4 {
                    self.q[index] += (next_low - low) * low_scale;
                } else {
                    self.p[index] += (next_high - high) * high_scale;
                }
            }
        }
    }

    /// A light, spring-mounted wire bed only pushes on a downward membrane.
    fn snare_step(&mut self, dt: f64, friction: f64) {
        let (displacement, velocity) = self.contact_point();
        let compression = (self.wire_pos - displacement - 2e-6).max(0.0);
        let force = if compression > 0.0 {
            (8_000.0 * compression + 0.06 * (self.wire_vel - velocity)).max(0.0)
        } else {
            0.0
        };
        let acceleration = (-force - 12_000.0 * self.wire_pos - 0.08 * self.wire_vel) / 0.0004;
        self.wire_vel += acceleration * dt;
        self.wire_pos += self.wire_vel * dt;
        for index in 0..VOICE_MODES {
            self.p[index] += force * dt * self.shape[index] * (0.3 + 0.7 * friction);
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
        let physical_step = dt.is_finite() && dt > 0.0 && dt < 0.1;
        let lifted = self.key_down || patch.params.perf_damping_pedal > 0.25;
        let release_rate = if patch.archetype == crate::Archetype::SnareMembrane {
            180.0
        } else {
            60.0
        };
        let damping = if self.key_down {
            1.0
        } else {
            release.powf(release_rate / 60.0 / self.substeps as f64)
        };
        let step_dt = dt / self.substeps as f64;
        for _ in 0..self.substeps {
            if physical_step {
                if self.hammer_active {
                    self.hammer_step(step_dt);
                }
                match patch.archetype {
                    crate::Archetype::BowedCello => self.bow_step(step_dt, patch),
                    crate::Archetype::BronzeGong => {
                        self.plate_step(step_dt, patch.params.body_nonlinearity)
                    }
                    crate::Archetype::SnareMembrane => {
                        self.snare_step(step_dt, patch.params.exciter_friction)
                    }
                    crate::Archetype::ConcertPiano => {}
                }
            }
            for index in 0..VOICE_MODES {
                if self.omega[index] == 0.0 {
                    continue;
                }
                if lifted && physical_step {
                    self.p[index] +=
                        sympathetic_drive * coupling_weight * self.bridge_shape[index] * step_dt;
                }
                let q = self.q[index];
                let p = self.p[index];
                self.q[index] = (self.cosine[index] * q + self.sine[index] * p) * damping;
                self.p[index] = (self.cosine[index] * p - self.sine[index] * q) * damping;
            }
        }
        // Velocity radiation rejects static string sag. The AC coupling also
        // removes the small DC term from the split friction-force integration.
        let output: f64 = self
            .p
            .iter()
            .zip(&self.radiation)
            .map(|(p, radiation)| p * radiation)
            .sum();
        if self.dc_alpha > 0.0 {
            self.radiation_dc += self.dc_alpha * (output - self.radiation_dc);
            output - self.radiation_dc
        } else {
            output
        }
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
    coprocessor: Option<Box<dyn BodyCoProcessor>>,
    coprocessor_ready: bool,
    bridge: [f32; MAX_BLOCK_FRAMES],
    alternate_left: [f32; MAX_BLOCK_FRAMES],
    alternate_right: [f32; MAX_BLOCK_FRAMES],
    prev_bridge_signal: f64,
    pedal: f64,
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
        Ok(Self {
            sample_rate_hz,
            max_block_frames,
            patch: patch.clone(),
            voices: [Voice::default(); MAX_VOICES],
            pitch_bend: 0.0,
            body,
            coprocessor: None,
            coprocessor_ready: false,
            bridge: [0.0; MAX_BLOCK_FRAMES],
            alternate_left: [0.0; MAX_BLOCK_FRAMES],
            alternate_right: [0.0; MAX_BLOCK_FRAMES],
            prev_bridge_signal: 0.0,
            pedal: patch.params.perf_damping_pedal,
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
        if let Some(body) = self.coprocessor.as_mut() {
            body.reset();
        }
        self.bridge.fill(0.0);
        self.alternate_left.fill(0.0);
        self.alternate_right.fill(0.0);
        self.prev_bridge_signal = 0.0;
        self.pedal = self.patch.params.perf_damping_pedal;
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
            voice.launch(velocity, &self.patch);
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
        voice.launch(velocity, &self.patch);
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
        let dt = 1.0 / self.sample_rate_hz;
        let sympathetic_coeff = (0.04 * self.patch.params.body_coupling)
            * (0.5 + 0.5 * self.patch.params.resonator_decay_time);
        self.bridge[..count].fill(0.0);

        let coupling_weights: [f64; MAX_VOICES] = std::array::from_fn(|index| {
            let receiver = &self.voices[index];
            self.voices
                .iter()
                .filter(|source| source.active && source.key_down && source.note != receiver.note)
                .map(|source| harmonic_relationship_weight(receiver.note, source.note))
                .fold(0.0, f64::max)
        });
        let pedal_alpha = -(-dt / 0.008).exp_m1();
        for sample_idx in 0..count {
            self.pedal += (self.patch.params.perf_damping_pedal - self.pedal) * pedal_alpha;
            let release = (-60.0 * (1.0 - self.pedal).powi(4) / self.sample_rate_hz).exp();
            let sympathetic_drive = self.prev_bridge_signal * sympathetic_coeff;
            let mut voice_sum = 0.0_f64;
            for (voice_index, harmonic_weight) in coupling_weights.iter().enumerate() {
                if !self.voices[voice_index].active {
                    continue;
                }
                let voice = &mut self.voices[voice_index];
                if !voice.key_down
                    && !voice.hammer_active
                    && self.pedal < 0.001
                    && voice.energy() < 1e-18
                {
                    *voice = Voice::default();
                    continue;
                }
                voice_sum += voice.step(
                    release,
                    sympathetic_drive,
                    *harmonic_weight,
                    dt,
                    &self.patch,
                );
            }
            let bridge_signal = voice_sum;
            self.bridge[sample_idx] = bridge_signal as f32;
            self.prev_bridge_signal = bridge_signal;
            if !voice_sum.is_finite() {
                self.bridge[sample_idx] = 0.0;
                self.prev_bridge_signal = 0.0;
            }
        }

        let cpu_stats = self
            .body
            .process_block(&self.bridge[..count], out_left, out_right);
        let stats = self.process_body(count, out_left, out_right, cpu_stats);
        let mut frame = BlockTelemetryFrame {
            gpu_shader_ns: stats.shader_duration_ns,
            gpu_wakeup_ns: stats.wakeup_duration_ns,
            simd_lane_width: 2,
            used_gpu: stats.used_gpu,
            deadline_missed: stats.deadline_missed,
            body_energy_j: stats.hamiltonian_energy_j,
            ..BlockTelemetryFrame::default()
        };
        for voice in &self.voices {
            if voice.active {
                if voice.hammer_active {
                    let (displacement, _) = voice.contact_point();
                    let compression = (voice.hammer_pos - displacement).max(0.0);
                    frame.nonlinear_energy_j +=
                        voice.hammer_stiffness * compression.powf(3.35) / 3.35;
                    frame.kinetic_energy_j += 0.5 * voice.hammer_mass * voice.hammer_vel.powi(2);
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Archetype, MacroParams};

    fn piano() -> (Voice, PatchState) {
        let patch = PatchState {
            archetype: Archetype::ConcertPiano,
            params: MacroParams::default(),
        };
        let mut voice = Voice {
            active: true,
            key_down: true,
            note: 60,
            ..Voice::default()
        };
        voice.configure(48_000.0, &patch, 0.0);
        (voice, patch)
    }

    #[test]
    fn hammer_impulse_matches_reaction_and_has_finite_contact_duration() {
        let (mut voice, patch) = piano();
        voice.launch(0.8, &patch);
        let initial_velocity = voice.hammer_vel;
        let mut impulse = 0.0;
        let dt = 1.0 / 96_000.0;
        let mut steps = 0;
        while voice.hammer_active && steps < 2_000 {
            let before = voice.hammer_vel;
            let previous_p = voice.p;
            voice.hammer_step(dt);
            let step_impulse = voice.hammer_mass * (before - voice.hammer_vel);
            impulse += step_impulse;
            for (index, previous) in previous_p.iter().enumerate() {
                assert!(
                    (voice.p[index] - previous - step_impulse * voice.shape[index]).abs() < 1e-14
                );
            }
            for index in 0..VOICE_MODES {
                let q = voice.q[index];
                let p = voice.p[index];
                voice.q[index] = voice.cosine[index] * q + voice.sine[index] * p;
                voice.p[index] = voice.cosine[index] * p - voice.sine[index] * q;
            }
            steps += 1;
        }
        let duration = steps as f64 * dt;
        println!("hammer duration {duration:.6}s, impulse {impulse:.6} Ns");
        assert!(!voice.hammer_active);
        assert!((0.0012..0.0035).contains(&duration));
        assert!(impulse > voice.hammer_mass * initial_velocity);
        assert!(
            (impulse - voice.hammer_mass * (initial_velocity - voice.hammer_vel)).abs() < 1e-14
        );
    }

    #[test]
    fn unison_choir_begins_in_phase_and_has_slower_decay() {
        let (voice, _) = piano();
        for primary in 0..9 {
            let left = 44 + 2 * primary;
            let right = left + 1;
            assert!(voice.shape[primary] * voice.shape[left] > 0.0);
            assert!(voice.shape[primary] * voice.shape[right] > 0.0);
            assert!(voice.omega[left] < voice.omega[primary]);
            assert!(voice.omega[right] > voice.omega[primary]);
            let primary_loss = voice.cosine[primary].hypot(voice.sine[primary]);
            let choir_loss = voice.cosine[left].hypot(voice.sine[left]);
            assert!(choir_loss > primary_loss);
        }
    }

    #[test]
    fn cubic_plate_transfer_preserves_modal_energy() {
        let (mut voice, _) = piano();
        for index in 0..VOICE_MODES {
            if voice.omega[index] > 0.0 {
                voice.q[index] = 0.003 * (index as f64).cos();
                voice.p[index] = 0.002 * (index as f64).sin();
            }
        }
        let before = voice.energy();
        voice.plate_step(1.0 / 96_000.0, 1.0);
        assert!((voice.energy() - before).abs() < 1e-16);
    }
}
