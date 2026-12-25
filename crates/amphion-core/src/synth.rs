//! Standalone polyphonic synthesis facade and real-time voice ownership.

use crate::body::validate_configuration;
use crate::bow::Bow;
use crate::gong::Gong;
use crate::params::sanitize;
use crate::snare::Snare;
use crate::{
    Archetype, BlockTelemetryFrame, BodyBlockStats, BodyCoProcessor, MAX_BLOCK_FRAMES, PatchState,
    PhysicsProbe, SimdBodySolver,
};
use std::f64::consts::{PI, TAU};

/// Fixed polyphony capacity, shared by all instrument archetypes.
pub const MAX_VOICES: usize = 32;
const VOICE_MODES: usize = 64;

/// A modal energy coordinate has units sqrt(kg) m/s. Thus q / omega is
/// mass-weighted displacement, p is mass-weighted velocity, and (q^2+p^2)/2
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
    hammer_z_hyst: f64,
    hammer_action: f64,
    hammer_age: f64,
    woody_pos: f64,
    woody_vel: f64,
    last_hammer_impulse: f64,
    bow: Bow,
    gong: Gong,
    snare: Snare,
    radiation_dc: f64,
    dc_alpha: f64,
    substeps: usize,
}

impl Default for Voice {
    fn default() -> Self {
        let z = [0.0; VOICE_MODES];
        Self {
            active: false,
            key_down: false,
            note: 0,
            q: z,
            p: z,
            cosine: z,
            sine: z,
            omega: z,
            shape: z,
            radiation: z,
            bridge_shape: z,
            hammer_active: false,
            hammer_pos: 0.0,
            hammer_vel: 0.0,
            hammer_mass: 0.008,
            hammer_stiffness: 1e9,
            hammer_z_hyst: 0.0,
            hammer_action: 0.0,
            hammer_age: 0.0,
            woody_pos: 0.0,
            woody_vel: 0.0,
            last_hammer_impulse: 0.0,
            bow: Bow::default(),
            gong: Gong::default(),
            snare: Snare::default(),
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
        self.dc_alpha = if patch.archetype == Archetype::BowedCello {
            -(-TAU * 28.0 / rate).exp_m1()
        } else {
            0.0
        };

        match patch.archetype {
            Archetype::BowedCello => {
                self.bow.configure(
                    fundamental,
                    step_rate,
                    params,
                    &mut self.omega,
                    &mut self.cosine,
                    &mut self.shape,
                    &mut self.radiation,
                );
                for i in 0..VOICE_MODES {
                    if self.omega[i] > 0.0 {
                        self.bridge_shape[i] = 0.08 / (i as f64 + 1.0);
                    } else {
                        self.q[i] = 0.0;
                        self.p[i] = 0.0;
                        self.bridge_shape[i] = 0.0;
                    }
                }
                return;
            }
            Archetype::BronzeGong => {
                self.gong.configure(
                    self.note,
                    bend,
                    step_rate,
                    params,
                    &mut self.omega,
                    &mut self.cosine,
                    &mut self.sine,
                    &mut self.shape,
                    &mut self.bridge_shape,
                    &mut self.radiation,
                );
                for i in 0..VOICE_MODES {
                    if self.omega[i] == 0.0 {
                        self.q[i] = 0.0;
                        self.p[i] = 0.0;
                    }
                }
                return;
            }
            Archetype::SnareMembrane => {
                self.snare.configure(
                    self.note,
                    bend,
                    step_rate,
                    params,
                    &mut self.omega,
                    &mut self.sine,
                    &mut self.shape,
                    &mut self.radiation,
                );
                for i in 0..VOICE_MODES {
                    if self.omega[i] == 0.0 {
                        self.q[i] = 0.0;
                        self.p[i] = 0.0;
                    }
                    self.bridge_shape[i] = 0.0;
                }
                return;
            }
            Archetype::ConcertPiano => {}
        }

        // ConcertPiano: preserved verbatim from 6bf36ad / 45acbe2 baseline.
        let position = 0.06 + 0.20 * params.exciter_position;
        for index in 0..VOICE_MODES {
            let mut partial = index as f64 + 1.0;
            let mut choir_gain = 1.0;
            let mut decay_scale = 1.0;
            let dispersion = (0.00003 + 0.00032 * params.resonator_inharmonicity.powi(2))
                * (fundamental / 261.63).powf(0.7);
            let ratio = if index >= 62 {
                partial = 12.4 + 7.1 * (index - 62) as f64;
                choir_gain = 0.035 * ((523.25 - fundamental) / 261.63).clamp(0.0, 1.0);
                decay_scale = 0.12;
                partial
            } else {
                let detune = if index >= 44 {
                    partial = ((index - 44) / 2 + 1) as f64;
                    let extra_string = (index - 44) % 2;
                    choir_gain = 0.4 * ((fundamental - 70.0) / 30.0).clamp(0.0, 1.0);
                    decay_scale = 3.0;
                    let cents = (0.18 + 0.27 * params.resonator_detune_stereo)
                        * if extra_string == 0 { -1.0 } else { 1.0 };
                    2.0_f64.powf(cents / 1200.0)
                } else {
                    1.0
                };
                partial
                    * ((1.0 + dispersion * partial * partial) / (1.0 + dispersion)).sqrt()
                    * detune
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
            self.shape[index] = 5.0 * (PI * partial * position).sin() * choir_gain;
            self.bridge_shape[index] = 0.2 * choir_gain / partial;
            self.radiation[index] = 1.4 * choir_gain / partial.powf(1.35);
        }
    }

    /// Launches the SI contact for a new or already vibrating resonator.
    fn launch(&mut self, rate: f64, velocity: f64, patch: &PatchState) {
        let params = patch.params;
        let step_rate = rate * self.substeps as f64;
        match patch.archetype {
            Archetype::BowedCello => {
                self.bow.launch(velocity, params);
            }
            Archetype::BronzeGong => {
                self.gong.launch(velocity, step_rate, params);
            }
            Archetype::SnareMembrane => {
                self.snare.launch(self.note, velocity, step_rate, params);
            }
            Archetype::ConcertPiano => {
                self.hammer_active = true;
                self.hammer_pos = 0.0;
                self.hammer_vel = 4.0 * velocity.powf(0.72);
                self.hammer_mass = 0.008;
                self.hammer_stiffness = 4e8 + 2.6e9 * params.exciter_hardness.powi(2);
                self.hammer_z_hyst = 0.0;
                self.hammer_action = 0.0;
                self.hammer_age = 0.0;
                self.woody_pos = 0.0;
                self.woody_vel = 0.0;
                self.last_hammer_impulse = 0.0;
            }
        }
    }

    fn is_exciter_active(&self, archetype: Archetype) -> bool {
        match archetype {
            Archetype::ConcertPiano => self.hammer_active,
            Archetype::BowedCello => self.bow.force > 1e-6,
            Archetype::BronzeGong => self.gong.mallet_active,
            Archetype::SnareMembrane => self.snare.active(),
        }
    }

    fn woody_step(&mut self, dt: f64) {
        let envelope = (1.0 - self.hammer_age / 0.015).max(0.0);
        if envelope == 0.0 {
            self.last_hammer_impulse = 0.0;
            return;
        }
        let woody_frequency = 360.0;
        self.woody_vel += self.last_hammer_impulse * 0.18 * envelope
            - 38.0 * self.woody_vel * dt
            - TAU * woody_frequency * woody_frequency * self.woody_pos * dt;
        self.woody_pos += self.woody_vel * dt;
        for index in 0..VOICE_MODES {
            let frequency = self.omega[index] / TAU;
            let wood_shape = (-(frequency - woody_frequency).powi(2) / (115.0 * 115.0)).exp();
            let click_shape = (-(frequency - 2_400.0).powi(2) / (1_100.0 * 1_100.0)).exp();
            self.p[index] += self.woody_vel * dt * wood_shape * envelope
                + self.last_hammer_impulse * 20.0 * click_shape * envelope;
        }
        self.last_hammer_impulse = 0.0;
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
        let relative_velocity = self.hammer_vel - velocity;
        let compression = (self.hammer_pos - displacement).max(0.0);
        let bristle_rate = relative_velocity
            - relative_velocity.abs() * self.hammer_z_hyst
                / (0.00035 + 0.0008 * self.hammer_action.sqrt());
        self.hammer_z_hyst = (self.hammer_z_hyst + dt * bristle_rate).clamp(-0.002, 0.002);
        self.hammer_action = (self.hammer_action
            + dt * compression.max(0.0) * relative_velocity.abs() * 42_000.0)
            .clamp(0.0, 1.0);
        let contact_exponent = 2.15 + 0.35 * self.hammer_action;
        let loss = 1.0 + 0.22 * self.hammer_z_hyst.signum() * self.hammer_z_hyst.abs() * 500.0;
        let force = self.hammer_stiffness * compression.powf(contact_exponent) * loss.max(0.35);
        let impulse = force * dt;
        self.last_hammer_impulse = impulse;
        self.hammer_vel -= impulse / self.hammer_mass;
        self.hammer_pos += self.hammer_vel * dt;
        self.hammer_age += dt;

        for index in 0..VOICE_MODES {
            self.p[index] += impulse * self.shape[index];
        }
        if self.hammer_pos < -1e-6 && self.hammer_vel < 0.0 {
            self.hammer_active = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        rate: f64,
        pedal: f64,
        release: f64,
        sympathetic_drive: f64,
        coupling_weight: f64,
        dt: f64,
        patch: &PatchState,
    ) -> f64 {
        let physical_step = dt.is_finite() && dt > 0.0 && dt < 0.1;
        let step_dt = dt / self.substeps as f64;
        let step_rate = rate * self.substeps as f64;

        if !physical_step && patch.archetype != Archetype::ConcertPiano {
            let output: f64 = self.p.iter().zip(&self.radiation).map(|(p, r)| p * r).sum();
            if self.dc_alpha > 0.0 {
                self.radiation_dc += self.dc_alpha * (output - self.radiation_dc);
                return output - self.radiation_dc;
            }
            return output;
        }
        match patch.archetype {
            Archetype::BowedCello => {
                let held = self.key_down || pedal > 0.25;
                let mut output = 0.0;
                for _ in 0..self.substeps {
                    if held && coupling_weight > 0.0 {
                        for i in 0..VOICE_MODES {
                            if self.omega[i] > 0.0 {
                                self.p[i] += sympathetic_drive
                                    * coupling_weight
                                    * self.bridge_shape[i]
                                    * step_dt;
                            }
                        }
                    }
                    output = self.bow.step(
                        step_dt,
                        held,
                        &mut self.q,
                        &mut self.p,
                        &self.omega,
                        &self.cosine,
                        &self.shape,
                        &self.radiation,
                    );
                }
                self.radiation_dc += self.dc_alpha * (output - self.radiation_dc);
                return output - self.radiation_dc;
            }
            Archetype::BronzeGong => {
                let mut output = 0.0;
                for _ in 0..self.substeps {
                    output = self.gong.step(
                        step_dt,
                        patch.params,
                        &mut self.q,
                        &mut self.p,
                        &self.omega,
                        &self.cosine,
                        &self.sine,
                        &self.shape,
                        &self.bridge_shape,
                        &self.radiation,
                    );
                }
                return output;
            }
            Archetype::SnareMembrane => {
                let mut output = 0.0;
                for _ in 0..self.substeps {
                    output = self.snare.step(
                        step_dt,
                        step_rate,
                        patch.params,
                        &mut self.q,
                        &mut self.p,
                        &self.omega,
                        &self.sine,
                        &self.shape,
                        &self.radiation,
                    );
                }
                return output;
            }
            Archetype::ConcertPiano => {}
        }

        let lifted = self.key_down || patch.params.perf_damping_pedal > 0.25;
        let damping = if self.key_down {
            1.0
        } else {
            release.powf(1.0 / self.substeps as f64)
        };
        for _ in 0..self.substeps {
            if physical_step {
                if self.hammer_active {
                    self.hammer_step(step_dt);
                }
                self.woody_step(step_dt);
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
        self.p
            .iter()
            .zip(&self.radiation)
            .map(|(p, radiation)| p * radiation)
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
/// Internal solver arrays are heap-allocated once during [`AmphionSynth::new`] so
/// the handle stays compact (`<= 256` bytes on the stack) and safe under default
/// 2 MiB threads while all audio-thread methods remain strictly allocation-free.
pub struct AmphionSynth {
    state: Box<SynthState>,
}

struct SynthState {
    sample_rate_hz: f64,
    max_block_frames: usize,
    patch: PatchState,
    voices: Box<[Voice]>,
    pitch_bend: f64,
    body: Box<SimdBodySolver>,
    coprocessor: Option<Box<dyn BodyCoProcessor>>,
    coprocessor_ready: bool,
    bridge: Box<[f32]>,
    alternate_left: Box<[f32]>,
    alternate_right: Box<[f32]>,
    prev_bridge_signal: f64,
    pedal: f64,
}

impl AmphionSynth {
    /// Creates a silent instrument, sanitizing the supplied patch.
    pub fn new(
        sample_rate_hz: f64,
        max_block_frames: usize,
        mut patch: PatchState,
    ) -> Result<Self, &'static str> {
        validate_configuration(sample_rate_hz, max_block_frames)?;
        patch.params = patch.params.sanitized();
        let mut body = Box::<SimdBodySolver>::default();
        body.prepare(sample_rate_hz, max_block_frames, &patch)?;
        let pedal = patch.params.perf_damping_pedal;
        Ok(Self {
            state: Box::new(SynthState {
                sample_rate_hz,
                max_block_frames,
                patch,
                voices: vec![Voice::default(); MAX_VOICES].into_boxed_slice(),
                pitch_bend: 0.0,
                body,
                coprocessor: None,
                coprocessor_ready: false,
                bridge: vec![0.0_f32; MAX_BLOCK_FRAMES].into_boxed_slice(),
                alternate_left: vec![0.0_f32; MAX_BLOCK_FRAMES].into_boxed_slice(),
                alternate_right: vec![0.0_f32; MAX_BLOCK_FRAMES].into_boxed_slice(),
                prev_bridge_signal: 0.0,
                pedal,
            }),
        })
    }

    /// Installs an optional body processor and returns the previous processor.
    pub fn set_body_coprocessor(
        &mut self,
        mut coprocessor: Option<Box<dyn BodyCoProcessor>>,
    ) -> Option<Box<dyn BodyCoProcessor>> {
        let s = &mut *self.state;
        s.coprocessor_ready = coprocessor.as_mut().is_some_and(|body| {
            body.prepare(s.sample_rate_hz, s.max_block_frames, &s.patch)
                .is_ok()
        });
        std::mem::replace(&mut s.coprocessor, coprocessor)
    }

    /// Changes the sample rate while preserving voices and body state.
    pub fn set_sample_rate(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        validate_configuration(sample_rate_hz, self.state.max_block_frames)?;
        self.state.sample_rate_hz = sample_rate_hz;
        self.configure();
        Ok(())
    }

    /// Applies a sanitized patch while preserving held notes and body state.
    pub fn set_patch(&mut self, mut patch: PatchState) {
        patch.params = patch.params.sanitized();
        self.state.patch = patch;
        self.configure();
    }

    /// Borrows the current sanitized patch without exposing mutable state.
    pub fn patch(&self) -> &PatchState {
        &self.state.patch
    }

    /// Sets a normalized macro by its stable ParamID, returning whether known.
    pub fn set_macro_param(&mut self, id: u32, value: f64) -> bool {
        if !self.state.patch.params.set(id, value) {
            return false;
        }
        self.configure();
        true
    }

    /// Modulates live polyphonic aftertouch pressure on active voices for a MIDI note
    /// without mutating persistent PatchState macro controls.
    pub fn set_note_pressure(&mut self, note: u8, pressure: f64) {
        let p = if pressure.is_finite() {
            pressure.clamp(0.0, 1.0)
        } else {
            0.5
        };
        for voice in self.state.voices.iter_mut() {
            if voice.active && voice.note == note {
                voice.bow.pressure_scale = 0.65 + 0.70 * p;
            }
        }
    }

    /// Silences all voices and body state and centers pitch bend.
    pub fn reset(&mut self) {
        let s = &mut *self.state;
        s.voices.fill(Voice::default());
        s.pitch_bend = 0.0;
        s.body.reset();
        if let Some(body) = s.coprocessor.as_mut() {
            body.reset();
        }
        s.bridge.fill(0.0);
        s.alternate_left.fill(0.0);
        s.alternate_right.fill(0.0);
        s.prev_bridge_signal = 0.0;
        s.pedal = s.patch.params.perf_damping_pedal;
    }

    /// Starts a MIDI note with normalized velocity in the unit interval.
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
        let s = &mut *self.state;
        if let Some(voice) = s
            .voices
            .iter_mut()
            .find(|voice| voice.active && voice.note == note)
        {
            voice.key_down = true;
            voice.launch(s.sample_rate_hz, velocity, &s.patch);
            return;
        }
        let index = s
            .voices
            .iter()
            .position(|voice| !voice.active)
            .unwrap_or_else(|| {
                s.voices
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.energy().total_cmp(&b.energy()))
                    .map_or(0, |(index, _)| index)
            });
        let voice = &mut s.voices[index];
        *voice = Voice {
            active: true,
            key_down: true,
            note,
            ..Voice::default()
        };
        voice.configure(s.sample_rate_hz, &s.patch, s.pitch_bend);
        voice.launch(s.sample_rate_hz, velocity, &s.patch);
    }

    /// Releases all held instances of a MIDI note, respecting pedal damping.
    pub fn note_off(&mut self, note: u8) {
        for voice in self.state.voices.iter_mut() {
            if voice.active && voice.note == note {
                voice.key_down = false;
            }
        }
    }

    /// Handles MIDI CC64 sustain, CC120 all sound off, and CC123 all notes off.
    pub fn control_change(&mut self, controller: u8, value: u8) {
        match controller {
            64 => {
                self.state.patch.params.perf_damping_pedal = f64::from(value.min(127)) / 127.0;
            }
            120 => self.reset(),
            123 => {
                for voice in self.state.voices.iter_mut() {
                    voice.key_down = false;
                }
            }
            _ => {}
        }
    }

    /// Sets normalized pitch bend in [-1, 1], spanning two semitones each way.
    pub fn set_pitch_bend(&mut self, bend: f64) {
        let s = &mut *self.state;
        s.pitch_bend = if bend.is_finite() {
            bend.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        for voice in s.voices.iter_mut() {
            if voice.active {
                voice.configure(s.sample_rate_hz, &s.patch, s.pitch_bend);
            }
        }
    }

    /// Overwrites a stereo block and returns the same telemetry sent to probe.
    pub fn process_block(
        &mut self,
        out_left: &mut [f32],
        out_right: &mut [f32],
        probe: &mut dyn PhysicsProbe,
    ) -> BlockTelemetryFrame {
        let s = &mut *self.state;
        assert_eq!(out_left.len(), out_right.len());
        assert!(out_left.len() <= s.max_block_frames);
        let count = out_left.len();
        let dt = 1.0 / s.sample_rate_hz;
        let sympathetic_coeff = (0.04 * s.patch.params.body_coupling)
            * (0.5 + 0.5 * s.patch.params.resonator_decay_time);
        s.bridge[..count].fill(0.0);

        let coupling_weights: [f64; MAX_VOICES] = std::array::from_fn(|index| {
            let receiver = &s.voices[index];
            s.voices
                .iter()
                .filter(|source| source.active && source.key_down && source.note != receiver.note)
                .map(|source| harmonic_relationship_weight(receiver.note, source.note))
                .fold(0.0, f64::max)
        });
        let pedal_alpha = -(-dt / 0.008).exp_m1();
        for sample_idx in 0..count {
            s.pedal += (s.patch.params.perf_damping_pedal - s.pedal) * pedal_alpha;
            let release = (-60.0 * (1.0 - s.pedal).powi(4) / s.sample_rate_hz).exp();
            let sympathetic_drive = s.prev_bridge_signal * sympathetic_coeff;
            let mut voice_sum = 0.0_f64;
            for (voice_index, harmonic_weight) in coupling_weights.iter().enumerate() {
                if !s.voices[voice_index].active {
                    continue;
                }
                let voice = &mut s.voices[voice_index];
                if !voice.key_down
                    && !voice.is_exciter_active(s.patch.archetype)
                    && s.pedal < 0.001
                    && voice.energy() < 1e-18
                {
                    *voice = Voice::default();
                    continue;
                }
                voice_sum += voice.step(
                    s.sample_rate_hz,
                    s.pedal,
                    release,
                    sympathetic_drive,
                    *harmonic_weight,
                    dt,
                    &s.patch,
                );
            }
            let bridge_signal = voice_sum;
            s.bridge[sample_idx] = bridge_signal as f32;
            s.prev_bridge_signal = bridge_signal;
            if !voice_sum.is_finite() {
                s.bridge[sample_idx] = 0.0;
                s.prev_bridge_signal = 0.0;
            }
        }

        let cpu_stats = s
            .body
            .process_block(&s.bridge[..count], out_left, out_right);
        let stats = s.process_body(count, out_left, out_right, cpu_stats);
        let mut frame = BlockTelemetryFrame {
            gpu_shader_ns: stats.shader_duration_ns,
            gpu_wakeup_ns: stats.wakeup_duration_ns,
            simd_lane_width: crate::math::simd::detected_f64_lanes() as u32,
            used_gpu: stats.used_gpu,
            deadline_missed: stats.deadline_missed,
            body_energy_j: stats.hamiltonian_energy_j,
            ..BlockTelemetryFrame::default()
        };
        let mut stick_sum = 0.0;
        let mut stick_voices = 0u32;
        for voice in s.voices.iter() {
            if voice.active {
                if voice.hammer_active {
                    let (displacement, _) = voice.contact_point();
                    let compression = (voice.hammer_pos - displacement).max(0.0);
                    frame.nonlinear_energy_j +=
                        voice.hammer_stiffness * compression.powf(3.35) / 3.35;
                    frame.kinetic_energy_j += 0.5 * voice.hammer_mass * voice.hammer_vel.powi(2);
                }
                if s.patch.archetype == Archetype::BowedCello && voice.bow.steps > 0 {
                    stick_sum += voice.bow.stick_duty();
                    stick_voices += 1;
                }
                frame.active_modes += voice.active_mode_count();
                for index in 0..VOICE_MODES {
                    frame.kinetic_energy_j += voice.p[index] * voice.p[index] * 0.5;
                    frame.linear_energy_j += voice.q[index] * voice.q[index] * 0.5;
                }
            }
        }
        if stick_voices > 0 {
            frame.contact_stick_duty = stick_sum / f64::from(stick_voices);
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
        let s = &mut *self.state;
        s.body
            .prepare(s.sample_rate_hz, s.max_block_frames, &s.patch)
            .expect("validated built-in body configuration");
        for voice in s.voices.iter_mut() {
            if voice.active {
                voice.configure(s.sample_rate_hz, &s.patch, s.pitch_bend);
            }
        }
        s.coprocessor_ready = s.coprocessor.as_mut().is_some_and(|body| {
            body.prepare(s.sample_rate_hz, s.max_block_frames, &s.patch)
                .is_ok()
        });
    }
}

impl SynthState {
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
    use crate::{Archetype, MacroParams, NullProbe};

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
        voice.launch(48_000.0, 0.8, &patch);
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
    fn gong_cascade_is_strictly_passive_after_mallet_liftoff() {
        let patch = PatchState {
            archetype: Archetype::BronzeGong,
            params: MacroParams {
                body_nonlinearity: 1.0,
                ..MacroParams::default()
            },
        };
        let mut voice = Voice {
            active: true,
            key_down: true,
            note: 43,
            ..Voice::default()
        };
        voice.configure(48_000.0, &patch, 0.0);
        voice.launch(48_000.0, 1.0, &patch);
        let dt = 1.0 / 96_000.0;
        while voice.gong.mallet_active {
            voice.gong.step(
                dt,
                patch.params,
                &mut voice.q,
                &mut voice.p,
                &voice.omega,
                &voice.cosine,
                &voice.sine,
                &voice.shape,
                &voice.bridge_shape,
                &voice.radiation,
            );
        }
        let mut prev = voice.energy();
        assert!(prev > 0.0);
        for _ in 0..4_800 {
            voice.gong.step(
                dt,
                patch.params,
                &mut voice.q,
                &mut voice.p,
                &voice.omega,
                &voice.cosine,
                &voice.sine,
                &voice.shape,
                &voice.bridge_shape,
                &voice.radiation,
            );
            let now = voice.energy();
            assert!(
                now <= prev * (1.0 + 1e-12),
                "energy grew from {prev} to {now}"
            );
            prev = now;
        }
    }

    fn render(archetype: Archetype, note: u8, velocity: f64, frames: usize) -> Vec<f64> {
        let patch = PatchState {
            archetype,
            params: MacroParams::default(),
        };
        let mut synth = AmphionSynth::new(48_000.0, 256, patch).unwrap();
        synth.note_on(note, velocity);
        let mut result = Vec::with_capacity(frames);
        let mut left = [0.0_f32; 256];
        let mut right = [0.0_f32; 256];
        let mut remaining = frames;
        while remaining > 0 {
            let count = remaining.min(256);
            synth.process_block(&mut left[..count], &mut right[..count], &mut NullProbe);
            result.extend(
                left[..count]
                    .iter()
                    .zip(&right[..count])
                    .map(|(left, right)| (f64::from(*left) + f64::from(*right)) * 0.5),
            );
            remaining -= count;
        }
        result
    }

    fn spectral_band_energy(signal: &[f64], low: f64, high: f64) -> f64 {
        let length = signal.len().min(4_096);
        let mut energy = 0.0;
        for bin in 1..=length / 2 {
            let frequency = bin as f64 * 48_000.0 / length as f64;
            if !(low..high).contains(&frequency) {
                continue;
            }
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for (index, sample) in signal[..length].iter().enumerate() {
                let phase = TAU * bin as f64 * index as f64 / length as f64;
                let window = 0.5 - 0.5 * (TAU * index as f64 / length as f64).cos();
                real += sample * window * phase.cos();
                imaginary -= sample * window * phase.sin();
            }
            energy += real * real + imaginary * imaginary;
        }
        energy
    }

    fn centroid(signal: &[f64], start: usize, length: usize) -> f64 {
        let window = &signal[start..start + length];
        let mut weighted = 0.0;
        let mut total = 0.0;
        for bin in 1..=length / 2 {
            let frequency = bin as f64 * 48_000.0 / length as f64;
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for (index, sample) in window.iter().enumerate() {
                let phase = TAU * bin as f64 * index as f64 / length as f64;
                let weight = 0.5 - 0.5 * (TAU * index as f64 / length as f64).cos();
                real += sample * weight * phase.cos();
                imaginary -= sample * weight * phase.sin();
            }
            let power = real * real + imaginary * imaginary;
            weighted += frequency * power;
            total += power;
        }
        weighted / total.max(1e-30)
    }

    #[test]
    fn concert_piano_attack_memory_and_velocity_brightness_are_measurable() {
        let signal = render(Archetype::ConcertPiano, 60, 0.7, 24_000);
        let early = centroid(&signal, 0, 2_048);
        let late = centroid(&signal, 12_000, 2_048);
        let knock = signal[..720]
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>();
        let soft = render(Archetype::ConcertPiano, 60, 0.25, 8_192);
        let loud = render(Archetype::ConcertPiano, 60, 0.95, 8_192);
        let soft_brightness = spectral_band_energy(&soft, 900.0, 8_000.0)
            / spectral_band_energy(&soft, 80.0, 900.0).max(1e-30);
        let loud_brightness = spectral_band_energy(&loud, 900.0, 8_000.0)
            / spectral_band_energy(&loud, 80.0, 900.0).max(1e-30);
        println!(
            "piano early={early} late={late} knock={knock} brightness={}",
            loud_brightness / soft_brightness
        );
        assert!(early >= 520.0);
        assert!(late <= early - 15.0);
        assert!(knock > 1e-8);
        assert!(loud_brightness / soft_brightness >= 0.30);
    }

    #[test]
    fn bronze_gong_has_dense_modes_and_fortissimo_centroid_bloom() {
        let patch = PatchState {
            archetype: Archetype::BronzeGong,
            params: MacroParams::default(),
        };
        let mut voice = Voice {
            active: true,
            key_down: true,
            note: 43,
            ..Voice::default()
        };
        voice.configure(48_000.0, &patch, 0.0);
        assert!(voice.active_mode_count() >= 40);
        let soft = render(Archetype::BronzeGong, 43, 0.15, 16_384);
        let loud = render(Archetype::BronzeGong, 43, 0.95, 16_384);
        let soft_centroid = centroid(&soft, 6_000, 4_096);
        let loud_centroid = centroid(&loud, 6_000, 4_096);
        println!("gong soft={soft_centroid} loud={loud_centroid}");
        assert!(loud_centroid > soft_centroid);
    }

    #[test]
    fn bowed_cello_helmholtz_has_sustain_and_low_dc() {
        let signal = render(Archetype::BowedCello, 48, 0.85, 96_000);
        let initial_rms = (signal[9_600..24_000]
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>()
            / 14_400.0)
            .sqrt();
        let sustained_rms = (signal[48_000..]
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>()
            / 48_000.0)
            .sqrt();
        let mean = signal.iter().sum::<f64>() / signal.len() as f64;
        println!("cello initial={initial_rms} sustained={sustained_rms} dc={mean}");
        assert!(sustained_rms > initial_rms * 0.85);
        assert!(mean.abs() < 0.001);
    }
}
