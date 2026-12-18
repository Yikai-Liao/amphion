//! Standalone polyphonic synthesis facade and real-time voice ownership.

use crate::body::validate_configuration;
use crate::params::sanitize;
use crate::{
    BlockTelemetryFrame, BodyBlockStats, BodyCoProcessor, MAX_BLOCK_FRAMES, PatchState,
    PhysicsProbe, SimdBodySolver,
};
use std::f64::consts::{PI, TAU};

/// Fixed polyphony capacity, shared by all instrument archetypes.
pub const MAX_VOICES: usize = 32;
const VOICE_MODES: usize = 8;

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
}

impl Voice {
    fn configure(&mut self, rate: f64, patch: &PatchState, bend: f64) {
        let params = patch.params;
        let fundamental = 440.0 * 2.0_f64.powf((f64::from(self.note) - 69.0 + bend * 2.0) / 12.0);
        let decay = 0.1 + params.resonator_decay_time * 8.0;
        for index in 0..VOICE_MODES {
            let partial = index as f64 + 1.0;
            let stiffness = params.resonator_inharmonicity * 0.002;
            let ratio = match patch.archetype {
                crate::Archetype::ConcertPiano | crate::Archetype::BowedCello => {
                    partial * (1.0 + stiffness * partial * partial).sqrt()
                }
                crate::Archetype::BronzeGong => partial.powf(1.42),
                crate::Archetype::SnareMembrane => partial.powf(0.73),
            };
            let frequency = fundamental * ratio;
            if frequency >= rate * 0.45 {
                self.q[index] = 0.0;
                self.p[index] = 0.0;
                self.cosine[index] = 0.0;
                self.sine[index] = 0.0;
                self.radiation[index] = 0.0;
                continue;
            }
            let angle = TAU * frequency / rate;
            let damping = (-6.907_755_278_982_137 * (1.0 + partial * 0.03) / (decay * rate)).exp();
            self.cosine[index] = angle.cos() * damping;
            self.sine[index] = angle.sin() * damping;
            self.radiation[index] = 0.16 / partial.powf(1.5 - params.resonator_brightness);
        }
    }

    fn excite(&mut self, velocity: f64, patch: &PatchState) {
        let position = 0.05 + patch.params.exciter_position * 0.45;
        let hardness = 2.0 - patch.params.exciter_hardness * 1.5;
        let contact = 0.75 + patch.params.exciter_friction * 0.5;
        for index in 0..VOICE_MODES {
            let partial = index as f64 + 1.0;
            if self.radiation[index] != 0.0 {
                self.p[index] =
                    velocity * contact * (PI * partial * position).sin() / partial.powf(hardness);
            }
        }
    }

    fn step(&mut self, release: f64) -> f64 {
        let damping = if self.key_down { 1.0 } else { release };
        let mut drive = 0.0;
        for index in 0..VOICE_MODES {
            let q = self.q[index];
            let p = self.p[index];
            self.q[index] = (self.cosine[index] * q + self.sine[index] * p) * damping;
            self.p[index] = (self.cosine[index] * p - self.sine[index] * q) * damping;
            drive += self.q[index] * self.radiation[index];
        }
        drive
    }

    fn energy(&self) -> f64 {
        self.q
            .iter()
            .zip(self.p)
            .map(|(q, p)| q * q + p * p)
            .sum::<f64>()
            * 0.5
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
            patch,
            voices: [Voice::default(); MAX_VOICES],
            pitch_bend: 0.0,
            body,
            coprocessor: None,
            coprocessor_ready: false,
            bridge: [0.0; MAX_BLOCK_FRAMES],
            alternate_left: [0.0; MAX_BLOCK_FRAMES],
            alternate_right: [0.0; MAX_BLOCK_FRAMES],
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
        self.bridge[..count].fill(0.0);
        for voice in &mut self.voices {
            if !voice.active {
                continue;
            }
            for input in &mut self.bridge[..count] {
                *input += voice.step(release) as f32;
            }
            if !voice.key_down && voice.energy() < 1e-12 {
                *voice = Voice::default();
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
                for index in 0..VOICE_MODES {
                    if voice.radiation[index] != 0.0 {
                        frame.active_modes += 1;
                    }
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
        // Rate and capacity are validated at their only mutation boundaries.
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
        // Poison scratch so partial writes are caught as invalid output.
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
