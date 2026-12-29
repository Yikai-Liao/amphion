//! Expressive fretless left-hand & captive-bow right-hand controller for [`super::Erhu`].
//!
//! Converts MIDI note-on/off, 14-bit continuous pitch bend, and CC11 expression into
//! smooth Schelleng-consistent bow velocity, signed bow normal force (selecting inner D4
//! vs outer A4 string), push/pull bow reversals, and block-size-invariant pitch ratios.

use super::params::{A4_HZ, D4_HZ, ErhuPhysicalSpec};

/// MIDI split note separating Inner D4 string (`< 69`) from Outer A4 string (`>= 69`).
pub const OUTER_STRING_MIDI_SPLIT: u8 = 69;

/// One SI sample of a planned right and left hand performance.
/// The sign of the transverse load chooses the string. It does not determine stroke direction.
/// A bow can cross strings without reversing, or reverse without changing fingers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErhuMotion {
    /// Signed bow speed, positive for a pull (m/s).
    pub velocity_m_s: f64,
    /// Positive for inner D, negative for outer A (N).
    pub load_n: f64,
    /// Bow contact measured along the string from the bridge (m).
    pub contact_m: f64,
    /// Bridge to finger (or qianjin) for inner and outer strings (m).
    pub speaking_m: [f64; 2],
    /// Tension including the stopped finger load, for each string (N).
    pub tension_n: [f64; 2],
    /// Deliberate stop after a phrase. This is never inferred from zero bow velocity.
    pub damp: bool,
}

impl ErhuMotion {
    pub(super) fn valid(&self, spec: &ErhuPhysicalSpec) -> bool {
        let l = spec.string_length_m;
        self.velocity_m_s.abs() <= 1.8
            && self.load_n.abs() <= 2.5
            && (0.05 * l..=0.14 * l).contains(&self.contact_m)
            && self.speaking_m.iter().all(|&x| (0.31 * l..=l).contains(&x))
            && self
                .tension_n
                .iter()
                .zip([spec.tension_d4_n, spec.tension_a4_n])
                .all(|(&t, t0)| (0.85 * t0..=1.25 * t0).contains(&t))
            && (!self.damp || self.load_n == 0.0)
    }
}

/// Per-sample output of the expressive Erhu performance controller.
#[derive(Clone, Copy, Debug)]
pub struct BowGestureFrame {
    /// Active bowed string index (`0` = Inner D4, `1` = Outer A4).
    pub active_string: usize,
    /// Instantaneous bow hair velocity `v_B` (m/s, signed for push/pull bow direction).
    pub bow_vel_m_s: f64,
    /// Instantaneous normal bow force `F_N >= 0` (N) applied to `active_string`.
    pub bow_force_n: f64,
    /// Target pitch multiplier `[D4_ratio, A4_ratio]` relative to each string's open pitch.
    pub pitch_ratios: [f64; 2],
}

/// Stateful per-sample fretless pitch & bow-between-strings gesture engine.
#[derive(Clone, Debug)]
pub struct ErhuGestureController {
    sr_hz: f64,
    dt: f64,
    held_note: Option<u8>,
    last_note: u8,
    note_velocity: f64,
    expression: f64,
    pitch_bend_semi: f64,
    pedal: f64,
    active_string: usize,
    /// Signed normal bow force (`> 0` inner D4, `< 0` outer A4).
    signed_fn_curr: f64,
    /// Smoothed bow velocity magnitude (m/s).
    bow_vel_mag: f64,
    /// Current bow stroke polarity (`+1.0` pull-bow 拉弓, `-1.0` push-bow 推弓).
    bow_dir: f64,
    /// Smoothed bow velocity including direction reversal.
    bow_vel_signed: f64,
    /// Time elapsed since last `note_off` (s), distinguishing legato from fresh bow stroke.
    time_since_release_s: f64,
    /// Time elapsed inside current note (s), driving natural bow-grab attack transient.
    time_since_attack_s: f64,
    /// Smoothed MIDI pitch (semitones) for active string.
    curr_midi_pitch: [f64; 2],
    /// Target MIDI pitch (semitones) for each string.
    target_midi_pitch: [f64; 2],
    /// Crisp initial rosin-grab impulse scalar decaying over ~25 ms on fresh strokes.
    attack_accent: f64,
}

impl ErhuGestureController {
    /// Creates a new gesture controller configured for `sr_hz`.
    pub fn new(sr_hz: f64) -> Self {
        let mut ctrl = Self {
            sr_hz,
            dt: 1.0 / sr_hz.max(1.0),
            held_note: None,
            last_note: 62,
            note_velocity: 0.75,
            expression: 0.75,
            pitch_bend_semi: 0.0,
            pedal: 0.0,
            active_string: 0,
            signed_fn_curr: 0.0,
            bow_vel_mag: 0.0,
            bow_dir: 1.0,
            bow_vel_signed: 0.0,
            time_since_release_s: 1.0,
            time_since_attack_s: 0.0,
            curr_midi_pitch: [62.0, 69.0],
            target_midi_pitch: [62.0, 69.0],
            attack_accent: 0.0,
        };
        ctrl.prepare(sr_hz);
        ctrl
    }

    /// Updates sample-rate-dependent timing constants without allocating.
    pub fn prepare(&mut self, sr_hz: f64) {
        self.sr_hz = sr_hz.max(1.0);
        self.dt = 1.0 / self.sr_hz;
    }

    /// Resets all gesture envelopes to silent open-string rest.
    pub fn reset(&mut self) {
        self.held_note = None;
        self.last_note = 62;
        self.note_velocity = 0.75;
        self.expression = 0.75;
        self.pitch_bend_semi = 0.0;
        self.pedal = 0.0;
        self.active_string = 0;
        self.signed_fn_curr = 0.0;
        self.bow_vel_mag = 0.0;
        self.bow_dir = 1.0;
        self.bow_vel_signed = 0.0;
        self.time_since_release_s = 1.0;
        self.time_since_attack_s = 0.0;
        self.curr_midi_pitch = [62.0, 69.0];
        self.target_midi_pitch = [62.0, 69.0];
        self.attack_accent = 0.0;
    }

    /// Handles MIDI `note_on(note, velocity)` with automatic legato vs fresh bow-stroke detection.
    pub fn note_on(&mut self, note: u8, velocity: f64) {
        let vel = velocity.clamp(0.05, 1.0);
        let new_str = usize::from(note >= OUTER_STRING_MIDI_SPLIT);
        let is_legato = self.held_note.is_some()
            || (self.time_since_release_s < 0.048 && new_str == self.active_string);
        let is_string_cross = new_str != self.active_string;

        self.held_note = Some(note);
        self.last_note = note;
        self.note_velocity = vel;
        self.active_string = new_str;
        self.time_since_attack_s = 0.0;
        self.target_midi_pitch[new_str] = f64::from(note) + self.pitch_bend_semi;
        // Release unbowed partner string back toward open D4/A4 sympathetic tuning.
        self.target_midi_pitch[1 - new_str] = if new_str == 0 { 69.0 } else { 62.0 };

        if !is_legato || is_string_cross {
            // Only snap stopped pitch instantly when the string has decayed to rest; otherwise
            // smooth fretless finger placement avoids modal frequency-step click spikes.
            if self.time_since_release_s > 0.30 || is_string_cross {
                self.curr_midi_pitch[new_str] = self.target_midi_pitch[new_str];
            }
            if self.time_since_release_s >= 0.048 {
                self.bow_dir = -self.bow_dir;
            }
            self.attack_accent = vel.powf(1.5);
        } else {
            // Smooth fretless legato on same string: gentle velocity articulation without booming.
            self.attack_accent = 0.25 * vel.powf(1.5);
        }
    }

    /// Handles MIDI `note_off(note)`.
    pub fn note_off(&mut self, note: u8) {
        if self.held_note == Some(note) {
            self.held_note = None;
            self.time_since_release_s = 0.0;
        }
    }

    /// Returns whether any MIDI note is currently held.
    #[inline]
    pub fn is_held(&self) -> bool {
        self.held_note.is_some()
    }

    /// Sets continuous pitch bend in semitones (`±2` default RPN range).
    pub fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            if let Some(n) = self.held_note {
                self.target_midi_pitch[self.active_string] = f64::from(n) + self.pitch_bend_semi;
            }
        }
    }

    /// Sets continuous MIDI CC11 bow expression in `[0.0, 1.0]`.
    pub fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    /// Sets sustain/resonance pedal in `[0.0, 1.0]`.
    pub fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
        }
    }

    /// Advances the gesture state by one sample `dt` (100% block-size invariant!).
    pub fn step(
        &mut self,
        spec: &ErhuPhysicalSpec,
        char_impedances: [f64; 2],
        friction_macro: f64,
        lossless: bool,
    ) -> BowGestureFrame {
        let dt = self.dt;
        let is_sounding = self.held_note.is_some();
        if is_sounding {
            self.time_since_attack_s += dt;
        } else {
            self.time_since_release_s += dt;
        }

        // Fast continuous fretless pitch tracking (2.0 ms for crisp *Jianghe Shui* weeping slides & vibrato).
        let pitch_alpha = 1.0 - (-dt / 0.0020).exp();
        for s in 0..2 {
            self.curr_midi_pitch[s] +=
                pitch_alpha * (self.target_midi_pitch[s] - self.curr_midi_pitch[s]);
        }
        let pitch_ratios = [
            midi_to_hz_f64(self.curr_midi_pitch[0]) / D4_HZ,
            midi_to_hz_f64(self.curr_midi_pitch[1]) / A4_HZ,
        ];

        // In lossless audit mode, immediately zero bow when released/expression==0 so G2 conserves!
        if lossless && (!is_sounding || self.expression <= 1e-6) {
            self.signed_fn_curr = 0.0;
            self.bow_vel_mag = 0.0;
            self.bow_vel_signed = 0.0;
            return BowGestureFrame {
                active_string: self.active_string,
                bow_vel_m_s: 0.0,
                bow_force_n: 0.0,
                pitch_ratios,
            };
        }

        // Decay crisp attack accent over ~32 ms and compute Schelleng (1973) targets.
        self.attack_accent *= (-dt / 0.032).exp();
        let (target_vb, signed_fn_target) =
            self.compute_schelleng_targets(spec, char_impedances, friction_macro, is_sounding);

        // Responsive expressive bow engagement (~8 ms pressure, ~8 ms velocity) tracks Jianghe Shui cleanly.
        let tau_fn = if signed_fn_target.abs() > self.signed_fn_curr.abs() {
            0.010
        } else {
            0.007
        };
        let tau_vb = if target_vb > self.bow_vel_mag {
            0.040
        } else {
            0.008
        };
        self.signed_fn_curr +=
            (1.0 - (-dt / tau_fn).exp()) * (signed_fn_target - self.signed_fn_curr);
        self.bow_vel_mag += (1.0 - (-dt / tau_vb).exp()) * (target_vb - self.bow_vel_mag);

        let target_v_signed = self.bow_dir * self.bow_vel_mag;
        self.bow_vel_signed +=
            (1.0 - (-dt / 0.008).exp()) * (target_v_signed - self.bow_vel_signed);

        // Signed F_N selects which string the captive horsehair presses against.
        let curr_str = if self.signed_fn_curr >= 0.0 { 0 } else { 1 };
        let mut fn_out = self.signed_fn_curr.abs();
        if fn_out < 0.035 && !is_sounding {
            fn_out = 0.0;
        }

        BowGestureFrame {
            active_string: curr_str,
            bow_vel_m_s: self.bow_vel_signed,
            bow_force_n: fn_out,
            pitch_ratios,
        }
    }

    /// Computes exact Schelleng (1973) bow-velocity and signed normal-force targets.
    fn compute_schelleng_targets(
        &self,
        spec: &ErhuPhysicalSpec,
        char_impedances: [f64; 2],
        friction_macro: f64,
        is_sounding: bool,
    ) -> (f64, f64) {
        let expr_curve = self.expression.clamp(0.0, 1.0).powf(1.54);
        let vel_curve = 0.22 + 1.12 * self.note_velocity.powf(1.38);
        let open_midi = if self.active_string == 0 { 62.0 } else { 69.0 };
        let ratio = 2.0_f64
            .powf(((self.curr_midi_pitch[self.active_string] - open_midi) / 12.0).clamp(0.0, 2.0));
        // Natural bow-speed compensation for outer A4 string (lower Z0) and high stopped positions.
        let register_bow_boost =
            (if self.active_string == 1 { 1.14 } else { 1.0 }) * ratio.powf(0.24);
        let target_vb = if is_sounding {
            (spec.bow_vel_scale
                * register_bow_boost
                * expr_curve
                * vel_curve
                * (1.0 + 0.02 * self.attack_accent))
                .min(0.78)
        } else {
            0.0
        };
        let z0 = char_impedances[self.active_string];
        let mu_diff = (spec.bow_mu_s - spec.bow_mu_d).max(0.2);
        let beta_eff = (spec.bow_beta * ratio).clamp(0.045, 0.24);
        let f_max = 2.0 * z0 * (target_vb + 0.03) / (beta_eff * mu_diff);
        let fn_mag_target = if is_sounding && target_vb > 1e-4 {
            let eta = (spec.bow_force_per_vel * friction_macro).clamp(0.16, 0.50);
            (eta * f_max).clamp(0.08, 1.35)
        } else {
            0.0
        };
        let sign_target = if self.active_string == 0 { 1.0 } else { -1.0 };
        (target_vb, sign_target * fn_mag_target)
    }
}

#[inline]
fn midi_to_hz_f64(midi: f64) -> f64 {
    440.0 * 2.0_f64.powf((midi - 69.0) / 12.0)
}
