//! 5-octave concert rosewood marimba (`Marimba`, `C2-C7`) built strictly on
//! `amphion-core::phs` via the shared Layer 2.5 [`super::free_bar`] idiophone chassis.
//!
//! # Information Hiding & Contract
//! - **Hides**: 64-voice per-key/polyphonic free-ringing rosewood bar pool with
//!   physical re-strike on already-vibrating bars (zero hard reset clicks), exact
//!   arch-undercut `1:4:10` Euler-Bernoulli eigenmodes (`W_2(0.5) == 0`), dual-layer
//!   SI yarn+core [`crate::phs::MalletContactSav`], bidirectional Dirac-coupled
//!   quarter-wave [`crate::phs::HelmholtzCavityPort`] resonator tubes, and close-mic
//!   studio [`crate::phs::SubspaceFdnCoupler`] (`Fwht16`) with true dry `room_mix == 0.0`.
//! - **Contract**: Implements [`Instrument`] with zero audio-thread allocations,
//!   `< 1e-11` lossless Hamiltonian conservation, `<= 1e-11` per-step dissipative
//!   monotonicity, genuine analytical `EnergyLedger` dissipation (zero back-solving),
//!   `< 1 cent` concert pitch accuracy, and bounded SI calibration.

/// Arch-undercut rosewood bar eigenmodes and quarter-wave resonator tube sizing.
pub mod bar_modes;
/// Passive SI parameters and calibration bounds for [`Marimba`].
pub mod params;

pub use bar_modes::{
    BarNoteDesign, MARIMBA_FDN_CHANNELS, MARIMBA_MODES_PER_BAR, MARIMBA_VOICES, midi_note_to_hz,
};
pub use params::{MARIMBA_PARAM_COUNT, MARIMBA_PARAM_SPECS, MarimbaParams};

use super::free_bar::{FreeBarRoomBus, FreeBarVoice};
use super::{apply_calibration_preset, load_marimba_calibrated_preset};
use crate::MacroParams;
use crate::instruments::{BodyGpuSpec, Instrument, PhysicalParamBound};
use crate::phs::{EnergyLedger, FdnMixerKind, PrimitiveUsageCounters};
use bar_modes::{
    STUDIO_FDN_RAD_PA_PER_SQRT_J, build_mallet_strike, build_marimba_studio_room, design_bar_note,
};

/// 5-octave concert rosewood marimba with Dirac-coupled quarter-wave resonator tubes.
#[derive(Clone, Debug)]
pub struct Marimba {
    sample_rate_hz: f64,
    dt: f64,
    params: MarimbaParams,
    voices: Box<[FreeBarVoice<MARIMBA_MODES_PER_BAR>]>,
    room: FreeBarRoomBus,
    macros: MacroParams,
    pitch_bend_semi: f64,
    pedal: f64,
    expression: f64,
    lossless_audit: bool,
    last_dissipated_j: f64,
    strike_counter: u64,
}

impl Marimba {
    /// Constructs a calibrated 5-octave concert [`Marimba`] at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        let mut marimba = Self::from_params(sample_rate_hz, MarimbaParams::default())?;
        if let Ok(preset) = load_marimba_calibrated_preset() {
            let _ = apply_calibration_preset(&mut marimba, &preset);
        }
        Ok(marimba)
    }

    /// Constructs a [`Marimba`] directly from explicit passive SI [`MarimbaParams`].
    pub fn from_params(sample_rate_hz: f64, params: MarimbaParams) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        let init_design = design_bar_note(48, &params, 0.5 - params.strike_offset_ratio, 0.5, 1.0, 1.0, 0.7);
        let init_strike = build_mallet_strike(0.75, 1.0, &params, 1.0, 1.0);
        let mut voices = Vec::with_capacity(MARIMBA_VOICES);
        for _ in 0..MARIMBA_VOICES {
            voices.push(FreeBarVoice::new(sample_rate_hz, init_design, init_strike)?);
        }
        let room = build_marimba_studio_room(&params, sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            voices: voices.into_boxed_slice(),
            room,
            macros: MacroParams::default(),
            pitch_bend_semi: 0.0,
            pedal: 0.0,
            expression: 1.0,
            lossless_audit: false,
            last_dissipated_j: 0.0,
            strike_counter: 0,
        })
    }

    /// Returns current passive SI parameters.
    #[inline]
    pub fn params(&self) -> MarimbaParams {
        self.params
    }

    /// Sets live close-mic studio room mix (`0.0` = true dry decoupling with zero reverb leak,
    /// `1.0` = calibrated studio presence default).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.room.set_room_mix(room_mix);
    }

    /// Returns current live room mix.
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.room.room_mix()
    }

    /// Returns the total monotonic strike counter (used for deterministic 4-mallet alternation).
    #[inline]
    pub fn strike_counter(&self) -> u64 {
        self.strike_counter
    }

    fn effective_room_mix(&self) -> f64 {
        // Default `body_mic_distance == 0.5` -> `room_mix == 1.0` (calibrated studio presence);
        // `body_mic_distance == 0.0` -> `room_mix == 0.0` (strict zero-reverb true dry!).
        2.0 * self.macros.body_mic_distance
    }

    fn sync_room_acoustics(&mut self) {
        let couple = 0.25 + 1.50 * self.macros.body_coupling;
        let bar_angle = (self.params.room_fdn_coupling_rad * couple).clamp(0.0, 0.25);
        let wet_scale = self.params.room_fdn_wet_gain * STUDIO_FDN_RAD_PA_PER_SQRT_J;
        self.room.update_acoustics(
            bar_angle,
            0.75,
            self.params.room_fdn_rt60_s,
            self.params.room_fdn_lp_hz,
            wet_scale,
        );
        self.room.set_room_mix(self.effective_room_mix());
    }

    /// Selects a voice slot for `note`, returning `(slot_index, preserve_bar_state)`.
    ///
    /// Physical marimba invariant: an already-active voice on `note` is ALWAYS re-struck
    /// in place (`preserve_bar_state = true`) so the vibrating rosewood bar and resonator
    /// tube never suffer a discontinuous reset click.
    fn pick_voice_slot(&self, note: u8) -> (usize, bool) {
        if let Some((idx, _)) = self
            .voices
            .iter()
            .enumerate()
            .find(|(_, v)| v.active && v.note == note)
        {
            return (idx, true);
        }
        if let Some((idx, _)) = self.voices.iter().enumerate().find(|(_, v)| !v.active) {
            return (idx, false);
        }
        let quietest = self
            .voices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_energy_j().total_cmp(&b.total_energy_j()))
            .map_or(0, |(idx, _)| idx);
        (quietest, false)
    }

    fn step_frame_f64(&mut self) -> (f64, f64, f64) {
        let (mut out_l, mut out_r) = (0.0_f64, 0.0_f64);
        let mut frame_diss_j = 0.0_f64;
        let dt = self.dt;
        for (idx, v) in self.voices.iter_mut().enumerate() {
            if v.active {
                let step = v.step(dt);
                out_l += step.out_l;
                out_r += step.out_r;
                frame_diss_j += step.dissipated_j;
                if v.active {
                    self.room.couple_voice(idx, v);
                }
            }
        }
        let ((fdn_l, fdn_r), fdn_diss_j) = self.room.step();
        if !self.lossless_audit {
            frame_diss_j += fdn_diss_j;
        }
        // Output scale converts SI Pascals (~0.1..5 Pa at close studio mic) to nominal studio dBFS.
        const STUDIO_MIC_GAIN: f64 = 0.14;
        (
            STUDIO_MIC_GAIN * (out_l + fdn_l),
            STUDIO_MIC_GAIN * (out_r + fdn_r),
            frame_diss_j,
        )
    }
}

impl Instrument for Marimba {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        validate_sr(sample_rate_hz)?;
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        for v in self.voices.iter_mut() {
            v.prepare(sample_rate_hz)?;
        }
        self.room.prepare(sample_rate_hz)?;
        self.sync_room_acoustics();
        Ok(())
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            v.reset();
        }
        self.room.reset();
        self.last_dissipated_j = 0.0;
        self.strike_counter = 0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        let clamped_note = note.clamp(24, 108);
        let (slot, preserve_bar_state) = self.pick_voice_slot(clamped_note);

        // Deterministic 4-mallet hand alternation: alternates symmetrically across the bar center
        // (`0.5 ± offset`) with prime-length (7) micro-jitter (~±1 mm) so rhythmic 2/4/8/16-note
        // subdivisions never alias onto one hand or systematically cancel antisymmetric W_2(0.5).
        const SIDE_SIGN: [f64; 2] = [-1.0, 1.0];
        const OFF_JITTER: [f64; 7] = [0.0, 0.0025, -0.0020, 0.0015, -0.0025, 0.0020, -0.0015];
        const HARD_ALT: [f64; 7] = [1.0, 0.985, 1.015, 0.99, 1.01, 0.995, 1.005];
        let side = SIDE_SIGN[(self.strike_counter as usize) % SIDE_SIGN.len()];
        let alt_idx = (self.strike_counter as usize) % OFF_JITTER.len();
        self.strike_counter = self.strike_counter.wrapping_add(1);

        let signed_offset =
            side * (self.params.strike_offset_ratio + OFF_JITTER[alt_idx]).max(0.0);
        let strike_pos = (0.5 + signed_offset + 0.34 * (self.macros.exciter_position - 0.5))
            .clamp(0.10, 0.90);
        let decay_scale = (0.45 + 1.10 * self.macros.resonator_decay_time)
            * (1.0 + 0.20 * self.pedal);
        let bright_scale = 0.50 + 1.00 * self.macros.resonator_brightness;
        let stereo_width = 0.20 + 0.45 * self.macros.resonator_detune_stereo;
        let hardness = (0.45 + 1.10 * self.macros.exciter_hardness) * HARD_ALT[alt_idx];
        let friction = 0.60 + 0.80 * self.macros.exciter_friction;
        let size_ratio = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.20);
        let pitch_ratio = size_ratio * 2.0_f64.powf(self.pitch_bend_semi / 12.0);

        let design = design_bar_note(
            clamped_note,
            &self.params,
            strike_pos,
            self.macros.resonator_inharmonicity,
            decay_scale,
            bright_scale,
            stereo_width,
        );
        let strike = build_mallet_strike(
            velocity,
            self.expression,
            &self.params,
            hardness,
            friction,
        );
        self.voices[slot].strike(
            clamped_note,
            design,
            strike,
            self.sample_rate_hz,
            pitch_ratio,
            preserve_bar_state,
        );
    }

    fn note_off(&mut self, _note: u8) {}

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
        }
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            let size_ratio = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.20);
            let ratio = size_ratio * 2.0_f64.powf(self.pitch_bend_semi / 12.0);
            for v in self.voices.iter_mut() {
                if v.active {
                    v.bar.set_pitch_ratio(ratio);
                }
            }
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        let san = params.sanitized();
        if san != self.macros {
            self.macros = san;
            self.sync_room_acoustics();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let frames = out_left.len().min(out_right.len());
        let mut block_diss_j = 0.0_f64;
        for i in 0..frames {
            let (l, r, d) = self.step_frame_f64();
            out_left[i] = l as f32;
            out_right[i] = r as f32;
            block_diss_j += d;
        }
        self.last_dissipated_j = block_diss_j;
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for v in self.voices.iter_mut() {
            v.set_lossless_audit(enabled);
        }
        self.room.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let (mut linear_j, mut nonlinear_j) = (self.room.bus_energy_j(), 0.0_f64);
        for v in self.voices.iter() {
            let (vl, vnl) = v.energy_split_j();
            linear_j += vl;
            nonlinear_j += vnl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: self.room.wave_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: 0.0,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.room.usage_counters();
        for v in self.voices.iter() {
            total.merge(v.usage_counters());
        }
        total
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        Some(BodyGpuSpec {
            core_modes: 0,
            upper_modes: (MARIMBA_VOICES * MARIMBA_MODES_PER_BAR) as u32,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        })
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &MARIMBA_PARAM_SPECS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_to_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = MarimbaParams::from_slice(theta)?;
        self.sync_room_acoustics();
        Ok(())
    }
}

fn validate_sr(sr: f64) -> Result<(), &'static str> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    Ok(())
}
