//! 5-octave concert rosewood marimba (`Marimba`, `C2-C7`) built strictly on `amphion-core::phs`.
//!
//! # Information Hiding & Contract
//! - **Hides**: 16-voice polyphonic free-ringing rosewood bar allocation, exact
//!   arch-undercut `1:4:10` Timoshenko/Euler-Bernoulli eigenmodes, soft yarn
//!   Hunt-Crossley contact, bidirectional Dirac-coupled quarter-wave resonator
//!   tubes, and orthogonal `Fwht16` recital-hall FDN coupling.
//! - **Contract**: Implements [`Instrument`] with zero audio-thread allocations,
//!   `< 1e-11` lossless Hamiltonian conservation, `<= 1e-11` per-step dissipative
//!   monotonicity, `< 1 cent` pitch accuracy, and bounded passive SI calibration.

/// Arch-undercut rosewood bar eigenmodes and quarter-wave resonator tube sizing.
pub mod bar_modes;
/// Passive SI parameters and calibration bounds for [`Marimba`].
pub mod params;
mod voice;

pub use bar_modes::{
    BarNoteDesign, MARIMBA_FDN_CHANNELS, MARIMBA_MODES_PER_BAR, MARIMBA_VOICES, midi_note_to_hz,
};
pub use params::{MARIMBA_PARAM_COUNT, MARIMBA_PARAM_SPECS, MarimbaParams};

use super::{apply_calibration_preset, load_marimba_calibrated_preset};
use crate::MacroParams;
use crate::instruments::{BodyGpuSpec, Instrument, PhysicalParamBound};
use crate::phs::{
    EnergyLedger, FdnMixerKind, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use bar_modes::build_marimba_hall_fdn;
use voice::MarimbaVoice;

const IDENTITY_FDN_MODES: [usize; MARIMBA_FDN_CHANNELS] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// 5-octave concert rosewood marimba with Dirac-coupled quarter-wave resonator tubes.
#[derive(Clone, Debug)]
pub struct Marimba {
    sample_rate_hz: f64,
    dt: f64,
    params: MarimbaParams,
    voices: Box<[MarimbaVoice]>,
    fdn: UnitaryFdnBank,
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
        let mut voices = Vec::with_capacity(MARIMBA_VOICES);
        for _ in 0..MARIMBA_VOICES {
            voices.push(MarimbaVoice::new(sample_rate_hz, &params)?);
        }
        let fdn = build_marimba_hall_fdn(params.hall_rt60_s, sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            voices: voices.into_boxed_slice(),
            fdn,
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

    fn effective_fdn_angle(&self) -> f64 {
        let couple = 0.25 + 1.50 * self.macros.body_coupling;
        (self.params.fdn_coupling_rad * couple * (48_000.0 / self.sample_rate_hz).sqrt())
            .clamp(0.0, 0.22)
    }

    fn update_active_fdn_ports(&mut self) {
        let angle = self.effective_fdn_angle();
        for (ch, v) in self.voices.iter().enumerate() {
            self.fdn
                .set_port_angle(ch, if v.active { angle } else { 0.0 });
        }
    }

    fn pick_voice_slot(&self, note: u8) -> usize {
        if let Some((idx, _)) = self.voices.iter().enumerate().find(|(_, v)| !v.active) {
            return idx;
        }
        // Prefer stealing an already-decaying older voice on the same note, else quietest voice.
        if let Some((idx, _)) = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.note == note)
            .max_by_key(|(_, v)| v.age_frames)
        {
            return idx;
        }
        self.voices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_energy_j().total_cmp(&b.total_energy_j()))
            .map_or(0, |(idx, _)| idx)
    }

    fn step_frame_f64(&mut self) -> (f64, f64) {
        let (mut out_l, mut out_r) = (0.0_f64, 0.0_f64);
        let mut bus_p = [0.0_f64; MARIMBA_FDN_CHANNELS];
        let dt = self.dt;
        for (idx, v) in self.voices.iter_mut().enumerate() {
            if v.active {
                let (vl, vr) = v.step(dt);
                out_l += vl;
                out_r += vr;
                if v.active {
                    bus_p[idx] = v.bar.p[0];
                } else {
                    self.fdn.set_port_angle(idx, 0.0);
                }
            }
        }

        // Exact orthogonal Givens coupling between active bar fundamentals and recital-hall FDN!
        let (fdn_l, fdn_r) = self
            .fdn
            .step_coupled_modal(&mut bus_p, &IDENTITY_FDN_MODES);
        for (idx, v) in self.voices.iter_mut().enumerate() {
            if v.active {
                v.bar.p[0] = bus_p[idx];
            }
        }

        let wet = 0.08 + 0.42 * self.macros.body_mic_distance;
        let dry = 1.0 - 0.12 * self.macros.body_mic_distance;
        (dry * out_l + wet * fdn_l, dry * out_r + wet * fdn_r)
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
        self.fdn.prepare(sample_rate_hz)?;
        self.update_active_fdn_ports();
        Ok(())
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            v.reset();
        }
        self.fdn.reset();
        for ch in 0..MARIMBA_FDN_CHANNELS {
            self.fdn.set_port_angle(ch, 0.0);
        }
        self.last_dissipated_j = 0.0;
        self.strike_counter = 0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        let clamped_note = note.clamp(24, 108);
        let slot = self.pick_voice_slot(clamped_note);
        // Deterministic 4-mallet hand alternation micro-variation eliminates mechanical repetition.
        const POS_ALT: [f64; 6] = [0.0, -0.042, 0.036, -0.024, 0.046, -0.018];
        const HARD_ALT: [f64; 6] = [1.0, 0.96, 1.04, 0.97, 1.03, 0.98];
        let alt_idx = (self.strike_counter as usize) % POS_ALT.len();
        self.strike_counter = self.strike_counter.wrapping_add(1);

        let strike_pos =
            (0.44 + 0.34 * (self.macros.exciter_position - 0.5) + POS_ALT[alt_idx]).clamp(0.14, 0.86);
        let decay_scale = (0.45 + 1.10 * self.macros.resonator_decay_time)
            * (1.0 + 0.20 * self.pedal);
        let bright_scale = 0.50 + 1.00 * self.macros.resonator_brightness;
        let stereo_width = 0.20 + 0.45 * self.macros.resonator_detune_stereo;
        let hardness = (0.45 + 1.10 * self.macros.exciter_hardness) * HARD_ALT[alt_idx];
        let friction = 0.60 + 0.80 * self.macros.exciter_friction;
        let size_ratio = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.20);
        let pitch_ratio = size_ratio * 2.0_f64.powf(self.pitch_bend_semi / 12.0);

        self.voices[slot].strike_note(
            clamped_note,
            velocity,
            &self.params,
            self.sample_rate_hz,
            pitch_ratio,
            strike_pos,
            self.macros.resonator_inharmonicity,
            decay_scale,
            bright_scale,
            stereo_width,
            hardness,
            friction,
        );
        self.fdn.set_port_angle(slot, self.effective_fdn_angle());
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
            self.update_active_fdn_ports();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let frames = out_left.len().min(out_right.len());
        for i in 0..frames {
            let (l, r) = self.step_frame_f64();
            out_left[i] = l as f32;
            out_right[i] = r as f32;
        }
        self.last_dissipated_j = 0.0;
        self.strike_counter = 0;
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for v in self.voices.iter_mut() {
            v.set_lossless_audit(enabled);
        }
        self.fdn.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let (mut linear_j, mut nonlinear_j) = (0.0_f64, 0.0_f64);
        for v in self.voices.iter() {
            let (vl, vnl) = v.energy_split_j();
            linear_j += vl;
            nonlinear_j += vnl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: self.fdn.hamiltonian_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: 0.0,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.fdn.usage_counters();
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
        let mut fdn = build_marimba_hall_fdn(self.params.hall_rt60_s, self.sample_rate_hz)?;
        fdn.set_lossless_audit(self.lossless_audit);
        self.fdn = fdn;
        self.update_active_fdn_ports();
        Ok(())
    }
}

fn validate_sr(sr: f64) -> Result<(), &'static str> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    Ok(())
}
