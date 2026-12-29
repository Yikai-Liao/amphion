//! Universal Lightweight `PhysicalCalibrator` (zero heavy neural networks).
//!
//! # Information Hiding & Contract
//! - **Hides**: `std::thread::scope` multi-core parallel population evaluation reusing one
//!   instrument per worker thread, Hansen `(\mu/\mu_w, \lambda)`-CMA-ES in bounded unit
//!   coordinates, and optional pattern-search coordinate polish.
//! - **Contract**: Operates on ANY [`Instrument`] via its dynamic `&[PhysicalParamBound]`
//!   (arbitrary model-driven dimension `D` — zero fixed cap!), guarantees every evaluated
//!   and exported parameter stays strictly inside passive physical bounds, and outputs a
//!   JSON-serializable [`PhysicalCalibrationPreset`].
//! - **Failure**: Returns `Err(String)` if target audio is empty or instrument exposes zero
//!   calibratable physical parameter bounds.

use super::cma_es::{CmaEs, CmaEsConfig};
use super::objective::{TargetFeatures, si_to_unit, unit_to_si};
use crate::io::{AudioBuffer, MidiEvent, load_wav, parse_midi_events, render_instrument_events};
use amphion_core::MacroParams;
use amphion_core::instruments::{Instrument, PhysicalCalibrationPreset, PhysicalParamBound};
use amphion_core::phs::{EnergyLedger, PrimitiveUsageCounters};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

/// Target reference WAV + MIDI score pair for physical parameter calibration.
#[derive(Clone, Debug)]
pub struct CalibrationTarget {
    /// Reference target audio waveform.
    pub audio: AudioBuffer,
    /// Aligned MIDI events driving the instrument during synthesis.
    pub events: Vec<MidiEvent>,
}

impl CalibrationTarget {
    /// Constructs a target directly from an in-memory [`AudioBuffer`] and [`MidiEvent`] slice.
    pub fn from_audio_and_events(audio: AudioBuffer, events: Vec<MidiEvent>) -> Self {
        Self { audio, events }
    }

    /// Loads a target WAV and MIDI score from disk.
    pub fn from_wav_and_midi(wav_path: &Path, midi_path: &Path) -> Result<Self, String> {
        let audio = load_wav(wav_path)?;
        let events = parse_midi_events(midi_path)?;
        Ok(Self { audio, events })
    }
}

/// Hyperparameters for [`PhysicalCalibrator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationConfig {
    /// Number of CMA-ES generations (default `24`).
    pub generations: usize,
    /// Population size `lambda` (`0` selects Hansen default `max(8, 4 + floor(3*ln(D)))`).
    pub population_size: usize,
    /// Initial CMA-ES step size in normalized `[0, 1]^D` coordinates (default `0.28`).
    pub initial_sigma: f64,
    /// Deterministic RNG seed (default `2026_1225`).
    pub seed: u64,
    /// Optional shrinking-step coordinate polish rounds after CMA-ES (default `2`).
    pub polish_rounds: usize,
    /// Initial coordinate polish step in normalized `[0, 1]` units (default `0.04`).
    pub polish_step0: f64,
    /// Render block size used during candidate synthesis (default `128`).
    pub block_size: usize,
    /// Maximum worker threads (`0` auto-detects CPU core count).
    pub max_threads: usize,
    /// Weight on 24-band ERB active MAE (dB).
    pub weight_erb: f64,
    /// Weight on 10-band octave Welch MAE (dB).
    pub weight_octave10: f64,
    /// Weight on fine-resolution 2048-pt STFT log-magnitude MAE (dB).
    pub weight_stft: f64,
    /// Weight on 10 ms RMS attack/decay envelope MAE (dB).
    pub weight_envelope: f64,
    /// Weight on overlapping worst-1s window STFT spike penalty (`audit_instrument.py` v2).
    #[serde(default = "default_weight_worst_1s_stft")]
    pub weight_worst_1s_stft: f64,
    /// Weight on 100–2500 Hz 1/12-octave narrowband comb smoothness penalty (`audit_instrument.py` v2).
    #[serde(default = "default_weight_narrowband_comb")]
    pub weight_narrowband_comb: f64,
    /// Weight on dynamic range (P95–P10) and RMS envelope correlation penalty (`audit_instrument.py` v2).
    #[serde(default = "default_weight_dynamics_corr")]
    pub weight_dynamics_corr: f64,
    /// Weight on upper-third vs lower-two-thirds pitch-register balance penalty (`audit_instrument.py` v2).
    #[serde(default = "default_weight_register_balance")]
    pub weight_register_balance: f64,
    /// Weight on aligned `0..60 ms` onset attack-window HF/percussive transient loss (`audit_instrument.py` v3).
    #[serde(default = "default_weight_attack_transient")]
    pub weight_attack_transient: f64,
    /// Weight on aligned `0..60 ms` `f/f0` overtone-ratio (`2..=10`) partial chime loss (`audit_instrument.py` v3).
    #[serde(default = "default_weight_overtone_chime")]
    pub weight_overtone_chime: f64,
}

const fn default_weight_worst_1s_stft() -> f64 {
    0.45
}
const fn default_weight_narrowband_comb() -> f64 {
    0.55
}
const fn default_weight_dynamics_corr() -> f64 {
    0.50
}
const fn default_weight_register_balance() -> f64 {
    0.40
}
const fn default_weight_attack_transient() -> f64 {
    0.70
}
const fn default_weight_overtone_chime() -> f64 {
    0.55
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            generations: 24,
            population_size: 0,
            initial_sigma: 0.28,
            seed: 2026_1225,
            polish_rounds: 2,
            polish_step0: 0.04,
            block_size: 128,
            max_threads: 0,
            weight_erb: 1.0,
            weight_octave10: 0.6,
            weight_stft: 0.8,
            weight_envelope: 0.9,
            weight_worst_1s_stft: default_weight_worst_1s_stft(),
            weight_narrowband_comb: default_weight_narrowband_comb(),
            weight_dynamics_corr: default_weight_dynamics_corr(),
            weight_register_balance: default_weight_register_balance(),
            weight_attack_transient: default_weight_attack_transient(),
            weight_overtone_chime: default_weight_overtone_chime(),
        }
    }
}

/// Output summary and JSON-ready [`PhysicalCalibrationPreset`] emitted by [`PhysicalCalibrator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationResult {
    /// Compact JSON-serializable calibrated physical preset strictly inside passive bounds.
    pub preset: PhysicalCalibrationPreset,
    /// Loss before optimization at the instrument's initial physical parameters.
    pub initial_loss: f64,
    /// Best objective loss achieved across CMA-ES and coordinate polish.
    pub final_loss: f64,
    /// Total candidate forward renders evaluated.
    pub evaluations: usize,
    /// Wall-clock optimization time in seconds.
    pub wall_time_s: f64,
    /// Best loss recorded after each CMA-ES generation.
    pub loss_history: Vec<f64>,
    /// Initial SI parameter vector before calibration.
    pub initial_params: Vec<f64>,
    /// Best calibrated SI parameter vector.
    pub best_params: Vec<f64>,
}

impl CalibrationResult {
    /// Serializes [`Self::preset`] as pretty UTF-8 JSON.
    pub fn preset_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(&self.preset)
            .map_err(|e| format!("failed to serialize PhysicalCalibrationPreset: {e}"))
    }

    /// Writes [`Self::preset`] to `path` as pretty UTF-8 JSON.
    pub fn save_preset_json(&self, path: &Path) -> Result<(), String> {
        let json = self.preset_json_pretty()?;
        fs::write(path, json).map_err(|e| format!("failed to write '{}': {e}", path.display()))
    }
}

/// Universal lightweight physical calibrator (CMA-ES + optional coordinate polish, multi-core).
#[derive(Clone, Debug)]
pub struct PhysicalCalibrator {
    config: CalibrationConfig,
}

impl PhysicalCalibrator {
    /// Creates a new calibrator with `config`.
    pub fn new(config: CalibrationConfig) -> Self {
        Self { config }
    }

    /// Calibrates any concrete [`Instrument`] factory against `target` using multi-core CMA-ES.
    pub fn calibrate<I, F>(
        &self,
        instrument_name: &str,
        make_instrument: F,
        target: &CalibrationTarget,
    ) -> Result<CalibrationResult, String>
    where
        I: Instrument,
        F: Fn() -> I + Sync,
    {
        if target.audio.is_empty() {
            return Err("calibration target audio is empty".into());
        }
        let t0 = Instant::now();
        let mut probe = make_instrument();
        let specs = probe.physical_param_specs().to_vec();
        if specs.is_empty() {
            return Err(format!(
                "instrument '{instrument_name}' exposes zero calibratable physical parameters"
            ));
        }
        let dim = specs.len();
        let mut init_si = vec![0.0_f64; dim];
        probe.get_physical_params(&mut init_si);
        for (val, spec) in init_si.iter_mut().zip(&specs) {
            *val = spec.sanitize(*val);
        }
        let init_u = si_to_unit(&init_si, &specs);
        let features = TargetFeatures::extract(&target.audio, &target.events);
        let initial_loss = self.eval_one(&mut probe, &init_si, target, &features);

        let (best_u, best_loss, evaluations, loss_history) = self.run_optimization(
            &make_instrument,
            &specs,
            &init_u,
            initial_loss,
            target,
            &features,
        )?;
        let best_si = unit_to_si(&best_u, &specs);
        let params: Vec<(String, f64)> = specs
            .iter()
            .zip(&best_si)
            .map(|(s, &v)| (s.name.to_string(), s.sanitize(v)))
            .collect();
        Ok(CalibrationResult {
            preset: PhysicalCalibrationPreset {
                instrument: instrument_name.to_string(),
                params,
                calibration_provenance: None,
            },
            initial_loss,
            final_loss: best_loss,
            evaluations,
            wall_time_s: t0.elapsed().as_secs_f64(),
            loss_history,
            initial_params: init_si,
            best_params: best_si,
        })
    }

    fn run_optimization<I, F>(
        &self,
        make_instrument: &F,
        specs: &[PhysicalParamBound],
        init_u: &[f64],
        initial_loss: f64,
        target: &CalibrationTarget,
        features: &TargetFeatures,
    ) -> Result<(Vec<f64>, f64, usize, Vec<f64>), String>
    where
        I: Instrument,
        F: Fn() -> I + Sync,
    {
        let dim = specs.len();
        let pop_size = if self.config.population_size >= 4 {
            self.config.population_size
        } else {
            (4.0 + (3.0 * (dim.max(2) as f64).ln()).floor()).max(8.0) as usize
        };
        let mut cma_cfg = CmaEsConfig::unit_box(dim, self.config.initial_sigma, self.config.seed);
        cma_cfg.lambda = pop_size;
        let mut cma = CmaEs::new(cma_cfg, init_u).map_err(str::to_string)?;

        let mut best_u = init_u.to_vec();
        let mut best_loss = initial_loss;
        let mut evaluations = 1_usize;
        let mut loss_history = Vec::with_capacity(self.config.generations + 1);
        loss_history.push(best_loss);

        let n_threads = self.resolve_threads(cma.lambda());
        for _gen in 0..self.config.generations {
            let pop = cma.ask();
            let losses =
                self.eval_population(make_instrument, specs, &pop, target, features, n_threads);
            evaluations += pop.len();
            for (cand_u, &loss) in pop.iter().zip(&losses) {
                if loss < best_loss {
                    best_loss = loss;
                    best_u = cand_u.clone();
                }
            }
            cma.tell(&pop, &losses);
            loss_history.push(best_loss);
        }

        if self.config.polish_rounds > 0 {
            evaluations += self.coordinate_polish(
                make_instrument,
                specs,
                &mut best_u,
                &mut best_loss,
                target,
                features,
                n_threads,
            );
        }
        Ok((best_u, best_loss, evaluations, loss_history))
    }

    /// Convenience wrapper calibrating a trait-object `Box<dyn Instrument>` factory.
    pub fn calibrate_boxed<F>(
        &self,
        instrument_name: &str,
        make_instrument: F,
        target: &CalibrationTarget,
    ) -> Result<CalibrationResult, String>
    where
        F: Fn() -> Box<dyn Instrument> + Sync,
    {
        self.calibrate(
            instrument_name,
            || BoxedInstrument(make_instrument()),
            target,
        )
    }

    fn resolve_threads(&self, work_items: usize) -> usize {
        let hw = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let cap = if self.config.max_threads == 0 {
            hw
        } else {
            self.config.max_threads
        };
        cap.clamp(1, work_items.max(1))
    }

    fn eval_population<I, F>(
        &self,
        make_instrument: &F,
        specs: &[PhysicalParamBound],
        pop: &[Vec<f64>],
        target: &CalibrationTarget,
        features: &TargetFeatures,
        n_threads: usize,
    ) -> Vec<f64>
    where
        I: Instrument,
        F: Fn() -> I + Sync,
    {
        if n_threads <= 1 || pop.len() <= 1 {
            let mut inst = make_instrument();
            return pop
                .iter()
                .map(|u| self.eval_one(&mut inst, &unit_to_si(u, specs), target, features))
                .collect();
        }
        let chunk_size = pop.len().div_ceil(n_threads);
        thread::scope(|scope| {
            let handles: Vec<_> = pop
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut inst = make_instrument();
                        chunk
                            .iter()
                            .map(|u| {
                                self.eval_one(&mut inst, &unit_to_si(u, specs), target, features)
                            })
                            .collect::<Vec<f64>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect()
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn coordinate_polish<I, F>(
        &self,
        make_instrument: &F,
        specs: &[PhysicalParamBound],
        best_u: &mut [f64],
        best_loss: &mut f64,
        target: &CalibrationTarget,
        features: &TargetFeatures,
        n_threads: usize,
    ) -> usize
    where
        I: Instrument,
        F: Fn() -> I + Sync,
    {
        let mut step = self.config.polish_step0.clamp(1e-4, 0.25);
        let mut evals = 0_usize;
        for _round in 0..self.config.polish_rounds {
            let mut probes = Vec::with_capacity(best_u.len() * 2);
            for d in 0..best_u.len() {
                if specs[d].max <= specs[d].min {
                    continue;
                }
                for sign in [-1.0_f64, 1.0_f64] {
                    let mut cand = best_u.to_vec();
                    cand[d] = (cand[d] + sign * step).clamp(0.0, 1.0);
                    probes.push(cand);
                }
            }
            if probes.is_empty() {
                break;
            }
            let losses =
                self.eval_population(make_instrument, specs, &probes, target, features, n_threads);
            evals += probes.len();
            let mut improved = false;
            for (cand, &loss) in probes.iter().zip(&losses) {
                if loss < *best_loss {
                    *best_loss = loss;
                    best_u.copy_from_slice(cand);
                    improved = true;
                }
            }
            if !improved {
                step *= 0.5;
            }
        }
        evals
    }

    fn eval_one(
        &self,
        inst: &mut dyn Instrument,
        theta: &[f64],
        target: &CalibrationTarget,
        features: &TargetFeatures,
    ) -> f64 {
        if inst.apply_physical_params(theta).is_err() {
            return 1e6;
        }
        let Ok(rendered) = render_instrument_events(
            inst,
            &target.events,
            target.audio.sample_rate_hz,
            target.audio.len(),
            self.config.block_size,
        ) else {
            return 1e6;
        };
        if !rendered.mono.iter().all(|v| v.is_finite()) {
            return 1e6;
        }
        features.loss_against(&rendered.mono, &self.config)
    }
}

struct BoxedInstrument(Box<dyn Instrument>);

impl Instrument for BoxedInstrument {
    fn prepare(&mut self, sr: f64, max_block_frames: usize) -> Result<(), &'static str> {
        self.0.prepare(sr, max_block_frames)
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn note_on(&mut self, note: u8, velocity: f64) {
        self.0.note_on(note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        self.0.note_off(note);
    }
    fn set_pedal(&mut self, pedal: f64) {
        self.0.set_pedal(pedal);
    }
    fn set_pitch_bend(&mut self, semitones: f64) {
        self.0.set_pitch_bend(semitones);
    }
    fn set_expression(&mut self, value: f64) {
        self.0.set_expression(value);
    }
    fn set_macros(&mut self, params: &MacroParams) {
        self.0.set_macros(params);
    }
    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.0.process_block(out_left, out_right);
    }
    fn set_lossless_audit(&mut self, enabled: bool) {
        self.0.set_lossless_audit(enabled);
    }
    fn energy_ledger(&self) -> EnergyLedger {
        self.0.energy_ledger()
    }
    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        self.0.primitive_usage()
    }
    fn body_gpu_spec(&self) -> Option<amphion_core::instruments::BodyGpuSpec> {
        self.0.body_gpu_spec()
    }
    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        self.0.physical_param_specs()
    }
    fn get_physical_params(&self, out: &mut [f64]) {
        self.0.get_physical_params(out);
    }
    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.0.apply_physical_params(theta)
    }
}
