//! Universal Lightweight `PhysicalCalibrator` (zero heavy neural networks).
//!
//! # Information Hiding & Contract
//! - **Hides**: One persistent `std::thread::scope` worker pool reusing one instrument
//!   instance per thread with lock-free dynamic work stealing across all CMA-ES generations
//!   and coordinate-polish rounds, Hansen `(\mu/\mu_w, \lambda)`-CMA-ES in bounded unit
//!   coordinates, and diagonal-combo pattern-search coordinate polish.
//! - **Contract**: Operates on ANY [`Instrument`] via its dynamic `&[PhysicalParamBound]`
//!   (arbitrary model-driven dimension `D` — zero fixed cap!), guarantees every evaluated
//!   and exported parameter stays strictly inside passive physical bounds, preserves exact
//!   candidate-index-ordered deterministic losses, and outputs a JSON-serializable
//!   [`PhysicalCalibrationPreset`].
//! - **Failure**: Returns `Err(String)` if target audio is empty or instrument exposes zero
//!   calibratable physical parameter bounds.

use super::cma_es::{CmaEs, CmaEsConfig};
use super::objective::{TargetFeatures, clamp_finite_bound, si_to_unit, unit_to_si};
use crate::io::{AudioBuffer, MidiEvent, load_wav, parse_midi_events, render_instrument_events};
use amphion_core::MacroParams;
use amphion_core::instruments::{Instrument, PhysicalCalibrationPreset, PhysicalParamBound};
use amphion_core::phs::{EnergyLedger, PrimitiveUsageCounters};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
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
    /// Weight on presence/air spectral flatness + inter-harmonic texture + HNR match penalty.
    #[serde(default = "default_weight_texture_hnr")]
    pub weight_texture_hnr: f64,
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
const fn default_weight_texture_hnr() -> f64 {
    1.28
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
            weight_texture_hnr: default_weight_texture_hnr(),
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
        let duration_s = target.audio.len() as f64 / target.audio.sample_rate_hz as f64;
        if target.audio.sample_rate_hz < 48_000 {
            return Err("calibration target sample rate must be at least 48000 Hz".into());
        }
        if !duration_s.is_finite()
            || duration_s <= 0.0
            || duration_s > super::MAX_CALIBRATION_AUDIO_SECONDS
        {
            return Err("calibration target duration must be in (0, 60] seconds".into());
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
            if !val.is_finite() {
                return Err(format!(
                    "instrument '{instrument_name}' returned non-finite initial parameter '{}' = {val}",
                    spec.name
                ));
            }
            *val = val.clamp(spec.min, spec.max);
        }
        let init_u = si_to_unit(&init_si, &specs);
        let features = TargetFeatures::extract(&target.audio, &target.events);
        let initial_loss = self.eval_one(&mut probe, &init_si, target, &features);

        let (best_u, best_loss, evaluations, loss_history) = self.run_optimization(
            &mut probe,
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
            .map(|(s, &v)| (s.name.to_string(), clamp_finite_bound(v, s)))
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

    #[allow(clippy::too_many_arguments)]
    fn run_optimization<I, F>(
        &self,
        probe: &mut I,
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
        let cma = CmaEs::new(cma_cfg, init_u).map_err(str::to_string)?;

        let max_batch = if self.config.generations > 0 {
            cma.lambda().max(if self.config.polish_rounds > 0 {
                dim * 2
            } else {
                1
            })
        } else if self.config.polish_rounds > 0 {
            dim * 2
        } else {
            1
        };
        let n_threads = self.resolve_threads(max_batch);

        if n_threads <= 1 {
            let mut eval_batch = |candidates: &[Vec<f64>]| -> Result<Vec<f64>, String> {
                Ok(candidates
                    .iter()
                    .map(|u| self.eval_one(probe, &unit_to_si(u, specs), target, features))
                    .collect())
            };
            return self.drive_optimization(cma, specs, init_u, initial_loss, &mut eval_batch);
        }

        let pool = EvalPool::new();
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads - 1);
            for _ in 1..n_threads {
                handles.push(scope.spawn(|| {
                    let mut abort_guard = WorkerAbortGuard::new(&pool);
                    let mut inst = make_instrument();
                    let mut seen_epoch = 0_u64;
                    loop {
                        let batch = {
                            let mut state = pool.lock.lock().unwrap_or_else(|e| e.into_inner());
                            while !state.done && state.epoch == seen_epoch {
                                state = pool.work_cv.wait(state).unwrap_or_else(|e| e.into_inner());
                            }
                            if state.done {
                                break;
                            }
                            seen_epoch = state.epoch;
                            state.batch.clone()
                        };
                        if let Some(batch) = batch {
                            self.run_batch_worker(
                                &mut inst, specs, &batch, target, features, &pool,
                            );
                        }
                    }
                    abort_guard.disarm();
                }));
            }

            let result = {
                let _shutdown = PoolShutdownGuard(&pool);
                let mut eval_batch = |candidates: &[Vec<f64>]| -> Result<Vec<f64>, String> {
                    if candidates.is_empty() {
                        return Ok(Vec::new());
                    }
                    let batch = Arc::new(EvalBatch::new(candidates.to_vec()));
                    {
                        let mut state = pool.lock.lock().unwrap_or_else(|e| e.into_inner());
                        if state.aborted {
                            return Err("calibration worker thread panicked".into());
                        }
                        state.epoch += 1;
                        state.batch = Some(Arc::clone(&batch));
                        pool.work_cv.notify_all();
                    }
                    self.run_batch_worker(probe, specs, &batch, target, features, &pool);
                    let mut state = pool.lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !state.aborted && batch.remaining.load(Ordering::Acquire) > 0 {
                        state = pool.done_cv.wait(state).unwrap_or_else(|e| e.into_inner());
                    }
                    state.batch = None;
                    if state.aborted {
                        return Err("calibration worker thread panicked".into());
                    }
                    drop(state);
                    Ok(batch.collect_losses())
                };
                self.drive_optimization(cma, specs, init_u, initial_loss, &mut eval_batch)
            };

            let mut worker_panicked = false;
            for handle in handles {
                if handle.join().is_err() {
                    worker_panicked = true;
                }
            }
            if worker_panicked {
                return Err("calibration worker thread panicked".into());
            }
            result
        })
    }

    fn drive_optimization<E>(
        &self,
        mut cma: CmaEs,
        specs: &[PhysicalParamBound],
        init_u: &[f64],
        initial_loss: f64,
        eval_batch: &mut E,
    ) -> Result<(Vec<f64>, f64, usize, Vec<f64>), String>
    where
        E: FnMut(&[Vec<f64>]) -> Result<Vec<f64>, String>,
    {
        let mut best_u = init_u.to_vec();
        let mut best_loss = initial_loss;
        let mut evaluations = 1_usize;
        let mut loss_history = Vec::with_capacity(self.config.generations + 1);
        loss_history.push(best_loss);

        for _gen in 0..self.config.generations {
            let pop = cma.ask();
            let losses = eval_batch(&pop)?;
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
            evaluations +=
                self.coordinate_polish(specs, &mut best_u, &mut best_loss, eval_batch)?;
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

    fn run_batch_worker(
        &self,
        inst: &mut dyn Instrument,
        specs: &[PhysicalParamBound],
        batch: &EvalBatch,
        target: &CalibrationTarget,
        features: &TargetFeatures,
        pool: &EvalPool,
    ) {
        loop {
            let idx = batch.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= batch.candidates.len() {
                break;
            }
            let loss = self.eval_one(
                inst,
                &unit_to_si(&batch.candidates[idx], specs),
                target,
                features,
            );
            batch.losses_bits[idx].store(loss.to_bits(), Ordering::Relaxed);
            if batch.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = pool.lock.lock().unwrap_or_else(|e| e.into_inner());
                pool.done_cv.notify_one();
                break;
            }
        }
    }

    fn coordinate_polish<E>(
        &self,
        specs: &[PhysicalParamBound],
        best_u: &mut [f64],
        best_loss: &mut f64,
        eval_batch: &mut E,
    ) -> Result<usize, String>
    where
        E: FnMut(&[Vec<f64>]) -> Result<Vec<f64>, String>,
    {
        let mut step = self.config.polish_step0.clamp(1e-4, 0.25);
        let mut evals = 0_usize;
        for _round in 0..self.config.polish_rounds {
            let base_u = best_u.to_vec();
            let base_loss = *best_loss;
            let mut probes = Vec::with_capacity(base_u.len() * 2);
            let mut probe_meta = Vec::with_capacity(base_u.len() * 2);
            for d in 0..base_u.len() {
                if specs[d].max <= specs[d].min {
                    continue;
                }
                for sign in [-1.0_f64, 1.0_f64] {
                    let mut cand = base_u.clone();
                    cand[d] = (cand[d] + sign * step).clamp(0.0, 1.0);
                    let delta = cand[d] - base_u[d];
                    probes.push(cand);
                    probe_meta.push((d, delta));
                }
            }
            if probes.is_empty() {
                break;
            }
            let losses = eval_batch(&probes)?;
            evals += probes.len();
            let mut improved = false;
            let mut best_dim_loss = vec![base_loss; base_u.len()];
            let mut best_dim_delta = vec![0.0_f64; base_u.len()];
            for ((cand, &(d, delta)), &loss) in probes.iter().zip(&probe_meta).zip(&losses) {
                if loss < *best_loss {
                    *best_loss = loss;
                    best_u.copy_from_slice(cand);
                    improved = true;
                }
                if loss < best_dim_loss[d] {
                    best_dim_loss[d] = loss;
                    best_dim_delta[d] = delta;
                }
            }
            let improving: Vec<(usize, f64)> = best_dim_delta
                .iter()
                .copied()
                .enumerate()
                .filter(|&(d, _)| best_dim_loss[d] < base_loss)
                .collect();
            if improving.len() >= 2 {
                let mut combo_full = base_u.clone();
                let mut combo_half = base_u;
                for &(d, delta) in &improving {
                    combo_full[d] = (combo_full[d] + delta).clamp(0.0, 1.0);
                    combo_half[d] = (combo_half[d] + 0.5 * delta).clamp(0.0, 1.0);
                }
                let combos = [combo_full, combo_half];
                let combo_losses = eval_batch(&combos)?;
                evals += combos.len();
                for (cand, &loss) in combos.iter().zip(&combo_losses) {
                    if loss < *best_loss {
                        *best_loss = loss;
                        best_u.copy_from_slice(cand);
                        improved = true;
                    }
                }
            }
            if !improved {
                step *= 0.5;
            }
        }
        Ok(evals)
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

struct EvalBatch {
    candidates: Vec<Vec<f64>>,
    losses_bits: Vec<AtomicU64>,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
}

impl EvalBatch {
    fn new(candidates: Vec<Vec<f64>>) -> Self {
        let len = candidates.len();
        Self {
            candidates,
            losses_bits: (0..len).map(|_| AtomicU64::new(0)).collect(),
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(len),
        }
    }

    fn collect_losses(&self) -> Vec<f64> {
        self.losses_bits
            .iter()
            .map(|b| f64::from_bits(b.load(Ordering::Relaxed)))
            .collect()
    }
}

struct PoolState {
    epoch: u64,
    done: bool,
    aborted: bool,
    batch: Option<Arc<EvalBatch>>,
}

struct EvalPool {
    lock: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

impl EvalPool {
    fn new() -> Self {
        Self {
            lock: Mutex::new(PoolState {
                epoch: 0,
                done: false,
                aborted: false,
                batch: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        }
    }
}

struct WorkerAbortGuard<'a> {
    pool: &'a EvalPool,
    armed: bool,
}

impl<'a> WorkerAbortGuard<'a> {
    fn new(pool: &'a EvalPool) -> Self {
        Self { pool, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WorkerAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.pool.lock.lock().unwrap_or_else(|e| e.into_inner());
            state.aborted = true;
            state.done = true;
            self.pool.work_cv.notify_all();
            self.pool.done_cv.notify_all();
        }
    }
}

struct PoolShutdownGuard<'a>(&'a EvalPool);

impl Drop for PoolShutdownGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
        state.done = true;
        state.batch = None;
        self.0.work_cv.notify_all();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MidiEventKind;

    const TEST_BOUNDS: [PhysicalParamBound; 2] = [
        PhysicalParamBound {
            name: "amp_a",
            unit: "ratio",
            min: 0.0,
            max: 1.0,
            default_value: 0.1,
            log_scale: false,
        },
        PhysicalParamBound {
            name: "amp_b",
            unit: "ratio",
            min: 0.0,
            max: 1.0,
            default_value: 0.1,
            log_scale: false,
        },
    ];

    struct CountingOsc {
        params: [f64; 2],
        sr: f64,
        phase: f64,
        active: bool,
    }

    impl CountingOsc {
        fn new(params: [f64; 2]) -> Self {
            Self {
                params,
                sr: 16_000.0,
                phase: 0.0,
                active: false,
            }
        }
    }

    impl Instrument for CountingOsc {
        fn prepare(&mut self, sr: f64, _max_block_frames: usize) -> Result<(), &'static str> {
            self.sr = sr;
            Ok(())
        }
        fn reset(&mut self) {
            self.phase = 0.0;
            self.active = false;
        }
        fn note_on(&mut self, _note: u8, _velocity: f64) {
            self.active = true;
        }
        fn note_off(&mut self, _note: u8) {
            self.active = false;
        }
        fn set_pedal(&mut self, _pedal: f64) {}
        fn set_pitch_bend(&mut self, _semitones: f64) {}
        fn set_expression(&mut self, _value: f64) {}
        fn set_macros(&mut self, _params: &MacroParams) {}
        fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
            let n = out_left.len().min(out_right.len());
            let amp = (0.45 * self.params[0] + 0.45 * self.params[1]) as f32;
            let inc = std::f64::consts::TAU * 440.0 / self.sr;
            for i in 0..n {
                let s = if self.active {
                    amp * (self.phase.sin() as f32)
                } else {
                    0.0
                };
                self.phase += inc;
                out_left[i] = s;
                out_right[i] = s;
            }
        }
        fn set_lossless_audit(&mut self, _enabled: bool) {}
        fn energy_ledger(&self) -> EnergyLedger {
            EnergyLedger::default()
        }
        fn primitive_usage(&self) -> PrimitiveUsageCounters {
            PrimitiveUsageCounters::default()
        }
        fn body_gpu_spec(&self) -> Option<amphion_core::instruments::BodyGpuSpec> {
            None
        }
        fn physical_param_specs(&self) -> &[PhysicalParamBound] {
            &TEST_BOUNDS
        }
        fn get_physical_params(&self, out: &mut [f64]) {
            out[..2].copy_from_slice(&self.params);
        }
        fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
            if theta.len() != 2 {
                return Err("expected 2 params");
            }
            if !TEST_BOUNDS[0].is_valid(theta[0]) || !TEST_BOUNDS[1].is_valid(theta[1]) {
                return Err("param out of bounds");
            }
            self.params[0] = theta[0];
            self.params[1] = theta[1];
            Ok(())
        }
    }

    fn test_target() -> CalibrationTarget {
        let sr = 48_000_u32;
        let events = vec![MidiEvent {
            seconds: 0.0,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 69,
                velocity: 100,
            },
        }];
        let mut gt = CountingOsc::new([0.7, 0.7]);
        let audio = render_instrument_events(&mut gt, &events, sr, 48_000, 128).unwrap();
        CalibrationTarget::from_audio_and_events(audio, events)
    }

    #[test]
    fn persistent_pool_reuses_workers_and_matches_single_thread_deterministically() {
        let target = test_target();
        let cfg_1 = CalibrationConfig {
            generations: 3,
            population_size: 14,
            polish_rounds: 2,
            max_threads: 1,
            seed: 42,
            ..CalibrationConfig::default()
        };
        let cfg_3 = CalibrationConfig {
            max_threads: 3,
            ..cfg_1.clone()
        };
        let built_1 = AtomicUsize::new(0);
        let built_3 = AtomicUsize::new(0);
        let res_1 = PhysicalCalibrator::new(cfg_1)
            .calibrate(
                "counting_osc",
                || {
                    built_1.fetch_add(1, Ordering::Relaxed);
                    CountingOsc::new([0.1, 0.1])
                },
                &target,
            )
            .unwrap();
        let res_3 = PhysicalCalibrator::new(cfg_3)
            .calibrate(
                "counting_osc",
                || {
                    built_3.fetch_add(1, Ordering::Relaxed);
                    CountingOsc::new([0.1, 0.1])
                },
                &target,
            )
            .unwrap();
        assert_eq!(built_1.load(Ordering::Relaxed), 1);
        assert_eq!(built_3.load(Ordering::Relaxed), 3);
        assert_eq!(res_1.evaluations, res_3.evaluations);
        assert_eq!(res_1.final_loss.to_bits(), res_3.final_loss.to_bits());
        assert_eq!(res_1.best_params, res_3.best_params);
        assert_eq!(res_1.loss_history, res_3.loss_history);
    }

    #[test]
    fn coordinate_polish_evaluates_and_selects_diagonal_combo_step() {
        let cal = PhysicalCalibrator::new(CalibrationConfig {
            polish_rounds: 1,
            polish_step0: 0.1,
            ..CalibrationConfig::default()
        });
        let mut best_u = [0.2_f64, 0.2_f64];
        // Bowl centered at (0.3, 0.3): both +0.1 moves individually improve, and the
        // simultaneous diagonal combo lands exactly on the minimum (0.3, 0.3) -> loss 0.0.
        let loss_fn = |u: &[f64]| (u[0] - 0.3).powi(2) + (u[1] - 0.3).powi(2);
        let mut best_loss = loss_fn(&best_u);
        let mut eval_batch = |cands: &[Vec<f64>]| -> Result<Vec<f64>, String> {
            Ok(cands.iter().map(|c| loss_fn(c)).collect())
        };
        let evals = cal
            .coordinate_polish(&TEST_BOUNDS, &mut best_u, &mut best_loss, &mut eval_batch)
            .unwrap();
        assert_eq!(evals, 6); // 2*D single-coordinate probes + 2 combo probes (full & 0.5x)
        assert!(
            best_loss < 1e-12,
            "expected exact diagonal hit, got {best_loss}"
        );
        assert!((best_u[0] - 0.3).abs() < 1e-12);
        assert!((best_u[1] - 0.3).abs() < 1e-12);

        // Coupled ridge where 0.5x damped combo beats full combo and both single-coord steps.
        let mut best_u2 = [0.0_f64, 0.0_f64];
        let ridge = |u: &[f64]| ((u[0] + u[1]) - 0.10).powi(2) + 0.1 * (u[0] - u[1]).powi(2);
        let mut best_loss2 = ridge(&best_u2);
        let mut eval_ridge = |cands: &[Vec<f64>]| -> Result<Vec<f64>, String> {
            Ok(cands.iter().map(|c| ridge(c)).collect())
        };
        let evals2 = cal
            .coordinate_polish(&TEST_BOUNDS, &mut best_u2, &mut best_loss2, &mut eval_ridge)
            .unwrap();
        assert_eq!(evals2, 6);
        assert!(
            best_loss2 < 1e-12,
            "expected 0.5x combo hit, got {best_loss2}"
        );
        assert!((best_u2[0] - 0.05).abs() < 1e-12);
        assert!((best_u2[1] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn worker_panic_returns_error_without_deadlock() {
        let target = test_target();
        let built = AtomicUsize::new(0);
        let res = PhysicalCalibrator::new(CalibrationConfig {
            generations: 1,
            population_size: 4,
            polish_rounds: 0,
            max_threads: 3,
            ..CalibrationConfig::default()
        })
        .calibrate(
            "panicking_osc",
            || {
                let n = built.fetch_add(1, Ordering::Relaxed);
                assert!(n == 0, "simulated worker startup panic");
                CountingOsc::new([0.1, 0.1])
            },
            &target,
        );
        assert!(res.is_err());
    }
}
