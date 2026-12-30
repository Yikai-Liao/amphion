//! Physics acceptance gates G1 (passivity & bounds), G2 (lossless conservation),
//! G3 (per-step dissipative passivity / power balance), and G6 (sample-rate invariance
//! across 44.1/47.952/48/96 kHz & block-partition invariance).

use super::{GateResult, InstrumentRegime, OracleConfig};
use crate::io::midi_to_hz;
use crate::metrics::EvaluationMode;
use crate::metrics::fft::{Radix2Fft, next_pow2, periodic_hann, single_frame_power};
use crate::metrics::pitch::spectral_peaks;
use amphion_core::instruments::Instrument;
use amphion_gpu::{ModalBodyConfig, ModalBodyTables};

pub use super::gpu_parity::{
    Gate5GpuParityReport, audit_airy_fvk_gpu_parity, audit_modal_body_gpu_parity,
};

/// Canonical DAW sample rates verified by Gate G6.
pub const CANONICAL_SAMPLE_RATES_HZ: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

/// Gate G1: validates physical parameter bounds, finiteness, boundary application, and ledger sanity.
pub fn audit_g1_passivity(inst: &mut dyn Instrument, cfg: &OracleConfig) -> GateResult {
    let mut reasons = Vec::new();
    let specs = inst.physical_param_specs().to_vec();
    let mut current = vec![0.0_f64; specs.len()];
    if !specs.is_empty() {
        inst.get_physical_params(&mut current);
    }

    for (idx, (spec, &val)) in specs.iter().zip(&current).enumerate() {
        if !(spec.min.is_finite()
            && spec.max.is_finite()
            && spec.default_value.is_finite()
            && spec.min <= spec.default_value
            && spec.default_value <= spec.max)
        {
            reasons.push(format!(
                "param[{idx}] '{}' has invalid bounds [{}, {}] default {}",
                spec.name, spec.min, spec.max, spec.default_value
            ));
        }
        if spec.log_scale && spec.min <= 0.0 {
            reasons.push(format!(
                "param[{idx}] '{}' requests log_scale with min <= 0 ({})",
                spec.name, spec.min
            ));
        }
        if !spec.is_valid(val) {
            reasons.push(format!(
                "param[{idx}] '{}' current value {val} outside passive [{}, {}]",
                spec.name, spec.min, spec.max
            ));
        }
    }

    if !specs.is_empty() {
        let mins: Vec<f64> = specs.iter().map(|s| s.min).collect();
        let maxs: Vec<f64> = specs.iter().map(|s| s.max).collect();
        if let Err(e) = inst.apply_physical_params(&mins) {
            reasons.push(format!("apply_physical_params(min) rejected: {e}"));
        }
        if let Err(e) = inst.apply_physical_params(&maxs) {
            reasons.push(format!("apply_physical_params(max) rejected: {e}"));
        }
        if let Err(e) = inst.apply_physical_params(&current) {
            reasons.push(format!("apply_physical_params(restore) rejected: {e}"));
        }
        let wrong_len = vec![0.0_f64; specs.len() + 1];
        if inst.apply_physical_params(&wrong_len).is_ok() {
            reasons.push("apply_physical_params accepted mismatched vector length".into());
        }
    }

    if let Err(e) = inst.prepare(cfg.sample_rate_hz, cfg.block_size) {
        reasons.push(format!("prepare() failed: {e}"));
    }
    inst.reset();
    let led = inst.energy_ledger();
    if !(led.total_j().is_finite()
        && led.linear_j >= 0.0
        && led.nonlinear_j >= 0.0
        && led.wave_j >= 0.0)
    {
        reasons.push(format!("non-passive initial EnergyLedger: {led:?}"));
    }

    GateResult {
        gate: "G1_passivity_and_bounds".into(),
        passed: reasons.is_empty(),
        summary: format!("checked {} calibratable passive parameters", specs.len()),
        reasons,
    }
}

/// Validates passivity, unitarity (`||R||_2 == 1 +- 1e-10`), and `f64 <-> f32` sync on GPU body tables.
pub fn audit_modal_body_tables_passivity(
    config: &ModalBodyConfig,
    tables: &ModalBodyTables,
) -> GateResult {
    let mut reasons = Vec::new();
    if let Err(e) = tables.validate(config) {
        reasons.push(format!("ModalBodyTables::validate failed: {e}"));
    }
    let um = config.upper_modes as usize;
    let fc = config.fdn_channels as usize;
    let mut max_sync_err = 0.0_f64;

    if tables.upper_params_soa.len() == um * 7 {
        for m in 0..um {
            let (dm1, sn, dc) = (
                tables.upper_params_soa[m],
                tables.upper_params_soa[um + m],
                tables.upper_params_soa[2 * um + m],
            );
            let norm_err = ((1.0 + dm1).powi(2) + sn * sn - 1.0).abs();
            if !(dc > 0.0 && dc < 1.0 && norm_err < 1e-10) {
                reasons.push(format!(
                    "upper mode {m} violates passive decay/unitarity (dc={dc}, norm_err={norm_err:.3e})"
                ));
                break;
            }
            max_sync_err = max_sync_err
                .max((dm1 - f64::from(dm1 as f32)).abs())
                .max((sn - f64::from(sn as f32)).abs())
                .max((dc - f64::from(dc as f32)).abs());
        }
    }
    if tables.fdn_params_soa.len() == fc * 5 + 2 {
        for c in 0..fc {
            let (cs, sn, g) = (
                tables.fdn_params_soa[c],
                tables.fdn_params_soa[fc + c],
                tables.fdn_params_soa[2 * fc + c],
            );
            let norm_err = (cs * cs + sn * sn - 1.0).abs();
            if !(g > 0.0 && g < 1.0 && norm_err < 1e-10) {
                reasons.push(format!(
                    "FDN ch {c} violates passive gain/Givens unitarity (g={g}, norm_err={norm_err:.3e})"
                ));
                break;
            }
            max_sync_err = max_sync_err.max((g - f64::from(g as f32)).abs());
        }
    }
    if max_sync_err > 5e-6 {
        reasons.push(format!(
            "f64<->f32 table quantization error {max_sync_err:.3e} exceeded 5e-6"
        ));
    }
    GateResult {
        gate: "G1_modal_body_tables".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "upper_modes={um}, fdn_channels={fc}, max_f64_f32_sync_err={max_sync_err:.3e}"
        ),
        reasons,
    }
}

/// Gate G2: verifies `< 1e-11` relative Hamiltonian conservation over 12,800 lossless steps.
pub fn audit_g2_lossless_conservation(inst: &mut dyn Instrument, cfg: &OracleConfig) -> GateResult {
    let mut reasons = Vec::new();
    let blk = cfg.block_size.max(1);
    if let Err(e) = inst.prepare(cfg.sample_rate_hz, blk) {
        return GateResult::fail("G2_lossless_conservation", vec![format!("prepare: {e}")]);
    }
    inst.reset();
    inst.set_lossless_audit(true);
    inst.set_pedal(1.0);
    inst.set_expression(0.0);
    inst.note_on(cfg.probe_note, cfg.probe_velocity);

    let mut left = vec![0.0_f32; blk];
    let mut right = vec![0.0_f32; blk];
    if inst.energy_ledger().total_j() <= 1e-18 {
        inst.set_expression(cfg.probe_expression.max(0.6));
        inst.process_block(&mut left, &mut right);
        inst.set_expression(0.0);
        inst.note_off(cfg.probe_note);
    }

    let e0 = inst.energy_ledger().total_j();
    if !e0.is_finite() || e0 <= 1e-18 {
        inst.set_lossless_audit(false);
        return GateResult::fail(
            "G2_lossless_conservation",
            vec![format!(
                "lossless initial energy non-positive/non-finite: {e0:.3e} J"
            )],
        );
    }

    let mut max_rel_drift = 0.0_f64;
    let mut done = 0_usize;
    while done < cfg.lossless_steps {
        let n = (cfg.lossless_steps - done).min(blk);
        left[..n].fill(0.0);
        right[..n].fill(0.0);
        inst.process_block(&mut left[..n], &mut right[..n]);
        if !left[..n].iter().chain(&right[..n]).all(|v| v.is_finite()) {
            reasons.push(format!("non-finite audio output at lossless step {done}"));
            break;
        }
        let e = inst.energy_ledger().total_j();
        if !e.is_finite() {
            reasons.push(format!(
                "non-finite Hamiltonian energy at lossless step {done}"
            ));
            break;
        }
        max_rel_drift = max_rel_drift.max((e - e0).abs() / e0);
        done += n;
    }
    let final_rel_drift = (inst.energy_ledger().total_j() - e0).abs() / e0;
    inst.set_lossless_audit(false);

    if !(max_rel_drift.is_finite() && max_rel_drift < cfg.lossless_drift_tol) {
        reasons.push(format!(
            "lossless drift over {} steps = {:.3e} (final {:.3e}) exceeded {:.1e}",
            cfg.lossless_steps, max_rel_drift, final_rel_drift, cfg.lossless_drift_tol
        ));
    }

    GateResult {
        gate: "G2_lossless_conservation".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "steps={}, E0={e0:.3e} J, max_rel_drift={max_rel_drift:.3e}, final_rel_drift={final_rel_drift:.3e}",
            cfg.lossless_steps
        ),
        reasons,
    }
}

/// Gate G3: audits per-step dissipative passivity or power balance (zero subsampling).
pub fn audit_g3_dissipative_passivity(inst: &mut dyn Instrument, cfg: &OracleConfig) -> GateResult {
    let mut reasons = Vec::new();
    if let Err(e) = inst.prepare(cfg.sample_rate_hz, cfg.block_size.max(1)) {
        return GateResult::fail("G3_dissipative_passivity", vec![format!("prepare: {e}")]);
    }
    inst.set_lossless_audit(false);
    inst.reset();
    let expr = match cfg.regime {
        InstrumentRegime::UnforcedPassive => 0.0,
        InstrumentRegime::SelfSustained => cfg.probe_expression.max(0.5),
    };
    inst.set_expression(expr);
    inst.note_on(cfg.probe_note, cfg.probe_velocity);

    let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
    let mut e_prev = inst.energy_ledger().total_j();
    let mut e_ref = e_prev.max(1e-15);
    let (mut max_pos_step_rel, mut max_bal_res_rel, mut min_dissip, mut total_dissip_j) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for step in 0..cfg.dissipative_steps {
        l1[0] = 0.0;
        r1[0] = 0.0;
        inst.process_block(&mut l1, &mut r1);
        if !(l1[0].is_finite() && r1[0].is_finite()) {
            reasons.push(format!("non-finite sample at dissipative step {step}"));
            break;
        }
        let led = inst.energy_ledger();
        let e_cur = led.total_j();
        if !(e_cur.is_finite() && led.dissipated_j.is_finite() && led.external_work_j.is_finite())
            || e_cur < -1e-15
        {
            reasons.push(format!(
                "invalid energy ledger {led:?} (total={e_cur:.3e}) at step {step}"
            ));
            break;
        }
        e_ref = e_ref.max(e_cur);
        min_dissip = min_dissip.min(led.dissipated_j);
        total_dissip_j += led.dissipated_j;
        max_pos_step_rel = max_pos_step_rel.max((e_cur - e_prev) / e_ref);
        max_bal_res_rel = max_bal_res_rel.max(led.balance_residual_j(e_prev).abs() / e_ref);
        e_prev = e_cur;
    }

    evaluate_g3_thresholds(
        cfg,
        e_ref,
        e_prev,
        min_dissip,
        total_dissip_j,
        max_pos_step_rel,
        max_bal_res_rel,
        &mut reasons,
    );
    GateResult {
        gate: "G3_dissipative_passivity".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "steps={}, max_pos_step_rel={max_pos_step_rel:.3e}, max_bal_res_rel={max_bal_res_rel:.3e}, total_dissip={total_dissip_j:.3e}",
            cfg.dissipative_steps
        ),
        reasons,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_g3_thresholds(
    cfg: &OracleConfig,
    e_ref: f64,
    e_final: f64,
    min_dissip: f64,
    total_dissip_j: f64,
    max_pos_step_rel: f64,
    max_bal_res_rel: f64,
    reasons: &mut Vec<String>,
) {
    if e_ref <= 1e-14 {
        reasons.push("energy remained near zero across dissipative passivity audit".into());
    }
    if min_dissip < -1e-15 {
        reasons.push(format!(
            "negative physical dissipation detected: {min_dissip:.3e} J"
        ));
    }
    match cfg.regime {
        InstrumentRegime::UnforcedPassive => {
            if !(max_pos_step_rel.is_finite() && max_pos_step_rel <= cfg.dissipative_step_tol) {
                reasons.push(format!(
                    "unforced per-step positive energy jump {max_pos_step_rel:.3e} exceeded {:.1e}",
                    cfg.dissipative_step_tol
                ));
            }
            if e_ref > 1e-14 && (e_ref - e_final) > e_ref * 1e-6 && total_dissip_j <= 0.0 {
                reasons.push(format!(
                    "unforced decaying passive run reported non-positive total dissipation {total_dissip_j:.3e} J (e_ref={e_ref:.3e} J, e_final={e_final:.3e} J)"
                ));
            }
            if cfg.enforce_power_balance_residual
                && !(max_bal_res_rel.is_finite() && max_bal_res_rel <= cfg.dissipative_step_tol)
            {
                reasons.push(format!(
                    "power-balance residual {max_bal_res_rel:.3e} exceeded {:.1e}",
                    cfg.dissipative_step_tol
                ));
            }
        }
        InstrumentRegime::SelfSustained => {
            if !(max_bal_res_rel.is_finite() && max_bal_res_rel <= cfg.dissipative_step_tol) {
                reasons.push(format!(
                    "self-sustained power-balance residual {max_bal_res_rel:.3e} exceeded {:.1e}",
                    cfg.dissipative_step_tol
                ));
            }
        }
    }
}

/// Gate G6: verifies sample-rate invariance (`44.1 / 47.952 / 48 / 96 kHz`) and block-partition invariance.
pub fn audit_g6_sample_rate_and_block_invariance(
    inst: &mut dyn Instrument,
    cfg: &OracleConfig,
) -> GateResult {
    let mut reasons = Vec::new();
    let mut detected_hz = Vec::new();
    let target_f0 = midi_to_hz(cfg.probe_note);

    for &sr in &CANONICAL_SAMPLE_RATES_HZ {
        let frames = (0.25 * sr).round() as usize;
        if let Err(e) = inst.prepare(sr, 256) {
            reasons.push(format!("prepare({sr}) failed: {e}"));
            continue;
        }
        inst.set_lossless_audit(false);
        inst.reset();
        inst.set_expression(cfg.probe_expression);
        inst.note_on(cfg.probe_note, cfg.probe_velocity);

        let mono = render_mono_blocks(inst, frames, &[256]);
        if !mono.iter().all(|v| v.is_finite()) {
            reasons.push(format!("non-finite samples at sr={sr} Hz"));
            continue;
        }
        let rms = (mono.iter().map(|&v| v * v).sum::<f64>() / mono.len().max(1) as f64).sqrt();
        let peak = mono.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if rms <= 1e-6 || peak > 100.0 {
            reasons.push(format!(
                "invalid signal level at sr={sr} Hz (rms={rms:.3e}, peak={peak:.3e})"
            ));
        }
        if cfg.mode == EvaluationMode::Pitched
            && let Some(f_peak) = dominant_peak_near(&mono, sr, target_f0)
        {
            detected_hz.push((sr, f_peak));
        }
    }

    let mut max_sr_cents = 0.0_f64;
    if cfg.mode == EvaluationMode::Pitched && detected_hz.len() >= 2 {
        let f_ref = detected_hz[0].1;
        for &(_, f_cur) in &detected_hz[1..] {
            max_sr_cents = max_sr_cents.max((1200.0 * (f_cur / f_ref).log2()).abs());
        }
        if max_sr_cents > cfg.max_sr_pitch_drift_cents {
            reasons.push(format!(
                "sample-rate pitch drift {max_sr_cents:.2} cents exceeded {:.2} cents ({detected_hz:?})",
                cfg.max_sr_pitch_drift_cents
            ));
        }
    }

    let max_part_diff = measure_block_partition_diff(inst, cfg);
    if !(max_part_diff.is_finite() && max_part_diff <= 1e-5) {
        reasons.push(format!(
            "block-partition invariance diff {max_part_diff:.3e} exceeded 1e-5"
        ));
    }

    GateResult {
        gate: "G6_sample_rate_and_block_invariance".into(),
        passed: reasons.is_empty(),
        summary: format!(
            "rates=4, max_sr_pitch_drift={max_sr_cents:.2} cents, block_part_diff={max_part_diff:.3e}"
        ),
        reasons,
    }
}

fn measure_block_partition_diff(inst: &mut dyn Instrument, cfg: &OracleConfig) -> f64 {
    let part_frames = 512_usize;
    let irregular = [17_usize, 63, 1, 199, 100, 132];
    if inst.prepare(cfg.sample_rate_hz, 256).is_err() {
        return f64::INFINITY;
    }
    inst.reset();
    inst.set_expression(cfg.probe_expression);
    inst.note_on(cfg.probe_note, cfg.probe_velocity);
    let a = render_mono_blocks(inst, part_frames, &[128]);
    inst.reset();
    inst.set_expression(cfg.probe_expression);
    inst.note_on(cfg.probe_note, cfg.probe_velocity);
    let b = render_mono_blocks(inst, part_frames, &irregular);
    a.iter()
        .zip(&b)
        .fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs()))
}

fn render_mono_blocks(
    inst: &mut dyn Instrument,
    total_frames: usize,
    pattern: &[usize],
) -> Vec<f64> {
    let max_blk = pattern.iter().copied().max().unwrap_or(128).max(1);
    let (mut left, mut right) = (vec![0.0_f32; max_blk], vec![0.0_f32; max_blk]);
    let mut out = Vec::with_capacity(total_frames);
    let (mut done, mut idx) = (0_usize, 0_usize);
    while done < total_frames {
        let blk = pattern[idx % pattern.len()].min(total_frames - done);
        left[..blk].fill(0.0);
        right[..blk].fill(0.0);
        inst.process_block(&mut left[..blk], &mut right[..blk]);
        for i in 0..blk {
            out.push(0.5 * (f64::from(left[i]) + f64::from(right[i])));
        }
        done += blk;
        idx += 1;
    }
    out
}

fn dominant_peak_near(mono: &[f64], sr: f64, f0: f64) -> Option<f64> {
    let size = next_pow2((sr * 0.17).round() as usize);
    let plan = Radix2Fft::new(size);
    let (win, we) = periodic_hann(size);
    let power = single_frame_power(mono, (mono.len() / 2) as isize, size, &plan, &win, we);
    let peaks = spectral_peaks(&power, sr);
    peaks
        .iter()
        .filter(|&&(hz, _)| (1200.0 * (hz / f0).log2()).abs() < 150.0)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|&(hz, _)| hz)
        .or_else(|| {
            peaks
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|&(hz, _)| hz)
        })
}
