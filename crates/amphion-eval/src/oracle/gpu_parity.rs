//! Gate G5: Cross-backend CPU `f64` vs CubeCL GPU (`f32`/`f64`) parity verification
//! for [`ModalBodyGpuEngine`] and [`AiryFvkGpuEngine`].

use super::{GateResult, OracleConfig};
use crate::metrics::spectral::compute_16band_parity_mae_db;
use amphion_core::instruments::Instrument;
use amphion_gpu::{
    AiryFvkCpuRef, AiryFvkGpuEngine, AiryShellConfig, AiryShellTables, GpuPrecision, GpuRuntime,
    ModalBodyConfig, ModalBodyCpuRef, ModalBodyGpuEngine, ModalBodyTables,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Optional GPU body tables passed into Gate G5 cross-backend parity verification.
#[derive(Clone, Debug)]
pub struct GpuParityInput {
    /// Modal body kernel configuration (`f32` or `f64`).
    pub config: ModalBodyConfig,
    /// Coalesced SoA tables (`f64` authority).
    pub tables: ModalBodyTables,
    /// Number of blocks to simulate (`75` × `128` = `9,600` frames canonical).
    pub blocks: usize,
    /// Maximum accepted 16-band early & sustain parity MAE (dB, default `0.05`).
    pub tolerance_db: f64,
    /// Fail Gate G5 if no GPU adapter is present (false skips gracefully on CPU-only CI).
    pub require_gpu: bool,
}

/// Detailed result from Gate G5 cross-backend CPU `f64` vs CubeCL GPU parity verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gate5GpuParityReport {
    /// Whether the parity check passed (or cleanly skipped when GPU optional and absent).
    pub passed: bool,
    /// Whether a hardware/fallback CubeCL GPU adapter was initialized.
    pub gpu_available: bool,
    /// Adapter name and backend label, if initialized.
    pub adapter_label: Option<String>,
    /// 16-band early-window spectral MAE between CPU `f64` and CubeCL GPU (dB).
    pub early_16band_mae_db: f64,
    /// 16-band sustain-window spectral MAE between CPU `f64` and CubeCL GPU (dB).
    pub sustain_16band_mae_db: f64,
    /// Maximum sample-wise absolute difference between CPU `f64` and GPU stereo outputs.
    pub max_abs_diff: f64,
    /// Total CubeCL kernel dispatches executed during the parity audit.
    pub gpu_dispatches: u64,
    /// Failure or skip diagnostic messages.
    pub reasons: Vec<String>,
}

/// Audits Gate G5 for an [`Instrument`]: validates `body_gpu_spec()` and optional GPU tables.
pub(crate) fn audit_g5_for_instrument(
    inst: &dyn Instrument,
    cfg: &OracleConfig,
) -> (GateResult, Option<Gate5GpuParityReport>) {
    let mut reasons = Vec::new();
    if let Some(spec) = inst.body_gpu_spec() {
        if spec.upper_modes < 256 || spec.upper_modes > 65_536 {
            reasons.push(format!(
                "body_gpu_spec.upper_modes {} outside [256, 65536]",
                spec.upper_modes
            ));
        }
        if spec.uses_airy_fvk_kernel && (spec.airy_modes == 0 || spec.airy_modes > 64) {
            reasons.push(format!(
                "body_gpu_spec.airy_modes {} outside 1..=64",
                spec.airy_modes
            ));
        }
    }
    if let Some(inp) = &cfg.gpu_parity {
        let tbl_gate =
            super::physics_gates::audit_modal_body_tables_passivity(&inp.config, &inp.tables);
        if !tbl_gate.passed {
            reasons.extend(tbl_gate.reasons);
        }
        let report = audit_modal_body_gpu_parity(
            inp.config,
            &inp.tables,
            cfg.sample_rate_hz,
            inp.blocks,
            inp.tolerance_db,
            inp.require_gpu,
        );
        if !report.passed {
            reasons.extend(report.reasons.clone());
        }
        let gate = GateResult {
            gate: "G5_gpu_parity".into(),
            passed: reasons.is_empty(),
            summary: format!(
                "gpu_avail={}, early_mae={:.4} dB, sust_mae={:.4} dB, dispatches={}",
                report.gpu_available,
                report.early_16band_mae_db,
                report.sustain_16band_mae_db,
                report.gpu_dispatches
            ),
            reasons,
        };
        return (gate, Some(report));
    }
    let summary = match inst.body_gpu_spec() {
        Some(s) => format!(
            "body_gpu_spec valid (upper_modes={}, core_modes={}, airy={})",
            s.upper_modes, s.core_modes, s.airy_modes
        ),
        None => "CPU-only instrument (body_gpu_spec = None)".into(),
    };
    (
        GateResult {
            gate: "G5_gpu_parity".into(),
            passed: reasons.is_empty(),
            summary,
            reasons,
        },
        None,
    )
}

/// Gate G5 helper: verifies CPU `f64` vs CubeCL GPU parity for [`ModalBodyGpuEngine`].
pub fn audit_modal_body_gpu_parity(
    config: ModalBodyConfig,
    tables: &ModalBodyTables,
    sample_rate_hz: f64,
    blocks: usize,
    tolerance_db: f64,
    require_gpu: bool,
) -> Gate5GpuParityReport {
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(err) => return gpu_unavailable_report(err, require_gpu),
    };
    let info = runtime.adapter_info().clone();
    let label = format!("{} ({})", info.name, info.backend);
    if config.precision == GpuPrecision::F64 && !info.supports_f64 {
        return Gate5GpuParityReport {
            passed: !require_gpu,
            gpu_available: true,
            adapter_label: Some(label),
            early_16band_mae_db: 0.0,
            sustain_16band_mae_db: 0.0,
            max_abs_diff: 0.0,
            gpu_dispatches: 0,
            reasons: vec!["adapter does not support native f64".into()],
        };
    }

    let mut cpu = match ModalBodyCpuRef::new(config, tables.clone()) {
        Ok(c) => c,
        Err(e) => return parity_error(Some(label), format!("ModalBodyCpuRef::new: {e}")),
    };
    let mut gpu = match ModalBodyGpuEngine::new(runtime, config, tables) {
        Ok(g) => g,
        Err(e) => return parity_error(Some(label), format!("ModalBodyGpuEngine::new: {e}")),
    };

    let (cpu_mono, gpu_mono, max_abs_diff) =
        match run_modal_body_parity_blocks(&mut cpu, &mut gpu, config, sample_rate_hz, blocks) {
            Ok(v) => v,
            Err(e) => return parity_error(Some(label), e),
        };
    finalize_parity_report(
        label,
        &cpu_mono,
        &gpu_mono,
        sample_rate_hz,
        max_abs_diff,
        gpu.gpu_dispatches(),
        tolerance_db,
        "ModalBody",
    )
}

fn run_modal_body_parity_blocks(
    cpu: &mut ModalBodyCpuRef,
    gpu: &mut ModalBodyGpuEngine,
    config: ModalBodyConfig,
    sample_rate_hz: f64,
    blocks: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let frames = config.frames as usize;
    let cm = config.core_modes as usize;
    let (mut cpu_mono, mut gpu_mono) = (
        Vec::with_capacity(frames * blocks),
        Vec::with_capacity(frames * blocks),
    );
    let core_q = vec![0.0_f32; frames * cm];
    let core_v = vec![0.0_f32; frames * cm];
    let mut drive = vec![0.0_f32; frames * 4];
    let (mut cl, mut cr, mut gl, mut gr) = (
        vec![0.0_f32; frames],
        vec![0.0_f32; frames],
        vec![0.0_f32; frames],
        vec![0.0_f32; frames],
    );
    let mut max_abs_diff = 0.0_f64;

    for b in 0..blocks {
        for f in 0..frames {
            let t = (b * frames + f) as f64 / sample_rate_hz;
            let fv = if b < 4 {
                (0.25 * (-t * 24.0).exp() * (TAU * 220.0 * t).sin()) as f32
            } else {
                0.0
            };
            drive[f * 4] = fv;
            drive[f * 4 + 1] = 0.35 * fv;
            drive[f * 4 + 2] = 0.0;
            drive[f * 4 + 3] = 0.0;
        }
        cpu.process_block(frames, &core_q, &core_v, &drive, &mut cl, &mut cr);
        gpu.process_block(&core_q, &core_v, &drive, &mut gl, &mut gr)
            .map_err(|e| format!("GPU process_block failed: {e}"))?;
        for f in 0..frames {
            max_abs_diff = max_abs_diff
                .max((f64::from(cl[f]) - f64::from(gl[f])).abs())
                .max((f64::from(cr[f]) - f64::from(gr[f])).abs());
            cpu_mono.push(0.5 * (f64::from(cl[f]) + f64::from(cr[f])));
            gpu_mono.push(0.5 * (f64::from(gl[f]) + f64::from(gr[f])));
        }
    }
    Ok((cpu_mono, gpu_mono, max_abs_diff))
}

/// Gate G5 helper: verifies CPU `f64` vs CubeCL GPU parity for [`AiryFvkGpuEngine`].
pub fn audit_airy_fvk_gpu_parity(
    config: AiryShellConfig,
    tables: &AiryShellTables,
    sample_rate_hz: f64,
    blocks: usize,
    tolerance_db: f64,
    require_gpu: bool,
) -> Gate5GpuParityReport {
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(err) => return gpu_unavailable_report(err, require_gpu),
    };
    let info = runtime.adapter_info().clone();
    let label = format!("{} ({})", info.name, info.backend);
    let mut cpu = match AiryFvkCpuRef::new(config, tables) {
        Ok(c) => c,
        Err(e) => return parity_error(Some(label), format!("AiryFvkCpuRef::new: {e}")),
    };
    let mut gpu = match AiryFvkGpuEngine::new(runtime, config, tables) {
        Ok(g) => g,
        Err(e) => return parity_error(Some(label), format!("AiryFvkGpuEngine::new: {e}")),
    };
    let nm = config.n_modes as usize;
    let (q0, v0) = (vec![0.0_f32; nm], vec![0.0_f32; nm]);
    cpu.seed_state(&q0, &v0, -0.001, 2.5);
    if let Err(e) = gpu.seed_state(&q0, &v0, -0.001, 2.5) {
        return parity_error(Some(label), format!("AiryFvkGpuEngine::seed_state: {e}"));
    }

    let frames = config.frames as usize;
    let (mut cpu_mono, mut gpu_mono) = (Vec::new(), Vec::new());
    let (mut cl, mut cr, mut gl, mut gr) = (
        vec![0.0_f32; frames],
        vec![0.0_f32; frames],
        vec![0.0_f32; frames],
        vec![0.0_f32; frames],
    );
    let mut max_abs_diff = 0.0_f64;
    for _ in 0..blocks {
        cpu.process_block(&mut cl, &mut cr);
        if let Err(e) = gpu.process_block(&mut gl, &mut gr) {
            return parity_error(Some(label), format!("AiryFvkGpuEngine::process_block: {e}"));
        }
        for f in 0..frames {
            max_abs_diff = max_abs_diff
                .max((f64::from(cl[f]) - f64::from(gl[f])).abs())
                .max((f64::from(cr[f]) - f64::from(gr[f])).abs());
            cpu_mono.push(0.5 * (f64::from(cl[f]) + f64::from(cr[f])));
            gpu_mono.push(0.5 * (f64::from(gl[f]) + f64::from(gr[f])));
        }
    }
    finalize_parity_report(
        label,
        &cpu_mono,
        &gpu_mono,
        sample_rate_hz,
        max_abs_diff,
        gpu.gpu_dispatches(),
        tolerance_db,
        "Airy-FvK",
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_parity_report(
    adapter_label: String,
    cpu_mono: &[f64],
    gpu_mono: &[f64],
    sample_rate_hz: f64,
    max_abs_diff: f64,
    gpu_dispatches: u64,
    tolerance_db: f64,
    engine_name: &str,
) -> Gate5GpuParityReport {
    let (early_mae, sust_mae) = compute_16band_parity_mae_db(cpu_mono, gpu_mono, sample_rate_hz);
    let mut reasons = Vec::new();
    if !(early_mae.is_finite()
        && sust_mae.is_finite()
        && early_mae < tolerance_db
        && sust_mae < tolerance_db)
    {
        reasons.push(format!(
            "{engine_name} 16-band parity MAE (early={early_mae:.4} dB, sustain={sust_mae:.4} dB) exceeded {tolerance_db:.4} dB"
        ));
    }
    Gate5GpuParityReport {
        passed: reasons.is_empty(),
        gpu_available: true,
        adapter_label: Some(adapter_label),
        early_16band_mae_db: early_mae,
        sustain_16band_mae_db: sust_mae,
        max_abs_diff,
        gpu_dispatches,
        reasons,
    }
}

fn gpu_unavailable_report(err: String, require_gpu: bool) -> Gate5GpuParityReport {
    Gate5GpuParityReport {
        passed: !require_gpu,
        gpu_available: false,
        adapter_label: None,
        early_16band_mae_db: 0.0,
        sustain_16band_mae_db: 0.0,
        max_abs_diff: 0.0,
        gpu_dispatches: 0,
        reasons: if require_gpu {
            vec![format!("GPU adapter unavailable: {err}")]
        } else {
            vec![format!("GPU skipped (no hardware adapter): {err}")]
        },
    }
}

fn parity_error(adapter_label: Option<String>, msg: String) -> Gate5GpuParityReport {
    Gate5GpuParityReport {
        passed: false,
        gpu_available: adapter_label.is_some(),
        adapter_label,
        early_16band_mae_db: f64::INFINITY,
        sustain_16band_mae_db: f64::INFINITY,
        max_abs_diff: f64::INFINITY,
        gpu_dispatches: 0,
        reasons: vec![msg],
    }
}
