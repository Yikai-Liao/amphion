//! Gate G9: Tier-1/2 Narrow-Waist Primitive Execution Audit and `EnergyLedger` consistency.
//!
//! Mechanically verifies that an [`Instrument`] actually executes through
//! `amphion_core::phs::*` primitives (zero silent bypass) and maintains a finite,
//! non-negative, active [`EnergyLedger`] matching its declared primitive topology.

use super::GateResult;
use amphion_core::instruments::Instrument;
use amphion_core::phs::{EnergyLedger, PrimitiveUsageCounters};
use serde::{Deserialize, Serialize};

/// Declared narrow-waist primitive domains required to be nonzero during Gate G9 audit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequiredPrimitives {
    /// Requires nonzero `ModalBank` steps.
    pub modal_bank: bool,
    /// Requires nonzero nonlinear `ModalBank` SAV steps.
    pub modal_sav: bool,
    /// Requires nonzero `LossyBore1D` / `NonlinearEulerHorn1D` waveguide steps.
    pub waveguide: bool,
    /// Requires nonzero `UnitaryFdnBank` steps.
    pub fdn: bool,
    /// Requires nonzero `HelmholtzCavityPort` steps.
    pub helmholtz: bool,
    /// Requires nonzero `DiracJunction` port solves.
    pub dirac_junction: bool,
    /// Requires nonzero `PortExciter` steps.
    pub exciter: bool,
    /// Requires nonzero `amphion-gpu` CubeCL kernel dispatches.
    pub gpu_kernel: bool,
}

impl RequiredPrimitives {
    /// Convenience preset requiring only `ModalBank` execution.
    pub const fn modal_only() -> Self {
        Self {
            modal_bank: true,
            modal_sav: false,
            waveguide: false,
            fdn: false,
            helmholtz: false,
            dirac_junction: false,
            exciter: false,
            gpu_kernel: false,
        }
    }

    /// Convenience preset requiring `ModalBank`, `UnitaryFdnBank`, and `DiracJunction`.
    pub const fn modal_fdn_junction() -> Self {
        Self {
            modal_bank: true,
            modal_sav: false,
            waveguide: false,
            fdn: true,
            helmholtz: false,
            dirac_junction: true,
            exciter: false,
            gpu_kernel: false,
        }
    }
}

/// Detailed telemetry produced by Gate G9 primitive execution & energy-ledger audit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrimitiveAuditReport {
    /// Overall G9 pass/fail verdict.
    pub passed: bool,
    /// Delta `modal_bank_steps` observed during the probe.
    pub delta_modal_bank_steps: u64,
    /// Delta `modal_sav_steps` observed during the probe.
    pub delta_modal_sav_steps: u64,
    /// Delta `waveguide_steps` observed during the probe.
    pub delta_waveguide_steps: u64,
    /// Delta `fdn_steps` observed during the probe.
    pub delta_fdn_steps: u64,
    /// Delta `helmholtz_steps` observed during the probe.
    pub delta_helmholtz_steps: u64,
    /// Delta `dirac_junction_solves` observed during the probe.
    pub delta_dirac_junction_solves: u64,
    /// Delta `exciter_steps` observed during the probe.
    pub delta_exciter_steps: u64,
    /// Delta `gpu_kernel_dispatches` observed during the probe.
    pub delta_gpu_kernel_dispatches: u64,
    /// Total primitive step delta across all domains.
    pub delta_total_steps: u64,
    /// Peak `EnergyLedger::total_j()` observed while excited.
    pub peak_total_energy_j: f64,
    /// Rest `linear_j + wave_j` observed immediately after `reset()`.
    pub rest_linear_wave_energy_j: f64,
    /// Output mono RMS during the probe.
    pub probe_audio_rms: f64,
    /// Detailed failure reasons (empty when passed).
    pub reasons: Vec<String>,
}

/// Runs Gate G9: audits primitive execution deltas and `EnergyLedger` consistency.
pub fn audit_g9_primitive_execution(
    inst: &mut dyn Instrument,
    sample_rate_hz: f64,
    probe_note: u8,
    probe_velocity: f64,
    expression: f64,
    probe_frames: usize,
    required: RequiredPrimitives,
) -> (GateResult, PrimitiveAuditReport) {
    let mut reasons = Vec::new();
    let blk = 128_usize.min(probe_frames.max(1));
    if let Err(e) = inst.prepare(sample_rate_hz, blk) {
        reasons.push(format!("prepare({sample_rate_hz}) failed: {e}"));
    }
    inst.set_lossless_audit(false);
    inst.reset();
    let rest_ledger = inst.energy_ledger();
    let rest_lin_wave = rest_ledger.linear_j + rest_ledger.wave_j;
    check_ledger_fields("rest", rest_ledger, &mut reasons);
    if !(rest_lin_wave.is_finite() && rest_lin_wave <= 1e-10) {
        reasons.push(format!(
            "reset() left nonzero linear+wave energy ({rest_lin_wave:.3e} J)"
        ));
    }

    let before = inst.primitive_usage();
    inst.set_expression(expression);
    inst.note_on(probe_note, probe_velocity);
    let (rms, peak_e) = run_g9_probe_loop(inst, probe_frames, blk, &mut reasons);
    let delta = diff_counters(before, inst.primitive_usage(), &mut reasons);

    if delta.total_steps() < probe_frames as u64 {
        reasons.push(format!(
            "primitive usage total delta {} < probe_frames {} (possible narrow-waist bypass)",
            delta.total_steps(),
            probe_frames
        ));
    }
    check_required_domains(delta, required, &mut reasons);
    if rms > 1e-6 && peak_e <= 1e-18 {
        reasons.push(format!(
            "audible output (rms={rms:.3e}) with zero EnergyLedger stored energy ({peak_e:.3e} J)"
        ));
    }
    if delta.modal_bank_steps > 0 && rms > 1e-6 && peak_e <= rest_ledger.nonlinear_j + 1e-18 {
        reasons.push(format!(
            "ModalBank executed {} steps with audible output but energy did not exceed rest SAV floor",
            delta.modal_bank_steps
        ));
    }
    build_g9_result(delta, peak_e, rest_lin_wave, rms, reasons)
}

fn run_g9_probe_loop(
    inst: &mut dyn Instrument,
    probe_frames: usize,
    blk: usize,
    reasons: &mut Vec<String>,
) -> (f64, f64) {
    let (mut left, mut right) = (vec![0.0_f32; blk], vec![0.0_f32; blk]);
    let mut sq_sum = 0.0_f64;
    let mut peak_e = inst.energy_ledger().total_j();
    let mut done = 0_usize;
    while done < probe_frames {
        let n = (probe_frames - done).min(blk);
        left[..n].fill(0.0);
        right[..n].fill(0.0);
        inst.process_block(&mut left[..n], &mut right[..n]);
        for i in 0..n {
            let m = 0.5 * (f64::from(left[i]) + f64::from(right[i]));
            sq_sum += m * m;
        }
        let led = inst.energy_ledger();
        check_ledger_fields("active", led, reasons);
        if led.total_j().is_finite() {
            peak_e = peak_e.max(led.total_j());
        }
        done += n;
    }
    ((sq_sum / probe_frames.max(1) as f64).sqrt(), peak_e)
}

fn build_g9_result(
    delta: PrimitiveUsageCounters,
    peak_e: f64,
    rest_lin_wave: f64,
    rms: f64,
    reasons: Vec<String>,
) -> (GateResult, PrimitiveAuditReport) {
    let passed = reasons.is_empty();
    let report = PrimitiveAuditReport {
        passed,
        delta_modal_bank_steps: delta.modal_bank_steps,
        delta_modal_sav_steps: delta.modal_sav_steps,
        delta_waveguide_steps: delta.waveguide_steps,
        delta_fdn_steps: delta.fdn_steps,
        delta_helmholtz_steps: delta.helmholtz_steps,
        delta_dirac_junction_solves: delta.dirac_junction_solves,
        delta_exciter_steps: delta.exciter_steps,
        delta_gpu_kernel_dispatches: delta.gpu_kernel_dispatches,
        delta_total_steps: delta.total_steps(),
        peak_total_energy_j: peak_e,
        rest_linear_wave_energy_j: rest_lin_wave,
        probe_audio_rms: rms,
        reasons: reasons.clone(),
    };
    let gate = GateResult {
        gate: "G9_primitive_audit".into(),
        passed,
        summary: format!(
            "delta_total={}, modal={}, sav={}, wg={}, fdn={}, helm={}, dirac={}, exc={}, gpu={}, peak_E={:.3e} J",
            delta.total_steps(),
            delta.modal_bank_steps,
            delta.modal_sav_steps,
            delta.waveguide_steps,
            delta.fdn_steps,
            delta.helmholtz_steps,
            delta.dirac_junction_solves,
            delta.exciter_steps,
            delta.gpu_kernel_dispatches,
            peak_e
        ),
        reasons,
    };
    (gate, report)
}

fn check_ledger_fields(stage: &str, ledger: EnergyLedger, reasons: &mut Vec<String>) {
    let vals = [
        ("linear_j", ledger.linear_j),
        ("nonlinear_j", ledger.nonlinear_j),
        ("wave_j", ledger.wave_j),
        ("dissipated_j", ledger.dissipated_j),
    ];
    for (name, v) in vals {
        if !v.is_finite() || v < -1e-15 {
            reasons.push(format!("EnergyLedger.{name} invalid at {stage}: {v:.3e}"));
        }
    }
    if !ledger.external_work_j.is_finite() {
        reasons.push(format!(
            "EnergyLedger.external_work_j non-finite at {stage}: {}",
            ledger.external_work_j
        ));
    }
}

fn diff_counters(
    before: PrimitiveUsageCounters,
    after: PrimitiveUsageCounters,
    reasons: &mut Vec<String>,
) -> PrimitiveUsageCounters {
    let mut sub = |name: &str, a: u64, b: u64| -> u64 {
        if a < b {
            reasons.push(format!("primitive counter '{name}' decreased ({b} -> {a})"));
            0
        } else {
            a - b
        }
    };
    PrimitiveUsageCounters {
        modal_bank_steps: sub(
            "modal_bank",
            after.modal_bank_steps,
            before.modal_bank_steps,
        ),
        modal_sav_steps: sub("modal_sav", after.modal_sav_steps, before.modal_sav_steps),
        waveguide_steps: sub("waveguide", after.waveguide_steps, before.waveguide_steps),
        fdn_steps: sub("fdn", after.fdn_steps, before.fdn_steps),
        helmholtz_steps: sub("helmholtz", after.helmholtz_steps, before.helmholtz_steps),
        dirac_junction_solves: sub(
            "dirac_junction",
            after.dirac_junction_solves,
            before.dirac_junction_solves,
        ),
        exciter_steps: sub("exciter", after.exciter_steps, before.exciter_steps),
        gpu_kernel_dispatches: sub(
            "gpu_kernel",
            after.gpu_kernel_dispatches,
            before.gpu_kernel_dispatches,
        ),
    }
}

fn check_required_domains(
    delta: PrimitiveUsageCounters,
    req: RequiredPrimitives,
    reasons: &mut Vec<String>,
) {
    let checks = [
        ("modal_bank_steps", req.modal_bank, delta.modal_bank_steps),
        ("modal_sav_steps", req.modal_sav, delta.modal_sav_steps),
        ("waveguide_steps", req.waveguide, delta.waveguide_steps),
        ("fdn_steps", req.fdn, delta.fdn_steps),
        ("helmholtz_steps", req.helmholtz, delta.helmholtz_steps),
        (
            "dirac_junction_solves",
            req.dirac_junction,
            delta.dirac_junction_solves,
        ),
        ("exciter_steps", req.exciter, delta.exciter_steps),
        (
            "gpu_kernel_dispatches",
            req.gpu_kernel,
            delta.gpu_kernel_dispatches,
        ),
    ];
    for (name, needed, count) in checks {
        if needed && count == 0 {
            reasons.push(format!(
                "required primitive counter '{name}' remained 0 during synthesis"
            ));
        }
    }
}
