//! Non-Hardcoded 9-Gate Physics, Passivity, Tribology, Envelope, and Clean-Room Acceptance Oracle.
//! Dynamically audits every CanonicalDiscreteSpec candidate across BOTH f64 & exported gpu_f32 tables:
//!   1. Strict passive modal decay & FDN reflection gain bounds (0, 1), Givens unitarity, and f64<->gpu_f32 table parity
//!   2. Core 88-key 2-DOF C2 wool-crown impact + SAV/longitudinal/Cayley-bridge lossless Hamiltonian conservation
//!   3. 4,096-mode (3,536 upper + 560 core) + 64-ch FWHT closed-box lossless energy conservation
//!   4. Per-step (every single step across 12,800 steps) dissipative free-decay storage-function monotonicity
//!   5. Zero exported recording nuisance / static post-EQ bypass
//!   6. Unseen 5-note held-out Salamander generalization (with nuisance strictly stripped to c = 0)
//!   7. Percussive concert-grand piano envelope gate (attack peak <= 30.0 ms, natural 700 ms sustain)
//!   8. Mechanical ballistic NoteOff key-return, rest passivity (0.0 J), and passive cushioned sustain-pedal gate
//!   9. Nonharmonic keybed wood-knock, soundboard halo, copper-wound longitudinal scrape, and capo/agraffe duplex closure gate

use crate::calibrator::simulate_full_4096_from_core_piano_f64;
use crate::sota_piano::{AmphionMitPiano, PianoPhysicalSpec, LONG_MODES};
use crate::spec::UPPER_PARAM_STRIDE;
use crate::spec::{
    build_full_4096_tables, CanonicalDiscreteSpec, CORE_MODES, FDN_CH, FDN_STRIDE, SR_HOST,
    UPPER_GPU_MODES,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct OracleAuditReport {
    pub mechanical_release_and_rest_passivity_ok: bool,
    pub nonharmonic_tribology_and_wood_closure_ok: bool,
    pub candidate_label: String,
    pub accepted: bool,
    pub passivity_decay_bounds_ok: bool,
    pub gpu_f32_table_sync_max_err: f64,
    pub core_contact_hamiltonian_rel_drift: f64,
    pub core_free_hamiltonian_rel_drift: f64,
    pub core_hamiltonian_ok: bool,
    pub lossless_12800_rel_energy_drift: f64,
    pub lossless_conservation_ok: bool,
    pub dissipative_max_positive_energy_step_rel: f64,
    pub dissipative_monotonic_ok: bool,
    pub exported_nuisance_l2_norm: f64,
    pub zero_post_eq_ok: bool,
    pub held_out_loss: f64,
    pub held_out_loss_vs_prior_delta: f64,
    pub held_out_decay_mae_db: f64,
    pub held_out_generalization_ok: bool,
    pub c3_attack_peak_ms: f64,
    pub c3_sustain_700ms_drop_db: f64,
    pub percussive_piano_envelope_ok: bool,
    pub rejection_reasons: Vec<String>,
}

pub fn measure_envelope_5ms_metrics(mono_48k: &[f64]) -> (f64, f64) {
    let win = 240usize; // 5.0 ms @ 48 kHz
    let hop = 120usize; // 2.5 ms hop
    if mono_48k.len() < win * 4 {
        return (999.0, 999.0);
    }
    let mut rms_db = Vec::with_capacity(mono_48k.len() / hop);
    let mut peak_db = -200.0_f64;
    for start in (0..=(mono_48k.len() - win)).step_by(hop) {
        let mut s2 = 0.0_f64;
        for &v in &mono_48k[start..(start + win)] {
            s2 += v * v;
        }
        let db = 10.0 * (s2 / (win as f64) + 1.0e-24).log10();
        if db > peak_db {
            peak_db = db;
        }
        rms_db.push((start, db));
    }
    let onset_thresh = peak_db - 35.0;
    let onset_sample = rms_db
        .iter()
        .find(|&&(_, db)| db >= onset_thresh)
        .map(|&(s, _)| s)
        .unwrap_or(0);
    let search_end = (onset_sample + (0.250 * SR_HOST) as usize).min(mono_48k.len());
    let mut local_peak_db = -200.0_f64;
    let mut peak_sample = onset_sample;
    for &(s, db) in &rms_db {
        if s >= onset_sample && s <= search_end && db > local_peak_db {
            local_peak_db = db;
            peak_sample = s;
        }
    }
    let first_impact_sample = rms_db
        .iter()
        .find(|&&(s, db)| s >= onset_sample && s <= peak_sample && db >= local_peak_db - 0.6)
        .map(|&(s, _)| s)
        .unwrap_or(peak_sample);
    let attack_peak_ms =
        ((first_impact_sample.saturating_sub(onset_sample)) as f64) * 1000.0 / SR_HOST;

    let s_lo = onset_sample + (0.660 * SR_HOST) as usize;
    let s_hi = onset_sample + (0.740 * SR_HOST) as usize;
    let mut sust_acc = 0.0_f64;
    let mut sust_cnt = 0usize;
    for &(s, db) in &rms_db {
        if s >= s_lo && s <= s_hi {
            sust_acc += db;
            sust_cnt += 1;
        }
    }
    let sust_db = if sust_cnt > 0 {
        sust_acc / (sust_cnt as f64)
    } else {
        rms_db
            .last()
            .map(|&(_, d)| d)
            .unwrap_or(local_peak_db - 40.0)
    };
    let drop_700ms_db = local_peak_db - sust_db;
    (attack_peak_ms, drop_700ms_db)
}

pub fn audit_candidate_spec(
    candidate_label: &str,
    spec: &CanonicalDiscreteSpec,
    held_out_loss: f64,
    prior_held_out_loss: f64,
    held_out_decay_mae_db: f64,
    prior_held_out_decay_mae_db: f64,
) -> OracleAuditReport {
    let mut reasons = Vec::new();

    // Gate 1: Strict passive modal decay, FDN reflection bounds, Givens unitarity,
    // AND exact f64 <-> exported gpu_f32 table consistency across upper_params, core_rad, fdn_lens, fdn_params!
    let mut decay_ok = spec.ops_f64.core_rad_scale.len() == CORE_MODES
        && spec.gpu_f32.upper_params.len() == UPPER_GPU_MODES * UPPER_PARAM_STRIDE
        && spec.gpu_f32.core_rad.len() == CORE_MODES * 4
        && spec.gpu_f32.fdn_lens.len() == FDN_CH
        && spec.gpu_f32.fdn_params.len() == FDN_CH * 5;

    for &g in &spec.ops_f64.core_rad_scale {
        if !(g.is_finite() && (0.25..=3.0).contains(&g)) {
            decay_ok = false;
        }
    }
    for &d in &spec.ops_f64.proto_decay {
        if !(d.is_finite() && d > 0.0 && d < 1.0) {
            decay_ok = false;
        }
    }
    for row in spec.gpu_f32.upper_params.chunks_exact(UPPER_PARAM_STRIDE) {
        let cs = row[0] as f64;
        let sn = row[1] as f64;
        let dc = row[2] as f64;
        if !(row.iter().all(|v| v.is_finite())
            && dc > 0.0
            && dc < 1.0
            && ((cs * cs + sn * sn) - 1.0).abs() < 1.0e-5)
        {
            decay_ok = false;
        }
    }
    for c in 0..FDN_CH {
        let fg64 = spec.ops_f64.fdn_gain[c];
        let cs64 = spec.ops_f64.fdn_cos[c];
        let sn64 = spec.ops_f64.fdn_sin[c];
        let len64 = spec.ops_f64.fdn_lens[c] as usize;
        let len32 = spec.gpu_f32.fdn_lens.get(c).copied().unwrap_or(0) as usize;
        let fp_base = c * 5;
        let cs32 = spec.gpu_f32.fdn_params.get(fp_base).copied().unwrap_or(0.0) as f64;
        let sn32 = spec
            .gpu_f32
            .fdn_params
            .get(fp_base + 1)
            .copied()
            .unwrap_or(0.0) as f64;
        let fg32 = spec
            .gpu_f32
            .fdn_params
            .get(fp_base + 2)
            .copied()
            .unwrap_or(0.0) as f64;

        if !(fg64.is_finite()
            && fg64 > 0.0
            && fg64 < 1.0
            && ((cs64 * cs64 + sn64 * sn64) - 1.0).abs() < 1.0e-10
            && fg32.is_finite()
            && fg32 > 0.0
            && fg32 < 1.0
            && ((cs32 * cs32 + sn32 * sn32) - 1.0).abs() < 1.0e-5
            && len64 >= 1
            && len64 <= FDN_STRIDE
            && len32 == len64)
        {
            decay_ok = false;
        }
    }

    for slice in [
        &spec.ops_f64.core_rad_lv,
        &spec.ops_f64.core_rad_ld,
        &spec.ops_f64.core_rad_rv,
        &spec.ops_f64.core_rad_rd,
        &spec.ops_f64.proto_freqs_hz,
        &spec.ops_f64.proto_cos,
        &spec.ops_f64.proto_sin,
        &spec.ops_f64.proto_bw_v,
        &spec.ops_f64.proto_bw_h,
        &spec.ops_f64.proto_bw_chassis,
        &spec.ops_f64.proto_bw_duplex,
        &spec.ops_f64.proto_rad_l,
        &spec.ops_f64.proto_rad_r,
        &spec.ops_f64.fdn_rad_l,
        &spec.ops_f64.fdn_rad_r,
    ] {
        if !slice.iter().all(|v| v.is_finite()) {
            decay_ok = false;
        }
    }
    if !(spec.gpu_f32.upper_params.iter().all(|v| v.is_finite())
        && spec.gpu_f32.core_rad.iter().all(|v| v.is_finite())
        && spec.gpu_f32.fdn_params.iter().all(|v| v.is_finite()))
    {
        decay_ok = false;
    }

    let (_, expected_gpu_f32) = build_full_4096_tables(&spec.ops_f64);
    let mut max_sync_err = 0.0_f64;
    let accum_sync_diff = |cur: &mut f64, ok: &mut bool, a: f32, b: f32| {
        if !(a.is_finite() && b.is_finite()) {
            *ok = false;
            *cur = f64::INFINITY;
        } else {
            let d = ((a as f64) - (b as f64)).abs();
            if d > *cur {
                *cur = d;
            }
        }
    };
    for (&a, &b) in spec
        .gpu_f32
        .upper_params
        .iter()
        .zip(expected_gpu_f32.upper_params.iter())
    {
        accum_sync_diff(&mut max_sync_err, &mut decay_ok, a, b);
    }
    for (&a, &b) in spec
        .gpu_f32
        .core_rad
        .iter()
        .zip(expected_gpu_f32.core_rad.iter())
    {
        accum_sync_diff(&mut max_sync_err, &mut decay_ok, a, b);
    }
    for (&a, &b) in spec
        .gpu_f32
        .fdn_params
        .iter()
        .zip(expected_gpu_f32.fdn_params.iter())
    {
        accum_sync_diff(&mut max_sync_err, &mut decay_ok, a, b);
    }
    if !(max_sync_err.is_finite() && max_sync_err <= 5.0e-6) {
        decay_ok = false;
    }
    if !decay_ok {
        reasons.push(format!(
            "Passivity bounds or f64<->gpu_f32 table parity failed (max_sync_err = {:.3e})",
            max_sync_err
        ));
    }

    // Gate 2: Core 88-key 2-DOF C2 wool-crown contact + SAV/longitudinal/Cayley-bridge lossless Hamiltonian conservation
    let mut phys_spec = PianoPhysicalSpec::from_json_str(&spec.sota_physical_spec_json, Some(1));
    phys_spec.solver.worker_threads = 1;
    let mut lossless_piano = AmphionMitPiano::from_spec(SR_HOST, phys_spec.clone());
    lossless_piano.enable_lossless_hamiltonian_audit_mode();
    lossless_piano.set_pedal(1.0);
    lossless_piano.note_on(45, 112);
    lossless_piano.note_on(60, 102);
    lossless_piano.note_on(72, 96);
    let h_strike0 = lossless_piano.coupled_free_hamiltonian_j().max(1.0e-15);
    let mut strike_blk = vec![[0.0_f64; 2]; 450];
    lossless_piano.process_block(&mut strike_blk);
    let h_strike1 = lossless_piano.coupled_free_hamiltonian_j();
    let contact_ham_drift = (h_strike1 - h_strike0).abs() / h_strike0;

    let mut warmup_blk = vec![[0.0_f64; 2]; 1150];
    lossless_piano.process_block(&mut warmup_blk);
    let h_free0 = lossless_piano.coupled_free_hamiltonian_j().max(1.0e-15);
    let mut free_blk = vec![[0.0_f64; 2]; 2000];
    lossless_piano.process_block(&mut free_blk);
    let h_free1 = lossless_piano.coupled_free_hamiltonian_j();
    let free_ham_drift = (h_free1 - h_free0).abs() / h_free0;
    let _ = LONG_MODES;

    let core_ham_ok = contact_ham_drift.is_finite()
        && free_ham_drift.is_finite()
        && contact_ham_drift < 1.0e-11
        && free_ham_drift < 1.0e-11;
    if !core_ham_ok {
        reasons.push(format!(
            "Core coupled C2 wool-crown contact ({:.3e}) or free SAV/Cayley ({:.3e}) Hamiltonian drift exceeded 1e-11",
            contact_ham_drift, free_ham_drift
        ));
    }

    // Gate 3 & Gate 4: 3,536-mode upper orthotropic bank + 64-ch FWHT closed-box lossless & EVERY-STEP dissipative audit
    let (lossless_drift, max_pos_dissip_rel) = run_upper_fdn_energy_probe(spec);
    let lossless_ok = lossless_drift < 1.0e-11;
    if !lossless_ok {
        reasons.push(format!(
            "Upper 3,536-mode + 64-ch FWHT 12,800-step lossless drift {:.3e} exceeded 1e-11",
            lossless_drift
        ));
    }
    let dissip_ok = max_pos_dissip_rel <= 1.0e-11;
    if !dissip_ok {
        reasons.push(format!(
            "Per-step dissipative free-decay trajectory generated positive energy step {:.3e}",
            max_pos_dissip_rel
        ));
    }

    // Gate 5: Zero exported recording nuisance / static post-EQ bypass
    let nuis_norm = spec
        .exported_nuisance_c
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    let zero_eq_ok = spec.post_eq_bypass && nuis_norm == 0.0;
    if !zero_eq_ok {
        reasons.push(format!(
            "Non-zero exported nuisance / static post-EQ detected (L2 norm = {:.4}, bypass = {})",
            nuis_norm, spec.post_eq_bypass
        ));
    }

    // Gate 6: Unseen 5-note held-out generalization (evaluated strictly with c = 0)
    let delta_loss = held_out_loss - prior_held_out_loss;
    let gen_ok = held_out_loss.is_finite()
        && held_out_loss < prior_held_out_loss - 0.05
        && held_out_decay_mae_db <= prior_held_out_decay_mae_db + 0.15;
    if !gen_ok {
        reasons.push(format!(
            "Held-out unseen-note generalization failed (loss {:.4} vs prior {:.4}, decay MAE {:.3} dB vs prior {:.3} dB)",
            held_out_loss, prior_held_out_loss, held_out_decay_mae_db, prior_held_out_decay_mae_db
        ));
    }

    // Gate 7: Percussive Concert-Grand Piano Envelope Gate (rejects > 30 ms bowed-cello swell or dead sustain!)
    let c3_lr = simulate_full_4096_from_core_piano_f64(&phys_spec, spec, 48, 95, 40_800);
    let finite_ok = c3_lr.iter().all(|s| s[0].is_finite() && s[1].is_finite());
    let c3_mono: Vec<f64> = c3_lr.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
    let (att_ms, drop_700_db) = measure_envelope_5ms_metrics(&c3_mono);
    let env_ok = finite_ok && att_ms <= 30.0 && (7.5..=24.5).contains(&drop_700_db);
    if !finite_ok {
        reasons.push("Non-finite audio sample produced during C3 forward synthesis".to_string());
    }
    if !env_ok {
        reasons.push(format!(
            "Percussive piano envelope gate failed: C3 attack peak {:.2} ms (must be <= 30.0 ms, anti-cello gate) or 700 ms drop {:.2} dB outside [7.5, 24.5] dB",
            att_ms, drop_700_db
        ));
    }

    // Gate 8 & Gate 9: Live mechanical release/rest/pedal passivity & 48 kHz comb-notched nonharmonic closure
    let live = crate::sota_piano::run_live_tribology_probes(&phys_spec);
    let mechanical_release_and_rest_passivity_ok =
        live["rest_pass"] == true && live["release_pass"] == true && live["pedal_pass"] == true;
    let nonharmonic_tribology_and_wood_closure_ok = live["acoustic_pass"] == true;
    if !mechanical_release_and_rest_passivity_ok {
        reasons.push("Mechanical release/rest/pedal gate failed".into());
    }
    if !nonharmonic_tribology_and_wood_closure_ok {
        reasons.push("Nonharmonic acoustic closure gate failed".into());
    }
    let accepted = decay_ok
        && core_ham_ok
        && lossless_ok
        && dissip_ok
        && zero_eq_ok
        && gen_ok
        && env_ok
        && mechanical_release_and_rest_passivity_ok
        && nonharmonic_tribology_and_wood_closure_ok;

    OracleAuditReport {
        mechanical_release_and_rest_passivity_ok,
        nonharmonic_tribology_and_wood_closure_ok,
        candidate_label: candidate_label.to_string(),
        accepted,
        passivity_decay_bounds_ok: decay_ok,
        gpu_f32_table_sync_max_err: max_sync_err,
        core_contact_hamiltonian_rel_drift: contact_ham_drift,
        core_free_hamiltonian_rel_drift: free_ham_drift,
        core_hamiltonian_ok: core_ham_ok,
        lossless_12800_rel_energy_drift: lossless_drift,
        lossless_conservation_ok: lossless_ok,
        dissipative_max_positive_energy_step_rel: max_pos_dissip_rel,
        dissipative_monotonic_ok: dissip_ok,
        exported_nuisance_l2_norm: nuis_norm,
        zero_post_eq_ok: zero_eq_ok,
        held_out_loss,
        held_out_loss_vs_prior_delta: delta_loss,
        held_out_decay_mae_db,
        held_out_generalization_ok: gen_ok,
        c3_attack_peak_ms: (att_ms * 100.0).round() / 100.0,
        c3_sustain_700ms_drop_db: (drop_700_db * 100.0).round() / 100.0,
        percussive_piano_envelope_ok: env_ok,
        rejection_reasons: reasons,
    }
}

fn run_upper_fdn_energy_probe(spec: &CanonicalDiscreteSpec) -> (f64, f64) {
    let steps = 12_800usize;
    let (upper_f64, _) = build_full_4096_tables(&spec.ops_f64);
    let run_mode = |lossless: bool| -> (f64, f64) {
        let mut q = vec![0.0_f64; UPPER_GPU_MODES];
        let mut p = vec![0.0_f64; UPPER_GPU_MODES];
        for m in 0..256 {
            p[m] = 0.20 / (1.0 + 0.05 * (m as f64));
        }
        let mut fdn = vec![0.0_f64; FDN_CH * FDN_STRIDE];
        let mut ptrs = [0usize; FDN_CH];
        let mut fdn_e = 0.0_f64;

        let modal_energy = |q: &[f64], p: &[f64]| -> f64 {
            let mut e = 0.0;
            for i in 0..UPPER_GPU_MODES {
                e += 0.5 * (q[i] * q[i] + p[i] * p[i]);
            }
            e
        };

        let e0 = (modal_energy(&q, &p) + fdn_e).max(1.0e-15);
        let mut e_prev = e0;
        let mut max_pos_step = 0.0_f64;

        for _step in 0..steps {
            for m in 0..UPPER_GPU_MODES {
                let row = &upper_f64[m];
                let q0 = q[m];
                let p0 = p[m];
                let dc = if lossless { 1.0 } else { row[2] };
                q[m] = dc * (row[0] * q0 + row[1] * p0);
                p[m] = dc * (row[0] * p0 - row[1] * q0);
            }
            let mut w_old = [0.0_f64; FDN_CH];
            let mut wmix = [0.0_f64; FDN_CH];
            for c in 0..FDN_CH {
                let w = fdn[c * FDN_STRIDE + ptrs[c]];
                w_old[c] = w;
                wmix[c] = w;
            }
            let mut h = 1usize;
            while h < FDN_CH {
                for base in (0..FDN_CH).step_by(2 * h) {
                    for j in 0..h {
                        let a = wmix[base + j];
                        let b = wmix[base + j + h];
                        wmix[base + j] = a + b;
                        wmix[base + j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for c in 0..FDN_CH {
                let wm = wmix[c] * 0.125;
                let vb = p[c];
                let gain = if lossless {
                    1.0
                } else {
                    spec.ops_f64.fdn_gain[c]
                };
                let cs = spec.ops_f64.fdn_cos[c];
                let sn = spec.ops_f64.fdn_sin[c];
                p[c] = cs * vb + sn * wm;
                let w_new = gain * (cs * wm - sn * vb);
                fdn[c * FDN_STRIDE + ptrs[c]] = w_new;
                fdn_e += 0.5 * (w_new * w_new - w_old[c] * w_old[c]);
                ptrs[c] += 1;
                if ptrs[c] >= (spec.ops_f64.fdn_lens[c] as usize) {
                    ptrs[c] = 0;
                }
            }

            // Checked at EVERY single discrete step (all 12,800 steps, zero subsampling!)
            let e_cur = modal_energy(&q, &p) + fdn_e;
            let d_rel = (e_cur - e_prev) / e0;
            if d_rel > max_pos_step {
                max_pos_step = d_rel;
            }
            e_prev = e_cur;
        }

        let mut exact_fdn_e = 0.0_f64;
        for c in 0..FDN_CH {
            let len = spec.ops_f64.fdn_lens[c] as usize;
            for i in 0..len {
                let w = fdn[c * FDN_STRIDE + i];
                exact_fdn_e += 0.5 * w * w;
            }
        }
        let inc_err_rel = (fdn_e - exact_fdn_e).abs() / e0;
        if !(inc_err_rel.is_finite() && inc_err_rel <= 1.0e-11) {
            return (f64::INFINITY, f64::INFINITY);
        }
        let e_end = modal_energy(&q, &p) + exact_fdn_e;
        ((e_end - e0).abs() / e0, max_pos_step)
    };

    let (drift_lossless, _) = run_mode(true);
    let (_, max_pos_dissip) = run_mode(false);
    (drift_lossless, max_pos_dissip)
}
