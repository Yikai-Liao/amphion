//! Comprehensive physics, passivity, real-time, and preset verification suite for
//! [`BowedCello`] and [`ClassicalGuitar`] (`amphion-core::instruments::chordophones`).

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::guitar::{
    GUITAR_PARAM_BOUNDS, GUITAR_PARAM_COUNT, GuitarPhysicalParams,
};
use amphion_core::instruments::chordophones::{
    BowedCello, ChordophoneGpuBodyTables, ClassicalGuitar,
};
use amphion_core::instruments::{Instrument, PassiveBodyBpttPreset, PhysicalCalibrationPreset};
use amphion_core::phs::FdnMixerKind;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::path::PathBuf;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;
const CANONICAL_SRS: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

fn preset_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets")
        .join(name)
}

fn verify_gpu_tables_passive(tbl: &ChordophoneGpuBodyTables, expected_modes: usize) {
    assert_eq!(tbl.upper_modes, expected_modes);
    assert_eq!(tbl.fdn_channels, 16);
    assert_eq!(tbl.mixer_kind, FdnMixerKind::Fwht16);
    assert_eq!(tbl.upper_params_f32.len(), expected_modes * 7);
    assert_eq!(tbl.fdn_lens.len(), 16);
    assert_eq!(tbl.fdn_params_f32.len(), 16 * 5);

    for m in 0..expected_modes {
        let base = m * 7;
        let cs = f64::from(tbl.upper_params_f32[base]);
        let sn = f64::from(tbl.upper_params_f32[base + 1]);
        let dc = f64::from(tbl.upper_params_f32[base + 2]);
        assert!(cs.is_finite() && sn.is_finite() && dc.is_finite());
        let unit_err = (cs * cs + sn * sn - 1.0).abs();
        assert!(
            unit_err < 2e-5,
            "mode {m} rotation non-unitary: {unit_err:.3e}"
        );
        assert!(dc > 0.0 && dc < 1.0, "mode {m} decay non-passive: {dc}");
        for j in 3..7 {
            assert!(tbl.upper_params_f32[base + j].is_finite());
        }
    }
    for ch in 0..16 {
        assert!(tbl.fdn_lens[ch] > 0);
        let base = ch * 5;
        let fcos = f64::from(tbl.fdn_params_f32[base]);
        let fsin = f64::from(tbl.fdn_params_f32[base + 1]);
        let fgain = f64::from(tbl.fdn_params_f32[base + 2]);
        assert!((fcos * fcos + fsin * fsin - 1.0).abs() < 2e-5);
        assert!(fgain > 0.0 && fgain < 1.0);
    }
}

fn rms_stereo(left: &[f32], right: &[f32]) -> f64 {
    let n = left.len().min(right.len()).max(1);
    let sum: f64 = left[..n]
        .iter()
        .zip(&right[..n])
        .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
        .sum();
    (sum / n as f64).sqrt()
}

fn assert_lossless_conservation(
    inst: &mut dyn Instrument,
    note: u8,
    velocity: f64,
    is_self_sustained: bool,
) {
    inst.reset();
    inst.set_lossless_audit(true);
    inst.set_pedal(1.0);
    inst.set_expression(if is_self_sustained { 0.0 } else { 1.0 });
    inst.note_on(note, velocity);

    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    if is_self_sustained {
        inst.set_expression(0.8);
        inst.process_block(&mut l, &mut r);
        inst.set_expression(0.0);
        inst.note_off(note);
    } else if inst.energy_ledger().linear_j <= 1e-15 {
        // Live real-time pluck exciter: advance through the compliant draw & release phase
        // until external finger work drops strictly to zero before auditing lossless decay.
        for _ in 0..8 {
            inst.process_block(&mut l, &mut r);
            let led = inst.energy_ledger();
            if led.linear_j > 1e-12 && led.external_work_j.abs() <= 1e-18 {
                break;
            }
        }
    }
    let e0 = inst.energy_ledger().total_j();
    assert!(
        e0.is_finite() && e0 > 1e-18,
        "initial lossless energy too small: {e0:.3e}"
    );

    let mut max_rel_drift = 0.0_f64;
    for _ in 0..32 {
        inst.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = inst.energy_ledger().total_j();
        assert!(e.is_finite());
        max_rel_drift = max_rel_drift.max((e - e0).abs() / e0);
    }
    inst.set_lossless_audit(false);
    assert!(
        max_rel_drift < 1e-10,
        "lossless Hamiltonian drift {max_rel_drift:.3e} exceeded 1e-10"
    );
}

#[test]
fn cello_lossless_dissipative_and_narrow_waist_contracts() {
    let mut cello = BowedCello::new(SR_48K).expect("build BowedCello");
    assert_lossless_conservation(&mut cello, 50, 0.78, true);

    // Dissipative passivity & power balance over active bowing + release.
    cello.reset();
    cello.set_expression(0.85);
    cello.note_on(50, 0.78);
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    let mut prev_e = cello.energy_ledger().total_j();
    for blk in 0..40 {
        if blk == 24 {
            cello.note_off(50);
        }
        cello.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = cello.energy_ledger();
        let e = led.total_j();
        assert!(e.is_finite() && led.dissipated_j >= -1e-12);
        let residual = e - prev_e + led.dissipated_j - led.external_work_j;
        let tol = 1e-6 * prev_e.max(e).max(1.0);
        assert!(
            residual <= tol,
            "cello power balance violated at block {blk}: residual={residual:.3e}, tol={tol:.3e}"
        );
        prev_e = e;
    }

    let usage = cello.primitive_usage();
    assert!(usage.modal_bank_steps > 0);
    assert!(usage.modal_sav_steps > 0);
    assert!(usage.fdn_steps > 0);
    assert!(usage.helmholtz_steps > 0);
    assert!(usage.dirac_junction_solves > 0);
    assert!(usage.exciter_steps > 0);
    verify_gpu_tables_passive(&cello.gpu_body_tables(), 512);
}

#[test]
fn cello_velocity_dynamics_monotonic_and_all_four_strings() {
    let measure_note = |note: u8, vel: f64| -> f64 {
        let mut cello = BowedCello::new(SR_48K).expect("build BowedCello");
        cello.note_on(note, vel);
        let mut l = vec![0.0_f32; 128];
        let mut r = vec![0.0_f32; 128];
        let mut sustain_l = Vec::new();
        let mut sustain_r = Vec::new();
        for blk in 0..160 {
            cello.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|v| v.is_finite()));
            if blk >= 90 {
                sustain_l.extend_from_slice(&l);
                sustain_r.extend_from_slice(&r);
            }
        }
        rms_stereo(&sustain_l, &sustain_r)
    };

    // Guard against Stribeck velocity inversion: forte must be strictly louder than piano.
    let rms_piano = measure_note(50, 0.35);
    let rms_forte = measure_note(50, 0.85);
    assert!(rms_piano > 1e-4, "piano cello too quiet: {rms_piano:.3e}");
    assert!(
        rms_forte > rms_piano * 1.4,
        "cello velocity dynamics inverted/compressed: piano={rms_piano:.4}, forte={rms_forte:.4}"
    );

    // All 4 open strings (C2=36, G2=43, D3=50, A3=57) must sustain cleanly.
    for midi in [36_u8, 43, 50, 57] {
        let rms = measure_note(midi, 0.72);
        assert!(
            rms > 1e-3,
            "cello open string MIDI {midi} failed to sustain: rms={rms:.3e}"
        );
    }
}

#[test]
fn guitar_lossless_dissipative_polyphony_and_dynamics() {
    let mut guitar = ClassicalGuitar::new(SR_48K).expect("build ClassicalGuitar");
    assert_lossless_conservation(&mut guitar, 59, 0.78, false);

    // Live real-time pluck draw + unforced passive free decay must obey exact analytical power
    // balance (`E_after - E_before + dissipated_j - external_work_j == 0`) at EVERY block
    // (zero back-solving), and strictly dissipate energy once released (`external_work_j == 0`).
    guitar.reset();
    guitar.note_on(52, 0.82);
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    let mut prev_e = guitar.energy_ledger().total_j();
    let mut prev_inst_e = guitar.energy_ledger().linear_j + guitar.energy_ledger().nonlinear_j;
    let mut saw_live_work = false;
    let mut free_decay_blocks = 0_usize;
    for blk in 0..56 {
        let was_engaged = guitar.any_pluck_engaged();
        guitar.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = guitar.energy_ledger();
        let e = led.total_j();
        if led.external_work_j > 1e-9 {
            saw_live_work = true;
        }
        assert!(
            led.dissipated_j >= 0.0,
            "negative dissipation: {}",
            led.dissipated_j
        );
        let residual = (e - prev_e + led.dissipated_j - led.external_work_j).abs();
        let tol = 1e-5 * prev_e.max(e).max(led.external_work_j.abs()).max(1e-12);
        assert!(
            residual <= tol,
            "guitar Gate-G3 analytical power balance violated at block {blk}: resid={residual:.3e}, tol={tol:.3e} (dE={:.3e}, diss={:.3e}, ext={:.3e})",
            e - prev_e,
            led.dissipated_j,
            led.external_work_j
        );
        if !was_engaged && !guitar.any_pluck_engaged() {
            // With strictly feed-forward room acoustics, room input work enters `external_work_j`,
            // while the instrument's mechanical energy (`linear_j + nonlinear_j`) strictly decays.
            let inst_e = led.linear_j + led.nonlinear_j;
            assert!(
                inst_e <= prev_inst_e + 1e-9 * prev_inst_e.max(1e-12),
                "guitar passive mechanical energy grew at block {blk}: {prev_inst_e:.6e} -> {inst_e:.6e}"
            );
            free_decay_blocks += 1;
        }
        prev_inst_e = led.linear_j + led.nonlinear_j;
        prev_e = e;
    }
    assert!(
        saw_live_work,
        "live PluckExciter never performed real-time finger work"
    );
    assert!(
        free_decay_blocks >= 40,
        "pluck stayed engaged too long: free={free_decay_blocks}"
    );
    assert!(prev_e > 1e-9, "post-pluck energy too small");

    // Verify true dry `room_mix == 0.0` decoupling: zero FDN energy & zero GPU wet port.
    guitar.reset();
    guitar.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    guitar.note_on(59, 0.85);
    for _ in 0..16 {
        guitar.process_block(&mut l, &mut r);
    }
    assert!(
        guitar.energy_ledger().wave_j <= 1e-18,
        "guitar dry mode leaked FDN energy: {:.3e}",
        guitar.energy_ledger().wave_j
    );
    let dry_tbl = guitar.gpu_body_tables();
    for ch in 0..dry_tbl.fdn_channels {
        let base = ch * 5;
        assert_eq!(dry_tbl.fdn_params_f32[base], 1.0);
        assert_eq!(dry_tbl.fdn_params_f32[base + 1], 0.0);
        assert_eq!(dry_tbl.fdn_params_f32[base + 3], 0.0);
        assert_eq!(dry_tbl.fdn_params_f32[base + 4], 0.0);
    }
    guitar.set_macros(&MacroParams::default());

    // Monotonic pluck dynamics + 3-voice Asturias polyphony (E3 + B3 + C4).
    let measure_pluck = |vel: f64| -> f64 {
        let mut g = ClassicalGuitar::new(SR_48K).expect("build ClassicalGuitar");
        g.note_on(59, vel);
        let mut bl = vec![0.0_f32; 2048];
        let mut br = vec![0.0_f32; 2048];
        g.process_block(&mut bl, &mut br);
        rms_stereo(&bl, &br)
    };
    let soft = measure_pluck(0.30);
    let loud = measure_pluck(0.90);
    assert!(
        soft > 1e-4 && loud > soft * 1.8,
        "guitar dynamics weak: soft={soft:.4}, loud={loud:.4}"
    );

    guitar.reset();
    guitar.note_on(52, 0.85);
    guitar.note_on(59, 0.55);
    guitar.note_on(60, 0.78);
    let mut poly_rms = 0.0_f64;
    for _ in 0..8 {
        guitar.process_block(&mut l, &mut r);
        poly_rms = poly_rms.max(rms_stereo(&l, &r));
    }
    assert!(
        poly_rms > 1e-3,
        "3-voice polyphony too quiet: {poly_rms:.3e}"
    );

    // Verify active unilateral fret-buzz collision preserves analytical Gate-G3 passivity
    // (tight low-action clearance + fortissimo E2 bass pluck exercising Hunt-Crossley contact).
    let mut buzz_params = *guitar.physical_params();
    buzz_params.fret_clearance_mm = 0.85;
    buzz_params.pluck_force_max_n = 8.5;
    let mut buzz_g = ClassicalGuitar::with_params(SR_48K, buzz_params).expect("buzz guitar");
    buzz_g.note_on(40, 1.0);
    let mut prev_eb = buzz_g.energy_ledger().total_j();
    let mut prev_inst_eb = buzz_g.energy_ledger().linear_j + buzz_g.energy_ledger().nonlinear_j;
    let mut peak_eb = 0.0_f64;
    for blk in 0..40 {
        let was_engaged = buzz_g.any_pluck_engaged();
        buzz_g.process_block(&mut l, &mut r);
        let led = buzz_g.energy_ledger();
        let e = led.total_j();
        peak_eb = peak_eb.max(e);
        assert!(led.dissipated_j >= 0.0);
        let residual = (e - prev_eb + led.dissipated_j - led.external_work_j).abs();
        let tol = 1e-5 * prev_eb.max(e).max(led.external_work_j.abs()).max(1e-12);
        assert!(
            residual <= tol,
            "guitar fret-buzz analytical Gate-G3 balance violated at block {blk}: resid={residual:.3e} > tol={tol:.3e}"
        );
        if !was_engaged && !buzz_g.any_pluck_engaged() {
            let inst_e = led.linear_j + led.nonlinear_j;
            assert!(
                inst_e <= prev_inst_eb + 1e-8 * prev_inst_eb.max(1e-12),
                "guitar fret-buzz mechanical energy grew at block {blk}: {prev_inst_eb:.6e} -> {inst_e:.6e}"
            );
        }
        prev_inst_eb = led.linear_j + led.nonlinear_j;
        prev_eb = e;
    }
    assert!(
        peak_eb > 1e-4,
        "fortissimo bass pluck energy too small: {peak_eb:.3e}"
    );

    let usage = guitar.primitive_usage();
    assert!(usage.modal_bank_steps > 0);
    assert!(usage.modal_sav_steps > 0);
    assert_eq!(guitar.body().fdn_delay_lengths().len(), 16);
    assert!(
        guitar.body().back_bank.is_some(),
        "guitar must use coupled back plate"
    );
    assert!(
        guitar.body().cavity.is_some(),
        "guitar must use Helmholtz cavity"
    );
    assert_eq!(guitar.body().top_bank.padded_len, 128);
    assert_eq!(
        guitar
            .body()
            .back_bank
            .as_ref()
            .expect("back plate")
            .padded_len,
        16
    );
    assert!(usage.helmholtz_steps > 0);
    assert!(usage.dirac_junction_solves > 0);
    assert!(usage.exciter_steps > 0);
    verify_gpu_tables_passive(&guitar.gpu_body_tables(), 512);
}

#[test]
fn cello_and_guitar_zero_alloc_multi_sr_macro_identity_and_presets() {
    let mut cello = BowedCello::new(SR_48K).expect("build BowedCello");
    let mut guitar = ClassicalGuitar::new(SR_48K).expect("build ClassicalGuitar");
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    let default_macros = MacroParams::default();

    // Audio-thread zero-allocation contract across all real-time entry points.
    assert_no_alloc(|| {
        cello.note_on(50, 0.75);
        cello.set_expression(0.8);
        cello.set_pitch_bend(0.25);
        cello.set_pedal(0.0);
        cello.set_macros(&default_macros);
        cello.process_block(&mut l, &mut r);
        cello.note_off(50);
        cello.process_block(&mut l, &mut r);
        cello.reset();
        let _ = cello.prepare(44_100.0, 128);

        guitar.note_on(59, 0.75);
        guitar.set_expression(0.9);
        guitar.set_pitch_bend(-0.5);
        guitar.set_pedal(1.0);
        guitar.set_macros(&default_macros);
        guitar.process_block(&mut l, &mut r);
        guitar.note_off(59);
        guitar.process_block(&mut l, &mut r);
        guitar.reset();
        let _ = guitar.prepare(44_100.0, 128);
    });

    // Reject invalid sample rates gracefully, accept all canonical SRs.
    assert!(cello.prepare(0.0, 128).is_err());
    assert!(cello.prepare(f64::NAN, 128).is_err());
    assert!(guitar.prepare(-48_000.0, 128).is_err());
    for sr in CANONICAL_SRS {
        cello.prepare(sr, 128).expect("cello prepare");
        cello.reset();
        cello.note_on(50, 0.75);
        cello.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));

        guitar.prepare(sr, 128).expect("guitar prepare");
        guitar.reset();
        guitar.note_on(59, 0.75);
        guitar.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    }

    // Macro identity at default 0.5 + NaN control resilience.
    let mut c_ref = BowedCello::new(SR_48K).expect("cello ref");
    let mut c_mac = BowedCello::new(SR_48K).expect("cello mac");
    c_mac.set_macros(&MacroParams::default());
    c_ref.note_on(50, 0.75);
    c_mac.note_on(50, 0.75);
    let (mut l1, mut r1, mut l2, mut r2) = (
        vec![0.0_f32; 256],
        vec![0.0_f32; 256],
        vec![0.0_f32; 256],
        vec![0.0_f32; 256],
    );
    c_ref.process_block(&mut l1, &mut r1);
    c_mac.process_block(&mut l2, &mut r2);
    let max_diff = l1
        .iter()
        .zip(&l2)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "default macros altered cello output: {max_diff:.3e}"
    );

    c_mac.set_expression(f64::NAN);
    c_mac.set_pitch_bend(f64::INFINITY);
    c_mac.process_block(&mut l2, &mut r2);
    assert!(l2.iter().chain(&r2).all(|v| v.is_finite()));

    // Calibrated presets load cleanly, enforce clean-room flags, and render finite audio.
    for (fname, is_cello) in [
        ("cello_calibrated.json", true),
        ("guitar_calibrated.json", false),
    ] {
        let path = preset_path(fname);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
        let preset: PhysicalCalibrationPreset =
            serde_json::from_str(&text).expect("parse calibrated preset JSON");
        assert!(
            !preset.params.is_empty(),
            "{fname} must contain physical SI parameters"
        );
        assert!(
            preset.params.iter().all(|(_, v)| v.is_finite()),
            "{fname} contains non-finite parameter value"
        );
        if is_cello {
            let mut inst = BowedCello::from_preset(SR_48K, &preset).expect("cello from_preset");
            for (name, val) in &preset.params {
                if let Some(bound) = inst.physical_param_specs().iter().find(|b| b.name == name) {
                    assert!(
                        bound.is_valid(*val),
                        "cello preset {name}={val} outside passive bounds"
                    );
                }
            }
            inst.note_on(50, 0.78);
            inst.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        } else {
            let bptt_path = preset_path("guitar_bptt.json");
            let bptt_preset: Option<PassiveBodyBpttPreset> = std::fs::read_to_string(&bptt_path)
                .ok()
                .map(|t| serde_json::from_str(&t).expect("parse guitar_bptt.json"));
            if let Some(ref bp) = bptt_preset {
                bp.validate().expect("guitar_bptt.json passive validation");
            }
            let mut inst = ClassicalGuitar::from_presets(SR_48K, &preset, bptt_preset.as_ref())
                .expect("guitar from_presets");
            for (name, val) in &preset.params {
                if let Some(bound) = inst.physical_param_specs().iter().find(|b| b.name == name) {
                    assert!(
                        bound.is_valid(*val),
                        "guitar preset {name}={val} outside passive bounds"
                    );
                }
            }
            // Verify zero-allocation real-time execution even with Stage-2 BPTT overlay active.
            let mut max_rms = 0.0_f64;
            assert_no_alloc(|| {
                inst.note_on(59, 0.78);
                inst.set_macros(&MacroParams::default());
                for _ in 0..6 {
                    inst.process_block(&mut l, &mut r);
                    max_rms = max_rms.max(rms_stereo(&l, &r));
                }
                inst.note_off(59);
                inst.process_block(&mut l, &mut r);
            });
            assert!(l.iter().chain(&r).all(|v| v.is_finite()) && max_rms > 1e-4);
        }
    }
}

fn cello_harmonic_mag(samples: &[f32], sr: f64, center_hz: f64) -> f64 {
    let n = samples.len();
    if n < 64 {
        return 0.0;
    }
    let mut best = 0.0_f64;
    for step in -7..=7 {
        let f = center_hz * 2.0_f64.powf((step as f64 * 5.0) / 1200.0);
        if f >= 0.48 * sr {
            continue;
        }
        let w = std::f64::consts::TAU * f / sr;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (i, &s) in samples.iter().enumerate() {
            let win = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos();
            let v = f64::from(s) * win;
            let ph = w * i as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        best = best.max((re * re + im * im).sqrt());
    }
    best
}

#[test]
fn cello_true_dry_decoupling_zero_fdn_leak_and_multi_sr_gate_g3() {
    let dry_macros = MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    };

    // 1. Two cellos with opposite FDN bounds must render bit-exact identical stereo output
    //    and strictly zero FDN energy when `room_mix == 0.0`.
    let mut c_a = BowedCello::new(SR_48K).expect("cello a");
    let mut c_b = BowedCello::new(SR_48K).expect("cello b");
    let specs = c_a.physical_param_specs().to_vec();
    let mut theta_a = vec![0.0_f64; specs.len()];
    let mut theta_b = vec![0.0_f64; specs.len()];
    c_a.get_physical_params(&mut theta_a);
    c_b.get_physical_params(&mut theta_b);
    for (i, s) in specs.iter().enumerate() {
        if s.name == "room.fdn_rt60_s" || s.name == "room.fdn_wet" {
            theta_a[i] = s.min;
            theta_b[i] = s.max;
        }
    }
    c_a.apply_physical_params(&theta_a).expect("apply a");
    c_b.apply_physical_params(&theta_b).expect("apply b");
    c_a.set_macros(&dry_macros);
    c_b.set_macros(&dry_macros);

    for ch in 0..c_a.corpus().fdn().channels {
        assert_eq!(c_a.corpus().fdn().sin_port[ch], 0.0);
        assert!((c_a.corpus().fdn().cos_port[ch] - 1.0).abs() < 1e-15);
    }
    let dry_gpu = c_a.gpu_body_tables();
    for ch in 0..dry_gpu.fdn_channels {
        let base = ch * 5;
        assert_eq!(dry_gpu.fdn_params_f32[base], 1.0);
        assert_eq!(dry_gpu.fdn_params_f32[base + 1], 0.0);
        assert_eq!(dry_gpu.fdn_params_f32[base + 3], 0.0);
        assert_eq!(dry_gpu.fdn_params_f32[base + 4], 0.0);
    }

    c_a.note_on(50, 0.80);
    c_b.note_on(50, 0.80);
    let (mut la, mut ra) = ([0.0_f32; 128], [0.0_f32; 128]);
    let (mut lb, mut rb) = ([0.0_f32; 128], [0.0_f32; 128]);
    for blk in 0..120 {
        if blk == 70 {
            c_a.note_off(50);
            c_b.note_off(50);
        }
        c_a.process_block(&mut la, &mut ra);
        c_b.process_block(&mut lb, &mut rb);
        assert_eq!(la, lb, "dry cello left leaked FDN parameter at blk {blk}");
        assert_eq!(ra, rb, "dry cello right leaked FDN parameter at blk {blk}");
        assert_eq!(c_a.corpus().fdn_energy_j(), 0.0);
        assert_eq!(c_b.corpus().fdn_energy_j(), 0.0);
    }

    // 2. Exact two-sided Gate-G3 energy ledger balance (< 1e-10) across 44.1 / 48 / 96 kHz
    //    with maximum longitudinal rosin coupling and cross-string dynamic transitions.
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        let mut c = BowedCello::new(sr).expect("cello multi-sr G3");
        let mut th = vec![0.0_f64; c.physical_param_specs().len()];
        c.get_physical_params(&mut th);
        if let Some(idx) = c
            .physical_param_specs()
            .iter()
            .position(|b| b.name == "bow.rosin_long_coupling")
        {
            th[idx] = c.physical_param_specs()[idx].max;
        }
        c.apply_physical_params(&th).expect("apply max rosin");
        let mut prev_e = c.energy_ledger().total_j();
        for blk in 0..48 {
            match blk {
                0 => c.note_on(36, 0.90),
                14 => c.note_on(49, 0.45),
                26 => c.note_off(49),
                34 => c.note_on(57, 0.95),
                _ => {}
            }
            c.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            let led = c.energy_ledger();
            let e = led.total_j();
            assert!(led.dissipated_j >= -1e-12);
            let res = ((e - prev_e) + led.dissipated_j - led.external_work_j).abs();
            let sc = prev_e
                .max(e)
                .max(led.external_work_j.abs())
                .max(led.dissipated_j.abs())
                .max(1e-9);
            assert!(
                res / sc < 1e-10,
                "cello two-sided Gate-G3 residual at {sr} Hz blk {blk}: {:.3e}",
                res / sc
            );
            prev_e = e;
        }
    }
}

#[test]
fn cello_helmholtz_wolf_stability_3ch_tap_and_bptt_contract() {
    // 1. Soft & forte notes across the B1-/B1+ cello wolf zone (C#3, D3, E3) and A3 must lock
    //    into fundamental single-slip Helmholtz oscillation without octave-jump double-slip.
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(preset_path("cello_calibrated.json"))
            .expect("read cello_calibrated.json"),
    )
    .expect("parse cello_calibrated.json");
    let bptt_file = preset_path("cello_bptt.json");
    let bptt_preset: Option<PassiveBodyBpttPreset> = if bptt_file.exists() {
        let p: PassiveBodyBpttPreset = serde_json::from_str(
            &std::fs::read_to_string(&bptt_file).expect("read cello_bptt.json"),
        )
        .expect("parse cello_bptt.json");
        p.validate().expect("validate cello_bptt.json");
        Some(p)
    } else {
        None
    };

    for &(midi, f0_hz, vel) in &[
        (49_u8, 138.591_315_f64, 50.0 / 127.0),
        (50_u8, 146.832_384_f64, 48.0 / 127.0),
        (52_u8, 164.813_778_f64, 103.0 / 127.0),
        (57_u8, 220.000_000_f64, 80.0 / 127.0),
    ] {
        let mut c = BowedCello::from_presets(SR_48K, &si_preset, bptt_preset.as_ref())
            .expect("cello calibrated");
        c.note_on(midi, vel);
        let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
        let mut mono = Vec::new();
        for blk in 0..240 {
            c.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            if blk >= 120 {
                for i in 0..128 {
                    mono.push(0.5 * (l[i] + r[i]));
                }
            }
        }
        let h1 = cello_harmonic_mag(&mono, SR_48K, f0_hz);
        let h2 = cello_harmonic_mag(&mono, SR_48K, 2.0 * f0_hz);
        let h1_over_h2_db = 20.0 * (h1 / h2.max(1e-12)).log10();
        assert!(
            h1 > 1e-4 && h1_over_h2_db > -10.0,
            "cello MIDI {midi} (vel={vel:.2}) collapsed into double-slip: h1={h1:.3e}, H1-H2={h1_over_h2_db:.1} dB"
        );
    }

    // 2. 3-channel bridge drive tap & cavity radiation tap are active during bowing and dl==0 in lossless mode.
    let mut c3 =
        BowedCello::from_presets(SR_48K, &si_preset, bptt_preset.as_ref()).expect("cello 3ch");
    c3.note_on(50, 0.82);
    let (mut dv_sq, mut dl_sq, mut cav_sq) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..2048 {
        let ((l, r), (dv, dh, dl)) = c3.step_frame_with_bridge_drive_3ch();
        let cav = c3.last_cavity_rad();
        assert!(
            l.is_finite()
                && r.is_finite()
                && dv.is_finite()
                && dh.is_finite()
                && dl.is_finite()
                && cav.is_finite()
        );
        assert_eq!(c3.last_bridge_drive_3ch(), (dv, dh, dl));
        dv_sq += dv * dv;
        dl_sq += dl * dl;
        cav_sq += cav * cav;
    }
    assert!((dv_sq / 2048.0).sqrt() > 1e-9);
    assert!((dl_sq / 2048.0).sqrt() > 1e-10);
    assert!((cav_sq / 2048.0).sqrt() > 1e-9);
    c3.reset();
    c3.set_lossless_audit(true);
    c3.note_on(50, 0.82);
    for _ in 0..128 {
        let (_, (_, _, dl)) = c3.step_frame_with_bridge_drive_3ch();
        assert_eq!(
            dl, 0.0,
            "lossless audit must emit strictly zero longitudinal rosin impulse"
        );
    }

    // 3. Strictly interior SI parameter bounds on `cello_calibrated.json` (zero boundary pinning).
    let specs = c3.physical_param_specs();
    assert_eq!(si_preset.params.len(), specs.len());
    for (name, val) in &si_preset.params {
        let b = specs
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("unknown cello preset key: {name}"));
        assert!(
            val.is_finite() && *val > b.min && *val < b.max,
            "cello preset {name}={val} not strictly interior to ({}, {})",
            b.min,
            b.max
        );
    }

    // 3. Stage-2 BPTT lossless Gate-G2 + zero-alloc RT + strict dry contract.
    if let Some(ref bp) = bptt_preset {
        let mut cb = BowedCello::from_presets(SR_48K, &si_preset, Some(bp)).expect("cello bptt");
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let dry_macros = MacroParams {
            room_mix: 0.0,
            ..MacroParams::default()
        };
        let wet_macros = MacroParams::default();
        assert_no_alloc(|| {
            cb.set_macros(&dry_macros);
            cb.note_on(50, 0.80);
            cb.process_block(&mut l, &mut r);
            cb.set_macros(&wet_macros);
            cb.process_block(&mut l, &mut r);
            cb.note_off(50);
            cb.process_block(&mut l, &mut r);
            cb.reset();
            let _ = cb.prepare(44_100.0, 128);
        });
        cb.prepare(SR_48K, 128).expect("prepare 48k");
        cb.reset();
        cb.set_macros(&dry_macros);
        cb.note_on(50, 0.80);
        for _ in 0..24 {
            cb.process_block(&mut l, &mut r);
            assert_eq!(cb.corpus().fdn_energy_j(), 0.0);
        }
        cb.set_macros(&wet_macros);
        assert_lossless_conservation(&mut cb, 50, 0.80, true);
    }
}

#[test]
fn guitar_strict_params_and_preset_validation() {
    let mut theta = [0.0_f64; GUITAR_PARAM_COUNT];
    GuitarPhysicalParams::default().write_slice(&mut theta);
    assert!(GuitarPhysicalParams::from_slice(&theta).is_ok());
    assert!(GuitarPhysicalParams::from_slice(&theta[..GUITAR_PARAM_COUNT - 1]).is_err());

    let mut too_long = theta.to_vec();
    too_long.push(0.0);
    assert!(GuitarPhysicalParams::from_slice(&too_long).is_err());

    let spec0 = &GUITAR_PARAM_BOUNDS[0];
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        spec0.min - 1e-4,
        spec0.max + 1e-4,
    ] {
        let mut v = theta;
        v[0] = bad;
        assert!(
            GuitarPhysicalParams::from_slice(&v).is_err(),
            "from_slice must reject {bad}"
        );
    }

    let k0 = spec0.name.to_string();
    let mid0 = 0.5 * (spec0.min + spec0.max);
    let k1 = GUITAR_PARAM_BOUNDS[1].name.to_string();

    // Unknown key (even after a valid key).
    let unknown = PhysicalCalibrationPreset {
        instrument: "classical_guitar".into(),
        params: vec![(k0.clone(), mid0), ("no.such_param".into(), 1.0)],
        calibration_provenance: None,
    };
    assert!(GuitarPhysicalParams::from_preset(&unknown).is_err());

    // Duplicate key.
    let dup = PhysicalCalibrationPreset {
        instrument: "classical_guitar".into(),
        params: vec![(k0.clone(), mid0), (k0.clone(), spec0.default_value)],
        calibration_provenance: None,
    };
    assert!(GuitarPhysicalParams::from_preset(&dup).is_err());

    // Non-finite and out-of-bounds values.
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        GUITAR_PARAM_BOUNDS[1].min - 1e-4,
        GUITAR_PARAM_BOUNDS[1].max + 1e-4,
    ] {
        let bad_preset = PhysicalCalibrationPreset {
            instrument: "classical_guitar".into(),
            params: vec![(k0.clone(), mid0), (k1.clone(), bad)],
            calibration_provenance: None,
        };
        assert!(
            GuitarPhysicalParams::from_preset(&bad_preset).is_err(),
            "from_preset must reject {bad}"
        );
    }

    // Legacy non-canonical "guitar" slug MUST be rejected; canonical "classical_guitar" succeeds.
    let legacy_preset = PhysicalCalibrationPreset {
        instrument: "guitar".into(),
        params: vec![(k0.clone(), mid0)],
        calibration_provenance: None,
    };
    assert!(GuitarPhysicalParams::from_preset(&legacy_preset).is_err());

    let ok_preset = PhysicalCalibrationPreset {
        instrument: "classical_guitar".into(),
        params: vec![(k0.clone(), mid0)],
        calibration_provenance: None,
    };
    let parsed = GuitarPhysicalParams::from_preset(&ok_preset).expect("valid partial preset");
    assert!((parsed.pluck_distance_m - mid0).abs() <= 1e-12);
    assert!((parsed.pluck_vel_shift_m - GUITAR_PARAM_BOUNDS[1].default_value).abs() <= 1e-12);

    // Failed apply_physical_params leaves live state unchanged.
    let mut guitar = ClassicalGuitar::new(SR_48K).expect("guitar");
    let mut before = [0.0_f64; GUITAR_PARAM_COUNT];
    guitar.get_physical_params(&mut before);
    let mut bad_slice = before;
    bad_slice[0] = f64::NAN;
    assert!(guitar.apply_physical_params(&bad_slice).is_err());
    let mut after = [0.0_f64; GUITAR_PARAM_COUNT];
    guitar.get_physical_params(&mut after);
    assert_eq!(after, before);

    // Checked-in data/presets/guitar_calibrated.json uses canonical slug and passes strictly.
    let text = std::fs::read_to_string(preset_path("guitar_calibrated.json"))
        .expect("read guitar_calibrated.json");
    let preset: PhysicalCalibrationPreset =
        serde_json::from_str(&text).expect("parse guitar_calibrated.json");
    assert_eq!(preset.instrument, "classical_guitar");
    ClassicalGuitar::from_preset(SR_48K, &preset).expect("ClassicalGuitar::from_preset");
}

#[test]
fn guitar_refret_pitch_bend_and_macro_gate_g3_ledger() {
    let mut guitar = ClassicalGuitar::new(SR_48K).expect("build ClassicalGuitar");
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    let mut prev_e = guitar.energy_ledger().total_j();
    let mut max_rel = 0.0_f64;

    for blk in 0..64 {
        match blk {
            0 => guitar.note_on(40, 0.88),
            12 => guitar.note_on(45, 0.85),
            20 => guitar.set_pitch_bend(1.5),
            28 => guitar.set_pitch_bend(-0.75),
            34 => guitar.set_macros(&MacroParams {
                resonator_inharmonicity: 0.78,
                exciter_position: 0.30,
                ..MacroParams::default()
            }),
            42 => guitar.note_on(47, 0.82),
            48 => guitar.set_pitch_bend(0.0),
            54 => guitar.note_off(47),
            _ => {}
        }
        guitar.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = guitar.energy_ledger();
        let e = led.total_j();
        assert!(led.dissipated_j >= 0.0);
        let res = (e - prev_e + led.dissipated_j - led.external_work_j).abs();
        let scale = prev_e.max(e).max(led.external_work_j.abs()).max(1e-12);
        max_rel = max_rel.max(res / scale);
        prev_e = e;
    }
    assert!(max_rel < 1e-10, "guitar Gate-G3 residual {max_rel:.3e}");
}

#[test]
fn guitar_back_plate_coupling_radiation_and_hot_path_are_active() {
    let mut active = ClassicalGuitar::new(SR_48K).expect("build guitar");
    let expected_back_mass = (active.physical_params().body_top_mass_kg * 1.55).max(0.05);
    assert!(
        (active.back_plate_modal_mass_kg() - expected_back_mass).abs() < 1.0e-12,
        "back-plate mass does not match top mass times the physical mass ratio"
    );
    let mut decoupled = active.clone();
    decoupled.set_back_radiation_enabled(false);
    active.note_on(52, 0.9);
    decoupled.note_on(52, 0.9);
    let mut left_a = [0.0_f32; 128];
    let mut right_a = [0.0_f32; 128];
    let mut left_b = [0.0_f32; 128];
    let mut right_b = [0.0_f32; 128];
    for _ in 0..8 {
        active.process_block(&mut left_a, &mut right_a);
        decoupled.process_block(&mut left_b, &mut right_b);
    }
    assert!(
        active.back_plate_energy_j() > 0.0,
        "back plate received no cavity energy"
    );
    let radiation_delta = left_a
        .iter()
        .zip(&left_b)
        .chain(right_a.iter().zip(&right_b))
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .sum::<f64>();
    assert!(
        radiation_delta > 1.0e-12,
        "back-plate radiation was not observable"
    );

    active.set_back_radiation_enabled(false);
    for _ in 0..512 {
        active.process_block(&mut left_a, &mut right_a);
        decoupled.process_block(&mut left_b, &mut right_b);
    }
    let post_toggle_delta = left_a
        .iter()
        .zip(&left_b)
        .chain(right_a.iter().zip(&right_b))
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .sum::<f64>();
    assert!(
        post_toggle_delta < 1.0e-8,
        "runtime back-radiation disable retained stale element input: {post_toggle_delta:.3e}"
    );

    active.reset();
    active.note_on(40, 0.85);
    active.note_on(52, 0.75);
    assert_no_alloc(|| {
        for _ in 0..16 {
            active.process_block(&mut left_a, &mut right_a);
            let _ = active.step_frame_f64();
        }
    });
}
