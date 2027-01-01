//! Comprehensive physics, 13-port Schur power balance, stopped-string harmonic richness,
//! real-time zero-allocation, and preset verification suite for [`Erhu`]
//! (`amphion-core::instruments::chordophones::erhu`).

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{
    ChordophoneGpuBodyTables, Erhu, ErhuPhysicalSpec,
};
use amphion_core::instruments::{Instrument, PhysicalCalibrationPreset};
use amphion_core::phs::FdnMixerKind;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::TAU;
use std::path::PathBuf;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;
const CANONICAL_SRS: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

fn goertzel_mag(signal: &[f32], freq_hz: f64, sr_hz: f64) -> f64 {
    let n = signal.len().max(1) as f64;
    let w = TAU * freq_hz / sr_hz;
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (i, &s) in signal.iter().enumerate() {
        let win = 0.5 - 0.5 * (TAU * i as f64 / n).cos();
        let x = f64::from(s) * win;
        let ang = w * i as f64;
        re += x * ang.cos();
        im -= x * ang.sin();
    }
    (re * re + im * im).sqrt() / n
}

fn verify_gpu_tables_passive(tbl: &ChordophoneGpuBodyTables) {
    assert_eq!(tbl.upper_modes, 256);
    assert_eq!(tbl.fdn_channels, 16);
    assert_eq!(tbl.mixer_kind, FdnMixerKind::Fwht16);
    assert_eq!(tbl.upper_params_f32.len(), 256 * 7);
    assert_eq!(tbl.fdn_lens.len(), 16);
    assert_eq!(tbl.fdn_params_f32.len(), 16 * 5);
    for m in 0..tbl.upper_modes {
        let base = m * 7;
        let cs = f64::from(tbl.upper_params_f32[base]);
        let sn = f64::from(tbl.upper_params_f32[base + 1]);
        let dc = f64::from(tbl.upper_params_f32[base + 2]);
        assert!((cs * cs + sn * sn - 1.0).abs() < 2e-5);
        assert!(dc > 0.0 && dc < 1.0);
    }
    for ch in 0..tbl.fdn_channels {
        let base = ch * 5;
        let fcos = f64::from(tbl.fdn_params_f32[base]);
        let fsin = f64::from(tbl.fdn_params_f32[base + 1]);
        let fgain = f64::from(tbl.fdn_params_f32[base + 2]);
        assert!((fcos * fcos + fsin * fsin - 1.0).abs() < 2e-5);
        assert!(fgain > 0.0 && fgain < 1.0);
    }
}

#[test]
fn erhu_lossless_conservation_and_13port_schur_power_balance() {
    let mut erhu = Erhu::new(SR_48K).expect("build Erhu");

    // Gate G2 lossless Hamiltonian conservation (< 1e-10).
    erhu.reset();
    erhu.set_lossless_audit(true);
    erhu.set_pedal(1.0);
    erhu.set_expression(0.0);
    erhu.note_on(69, 0.80);
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    erhu.set_expression(0.80);
    erhu.process_block(&mut l, &mut r);
    erhu.set_expression(0.0);
    erhu.note_off(69);
    let e0 = erhu.energy_ledger().total_j();
    assert!(e0.is_finite() && e0 > 1e-18, "erhu initial lossless energy too small: {e0:.3e}");

    let mut max_rel_drift = 0.0_f64;
    for _ in 0..32 {
        erhu.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = erhu.energy_ledger().total_j();
        max_rel_drift = max_rel_drift.max((e - e0).abs() / e0);
    }
    erhu.set_lossless_audit(false);
    assert!(
        max_rel_drift < 1e-10,
        "erhu 13-port Schur lossless drift {max_rel_drift:.3e} exceeded 1e-10"
    );

    // Gate G3 dissipative power balance across inner D4 -> outer A4 string crossing + release.
    erhu.reset();
    erhu.set_expression(0.80);
    erhu.note_on(62, 0.80);
    let mut prev_e = erhu.energy_ledger().total_j();
    for blk in 0..48 {
        if blk == 16 {
            erhu.note_on(74, 0.82); // Cross from inner D4 to stopped outer A4 (D5)
        } else if blk == 32 {
            erhu.note_off(74);
        }
        erhu.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = erhu.energy_ledger();
        let e = led.total_j();
        assert!(e.is_finite() && led.dissipated_j >= -1e-12);
        let residual = e - prev_e + led.dissipated_j - led.external_work_j;
        let tol = 1e-6 * prev_e.max(e).max(1.0);
        assert!(
            residual <= tol,
            "erhu 13-port power balance violated at blk {blk}: residual={residual:.3e}"
        );
        prev_e = e;
    }

    let usage = erhu.primitive_usage();
    assert!(usage.modal_bank_steps > 0);
    assert!(usage.modal_sav_steps > 0);
    assert!(usage.waveguide_steps > 0);
    assert!(usage.fdn_steps > 0);
    assert!(usage.helmholtz_steps > 0);
    assert!(usage.dirac_junction_solves > 0);
    assert!(usage.exciter_steps > 0);
    verify_gpu_tables_passive(&erhu.gpu_body_tables());
}

#[test]
fn erhu_continuous_motion_balances_left_hand_work_per_millisecond() {
    use amphion_core::instruments::chordophones::erhu::ErhuMotion;

    let mut erhu = Erhu::new(SR_48K).unwrap();
    let spec = erhu.physical_spec();
    let mut motion = ErhuMotion {
        velocity_m_s: 0.21,
        load_n: 0.3,
        contact_m: 0.1 * spec.string_length_m,
        speaking_m: [spec.string_length_m; 2],
        tension_n: [spec.tension_d4_n, spec.tension_a4_n],
        damp: false,
    };
    let initial_length = motion.speaking_m[0];
    for ms in 0..80 {
        // Establish a ringing string before a continuous slide and its return.
        let travel = (20.0 - (ms as f64 - 50.0).abs()).max(0.0);
        motion.speaking_m[0] = initial_length * (1.0 - 0.002 * travel);
        let before = erhu.energy_ledger().total_j();
        erhu.process_motion(&[motion; 48], &mut [0.0; 48], &mut [0.0; 48])
            .unwrap();
        let ledger = erhu.energy_ledger();
        let residual = ledger.total_j() - before + ledger.dissipated_j - ledger.external_work_j;
        assert!(residual.abs() < 1e-10, "at {ms} ms: {residual:e} J");
    }
}

#[test]
fn erhu_stopped_strings_maintain_helmholtz_harmonics_without_sine_collapse() {
    // Regression guard: stopped notes on both inner D4 (G4=67) and outer A4 (D5=74) must
    // sustain rich Helmholtz bowed overtones (H2 and H3), never collapsing to pure sine waves.
    for (midi, f0_hz) in [(67_u8, 391.995_436), (74_u8, 587.329_536)] {
        let mut erhu = Erhu::new(SR_48K).expect("build Erhu");
        erhu.set_expression(0.82);
        erhu.note_on(midi, 0.82);
        let mut bl = [0.0_f32; 128];
        let mut br = [0.0_f32; 128];
        let mut tail = Vec::with_capacity(12_800);
        for blk in 0..220 {
            erhu.process_block(&mut bl, &mut br);
            assert!(bl.iter().chain(&br).all(|v| v.is_finite()));
            if blk >= 120 {
                tail.extend_from_slice(&bl);
            }
        }
        let h1 = goertzel_mag(&tail, f0_hz, SR_48K);
        let h2 = goertzel_mag(&tail, 2.0 * f0_hz, SR_48K);
        let h3 = goertzel_mag(&tail, 3.0 * f0_hz, SR_48K);
        assert!(h1 > 1e-4, "erhu MIDI {midi} failed to oscillate: h1={h1:.3e}");
        let h2_db = 20.0 * (h2 / h1.max(1e-12)).max(1e-6).log10();
        let h3_db = 20.0 * (h3 / h1.max(1e-12)).max(1e-6).log10();
        assert!(
            h2_db > -26.0 && h3_db > -30.0,
            "erhu stopped MIDI {midi} collapsed toward sine: H2={h2_db:.1} dB, H3={h3_db:.1} dB"
        );
    }
}

#[test]
fn erhu_zero_alloc_multi_sr_macro_identity_and_preset_contract() {
    let mut erhu = Erhu::new(SR_48K).expect("build Erhu");
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    let macros = MacroParams::default();

    assert_no_alloc(|| {
        erhu.note_on(67, 0.78);
        erhu.set_expression(0.80);
        erhu.set_pitch_bend(-0.35);
        erhu.set_pedal(0.0);
        erhu.set_macros(&macros);
        erhu.process_block(&mut l, &mut r);
        erhu.note_off(67);
        erhu.process_block(&mut l, &mut r);
        erhu.reset();
        let _ = erhu.prepare(44_100.0, 128);
    });

    assert!(erhu.prepare(0.0, 128).is_err());
    for sr in CANONICAL_SRS {
        erhu.prepare(sr, 128).expect("erhu prepare");
        erhu.reset();
        erhu.set_expression(0.80);
        erhu.note_on(69, 0.80);
        erhu.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    }

    // Macro identity at default 0.5.
    let mut e_ref = Erhu::new(SR_48K).expect("erhu ref");
    let mut e_mac = Erhu::new(SR_48K).expect("erhu mac");
    e_mac.set_macros(&MacroParams::default());
    e_ref.note_on(69, 0.80);
    e_mac.note_on(69, 0.80);
    let (mut l1, mut r1, mut l2, mut r2) = (
        vec![0.0_f32; 256],
        vec![0.0_f32; 256],
        vec![0.0_f32; 256],
        vec![0.0_f32; 256],
    );
    e_ref.process_block(&mut l1, &mut r1);
    e_mac.process_block(&mut l2, &mut r2);
    let max_diff = l1
        .iter()
        .zip(&l2)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-6, "default macros altered erhu output: {max_diff:.3e}");

    // Calibrated preset JSON round-trip & clean-room hygiene.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/erhu_calibrated.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let preset: PhysicalCalibrationPreset =
        serde_json::from_str(&text).expect("parse erhu_calibrated.json");
    assert!(!preset.params.is_empty());
    let spec = ErhuPhysicalSpec::from_preset_json(&text).expect("ErhuPhysicalSpec::from_preset_json");
    let mut e_preset = Erhu::from_spec(spec, SR_48K).expect("Erhu::from_spec");
    for (name, val) in &preset.params {
        if let Some(bound) = e_preset.physical_param_specs().iter().find(|b| b.name == name) {
            assert!(bound.is_valid(*val), "erhu preset {name}={val} outside passive bounds");
        }
    }
    e_preset.set_expression(0.80);
    e_preset.note_on(69, 0.80);
    e_preset.process_block(&mut l, &mut r);
    assert!(l.iter().chain(&r).all(|v| v.is_finite()));
}
