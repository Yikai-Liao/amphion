//! Comprehensive physics, passivity, real-time, expressive CC11/pitchwheel, and preset
//! verification suite for [`ConcertViolin`] (`amphion-core::instruments::chordophones::violin`).

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{ChordophoneGpuBodyTables, ConcertViolin};
use amphion_core::instruments::{Instrument, PhysicalCalibrationPreset};
use amphion_core::phs::FdnMixerKind;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::path::PathBuf;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;
const CANONICAL_SRS: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

fn rms_stereo(left: &[f32], right: &[f32]) -> f64 {
    let n = left.len().min(right.len()).max(1);
    let sum: f64 = left[..n]
        .iter()
        .zip(&right[..n])
        .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
        .sum();
    (sum / n as f64).sqrt()
}

fn verify_gpu_tables_passive(tbl: &ChordophoneGpuBodyTables) {
    assert_eq!(tbl.upper_modes, 512);
    assert_eq!(tbl.fdn_channels, 16);
    assert_eq!(tbl.mixer_kind, FdnMixerKind::Fwht16);
    assert_eq!(tbl.upper_params_f32.len(), 512 * 7);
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
fn violin_lossless_dissipative_and_narrow_waist_contracts() {
    let mut violin = ConcertViolin::new(SR_48K).expect("build ConcertViolin");

    // Gate G2 lossless Hamiltonian conservation (< 1e-10).
    violin.reset();
    violin.set_lossless_audit(true);
    violin.set_pedal(1.0);
    violin.set_expression(0.0);
    violin.note_on(69, 0.80);
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    violin.set_expression(0.85);
    violin.process_block(&mut l, &mut r);
    violin.set_expression(0.0);
    violin.note_off(69);
    let e0 = violin.energy_ledger().total_j();
    assert!(e0.is_finite() && e0 > 1e-18);
    let mut max_rel_drift = 0.0_f64;
    for _ in 0..32 {
        violin.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = violin.energy_ledger().total_j();
        max_rel_drift = max_rel_drift.max((e - e0).abs() / e0);
    }
    violin.set_lossless_audit(false);
    assert!(
        max_rel_drift < 1e-10,
        "violin lossless drift {max_rel_drift:.3e} exceeded 1e-10"
    );

    // Gate G3 dissipative power balance.
    violin.reset();
    violin.set_expression(0.85);
    violin.note_on(69, 0.80);
    let mut prev_e = violin.energy_ledger().total_j();
    for blk in 0..40 {
        if blk == 24 {
            violin.note_off(69);
        }
        violin.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = violin.energy_ledger();
        let e = led.total_j();
        let residual = e - prev_e + led.dissipated_j - led.external_work_j;
        let tol = 1e-6 * prev_e.max(e).max(1.0);
        assert!(residual <= tol, "violin power balance exceeded at blk {blk}: {residual:.3e}");
        prev_e = e;
    }

    let usage = violin.primitive_usage();
    assert!(usage.modal_bank_steps > 0);
    assert!(usage.modal_sav_steps > 0);
    assert!(usage.fdn_steps > 0);
    assert!(usage.helmholtz_steps > 0);
    assert!(usage.dirac_junction_solves > 0);
    assert!(usage.exciter_steps > 0);
    verify_gpu_tables_passive(&violin.gpu_body_tables());
}

#[test]
fn violin_continuous_cc11_idempotent_and_high_e6_stability() {
    // Regression guard: 500 consecutive CC11=0.75 updates must NOT cumulatively decay bow speed.
    let mut v_stream = ConcertViolin::new(SR_48K).expect("violin stream");
    let mut v_single = ConcertViolin::new(SR_48K).expect("violin single");
    v_stream.set_expression(0.75);
    v_single.set_expression(0.75);
    v_stream.note_on(69, 0.80);
    v_single.note_on(69, 0.80);

    let mut l1 = vec![0.0_f32; 96];
    let mut r1 = vec![0.0_f32; 96];
    let mut l2 = vec![0.0_f32; 96];
    let mut r2 = vec![0.0_f32; 96];
    let (mut tail1_l, mut tail1_r) = (Vec::new(), Vec::new());
    let (mut tail2_l, mut tail2_r) = (Vec::new(), Vec::new());

    for blk in 0..500 {
        v_stream.set_expression(0.75);
        v_stream.process_block(&mut l1, &mut r1);
        v_single.process_block(&mut l2, &mut r2);
        if blk >= 380 {
            tail1_l.extend_from_slice(&l1);
            tail1_r.extend_from_slice(&r1);
            tail2_l.extend_from_slice(&l2);
            tail2_r.extend_from_slice(&r2);
        }
    }
    let rms_stream = rms_stereo(&tail1_l, &tail1_r);
    let rms_single = rms_stereo(&tail2_l, &tail2_r);
    assert!(rms_stream > 1e-3, "CC11 stream collapsed violin sustain: {rms_stream:.3e}");
    let ratio = (rms_stream / rms_single.max(1e-12)).max(rms_single / rms_stream.max(1e-12));
    assert!(ratio < 1.05, "CC11 not idempotent: stream={rms_stream:.5}, single={rms_single:.5}");

    // High E6 (MIDI 88, 1318.5 Hz) with live pitchwheel vibrato must sustain cleanly without NaN.
    let mut v_hi = ConcertViolin::new(SR_48K).expect("violin high E6");
    v_hi.set_expression(0.90);
    v_hi.note_on(88, 0.85);
    let mut hi_l = Vec::new();
    let mut hi_r = Vec::new();
    for blk in 0..160 {
        let t = blk as f64 * 128.0 / SR_48K;
        v_hi.set_pitch_bend(0.18 * (std::f64::consts::TAU * 6.0 * t).sin());
        let mut bl = [0.0_f32; 128];
        let mut br = [0.0_f32; 128];
        v_hi.process_block(&mut bl, &mut br);
        assert!(bl.iter().chain(&br).all(|v| v.is_finite()));
        if blk >= 80 {
            hi_l.extend_from_slice(&bl);
            hi_r.extend_from_slice(&br);
        }
    }
    assert!(rms_stereo(&hi_l, &hi_r) > 1e-3, "high E6 failed to sustain cleanly");
}

#[test]
fn violin_zero_alloc_multi_sr_and_preset_contract() {
    let mut violin = ConcertViolin::new(SR_48K).expect("build ConcertViolin");
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    let macros = MacroParams::default();

    assert_no_alloc(|| {
        violin.note_on(76, 0.80);
        violin.set_expression(0.85);
        violin.set_pitch_bend(0.20);
        violin.set_pedal(0.0);
        violin.set_macros(&macros);
        violin.process_block(&mut l, &mut r);
        violin.note_off(76);
        violin.process_block(&mut l, &mut r);
        violin.reset();
        let _ = violin.prepare(44_100.0, 128);
    });

    assert!(violin.prepare(0.0, 128).is_err());
    for sr in CANONICAL_SRS {
        violin.prepare(sr, 128).expect("violin prepare");
        violin.reset();
        violin.note_on(69, 0.80);
        violin.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    }

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_calibrated.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let preset: PhysicalCalibrationPreset =
        serde_json::from_str(&text).expect("parse violin_calibrated.json");
    assert!(!preset.params.is_empty());
    let mut v_preset = ConcertViolin::from_preset(SR_48K, &preset).expect("violin from_preset");
    for (name, val) in &preset.params {
        if let Some(bound) = v_preset.physical_param_specs().iter().find(|b| b.name == name) {
            assert!(bound.is_valid(*val), "violin preset {name}={val} outside passive bounds");
        }
    }
    v_preset.note_on(69, 0.82);
    v_preset.process_block(&mut l, &mut r);
    assert!(l.iter().chain(&r).all(|v| v.is_finite()));
}

#[test]
fn violin_helmholtz_a0_coupling_dry_room_macro_and_rest_damping() {
    // 1. Genuine pneumatic Helmholtz A0 coupling & dry room_mix = 0.0 contract.
    let mut v_dry = ConcertViolin::new(SR_48K).expect("violin dry");
    let mut v_wet = ConcertViolin::new(SR_48K).expect("violin wet");
    let dry_macros = MacroParams {
        body_mic_distance: 0.0,
        ..MacroParams::default()
    };
    v_dry.set_macros(&dry_macros);
    v_dry.set_expression(0.85);
    v_wet.set_expression(0.85);
    v_dry.note_on(62, 0.82); // D4 (293.66 Hz), near A0 = 275 Hz
    v_wet.note_on(62, 0.82);

    let mut dl = [0.0_f32; 128];
    let mut dr = [0.0_f32; 128];
    let mut wl = [0.0_f32; 128];
    let mut wr = [0.0_f32; 128];
    let mut max_cav_ke = 0.0_f64;
    let mut sus_l = Vec::new();
    let mut sus_r = Vec::new();
    for blk in 0..96 {
        v_dry.process_block(&mut dl, &mut dr);
        v_wet.process_block(&mut wl, &mut wr);
        assert!(dl.iter().chain(&dr).all(|v| v.is_finite()));
        assert!(wl.iter().chain(&wr).all(|v| v.is_finite()));
        max_cav_ke = max_cav_ke.max(v_dry.corpus().cavity.kinetic_energy_j());
        if blk >= 48 {
            sus_l.extend_from_slice(&dl);
            sus_r.extend_from_slice(&dr);
        }
    }
    let sustain_rms = rms_stereo(&sus_l, &sus_r);
    assert!(
        max_cav_ke > 1e-11,
        "A0 Helmholtz cavity was not pneumatically excited on D4: max KE={max_cav_ke:.3e} J"
    );
    assert!(
        sustain_rms > 1e-3,
        "dry room_mix=0.0 violin failed to sustain: {sustain_rms:.3e}"
    );

    // 2. Release note: dry direct tail must damp cleanly (>= 18 dB drop by 0.35..0.55 s)
    //    with no unmuted open-G3 sympathetic drone, and strictly quieter than default room wet.
    v_dry.note_off(62);
    v_wet.note_off(62);
    let (mut tail_dry_l, mut tail_dry_r) = (Vec::new(), Vec::new());
    let (mut tail_wet_l, mut tail_wet_r) = (Vec::new(), Vec::new());
    for blk in 0..210 {
        v_dry.process_block(&mut dl, &mut dr);
        v_wet.process_block(&mut wl, &mut wr);
        assert!(dl.iter().chain(&dr).all(|v| v.is_finite()));
        assert!(wl.iter().chain(&wr).all(|v| v.is_finite()));
        if blk >= 132 {
            tail_dry_l.extend_from_slice(&dl);
            tail_dry_r.extend_from_slice(&dr);
            tail_wet_l.extend_from_slice(&wl);
            tail_wet_r.extend_from_slice(&wr);
        }
    }
    let tail_dry_rms = rms_stereo(&tail_dry_l, &tail_dry_r);
    let tail_wet_rms = rms_stereo(&tail_wet_l, &tail_wet_r);
    let drop_db = 20.0 * (sustain_rms / tail_dry_rms.max(1e-12)).log10();
    assert!(
        drop_db >= 18.0,
        "released dry violin tail rang excessively (drop={drop_db:.2} dB, sustain={sustain_rms:.4e}, tail={tail_dry_rms:.4e})"
    );
    assert!(
        tail_dry_rms < tail_wet_rms,
        "body_mic_distance=0.0 did not reduce room tail: dry={tail_dry_rms:.4e}, wet={tail_wet_rms:.4e}"
    );
}

#[test]
fn violin_extreme_edges_and_multi_sr_determinism() {
    // 1. Extreme velocities (15/127 vs 127/127), rapid CC11->0 sweep, open G3 & high G6.
    let mut rms_vel = [0.0_f64; 2];
    for (i, &vel) in [15.0 / 127.0, 1.0].iter().enumerate() {
        let mut v = ConcertViolin::new(SR_48K).expect("violin vel");
        v.set_expression(0.85);
        v.note_on(69, vel);
        let (mut l, mut r) = (vec![0.0_f32; 128], vec![0.0_f32; 128]);
        let (mut sus_l, mut sus_r) = (Vec::new(), Vec::new());
        for blk in 0..96 {
            v.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            if blk >= 48 {
                sus_l.extend_from_slice(&l);
                sus_r.extend_from_slice(&r);
            }
        }
        rms_vel[i] = rms_stereo(&sus_l, &sus_r);
        // Rapid CC11 sweep down to 0.0 must remain strictly finite.
        for step in 0..24 {
            let cc = (1.0 - step as f64 / 23.0).max(0.0);
            v.set_expression(cc);
            v.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
        }
    }
    assert!(
        rms_vel[1] > rms_vel[0] && rms_vel[0] > 1e-4,
        "velocity dynamics not monotonic/audible: vel15={:.4e}, vel127={:.4e}",
        rms_vel[0],
        rms_vel[1]
    );

    // Open G3 (MIDI 55) and high G6 (MIDI 91) sustain cleanly.
    for &midi in &[55_u8, 91_u8] {
        let mut v = ConcertViolin::new(SR_48K).expect("violin range");
        v.set_expression(0.90);
        v.note_on(midi, 0.85);
        let (mut l, mut r) = (vec![0.0_f32; 128], vec![0.0_f32; 128]);
        let (mut sus_l, mut sus_r) = (Vec::new(), Vec::new());
        for blk in 0..120 {
            v.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            if blk >= 60 {
                sus_l.extend_from_slice(&l);
                sus_r.extend_from_slice(&r);
            }
        }
        let rms = rms_stereo(&sus_l, &sus_r);
        assert!(rms > 1e-3, "MIDI {midi} failed to sustain cleanly: {rms:.3e}");
    }

    // 2. Bit-exact determinism across 44.1 / 48 / 96 kHz.
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        let mut a = ConcertViolin::new(sr).expect("violin det a");
        let mut b = ConcertViolin::new(sr).expect("violin det b");
        a.set_expression(0.85);
        b.set_expression(0.85);
        a.note_on(76, 0.80);
        b.note_on(76, 0.80);
        let (mut al, mut ar) = (vec![0.0_f32; 128], vec![0.0_f32; 128]);
        let (mut bl, mut br) = (vec![0.0_f32; 128], vec![0.0_f32; 128]);
        for _ in 0..24 {
            a.process_block(&mut al, &mut ar);
            b.process_block(&mut bl, &mut br);
            assert_eq!(al, bl, "left determinism mismatch at {sr} Hz");
            assert_eq!(ar, br, "right determinism mismatch at {sr} Hz");
        }
    }
}
