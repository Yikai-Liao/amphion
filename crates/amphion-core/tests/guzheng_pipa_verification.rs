//! Physics, Hamiltonian conservation (G2), analytical power balance (G3), per-string
//! left-hand press isolation, 5-finger lunzhi, true-dry decoupling, and RT zero-allocation
//! verification suite for [`Guzheng`] and [`Pipa`].

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{Guzheng, Pipa};
use amphion_core::instruments::Instrument;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::TAU;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;
const CANONICAL_SRS: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

fn goertzel_mag(sig: &[f32], freq_hz: f64, sr_hz: f64) -> f64 {
    let n = sig.len().max(1) as f64;
    let w = TAU * freq_hz / sr_hz;
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (i, &s) in sig.iter().enumerate() {
        let win = 0.5 - 0.5 * (TAU * i as f64 / n).cos();
        let x = f64::from(s) * win;
        let a = w * i as f64;
        re += x * a.cos();
        im -= x * a.sin();
    }
    (re * re + im * im).sqrt() / n
}

#[test]
fn guzheng_lossless_conservation_power_balance_and_isolated_left_hand_bend() {
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    assert!(gz.body_gpu_spec().is_none());

    // Gate G2: exact lossless Hamiltonian conservation (< 1e-10) after live pluck releases.
    gz.set_lossless_audit(true);
    gz.note_on(50, 0.80);
    gz.note_on(62, 0.85);
    gz.note_on(74, 0.78);
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    // Run 6 blocks (~16 ms) so live PluckExciter draw completes and enters pure free oscillation.
    for _ in 0..6 {
        gz.process_block(&mut l, &mut r);
    }
    let e0 = gz.energy_ledger().total_j();
    assert!(e0.is_finite() && e0 > 1e-10, "guzheng lossless energy too small: {e0:.3e}");
    let mut max_rel_drift = 0.0_f64;
    for _ in 0..32 {
        gz.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = gz.energy_ledger().total_j();
        max_rel_drift = max_rel_drift.max((e - e0).abs() / e0);
    }
    gz.set_lossless_audit(false);
    assert!(
        max_rel_drift < 1e-10,
        "guzheng lossless drift {max_rel_drift:.3e} exceeded 1e-10"
    );

    // Gate G3: dissipative analytical power balance across multi-string glissando + yaozhi.
    gz.reset();
    let mut prev_e = gz.energy_ledger().total_j();
    for blk in 0..48 {
        match blk {
            0 => gz.note_on(38, 0.82),
            3 => gz.note_on(50, 0.78),
            6 => gz.note_on(62, 0.84),
            9 => gz.note_on(67, 0.80), // Chromatic G4 (left-hand press on F#4 string!)
            12 => gz.note_on(69, 0.85),
            16 | 20 | 24 => gz.note_on(69, 0.76), // Rapid yaozhi re-plucks
            28 => gz.note_off(69),
            _ => {}
        }
        gz.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = gz.energy_ledger();
        let e = led.total_j();
        assert!(e.is_finite() && led.dissipated_j >= -1e-12);
        let residual = e - prev_e + led.dissipated_j - led.external_work_j;
        let tol = 1e-6 * prev_e.max(e).max(1.0);
        assert!(
            residual <= tol,
            "guzheng G3 power balance violated at blk {blk}: residual={residual:.3e}"
        );
        prev_e = e;
    }

    // Per-string left-hand tension-press isolation: open F#3 (185.00 Hz) stays unbent while
    // newly held A4 (440 Hz) bends +2 semitones to B4 (493.88 Hz)!
    // (F#3 avoids both D3's 3rd harmonic at 440.50 Hz = A4 and E3's 3rd harmonic at 494.44 Hz = B4.)
    gz.reset();
    gz.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    gz.note_on(54, 0.85); // Open F#3
    for _ in 0..20 {
        gz.process_block(&mut l, &mut r);
    }
    gz.note_off(54);
    gz.note_on(69, 0.85); // Active A4
    gz.set_pitch_bend(2.0); // Left hand presses A4 up +2 semitones to B4
    let mut tail = Vec::with_capacity(16_384);
    for blk in 0..150 {
        gz.process_block(&mut l, &mut r);
        if blk >= 22 {
            tail.extend_from_slice(&l);
        }
    }
    let mag_fs3_open = goertzel_mag(&tail, 184.997, SR_48K);
    let mag_fs3_bent = goertzel_mag(&tail, 207.652, SR_48K);
    let mag_b4_bent = goertzel_mag(&tail, 493.883, SR_48K);
    let mag_a4_unbent = goertzel_mag(&tail, 440.0, SR_48K);
    assert!(
        mag_fs3_open > mag_fs3_bent * 2.5,
        "guzheng open ringing F#3 was erroneously bent: open={mag_fs3_open:.3e} vs bent={mag_fs3_bent:.3e}"
    );
    assert!(
        mag_b4_bent > mag_a4_unbent * 2.5,
        "guzheng held A4 failed to bend +2st to B4: B4={mag_b4_bent:.3e} vs A4={mag_a4_unbent:.3e}"
    );
}

#[test]
fn pipa_lossless_conservation_power_balance_lunzhi_and_sealed_body_signature() {
    let mut pipa = Pipa::new(SR_48K).expect("build Pipa");
    assert!(pipa.body_gpu_spec().is_none());

    // Gate G2: exact lossless Hamiltonian conservation (< 1e-10).
    pipa.set_lossless_audit(true);
    pipa.note_on(50, 0.82);
    pipa.note_on(57, 0.85);
    let mut l = vec![0.0_f32; 128];
    let mut r = vec![0.0_f32; 128];
    for _ in 0..6 {
        pipa.process_block(&mut l, &mut r);
    }
    let e0 = pipa.energy_ledger().total_j();
    assert!(e0.is_finite() && e0 > 1e-10, "pipa lossless energy too small: {e0:.3e}");
    let mut max_rel_drift = 0.0_f64;
    for _ in 0..32 {
        pipa.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = pipa.energy_ledger().total_j();
        max_rel_drift = max_rel_drift.max((e - e0).abs() / e0);
    }
    pipa.set_lossless_audit(false);
    assert!(
        max_rel_drift < 1e-10,
        "pipa lossless drift {max_rel_drift:.3e} exceeded 1e-10"
    );

    // Gate G3: dissipative analytical power balance across rapid 5-finger lunzhi & pitch bend.
    pipa.reset();
    let mut prev_e = pipa.energy_ledger().total_j();
    for blk in 0..48 {
        match blk {
            0 => pipa.note_on(45, 0.88),
            4 | 8 | 12 | 16 | 20 => pipa.note_on(64, 0.84), // 5-finger lunzhi on E4
            24 => pipa.set_pitch_bend(1.5),
            32 => pipa.note_off(64),
            _ => {}
        }
        pipa.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = pipa.energy_ledger();
        let e = led.total_j();
        assert!(e.is_finite() && led.dissipated_j >= -1e-12);
        let residual = e - prev_e + led.dissipated_j - led.external_work_j;
        let tol = 1e-6 * prev_e.max(e).max(1.0);
        assert!(
            residual <= tol,
            "pipa G3 power balance violated at blk {blk}: residual={residual:.3e}"
        );
        prev_e = e;
    }

    // Sealed pear-wood cavity acoustic signature: A2 (110 Hz) projects far stronger into the
    // 440-880 Hz Wutong soundboard band than at 110 Hz (zero Helmholtz soundhole bass boom!).
    pipa.reset();
    pipa.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    pipa.note_on(45, 0.85);
    let mut sig = Vec::with_capacity(16_384);
    for _ in 0..128 {
        pipa.process_block(&mut l, &mut r);
        sig.extend_from_slice(&l);
    }
    let e_110 = goertzel_mag(&sig, 110.0, SR_48K);
    let e_mid = goertzel_mag(&sig, 440.0, SR_48K)
        .max(goertzel_mag(&sig, 550.0, SR_48K))
        .max(goertzel_mag(&sig, 660.0, SR_48K));
    assert!(
        e_mid > e_110 * 2.0,
        "pipa sealed pear-wood body should project strongly in 440-660 Hz over 110 Hz: mid={e_mid:.3e} vs 110={e_110:.3e}"
    );
}

#[test]
fn guzheng_and_pipa_zero_alloc_across_four_canonical_sample_rates() {
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    let mut pp = Pipa::new(SR_48K).expect("build Pipa");
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    let macros = MacroParams::default();

    for sr in CANONICAL_SRS {
        assert_no_alloc(|| {
            gz.prepare(sr, 128).unwrap();
            gz.reset();
            gz.set_macros(&macros);
            gz.note_on(62, 0.8);
            gz.set_pitch_bend(1.0);
            gz.process_block(&mut l, &mut r);
            gz.note_off(62);
            gz.process_block(&mut l, &mut r);

            pp.prepare(sr, 128).unwrap();
            pp.reset();
            pp.set_macros(&macros);
            pp.note_on(57, 0.8);
            pp.set_pitch_bend(1.0);
            pp.process_block(&mut l, &mut r);
            pp.note_off(57);
            pp.process_block(&mut l, &mut r);
        });
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    }
}
