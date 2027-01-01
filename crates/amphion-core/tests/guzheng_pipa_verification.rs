//! Physics, Hamiltonian conservation (G2), analytical power balance (G3), per-string
//! left-hand press isolation, 5-finger lunzhi, true-dry decoupling, and RT zero-allocation
//! verification suite for [`Guzheng`] and [`Pipa`].

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{Guzheng, Pipa};
use amphion_core::instruments::{Instrument, PassiveBodyBpttBounds, PassiveBodyBpttPreset};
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
    assert!(
        e0.is_finite() && e0 > 1e-10,
        "guzheng lossless energy too small: {e0:.3e}"
    );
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
    let mut max_g3_rel = 0.0_f64;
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
        let scale = prev_e.max(e).max(1e-12);
        let rel = (e - prev_e + led.dissipated_j - led.external_work_j).abs() / scale;
        max_g3_rel = max_g3_rel.max(rel);
        prev_e = e;
    }
    eprintln!("guzheng: G2 drift={max_rel_drift:.3e}, G3 rel={max_g3_rel:.3e}");
    assert!(
        max_g3_rel < 1e-10,
        "guzheng G3 power balance relative residual {max_g3_rel:.3e} exceeded 1e-10"
    );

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
    assert!(
        e0.is_finite() && e0 > 1e-10,
        "pipa lossless energy too small: {e0:.3e}"
    );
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
    let mut max_g3_rel = 0.0_f64;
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
        let scale = prev_e.max(e).max(1e-12);
        let rel = (e - prev_e + led.dissipated_j - led.external_work_j).abs() / scale;
        max_g3_rel = max_g3_rel.max(rel);
        prev_e = e;
    }
    eprintln!("pipa: G2 drift={max_rel_drift:.3e}, G3 rel={max_g3_rel:.3e}");
    assert!(
        max_g3_rel < 1e-10,
        "pipa G3 power balance relative residual {max_g3_rel:.3e} exceeded 1e-10"
    );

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

#[test]
fn modal_rayleigh_3d_spatial_imaging_guzheng_and_pipa_sealed_array() {
    let measure_lr = |inst: &mut dyn Instrument, note: u8, room_mix: f64| -> (f64, f64) {
        inst.reset();
        inst.set_macros(&MacroParams {
            room_mix,
            ..MacroParams::default()
        });
        inst.note_on(note, 0.85);
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let (mut sl, mut sr) = (0.0_f64, 0.0_f64);
        for _ in 0..100 {
            inst.process_block(&mut l, &mut r);
            for (&lv, &rv) in l.iter().zip(&r) {
                sl += f64::from(lv).powi(2);
                sr += f64::from(rv).powi(2);
            }
        }
        (sl.sqrt(), sr.sqrt())
    };

    // Guzheng 1.30 m arched soundboard with 3 spatial bridge zones:
    // bass D2 (zone 0, -x) localizes LEFT; treble D5 (zone 2, +x) localizes RIGHT.
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    let (bass_l, bass_r) = measure_lr(&mut gz, 38, 0.0);
    let (treb_l, treb_r) = measure_lr(&mut gz, 74, 0.0);
    eprintln!(
        "guzheng 3D ORTF imaging: D2 L/R={:.3}, D5 R/L={:.3}",
        bass_l / bass_r.max(1e-12),
        treb_r / treb_l.max(1e-12)
    );
    assert!(
        bass_l > bass_r,
        "guzheng bass D2 should localize left: L={bass_l:.4}, R={bass_r:.4}"
    );
    assert!(
        treb_r > treb_l,
        "guzheng treble D5 should localize right: L={treb_l:.4}, R={treb_r:.4}"
    );

    // Pipa sealed pear-shaped Wutong soundboard: zero soundhole aperture flow.
    let mut pp = Pipa::new(SR_48K).expect("build Pipa");
    pp.note_on(57, 0.85);
    for _ in 0..256 {
        let _ = pp.step_frame_f64();
        assert_eq!(
            pp.last_cavity_rad(),
            0.0,
            "sealed Pipa emitted soundhole cavity radiation"
        );
    }
    let (pl, pr) = measure_lr(&mut pp, 60, 0.25);
    assert!(pl > 1e-4 && pr > 1e-4 && pl.is_finite() && pr.is_finite());
}

#[test]
fn raw_close_mic_levels_smoke_check() {
    let measure = |name: &str, inst: &mut dyn Instrument, notes: &[(usize, u8, f64)]| {
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f64;
        let mut total = 0_usize;
        for blk in 0..250 {
            for &(b, n, v) in notes {
                if blk == b {
                    inst.note_on(n, v);
                }
            }
            inst.process_block(&mut l, &mut r);
            for (&a, &b) in l.iter().zip(r.iter()) {
                let fa = f64::from(a);
                let fb = f64::from(b);
                sum_sq += fa * fa + fb * fb;
                peak = peak.max(fa.abs()).max(fb.abs());
                total += 2;
            }
        }
        let rms = (sum_sq / total as f64).sqrt();
        let rms_db = 20.0 * rms.max(1e-12).log10();
        let pk_db = 20.0 * peak.max(1e-12).log10();
        eprintln!(
            "{name}: rms={rms_db:.2} dBFS, stereo_approx={:.2} dB, peak={pk_db:.2} dBFS",
            rms_db + 3.01
        );
        assert!(peak.is_finite() && peak < 1.0 && rms > 1e-3);
    };

    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    measure(
        "guzheng_f",
        &mut gz,
        &[
            (0, 50, 0.78),
            (60, 57, 0.74),
            (120, 62, 0.80),
            (180, 69, 0.76),
        ],
    );
    let mut pp = Pipa::new(SR_48K).expect("build Pipa");
    measure(
        "pipa_f",
        &mut pp,
        &[
            (0, 45, 0.80),
            (60, 52, 0.76),
            (120, 57, 0.82),
            (180, 62, 0.78),
        ],
    );
}

fn assert_energy_theorems(label: &str, inst: &mut dyn Instrument, note: u8, bend_semi: f64) {
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];

    // Gate G2: lossless Hamiltonian conservation (< 1e-10).
    inst.reset();
    inst.set_lossless_audit(true);
    inst.note_on(note, 0.82);
    inst.set_pitch_bend(bend_semi);
    for _ in 0..8 {
        inst.process_block(&mut l, &mut r);
    }
    let e0 = inst.energy_ledger().total_j();
    assert!(
        e0.is_finite() && e0 > 1e-10,
        "{label}: lossless energy too small ({e0:.3e})"
    );
    let mut max_g2_drift = 0.0_f64;
    for _ in 0..32 {
        inst.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = inst.energy_ledger().total_j();
        max_g2_drift = max_g2_drift.max((e - e0).abs() / e0);
    }
    inst.set_lossless_audit(false);
    assert!(
        max_g2_drift < 1e-10,
        "{label}: G2 drift {max_g2_drift:.3e} exceeded 1e-10"
    );

    // Gate G3: dissipative analytical power balance (< 1e-10).
    inst.reset();
    let mut prev_e = inst.energy_ledger().total_j();
    let mut max_g3_rel = 0.0_f64;
    for blk in 0..40 {
        if blk == 0 {
            inst.note_on(note, 0.85);
            inst.set_pitch_bend(bend_semi);
        } else if blk == 16 {
            inst.note_on(note, 0.78);
        } else if blk == 28 {
            inst.note_off(note);
        }
        inst.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = inst.energy_ledger();
        let e = led.total_j();
        assert!(e.is_finite() && led.dissipated_j >= -1e-12);
        let scale = prev_e.max(e).max(1e-12);
        let rel = (e - prev_e + led.dissipated_j - led.external_work_j).abs() / scale;
        max_g3_rel = max_g3_rel.max(rel);
        prev_e = e;
    }
    eprintln!("{label}: G2 drift={max_g2_drift:.3e}, G3 rel={max_g3_rel:.3e}");
    assert!(
        max_g3_rel < 1e-10,
        "{label}: G3 power balance relative residual {max_g3_rel:.3e} exceeded 1e-10"
    );
}

#[test]
fn nyquist_culled_conservation_and_sr_roundtrip_recovery() {
    // 1. Fixed 48 kHz high-register +2st bends push upper partials across Nyquist.
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    assert_energy_theorems("guzheng_48k_D6_+2st", &mut gz, 86, 2.0);

    let mut pp = Pipa::new(SR_48K).expect("build Pipa");
    assert_energy_theorems("pipa_48k_A4_+2st", &mut pp, 69, 2.0);

    // 2. Downshift 48k -> 24k must preserve exact G2 & G3 (< 1e-10) on culled modes.
    pp.prepare(24_000.0, 128).unwrap();
    assert_energy_theorems("pipa_24k_A3", &mut pp, 57, 0.0);
    gz.prepare(24_000.0, 128).unwrap();
    assert_energy_theorems("guzheng_24k_D6", &mut gz, 86, 0.0);

    // 3. Round-trip 48k -> 24k -> 48k must restore upper modes above 24k Nyquist (10.56 kHz)
    //    and preserve exact G2 & G3 (< 1e-10).
    let measure_hf_mag = |inst: &mut dyn Instrument, note: u8, sr_hz: f64, f_hz: f64| -> f64 {
        inst.reset();
        inst.set_macros(&MacroParams {
            room_mix: 0.0,
            ..MacroParams::default()
        });
        inst.note_on(note, 0.88);
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let mut buf = Vec::with_capacity(2_048);
        for _ in 0..16 {
            inst.process_block(&mut l, &mut r);
            buf.extend_from_slice(&l);
        }
        goertzel_mag(&buf, f_hz, sr_hz)
    };

    let mut gz_ref = Guzheng::new(SR_48K).expect("build reference Guzheng");
    let gz_hf_freq = 440.0 * 2.0_f64.powf((86.0 - 69.0) / 12.0) * 10.0; // ~11.75 kHz (> 0.44 * 24k)
    let gz_hf_ref = measure_hf_mag(&mut gz_ref, 86, SR_48K, gz_hf_freq);
    gz.prepare(SR_48K, 128).unwrap();
    let gz_hf_restored = measure_hf_mag(&mut gz, 86, SR_48K, gz_hf_freq);
    eprintln!("guzheng HF {gz_hf_freq:.1} Hz: ref={gz_hf_ref:.3e}, restored={gz_hf_restored:.3e}");
    assert!(
        gz_hf_ref > 1e-7 && (gz_hf_restored - gz_hf_ref).abs() / gz_hf_ref < 1e-4,
        "guzheng upper mode {gz_hf_freq:.1} Hz failed to recover after 48k->24k->48k: ref={gz_hf_ref:.3e}, restored={gz_hf_restored:.3e}"
    );
    assert_energy_theorems("guzheng_roundtrip_48k_D6_+2st", &mut gz, 86, 2.0);

    let mut pp_ref = Pipa::new(SR_48K).expect("build reference Pipa");
    let pp_hf_freq = 440.0 * 2.0_f64.powf((69.0 - 69.0) / 12.0) * 26.0; // ~11.44 kHz (> 0.44 * 24k)
    let pp_hf_ref = measure_hf_mag(&mut pp_ref, 69, SR_48K, pp_hf_freq);
    pp.prepare(SR_48K, 128).unwrap();
    let pp_hf_restored = measure_hf_mag(&mut pp, 69, SR_48K, pp_hf_freq);
    eprintln!("pipa HF {pp_hf_freq:.1} Hz: ref={pp_hf_ref:.3e}, restored={pp_hf_restored:.3e}");
    assert!(
        pp_hf_ref > 1e-7 && (pp_hf_restored - pp_hf_ref).abs() / pp_hf_ref < 1e-4,
        "pipa upper mode {pp_hf_freq:.1} Hz failed to recover after 48k->24k->48k: ref={pp_hf_ref:.3e}, restored={pp_hf_restored:.3e}"
    );
    assert_energy_theorems("pipa_roundtrip_48k_A4_+2st", &mut pp, 69, 2.0);
}

#[test]
fn pitch_bend_handoff_clears_lower_string_bend() {
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];

    // Exact verifier repro: A3 (57) bent +2st -> D5 (74) plucked -> bend(0) -> note_off(74).
    gz.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    gz.note_on(57, 0.85);
    for _ in 0..8 {
        gz.process_block(&mut l, &mut r);
    }
    gz.set_pitch_bend(2.0);
    for _ in 0..8 {
        gz.process_block(&mut l, &mut r);
    }
    gz.note_on(74, 0.85);
    gz.set_pitch_bend(0.0);
    gz.note_off(74);
    let mut tail = Vec::with_capacity(16_384);
    for _ in 0..128 {
        gz.process_block(&mut l, &mut r);
        tail.extend_from_slice(&l);
    }
    let a3 = goertzel_mag(&tail, 220.0, SR_48K);
    let b3 = goertzel_mag(&tail, 246.942, SR_48K);
    assert!(
        a3 > b3 * 5.0,
        "guzheng lower A3 stayed bent after bend handoff + zeroing: A3={a3:.3e}, B3={b3:.3e}"
    );

    // Also verify handoff clears A3 immediately on note_on(74) even while bend remains +2st.
    gz.reset();
    gz.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    gz.note_on(57, 0.85);
    for _ in 0..8 {
        gz.process_block(&mut l, &mut r);
    }
    gz.set_pitch_bend(2.0);
    for _ in 0..8 {
        gz.process_block(&mut l, &mut r);
    }
    gz.note_on(74, 0.85);
    gz.note_off(74);
    tail.clear();
    for _ in 0..128 {
        gz.process_block(&mut l, &mut r);
        tail.extend_from_slice(&l);
    }
    let a3_handoff = goertzel_mag(&tail, 220.0, SR_48K);
    let b3_handoff = goertzel_mag(&tail, 246.942, SR_48K);
    assert!(
        a3_handoff > b3_handoff * 5.0,
        "guzheng lower A3 stayed bent when higher D5 took over +2st bend: A3={a3_handoff:.3e}, B3={b3_handoff:.3e}"
    );

    // Verify Pipa lower A2 (45) returns cleanly to 110 Hz after handoff to E4 (64).
    let mut pp = Pipa::new(SR_48K).expect("build Pipa");
    pp.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    pp.note_on(45, 0.85);
    for _ in 0..8 {
        pp.process_block(&mut l, &mut r);
    }
    pp.set_pitch_bend(2.0);
    for _ in 0..8 {
        pp.process_block(&mut l, &mut r);
    }
    pp.note_on(64, 0.85);
    pp.set_pitch_bend(0.0);
    pp.note_off(64);
    tail.clear();
    for _ in 0..128 {
        pp.process_block(&mut l, &mut r);
        tail.extend_from_slice(&l);
    }
    let a2 = goertzel_mag(&tail, 110.0, SR_48K);
    let b2 = goertzel_mag(&tail, 123.471, SR_48K);
    assert!(
        a2 > b2 * 5.0,
        "pipa lower A2 stayed bent after bend handoff + zeroing: A2={a2:.3e}, B2={b2:.3e}"
    );
}

#[test]
fn guzheng_set_macros_preserves_active_midi_for_chromatic_note_off() {
    let measure_residual = |call_set_macros: Option<MacroParams>| -> f64 {
        let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        gz.note_on(67, 0.85); // Chromatic G4 pressed on F#4 (66) string
        for _ in 0..12 {
            gz.process_block(&mut l, &mut r);
        }
        if let Some(m) = call_set_macros {
            gz.set_macros(&m);
        }
        gz.note_off(67);
        for _ in 0..200 {
            gz.process_block(&mut l, &mut r);
        }
        gz.energy_ledger().total_j()
    };

    let baseline = measure_residual(None);
    let after_default = measure_residual(Some(MacroParams::default()));
    let after_dry = measure_residual(Some(MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    }));

    assert!(baseline > 0.0 && baseline.is_finite());
    assert!(
        after_default < baseline * 1.5,
        "Guzheng set_macros(default) broke note_off(67): after={after_default:.3e} vs baseline={baseline:.3e} ({:.1}x)",
        after_default / baseline
    );
    assert!(
        after_dry < baseline * 1.5,
        "Guzheng set_macros(room_mix=0) broke note_off(67): after={after_dry:.3e} vs baseline={baseline:.3e} ({:.1}x)",
        after_dry / baseline
    );
}

#[test]
fn guzheng_and_pipa_stage2_bptt_overlay_and_studio_fdn_contract() {
    fn check_bptt<T: Instrument>(
        label: &str,
        inst: &mut T,
        note: u8,
        get_base: impl Fn(&T) -> Result<amphion_core::instruments::PassiveBodyBaseline, &'static str>,
        apply_bptt: impl Fn(&mut T, &PassiveBodyBpttPreset) -> Result<(), &'static str>,
    ) {
        let render_phrase = |m: &mut T| -> (Vec<f32>, Vec<f32>) {
            m.reset();
            let mut out_l = Vec::with_capacity(48 * 128);
            let mut out_r = Vec::with_capacity(48 * 128);
            let mut l = [0.0_f32; 128];
            let mut r = [0.0_f32; 128];
            m.note_on(note, 0.82);
            for _ in 0..48 {
                m.process_block(&mut l, &mut r);
                out_l.extend_from_slice(&l);
                out_r.extend_from_slice(&r);
            }
            (out_l, out_r)
        };

        let (base_l, base_r) = render_phrase(inst);
        let baseline = get_base(inst).expect("body_bptt_baseline");
        assert_eq!(baseline.n_modes(), 128, "{label}: expected 128 top modes");
        assert_eq!(
            baseline.fdn_channels(),
            16,
            "{label}: expected 16 FDN channels"
        );
        assert!(
            baseline
                .sigma_s_inv
                .iter()
                .all(|&s| s.is_finite() && s > 0.0)
        );

        // 1. Identity BPTT preset must reproduce baseline output bit-identically in f32.
        let id_preset = PassiveBodyBpttPreset::identity(
            label,
            &baseline,
            16,
            8,
            PassiveBodyBpttBounds::default(),
        )
        .expect("identity BPTT preset");
        apply_bptt(inst, &id_preset).expect("apply identity BPTT preset");
        let (id_l, id_r) = render_phrase(inst);
        let max_id_diff = base_l
            .iter()
            .zip(&id_l)
            .chain(base_r.iter().zip(&id_r))
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max((f64::from(a) - f64::from(b)).abs())
            });
        assert!(
            max_id_diff < 1e-6,
            "{label}: identity BPTT preset differed from baseline by {max_id_diff:.3e}"
        );
        eprintln!("{label}_bptt: identity max_abs_diff={max_id_diff:.3e}");

        // 2. Non-trivial passive BPTT preset alters timbre cleanly without NaN/Inf,
        //    is idempotent on repeated application, obeys Theorems 1 & 2 (< 1e-10),
        //    and stays strictly zero-alloc on the RT audio thread.
        let mut active = id_preset;
        for (i, v) in active.damp_knots.iter_mut().enumerate() {
            *v = 0.25 * (i as f64 * 0.5).sin();
        }
        for (i, v) in active.admittance_knots.iter_mut().enumerate() {
            *v = 0.20 * (i as f64 * 0.4).cos();
        }
        for (i, v) in active.rad_gain_knots.iter_mut().enumerate() {
            *v = 0.30 * (i as f64 * 0.35 + 0.3).sin();
        }
        for (i, v) in active.rad_parity_knots.iter_mut().enumerate() {
            *v = 0.15 * if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        for (ch, v) in active.fdn_phi_logits.iter_mut().enumerate() {
            *v = 0.22 * (ch as f64 * 0.3).sin();
        }
        for (ch, v) in active.fdn_gain_logits.iter_mut().enumerate() {
            *v = -0.15 + 0.02 * (ch as f64);
        }
        for (ch, v) in active.fdn_rad_log.iter_mut().enumerate() {
            *v = 0.25 * (ch as f64 * 0.5).cos();
        }

        apply_bptt(inst, &active).expect("apply active BPTT preset");
        let (mod1_l, mod1_r) = render_phrase(inst);
        assert!(mod1_l.iter().chain(&mod1_r).all(|v| v.is_finite()));
        let max_mod_diff = base_l
            .iter()
            .zip(&mod1_l)
            .chain(base_r.iter().zip(&mod1_r))
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max((f64::from(a) - f64::from(b)).abs())
            });
        assert!(
            max_mod_diff > 1e-4,
            "{label}: non-trivial BPTT preset had negligible effect ({max_mod_diff:.3e})"
        );

        // Idempotency across repeated apply_body_bptt_preset() calls.
        apply_bptt(inst, &active).expect("re-apply active BPTT preset");
        let (mod2_l, mod2_r) = render_phrase(inst);
        let max_repeat_diff = mod1_l
            .iter()
            .zip(&mod2_l)
            .chain(mod1_r.iter().zip(&mod2_r))
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max((f64::from(a) - f64::from(b)).abs())
            });
        assert!(
            max_repeat_diff == 0.0,
            "{label}: repeated BPTT application drifted by {max_repeat_diff:.3e}"
        );

        // Trait-object apply_body_bptt_preset(Some(&p)) followed by None restores Stage-1 output.
        let dyn_inst: &mut dyn Instrument = inst;
        dyn_inst
            .apply_body_bptt_preset(Some(&active))
            .expect("dyn apply active BPTT preset");
        let (dyn_mod_l, dyn_mod_r) = {
            dyn_inst.reset();
            let mut out_l = Vec::with_capacity(48 * 128);
            let mut out_r = Vec::with_capacity(48 * 128);
            let mut l = [0.0_f32; 128];
            let mut r = [0.0_f32; 128];
            dyn_inst.note_on(note, 0.82);
            for _ in 0..48 {
                dyn_inst.process_block(&mut l, &mut r);
                out_l.extend_from_slice(&l);
                out_r.extend_from_slice(&r);
            }
            (out_l, out_r)
        };
        let dyn_match_diff = mod1_l
            .iter()
            .zip(&dyn_mod_l)
            .chain(mod1_r.iter().zip(&dyn_mod_r))
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max((f64::from(a) - f64::from(b)).abs())
            });
        assert!(
            dyn_match_diff == 0.0,
            "{label}: dyn apply_body_bptt_preset(Some) differed from inherent call by {dyn_match_diff:.3e}"
        );
        dyn_inst
            .apply_body_bptt_preset(None)
            .expect("dyn clear BPTT preset");
        let (cleared_l, cleared_r) = {
            dyn_inst.reset();
            let mut out_l = Vec::with_capacity(48 * 128);
            let mut out_r = Vec::with_capacity(48 * 128);
            let mut l = [0.0_f32; 128];
            let mut r = [0.0_f32; 128];
            dyn_inst.note_on(note, 0.82);
            for _ in 0..48 {
                dyn_inst.process_block(&mut l, &mut r);
                out_l.extend_from_slice(&l);
                out_r.extend_from_slice(&r);
            }
            (out_l, out_r)
        };
        let max_clear_diff = base_l
            .iter()
            .zip(&cleared_l)
            .chain(base_r.iter().zip(&cleared_r))
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max((f64::from(a) - f64::from(b)).abs())
            });
        assert!(
            max_clear_diff < 1e-7,
            "{label}: dyn apply_body_bptt_preset(None) failed to restore Stage-1 output (diff={max_clear_diff:.3e})"
        );
        // Zero-alloc check for dyn clear.
        assert_no_alloc(|| {
            let dyn_rt: &mut dyn Instrument = inst;
            dyn_rt.apply_body_bptt_preset(None).unwrap();
        });
        // Re-apply active BPTT preset so energy/RT checks below exercise the active overlay.
        apply_bptt(inst, &active).expect("re-apply active BPTT preset after clear check");

        assert_energy_theorems(&format!("{label}_bptt"), inst, note, 0.0);

        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let macros = MacroParams::default();
        assert_no_alloc(|| {
            inst.prepare(SR_48K, 128).unwrap();
            inst.reset();
            inst.set_macros(&macros);
            inst.note_on(note, 0.8);
            inst.process_block(&mut l, &mut r);
            inst.note_off(note);
            inst.process_block(&mut l, &mut r);
        });
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    }

    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    check_bptt(
        "guzheng",
        &mut gz,
        62,
        Guzheng::body_bptt_baseline,
        Guzheng::apply_body_bptt_preset,
    );
    let mut pp = Pipa::new(SR_48K).expect("build Pipa");
    check_bptt(
        "pipa",
        &mut pp,
        50,
        Pipa::body_bptt_baseline,
        Pipa::apply_body_bptt_preset,
    );

    // Studio FDN presence & strict dry decoupling check.
    let measure_fdn = |label: &str, inst: &mut dyn Instrument, notes: &[(usize, u8, f64)]| {
        let render = |m: &mut dyn Instrument, room_mix: f64| -> (Vec<f32>, Vec<f32>, f64) {
            m.reset();
            m.set_macros(&MacroParams {
                room_mix,
                ..MacroParams::default()
            });
            let mut l = [0.0_f32; 128];
            let mut r = [0.0_f32; 128];
            let mut out_l = Vec::with_capacity(300 * 128);
            let mut out_r = Vec::with_capacity(300 * 128);
            let mut max_wave = 0.0_f64;
            for blk in 0..300 {
                for &(b, n, v) in notes {
                    if blk == b {
                        m.note_on(n, v);
                    }
                }
                m.process_block(&mut l, &mut r);
                max_wave = max_wave.max(m.energy_ledger().wave_j);
                out_l.extend_from_slice(&l);
                out_r.extend_from_slice(&r);
            }
            (out_l, out_r, max_wave)
        };
        let (dry_l, dry_r, dry_wave) = render(inst, 0.0);
        let (wet_l, wet_r, wet_wave) = render(inst, 0.5);
        assert_eq!(
            dry_wave, 0.0,
            "{label}: room_mix=0.0 leaked FDN wave energy {dry_wave:.3e}"
        );
        assert!(
            wet_wave > 0.0,
            "{label}: room_mix=0.5 produced zero FDN wave energy"
        );

        let mut dry_sq = 0.0_f64;
        let mut diff_sq = 0.0_f64;
        let mut ll = 0.0_f64;
        let mut rr = 0.0_f64;
        let mut lr = 0.0_f64;
        for i in 0..dry_l.len() {
            let dl = f64::from(dry_l[i]);
            let dr = f64::from(dry_r[i]);
            let wl = f64::from(wet_l[i]);
            let wr = f64::from(wet_r[i]);
            dry_sq += dl * dl + dr * dr;
            let el = wl - dl;
            let er = wr - dr;
            diff_sq += el * el + er * er;
            ll += wl * wl;
            rr += wr * wr;
            lr += wl * wr;
        }
        let wet_dry_db = 10.0 * (diff_sq / dry_sq.max(1e-24)).log10();
        let corr = lr / (ll * rr).sqrt().max(1e-24);
        eprintln!(
            "{label}: wet-dry={wet_dry_db:.2} dB, stereo_corr={corr:.3}, dry_wave={dry_wave:.1e}"
        );
        assert!(
            wet_dry_db > -24.0,
            "{label}: studio FDN too quiet at room_mix=0.5 (wet-dry={wet_dry_db:.2} dB <= -24 dB)"
        );
    };

    let mut gz_fdn = Guzheng::new(SR_48K).expect("build Guzheng");
    measure_fdn(
        "guzheng",
        &mut gz_fdn,
        &[(0, 50, 0.80), (80, 62, 0.78), (160, 69, 0.82)],
    );
    let mut pp_fdn = Pipa::new(SR_48K).expect("build Pipa");
    measure_fdn(
        "pipa",
        &mut pp_fdn,
        &[(0, 45, 0.82), (80, 52, 0.78), (160, 57, 0.84)],
    );
}

fn measure_initial_pluck_polarization(
    label: &str,
    vert_v: f64,
    horiz_v: f64,
    angle: f64,
    expect_positive_angle: bool,
) {
    if expect_positive_angle {
        assert!(
            angle > 0.0,
            "{label}: expected positive angle, got {angle:.4}"
        );
    } else {
        assert!(
            angle < 0.0,
            "{label}: expected negative angle, got {angle:.4}"
        );
    }
    assert!(
        angle.cos() > 0.0,
        "{label}: angle {angle:.4} must preserve positive downward normal"
    );
    assert!(
        vert_v > 0.0,
        "{label}: expected positive vertical pluck-port velocity, got {vert_v:.3e}"
    );
    if expect_positive_angle {
        assert!(
            horiz_v > 0.0,
            "{label}: expected positive horizontal pluck-port velocity, got {horiz_v:.3e}"
        );
    } else {
        assert!(
            horiz_v < 0.0,
            "{label}: expected negative horizontal pluck-port velocity, got {horiz_v:.3e}"
        );
    }
}

fn assert_technique_g2_g3_and_zero_alloc(
    label: &str,
    inst: &mut dyn Instrument,
    events: &[(usize, u8, f64)],
    total_blocks: usize,
) {
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];

    // Gate G2: strict lossless Hamiltonian conservation (< 1e-12) after pluck releases.
    inst.reset();
    inst.set_lossless_audit(true);
    let mut last_event_blk = 0_usize;
    for &(blk, note, vel) in events {
        last_event_blk = last_event_blk.max(blk);
        if blk == 0 {
            inst.note_on(note, vel);
        }
    }
    for cur_blk in 0..=last_event_blk + 6 {
        if cur_blk > 0 {
            for &(blk, note, vel) in events {
                if blk == cur_blk {
                    inst.note_on(note, vel);
                }
            }
        }
        inst.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
    }
    let e0 = inst.energy_ledger().total_j();
    assert!(
        e0.is_finite() && e0 > 1e-10,
        "{label}: lossless energy too small ({e0:.3e})"
    );
    let mut max_g2_drift = 0.0_f64;
    for _ in 0..32 {
        inst.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let e = inst.energy_ledger().total_j();
        max_g2_drift = max_g2_drift.max((e - e0).abs() / e0);
    }
    inst.set_lossless_audit(false);
    assert!(
        max_g2_drift < 1e-12,
        "{label}: G2 drift {max_g2_drift:.3e} exceeded 1e-12"
    );

    // Gate G3: analytical power balance (< 1e-13) + RT zero-alloc across active technique stream.
    inst.reset();
    let mut prev_e = inst.energy_ledger().total_j();
    let mut max_g3_rel = 0.0_f64;
    for blk in 0..total_blocks {
        assert_no_alloc(|| {
            for &(eb, note, vel) in events {
                if eb == blk {
                    inst.note_on(note, vel);
                }
            }
            inst.process_block(&mut l, &mut r);
        });
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = inst.energy_ledger();
        let e = led.total_j();
        assert!(e.is_finite() && led.dissipated_j >= -1e-12);
        let scale = prev_e.max(e).max(1e-12);
        let rel = (e - prev_e + led.dissipated_j - led.external_work_j).abs() / scale;
        max_g3_rel = max_g3_rel.max(rel);
        prev_e = e;
    }
    eprintln!("{label}: G2 drift={max_g2_drift:.3e}, G3 rel={max_g3_rel:.3e}");
    assert!(
        max_g3_rel < 1e-13,
        "{label}: G3 power balance relative residual {max_g3_rel:.3e} exceeded 1e-13"
    );
}

#[test]
fn signed_pluck_polarizations_and_master_techniques_conservation() {
    // (a1) Pipa pluck direction A (seq 1, index +1) vs direction B (seq 2, thumb -1) on open A3 (string 3, MIDI 57).
    let mut pp_tan = Pipa::new(SR_48K).expect("build Pipa tan");
    pp_tan.note_on(57, 0.85);
    assert!(pp_tan.strings()[3].pluck.engaged);
    let ang_tan = pp_tan.strings()[3].pluck.pluck_angle_rad;
    for _ in 0..8 {
        let _ = pp_tan.step_frame_f64();
    }
    let st_tan = &pp_tan.strings()[3];
    let vv_tan = st_tan.vert_bank.gather_port_velocity(&st_tan.pluck_v_acc);
    let vh_tan = st_tan.horiz_bank.gather_port_velocity(&st_tan.pluck_h_acc);
    let ph0_tan = st_tan.horiz_bank.p[0];
    let pv0_tan = st_tan.vert_bank.p[0];
    measure_initial_pluck_polarization("pipa_tan", vv_tan, vh_tan, ang_tan, true);

    let mut pp_tiao = Pipa::new(SR_48K).expect("build Pipa tiao");
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    pp_tiao.note_on(45, 0.50); // Consume seq 1 on string 0
    for _ in 0..20 {
        // Advance ~53 ms (> 38 ms saofu window) so seq 2 tests normal direction alternation alternation.
        pp_tiao.process_block(&mut l, &mut r);
    }
    pp_tiao.note_on(57, 0.85); // seq 2 (even -> thumb inward, -1.0) on open string 3
    for _ in 0..80 {
        if pp_tiao.strings()[3].pluck.engaged {
            break;
        }
        let _ = pp_tiao.step_frame_f64();
    }
    let st_tiao_pre = &pp_tiao.strings()[3];
    assert!(
        st_tiao_pre.pluck.engaged,
        "pipa_tiao failed to engage after sympathetic plant"
    );
    let ang_tiao = st_tiao_pre.pluck.pluck_angle_rad;
    let vv_tiao_pre = st_tiao_pre
        .vert_bank
        .gather_port_velocity(&st_tiao_pre.pluck_v_acc);
    let vh_tiao_pre = st_tiao_pre
        .horiz_bank
        .gather_port_velocity(&st_tiao_pre.pluck_h_acc);
    let pv0_tiao_pre = st_tiao_pre.vert_bank.p[0];
    let ph0_tiao_pre = st_tiao_pre.horiz_bank.p[0];
    let _ = pp_tiao.step_frame_f64();
    let st_tiao = &pp_tiao.strings()[3];
    let dvv_tiao = st_tiao.vert_bank.gather_port_velocity(&st_tiao.pluck_v_acc) - vv_tiao_pre;
    let dvh_tiao = st_tiao
        .horiz_bank
        .gather_port_velocity(&st_tiao.pluck_h_acc)
        - vh_tiao_pre;
    let dpv0_tiao = st_tiao.vert_bank.p[0] - pv0_tiao_pre;
    let dph0_tiao = st_tiao.horiz_bank.p[0] - ph0_tiao_pre;
    measure_initial_pluck_polarization("pipa_tiao", dvv_tiao, dvh_tiao, ang_tiao, false);
    assert!(
        pv0_tan > 0.0 && dpv0_tiao > 0.0 && ph0_tan * dph0_tiao < 0.0,
        "pipa pluck direction modal momentum sign mismatch: pv=({pv0_tan:.3e}, {dpv0_tiao:.3e}), ph=({ph0_tan:.3e}, {dph0_tiao:.3e})"
    );

    // Verify five-finger alternating pluck order with positive-positive-positive-positive-negative signs.
    let mut pp_lz = Pipa::new(SR_48K).expect("build Pipa lunzhi");
    let mut lz_signs = Vec::new();
    for _ in 0..5 {
        pp_lz.note_on(64, 0.82);
        let s_idx = pp_lz
            .strings()
            .iter()
            .position(|st| st.active_midi == 64 && st.key_down)
            .expect("lunzhi active string");
        for _ in 0..40 {
            if pp_lz.strings()[s_idx].pluck.engaged {
                break;
            }
            let _ = pp_lz.step_frame_f64();
        }
        assert!(
            pp_lz.strings()[s_idx].pluck.engaged,
            "lunzhi pluck failed to engage"
        );
        lz_signs.push(pp_lz.strings()[s_idx].pluck.pluck_angle_rad.signum());
        for _ in 0..4 {
            pp_lz.process_block(&mut l, &mut r);
        }
    }
    assert_eq!(lz_signs, vec![1.0, 1.0, 1.0, 1.0, -1.0]);

    // (a2) Guzheng direction A (+1) vs direction B (-1) during tremolo on A4 (string 13, MIDI 69).
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    gz.note_on(69, 0.85);
    let ang_tuo = gz.strings()[13].pluck.pluck_angle_rad;
    for _ in 0..8 {
        let _ = gz.step_frame_f64();
    }
    let st_tuo = &gz.strings()[13];
    let vv_tuo = st_tuo.vert_bank.gather_port_velocity(&st_tuo.pluck_v_acc);
    let vh_tuo = st_tuo.horiz_bank.gather_port_velocity(&st_tuo.pluck_h_acc);
    let ph0_tuo = st_tuo.horiz_bank.p[0];
    let pv0_tuo = st_tuo.vert_bank.p[0];
    measure_initial_pluck_polarization("guzheng_tuo", vv_tuo, vh_tuo, ang_tuo, true);

    // Trigger fortissimo direction B (-1) following a pianissimo direction A (+1) inside the 135 ms tremolo window
    // so the 36x stronger negative horizontal direction-B draw unambiguously dominates residual vibration.
    let mut gz_pi = Guzheng::new(SR_48K).expect("build Guzheng pi");
    gz_pi.note_on(69, 0.05); // pianissimo direction A (+1)
    for _ in 0..2 {
        gz_pi.process_block(&mut l, &mut r);
    }
    gz_pi.note_on(69, 1.0); // fortissimo direction B (-1)
    for _ in 0..40 {
        if gz_pi.strings()[13].pluck.engaged {
            break;
        }
        let _ = gz_pi.step_frame_f64();
    }
    assert!(
        gz_pi.strings()[13].pluck.engaged,
        "guzheng direction B failed to engage after plant contact"
    );
    let ang_pi = gz_pi.strings()[13].pluck.pluck_angle_rad;
    // Step 16 frames (~0.33 ms) so the approaching direction-B nail catches up to the recoiling A4 string
    // and builds unmistakable positive vertical + negative horizontal draw momentum.
    for _ in 0..16 {
        let _ = gz_pi.step_frame_f64();
    }
    let st_pi = &gz_pi.strings()[13];
    let vv_pi = st_pi.vert_bank.gather_port_velocity(&st_pi.pluck_v_acc);
    let vh_pi = st_pi.horiz_bank.gather_port_velocity(&st_pi.pluck_h_acc);
    let pv0_pi = st_pi.vert_bank.p[0];
    let ph0_pi = st_pi.horiz_bank.p[0];
    measure_initial_pluck_polarization("guzheng_pi", vv_pi, vh_pi, ang_pi, false);
    assert!(
        pv0_tuo > 0.0 && pv0_pi > 0.0 && ph0_tuo * ph0_pi < 0.0,
        "guzheng direction momentum sign mismatch: pv=({pv0_tuo:.3e}, {pv0_pi:.3e}), ph=({ph0_tuo:.3e}, {ph0_pi:.3e})"
    );

    // (a3) Verify ascending vs descending glissando and outward vs inward sweep directions.
    let mut gz_gz = Guzheng::new(SR_48K).expect("build Guzheng guazou");
    gz_gz.note_on(62, 0.78); // s_idx 10
    for _ in 0..5 {
        gz_gz.process_block(&mut l, &mut r);
    }
    gz_gz.note_on(64, 0.78); // s_idx 11 (> 10, dt_any ~13 ms < 55 ms)
    let gz_up_ang = gz_gz.strings()[11].pluck.pluck_angle_rad;
    for _ in 0..5 {
        gz_gz.process_block(&mut l, &mut r);
    }
    gz_gz.note_on(59, 0.78); // s_idx 9 (< 11, diff = 2 <= 3, dt_any ~13 ms < 55 ms)
    let gz_dn_ang = gz_gz.strings()[9].pluck.pluck_angle_rad;
    assert!(
        gz_up_ang > 0.0 && gz_dn_ang < 0.0,
        "guzheng glissando direction signs wrong: up={gz_up_ang:.4}, down={gz_dn_ang:.4}"
    );

    let mut pp_sf = Pipa::new(SR_48K).expect("build Pipa saofu");
    pp_sf.note_on(45, 0.80); // s_idx 0
    for _ in 0..4 {
        pp_sf.process_block(&mut l, &mut r);
    }
    pp_sf.note_on(57, 0.80); // s_idx 3 (> 0, dt_any ~10.7 ms < 38 ms -> outward +1)
    let sf_up_ang = pp_sf.strings()[3].pluck.pluck_angle_rad;
    for _ in 0..4 {
        pp_sf.process_block(&mut l, &mut r);
    }
    pp_sf.note_on(52, 0.80); // s_idx 2 (< 3, fresh string, dt_any ~10.7 ms < 38 ms -> inward -1)
    let sf_dn_ang = pp_sf.strings()[2].pluck.pluck_angle_rad;
    assert!(
        sf_up_ang > 0.0 && sf_dn_ang < 0.0,
        "pipa sweep direction signs wrong: up={sf_up_ang:.4}, down={sf_dn_ang:.4}"
    );

    // (b) Exact G2 (< 1e-12), G3 (< 1e-13), finiteness, and zero-alloc for all 4 techniques.
    let mut pp = Pipa::new(SR_48K).expect("build Pipa techniques");
    assert_technique_g2_g3_and_zero_alloc(
        "pipa_lunzhi",
        &mut pp,
        &[
            (0, 64, 0.84),
            (4, 64, 0.82),
            (8, 64, 0.85),
            (12, 64, 0.80),
            (16, 64, 0.88),
            (20, 64, 0.83),
        ],
        48,
    );
    assert_technique_g2_g3_and_zero_alloc(
        "pipa_saofu",
        &mut pp,
        &[
            (0, 45, 0.86),
            (3, 50, 0.84),
            (6, 52, 0.85),
            (9, 57, 0.88),
            (13, 52, 0.82),
            (16, 50, 0.80),
            (19, 45, 0.83),
        ],
        48,
    );

    let mut gz_tech = Guzheng::new(SR_48K).expect("build Guzheng techniques");
    assert_technique_g2_g3_and_zero_alloc(
        "guzheng_yaozhi",
        &mut gz_tech,
        &[
            (0, 69, 0.82),
            (4, 69, 0.80),
            (8, 69, 0.84),
            (12, 69, 0.78),
            (16, 69, 0.85),
            (20, 69, 0.81),
        ],
        48,
    );
    assert_technique_g2_g3_and_zero_alloc(
        "guzheng_guazou",
        &mut gz_tech,
        &[
            (0, 50, 0.80),
            (4, 52, 0.79),
            (8, 54, 0.81),
            (12, 57, 0.82),
            (16, 59, 0.83),
            (20, 57, 0.78),
            (24, 54, 0.77),
        ],
        48,
    );
}

#[test]
fn pipa_fret_clearance_follows_the_calibrated_action() {
    let mut pipa = Pipa::new(SR_48K).unwrap();
    let bounds = pipa.physical_param_specs();
    let index = bounds
        .iter()
        .position(|p| p.name == "fret.clearance_m")
        .unwrap();
    let mut theta: Vec<_> = bounds.iter().map(|p| p.default_value).collect();
    let min = bounds[index].min;
    let max = bounds[index].max;
    for clearance in [theta[index], min, max] {
        theta[index] = clearance;
        pipa.apply_physical_params(&theta).unwrap();
        pipa.note_on(46, 0.7);
        for string in pipa.strings() {
            assert_eq!(string.fret_bed.clearance_m[0], clearance);
        }
    }
}

#[test]
fn pluck_fret_geometry_and_open_pipa_zero_fret_clipping() {
    use amphion_core::instruments::chordophones::ClassicalGuitar;

    let check_static_fret_ratio =
        |label: &str, st: &amphion_core::instruments::chordophones::plucked::PluckedString| {
            let (mut num, mut den) = (0.0_f64, 0.0_f64);
            for k in 0..st.n_vert {
                let w = st.vert_bank.omega_prewarped[k];
                if w > 0.0 {
                    let inv_w2 = 1.0 / (w * w);
                    let pp = st.pluck_v_acc.phi[k];
                    let pf = st.fret_acc[0].phi[k];
                    num += pp * pf * inv_w2;
                    den += pp * pp * inv_w2;
                }
            }
            assert!(den > 0.0);
            let ratio = (num / den).abs();
            eprintln!("{label}: static fret/pluck deflection ratio = {:.4}", ratio);
            assert!(
                ratio <= 0.15,
                "{label}: fret sits too close to pluck point (ratio={ratio:.4} > 0.15)"
            );
        };

    // Pipa open A2 (`beta ~ 0.091`) and extreme bridge-side pluck (`beta = 0.06`).
    let pp = Pipa::new(SR_48K).expect("build Pipa");
    for st in pp.strings() {
        check_static_fret_ratio(&format!("pipa_midi_{}", st.spec.open_midi), st);
    }
    let guitar = ClassicalGuitar::new(SR_48K).expect("build ClassicalGuitar");
    // Ensure guitar also uses symmetric mode counts covering min(0.44*sr, 16 kHz).
    let mut pp_run = Pipa::new(SR_48K).expect("build Pipa run");
    pp_run.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    pp_run.note_on(45, 0.70);
    let r_rest = (2.0 * pp_run.strings()[0].fret_bed.shift_c0).sqrt();
    let clear_m = pp_run.strings()[0].fret_bed.clearance_m[0];
    let mut max_neg_fret_disp = 0.0_f64;
    for frame in 0..48_000 {
        let _ = pp_run.step_frame_f64();
        let st = &pp_run.strings()[0];
        let wf = st.vert_bank.current_port_displacement(&st.fret_acc[0]);
        max_neg_fret_disp = max_neg_fret_disp.max(-wf);
        let r_err = (st.fret_bed.r_sav - r_rest).abs();
        assert!(
            r_err <= 1e-12,
            "open Pipa A2 at v=0.7 clipped fret at frame {frame}: r_sav_err={r_err:.3e}, -w_fret={:.3e} m vs clear={clear_m:.3e} m",
            -wf
        );
    }
    eprintln!(
        "pipa open A2 v=0.7: max(-w_fret)={max_neg_fret_disp:.4e} m, clearance={clear_m:.4e} m"
    );
    assert!(
        max_neg_fret_disp < clear_m,
        "open Pipa A2 v=0.7 exceeded fret clearance: {max_neg_fret_disp:.4e} >= {clear_m:.4e}"
    );
    // Keep guitar binding used for quick sanity check on its string specs.
    assert!(guitar.energy_ledger().total_j().is_finite());
}

#[test]
fn kirchhoff_carrier_sav_continuum_parity_and_guzheng_d2_pitch_glide() {
    use std::f64::consts::PI;

    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    // Symmetric mode counts covering min(0.44*sr, 16 kHz) up to 192 modes (zero 16-mode BLIT cap).
    let f_cap = (0.44 * SR_48K).min(16_000.0);
    for st in gz.strings() {
        assert_eq!(
            st.n_vert, st.n_horiz,
            "string MIDI {} n_vert != n_horiz",
            st.spec.open_midi
        );
        let expected = ((f_cap / st.spec.open_freq_hz).ceil() as usize)
            .next_multiple_of(8)
            .clamp(24, 192);
        assert_eq!(st.n_vert, expected);
    }

    // 1. Direct PDE continuum quadrature verification of Kirchhoff-Carrier potential:
    //    V_continuum = (EA_eff / (8 * L)) * (int_0^L (dw/dx)^2 dx)^2.
    let mut gz_chk = Guzheng::new(SR_48K).expect("build Guzheng KC check");
    gz_chk.set_lossless_audit(true);
    let st = &gz_chk.strings()[0];
    let len = st.active_length_m;
    let mu = st.spec.linear_mass_kg_m;
    let ea_ratio = gz_chk.physical_params().get(14);
    let ea_eff = ea_ratio * st.spec.axial_ea_n;
    let n_test = 16_usize;
    let mut x_modes = vec![0.0_f64; n_test];
    for (k, xk) in x_modes.iter_mut().enumerate() {
        *xk = 0.002 * (0.5 * mu * len).sqrt() / ((k + 1) as f64).powf(1.25);
    }
    // Midpoint quadrature of the pointwise Green-Lagrange transverse strain potential.
    let n_quad = 4096_usize;
    let dx = len / n_quad as f64;
    let norm = (2.0 / (mu * len)).sqrt();
    let g_exact = (ea_eff - st.spec.tension_n).max(0.0);
    let mut v_continuum = 0.0_f64;
    for i in 0..n_quad {
        let x = (i as f64 + 0.5) * dx;
        let mut dw_dx = 0.0_f64;
        for (k, &xk) in x_modes.iter().enumerate() {
            let kn = (k + 1) as f64 * PI / len;
            dw_dx += norm * kn * (kn * x).cos() * xk;
        }
        let r = (1.0 + dw_dx * dw_dx).sqrt();
        v_continuum += 0.5 * g_exact * (r - 1.0) * (r - 1.0) * dx;
    }

    let st_chk = &gz_chk.strings()[0];
    let mut bank_v = st_chk.vert_bank.clone();
    let mut bank_h = st_chk.horiz_bank.clone();
    let mut kc = st_chk.kc_sav.clone();
    let shift_c0 = kc.shift_c0;
    let populate = |bank: &mut amphion_core::phs::ModalBank, scale: f64| {
        bank.q.fill(0.0);
        bank.p.fill(0.0);
        for (k, &xk) in x_modes.iter().enumerate() {
            bank.q[k] = scale * xk * bank.omega_prewarped[k];
        }
    };

    // Single-polarization vertical & horizontal continuum parity.
    populate(&mut bank_v, 1.0);
    bank_h.q.fill(0.0);
    kc.sync_from_state(&bank_v, &bank_h);
    let v_vert = kc.sav_energy_j() - shift_c0;
    let rel_v = (v_vert / v_continuum - 1.0).abs();
    eprintln!(
        "Exact strain vert: V_bank={v_vert:.6e} J, V_cont={v_continuum:.6e} J, rel_err={rel_v:.3e}"
    );
    assert!(
        rel_v < 1e-9,
        "Exact strain vert mismatch vs continuum: rel_err={rel_v:.3e}"
    );

    bank_v.q.fill(0.0);
    populate(&mut bank_h, 1.0);
    kc.sync_from_state(&bank_v, &bank_h);
    let v_horiz = kc.sav_energy_j() - shift_c0;
    let rel_h = (v_horiz / v_continuum - 1.0).abs();
    eprintln!(
        "Exact strain horiz: V_bank={v_horiz:.6e} J, V_cont={v_continuum:.6e} J, rel_err={rel_h:.3e}"
    );
    assert!(
        rel_h < 1e-9,
        "Exact strain horiz mismatch vs continuum: rel_err={rel_h:.3e}"
    );

    // Coupled 2-polarization continuum parity verifying exact (S_v + S_h)^2 = S_v^2 + 2 S_v S_h + S_h^2!
    let scale_h = 0.75_f64;
    populate(&mut bank_v, 1.0);
    populate(&mut bank_h, scale_h);
    kc.sync_from_state(&bank_v, &bank_h);
    let v_coupled = kc.sav_energy_j() - shift_c0;
    let mut v_coupled_cont = 0.0_f64;
    for i in 0..n_quad {
        let x = (i as f64 + 0.5) * dx;
        let mut dw_dx = 0.0_f64;
        for (k, &xk) in x_modes.iter().enumerate() {
            let kn = (k + 1) as f64 * PI / len;
            dw_dx += norm * kn * (kn * x).cos() * xk;
        }
        let r = (1.0 + (1.0 + scale_h * scale_h) * dw_dx * dw_dx).sqrt();
        v_coupled_cont += 0.5 * g_exact * (r - 1.0) * (r - 1.0) * dx;
    }
    let rel_c = (v_coupled / v_coupled_cont - 1.0).abs();
    eprintln!(
        "Exact strain 2-pol coupled: V={v_coupled:.6e} J, V_cont={v_coupled_cont:.6e} J, rel_err={rel_c:.3e}"
    );
    assert!(
        rel_c < 1e-9,
        "Exact strain coupled 2-pol mismatch vs continuum: rel_err={rel_c:.3e}"
    );

    // 2. Measure realistic forte D2 pitch glide (3..60 cents) via upward zero-crossings of mode 1.
    gz.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    gz.note_on(38, 1.0); // Fortissimo D2 (73.416 Hz)
    let mut q0 = Vec::with_capacity(43_200);
    for _ in 0..43_200 {
        let _ = gz.step_frame_f64();
        q0.push(gz.strings()[0].vert_bank.q[0]);
    }
    let avg_freq_hz = |lo: usize, hi: usize| -> f64 {
        let mut crossings = Vec::new();
        for i in lo..hi {
            if q0[i - 1] <= 0.0 && q0[i] > 0.0 {
                let frac = -q0[i - 1] / (q0[i] - q0[i - 1]);
                crossings.push((i - 1) as f64 + frac);
            }
        }
        assert!(
            crossings.len() >= 4,
            "insufficient crossings in [{lo}, {hi})"
        );
        let periods = (crossings.len() - 1) as f64;
        let span_s = (crossings[crossings.len() - 1] - crossings[0]) / SR_48K;
        periods / span_s
    };
    let f_early = avg_freq_hz(960, 7_200); // 20..150 ms
    let f_late = avg_freq_hz(24_000, 40_800); // 500..850 ms
    let glide_cents = 1200.0 * (f_early / f_late).log2();
    eprintln!(
        "Guzheng D2 forte KC pitch glide: f_early={f_early:.3} Hz, f_late={f_late:.3} Hz, glide={glide_cents:.2} cents"
    );
    assert!(
        (3.0..=60.0).contains(&glide_cents),
        "Guzheng D2 forte KC pitch glide {glide_cents:.2} cents outside realistic [3, 60] cents"
    );
}

#[test]
fn plucked_zero_external_work_after_release() {
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    for (label, mut inst, note) in [
        (
            "guzheng_D3",
            Box::new(Guzheng::new(SR_48K).unwrap()) as Box<dyn Instrument>,
            50_u8,
        ),
        (
            "pipa_A2",
            Box::new(Pipa::new(SR_48K).unwrap()) as Box<dyn Instrument>,
            45_u8,
        ),
    ] {
        // 1. Dry mode: strictly zero post-release external work and zero feed-forward room wave energy.
        inst.set_macros(&MacroParams {
            room_mix: 0.0,
            ..MacroParams::default()
        });
        inst.note_on(note, 0.90);
        for _ in 0..8 {
            inst.process_block(&mut l, &mut r);
        }
        let mut prev_e = inst.energy_ledger().total_j();
        for blk in 0..200 {
            inst.process_block(&mut l, &mut r);
            let led = inst.energy_ledger();
            assert_eq!(
                led.external_work_j, 0.0,
                "{label} (dry): nonzero post-release external work {:.3e} J at block {blk}",
                led.external_work_j
            );
            assert_eq!(led.wave_j, 0.0);
            let e = led.total_j();
            assert!(
                e <= prev_e + 1e-11 * prev_e.max(1e-12),
                "{label} (dry): passive energy grew at block {blk}: {prev_e:.6e} -> {e:.6e}"
            );
            prev_e = e;
        }

        // 2. Wet mode (feed-forward room): instrument mechanical energy decays monotonically
        //    while full ledger (instrument + room FDN) balances analytically (< 1e-12).
        inst.reset();
        inst.set_macros(&MacroParams::default());
        inst.note_on(note, 0.90);
        for _ in 0..8 {
            inst.process_block(&mut l, &mut r);
        }
        let mut prev_inst_e = {
            let led = inst.energy_ledger();
            led.linear_j + led.nonlinear_j
        };
        let mut prev_tot = inst.energy_ledger().total_j();
        for blk in 0..64 {
            inst.process_block(&mut l, &mut r);
            let led = inst.energy_ledger();
            let inst_e = led.linear_j + led.nonlinear_j;
            assert!(
                inst_e <= prev_inst_e + 1e-11 * prev_inst_e.max(1e-12),
                "{label} (wet): instrument energy grew at block {blk}: {prev_inst_e:.6e} -> {inst_e:.6e}"
            );
            let tot = led.total_j();
            let scale = prev_tot.max(tot).max(led.external_work_j.abs()).max(1e-12);
            let rel = (tot - prev_tot + led.dissipated_j - led.external_work_j).abs() / scale;
            assert!(
                rel < 1e-12,
                "{label} (wet): ledger residual {rel:.3e} >= 1e-12"
            );
            prev_inst_e = inst_e;
            prev_tot = tot;
        }
    }
}

#[test]
fn hertz_reduced_radius_and_guzheng_pipa_macro_ledger() {
    use amphion_core::instruments::chordophones::plucked::hertz_contact_stiffness;

    let e_pa = 2.5e9_f64;
    let r_tip = 2.8e-4_f64;
    let r_str = 3.5e-4_f64;
    let r_star = (r_tip * r_str) / (r_tip + r_str);
    let e_star = e_pa / (1.0 - 0.35 * 0.35);
    let expected = (4.0 / 3.0) * e_star * r_star.sqrt();
    let got = hertz_contact_stiffness(e_pa, r_tip, r_str);
    assert!((got - expected).abs() / expected < 1e-12);
    assert_eq!(hertz_contact_stiffness(f64::NAN, r_tip, r_str), 0.0);
    assert_eq!(hertz_contact_stiffness(e_pa, 0.0, r_str), 0.0);
    assert_eq!(hertz_contact_stiffness(e_pa, r_tip, -1.0), 0.0);

    // Gate G3 across live set_macros while strings are ringing on both Guzheng and Pipa.
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    for (label, mut inst, note) in [
        (
            "guzheng_macro_g3",
            Box::new(Guzheng::new(SR_48K).unwrap()) as Box<dyn Instrument>,
            67_u8,
        ),
        (
            "pipa_macro_g3",
            Box::new(Pipa::new(SR_48K).unwrap()) as Box<dyn Instrument>,
            55_u8,
        ),
    ] {
        inst.note_on(note, 0.85);
        let mut prev_e = inst.energy_ledger().total_j();
        let mut max_rel = 0.0_f64;
        for blk in 0..32 {
            if blk == 10 {
                inst.set_macros(&MacroParams {
                    resonator_inharmonicity: 0.8,
                    ..MacroParams::default()
                });
            } else if blk == 18 {
                inst.set_macros(&MacroParams {
                    exciter_position: 0.25,
                    resonator_inharmonicity: 0.35,
                    ..MacroParams::default()
                });
            }
            inst.process_block(&mut l, &mut r);
            let led = inst.energy_ledger();
            let e = led.total_j();
            let res = (e - prev_e + led.dissipated_j - led.external_work_j).abs();
            let scale = prev_e.max(e).max(led.external_work_j.abs()).max(1e-12);
            max_rel = max_rel.max(res / scale);
            prev_e = e;
        }
        eprintln!("{label}: max_rel={max_rel:.3e}");
        assert!(
            max_rel < 1e-12,
            "{label}: G3 residual {max_rel:.3e} >= 1e-12"
        );
    }
}

#[test]
fn guzheng_21_string_sympathetic_resonance_halo_and_gate_g2_g3() {
    let mut gz = Guzheng::new(SR_48K).expect("build Guzheng");
    gz.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    gz.note_on(38, 0.92); // Pluck D2 (string 0, zone 0) only!

    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    let mut prev_e = gz.energy_ledger().total_j();
    let mut max_g3 = 0.0_f64;
    let mut max_e_by_str = [0.0_f64; 21];
    let total_blocks = (SR_48K / 128.0) as usize; // 1.0 s
    let t0 = std::time::Instant::now();
    for _ in 0..total_blocks {
        gz.process_block(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        let led = gz.energy_ledger();
        let e = led.total_j();
        let res = (e - prev_e + led.dissipated_j - led.external_work_j).abs();
        let scale = prev_e.max(e).max(led.external_work_j.abs()).max(1e-12);
        max_g3 = max_g3.max(res / scale);
        prev_e = e;
        for (i, st) in gz.strings().iter().enumerate() {
            let (lin_e, _) = st.energies_j();
            max_e_by_str[i] = max_e_by_str[i].max(lin_e);
        }
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let e_d2 = max_e_by_str[0];
    let e_d3 = max_e_by_str[5]; // D3 (2*f0, zone 0)
    let e_a3 = max_e_by_str[8]; // A3 (3*f0, zone 1 — cross-zone soundboard!)
    let e_d4 = max_e_by_str[10]; // D4 (4*f0, zone 1 — cross-zone soundboard!)
    let e_e2 = max_e_by_str[1]; // E2 (non-harmonic neighbor in zone 0)
    eprintln!(
        "guzheng sympathetic (1s wall={wall_s:.3}s): D2={e_d2:.3e}, D3={e_d3:.3e}, A3={e_a3:.3e}, D4={e_d4:.3e}, E2={e_e2:.3e}, G3={max_g3:.3e}"
    );
    assert!(
        max_g3 < 1e-12,
        "guzheng sympathetic G3 residual {max_g3:.3e} >= 1e-12"
    );
    assert!(
        e_d3 > 1e-12,
        "unplucked octave D3 failed to resonate sympathetically: {e_d3:.3e}"
    );
    assert!(
        e_a3 > 1e-12,
        "unplucked cross-zone fifth A3 failed to resonate sympathetically: {e_a3:.3e}"
    );
    assert!(
        e_d4 > 1e-12,
        "unplucked cross-zone 2-octave D4 failed to resonate sympathetically: {e_d4:.3e}"
    );
    assert!(
        e_d3 > e_e2 * 2.0,
        "sympathetic D3 ({e_d3:.3e}) should out-ring non-harmonic neighbor E2 ({e_e2:.3e})"
    );
    let active_symp = (1..21).filter(|&i| max_e_by_str[i] > 1e-13).count();
    assert!(
        active_symp >= 10,
        "expected broad 21-string sympathetic halo (>=10 woken strings), got {active_symp}"
    );

    // Lossless Gate-G2 with sympathetic bridge waking across all 3 zones.
    gz.reset();
    gz.set_lossless_audit(true);
    gz.note_on(38, 0.90);
    for _ in 0..16 {
        gz.process_block(&mut l, &mut r);
        if !gz.strings()[0].is_pluck_active() {
            break;
        }
    }
    assert!(
        !gz.strings()[0].is_pluck_active(),
        "D2 pluck remained engaged past 16 blocks"
    );
    let e0 = gz.energy_ledger().total_j();
    let mut prev_g2 = e0;
    let mut max_g2_blk = 0.0_f64;
    let mut max_g2 = 0.0_f64;
    for _ in 0..48 {
        gz.process_block(&mut l, &mut r);
        let led = gz.energy_ledger();
        assert_eq!(
            led.external_work_j, 0.0,
            "unexpected lossless work after release"
        );
        let e = led.total_j();
        max_g2_blk = max_g2_blk.max((e - prev_g2).abs() / e0);
        max_g2 = max_g2.max((e - e0).abs() / e0);
        prev_g2 = e;
    }
    eprintln!("guzheng sympathetic lossless G2: blk={max_g2_blk:.3e}, cum={max_g2:.3e}");
    assert!(
        max_g2 < 1e-12,
        "guzheng sympathetic lossless G2 drift {max_g2:.3e} >= 1e-12 (blk={max_g2_blk:.3e})"
    );
}

#[test]
fn guzheng_and_pipa_per_channel_mpe_pitch_bend_isolates_channels() {
    let mut gz = Guzheng::new(48_000.0).expect("guzheng");
    gz.note_on_channel(1, 50, 0.8); // D3 on ch 1 (string 5)
    gz.note_on_channel(2, 62, 0.8); // D4 on ch 2 (string 10)
    gz.set_channel_pitch_bend(1, 2.5);
    assert!(
        (gz.strings()[5].live_bend_semi - 2.5).abs() < 1e-9,
        "ch 1 string should receive +2.5 st MPE bend, got {}",
        gz.strings()[5].live_bend_semi
    );
    assert!(
        gz.strings()[10].live_bend_semi.abs() < 1e-9,
        "ch 2 string must remain unbent by ch 1 bend, got {}",
        gz.strings()[10].live_bend_semi
    );
    gz.set_channel_pitch_bend(2, -1.25);
    assert!(
        (gz.strings()[5].live_bend_semi - 2.5).abs() < 1e-9
            && (gz.strings()[10].live_bend_semi + 1.25).abs() < 1e-9,
        "independent ch 1 and ch 2 MPE bends must coexist cleanly"
    );
    gz.note_off_channel(2, 62);
    assert!(gz.strings()[5].key_down && !gz.strings()[10].key_down);

    let mut pp = Pipa::new(48_000.0).expect("pipa");
    pp.note_on_channel(3, 50, 0.8); // D3 on ch 3
    pp.note_on_channel(4, 57, 0.8); // A3 on ch 4
    pp.set_channel_pitch_bend(3, 1.5);
    let ch3_bent = pp
        .strings()
        .iter()
        .filter(|s| s.active_channel == 3 && (s.live_bend_semi - 1.5).abs() < 1e-9)
        .count();
    let ch4_unbent = pp
        .strings()
        .iter()
        .filter(|s| s.active_channel == 4 && s.live_bend_semi.abs() < 1e-9)
        .count();
    assert_eq!(ch3_bent, 1, "ch 3 pipa string should bend +1.5 st");
    assert_eq!(ch4_unbent, 1, "ch 4 pipa string must remain unbent");
}

#[test]
fn exact_strain_all_active_modes_and_basis_capacity() {
    use amphion_core::phs::modal_bank::CoupledQuarticSav;
    use amphion_core::phs::{ModalBank, ModalBankSpec, ModalDiscretization};

    let make_bank = |frequencies: Vec<f64>| {
        let count = frequencies.len();
        ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: frequencies,
                sigma_s_inv: vec![0.0; count],
                inv_mass: vec![1.0; count],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            48_000.0,
        )
        .expect("modal bank")
    };
    let mut frequencies: Vec<_> = (1..=192).map(|n| n as f64 * 100.0).collect();
    frequencies[3] = 30_000.0;
    let mut valid = make_bank(frequencies.clone());
    let mut horizontal = valid.clone();
    let mut exact =
        CoupledQuarticSav::new(1_000_001.0, 1.0, 1.0, 1.0, 1.0e-9, 0.0, &valid, &horizontal)
            .expect("all 192 modal coordinates must fit");
    valid.q[100] = 1.0;
    assert!(
        exact.potential(&valid, &horizontal) > 0.0,
        "active modes above 5000 Hz must couple"
    );
    valid.q.fill(0.0);
    horizontal.q.fill(0.0);
    for k in 0..192 {
        valid.q[k] = if k == 3 {
            0.0
        } else {
            0.02 / ((k + 1) * (k + 1)) as f64
        };
        horizontal.q[k] = if k == 3 {
            0.0
        } else {
            -0.013 / ((k + 1) * (k + 1)) as f64
        };
    }
    assert_ne!(valid.q[191], 0.0);
    assert_ne!(horizontal.q[191], 0.0);
    let mut grad_v = [0.0; 192];
    let mut grad_h = [0.0; 192];
    let potential = exact
        .exact_strain_power_gradient(&valid, &horizontal, &mut grad_v, &mut grad_h)
        .expect("full active power gradient");
    let reference: f64 = (0..2048)
        .map(|l| {
            let xi = (l as f64 + 0.5) / 2048.0;
            let (zv, zh) = (0..192)
                .filter(|&k| valid.omega_prewarped[k] > 0.0 && horizontal.omega_prewarped[k] > 0.0)
                .fold((0.0, 0.0), |(zv, zh), k| {
                    let rx = 2.0_f64.sqrt()
                        * (k + 1) as f64
                        * std::f64::consts::PI
                        * (((k + 1) as f64 * std::f64::consts::PI * xi).cos());
                    (
                        zv + rx * valid.q[k] / valid.omega_prewarped[k],
                        zh + rx * horizontal.q[k] / horizontal.omega_prewarped[k],
                    )
                });
            let z2 = zv * zv + zh * zh;
            let dr = z2 / ((1.0 + z2).sqrt() + 1.0);
            0.5 * 1_000_000.0 * dr * dr / 2048.0
        })
        .sum();
    let rel_err = (potential - reference).abs() / reference.abs().max(1.0e-30);
    assert!(rel_err < 1.0e-11, "potential relative error {rel_err:e}");
    let mut ref_gv = [0.0; 192];
    let mut ref_gh = [0.0; 192];
    for k in 0..192 {
        if k == 3 {
            continue;
        }
        for l in 0..2048 {
            let xi = (l as f64 + 0.5) / 2048.0;
            let (zv, zh) = (0..192)
                .filter(|&j| valid.omega_prewarped[j] > 0.0 && horizontal.omega_prewarped[j] > 0.0)
                .fold((0.0, 0.0), |(zv, zh), j| {
                    let rx = 2.0_f64.sqrt()
                        * (j + 1) as f64
                        * std::f64::consts::PI
                        * (((j + 1) as f64 * std::f64::consts::PI * xi).cos());
                    (
                        zv + rx * valid.q[j] / valid.omega_prewarped[j],
                        zh + rx * horizontal.q[j] / horizontal.omega_prewarped[j],
                    )
                });
            let z2 = zv * zv + zh * zh;
            let r = (1.0 + z2).sqrt();
            let dr = z2 / (r + 1.0);
            let rxk = 2.0_f64.sqrt()
                * (k + 1) as f64
                * std::f64::consts::PI
                * (((k + 1) as f64 * std::f64::consts::PI * xi).cos());
            ref_gv[k] += 1_000_000.0 * (dr / r) * zv * rxk / 2048.0;
            ref_gh[k] += 1_000_000.0 * (dr / r) * zh * rxk / 2048.0;
        }
    }
    let r_ref = (2.0 * (reference + exact.shift_c0)).sqrt();
    let mut err_v2 = 0.0;
    let mut err_h2 = 0.0;
    let mut ref_v2 = 0.0;
    let mut ref_h2 = 0.0;
    for k in 0..192 {
        if k == 3 {
            assert_eq!(grad_v[k], 0.0);
            assert_eq!(grad_h[k], 0.0);
            continue;
        }
        ref_gv[k] /= r_ref;
        ref_gh[k] /= r_ref;
        let ev = (grad_v[k] - ref_gv[k]).abs() / ref_gv[k].abs().max(1.0e-30);
        let eh = (grad_h[k] - ref_gh[k]).abs() / ref_gh[k].abs().max(1.0e-30);
        assert!(
            ev < 5.0e-11 && eh < 5.0e-11,
            "gradient mode {k}: {ev:e}, {eh:e}"
        );
        err_v2 += (grad_v[k] - ref_gv[k]).powi(2);
        err_h2 += (grad_h[k] - ref_gh[k]).powi(2);
        ref_v2 += ref_gv[k].powi(2);
        ref_h2 += ref_gh[k].powi(2);
    }
    assert!(
        (err_v2 / ref_v2).sqrt() < 1.0e-12,
        "vertical gradient L2 error"
    );
    assert!(
        (err_h2 / ref_h2).sqrt() < 1.0e-12,
        "horizontal gradient L2 error"
    );

    // Mode 4 was culled at construction. A bend can reactivate it without
    // rebuilding or reallocating the spatial basis. Only the vertical bank bends.
    let mut bent = valid.clone();
    let mut silent = horizontal.clone();
    bent.q.fill(0.0);
    silent.q.fill(0.0);
    bent.set_pitch_ratio(0.5);
    assert!(bent.is_mode_active(3) && !silent.is_mode_active(3));
    bent.q[3] = 1.0;
    let restored = exact
        .exact_strain_power_gradient(&bent, &silent, &mut grad_v, &mut grad_h)
        .unwrap();
    assert!(restored > 0.0 && grad_v[3] > 0.0);
    assert_eq!(grad_h[3], 0.0);

    frequencies[3] = 400.0;
    frequencies.push(19_300.0);
    let too_many = make_bank(frequencies);
    let capacity_error = "modes exceed exact-strain basis capacity";
    for (bank_v, bank_h) in [
        (&too_many, &horizontal),
        (&valid, &too_many),
        (&too_many, &too_many),
    ] {
        assert_eq!(
            CoupledQuarticSav::new(1_000_001.0, 1.0, 1.0, 1.0, 1.0e-9, 0.0, bank_v, bank_h,).err(),
            Some(capacity_error)
        );
        assert_eq!(
            exact.set_exact_strain_geometry(2_000_001.0, 1.0, 1.0, 1.0, bank_v, bank_h),
            Err(capacity_error)
        );
        assert_eq!(
            exact.potential(&valid, &horizontal).to_bits(),
            potential.to_bits(),
            "rejected basis updates must preserve the previous geometry"
        );
    }
}

#[test]
fn exact_strain_rejects_invalid_geometry_and_generates_spatial_intermodulation() {
    use amphion_core::phs::modal_bank::CoupledQuarticSav;
    use amphion_core::phs::{ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem};

    let make_bank = || {
        ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (0..72).map(|k| 100.0 + 50.0 * k as f64).collect(),
                sigma_s_inv: vec![0.0; 72],
                inv_mass: vec![1.0; 72],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            48_000.0,
        )
        .expect("modal bank")
    };
    let bank_v = make_bank();
    let bank_h = make_bank();
    for (ea, tension, mass, length, shift, drift) in [
        (1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
        (f64::NAN, 1.0, 1.0, 1.0, 1.0e-12, 0.0),
        (0.5, 1.0, 1.0, 1.0, 1.0e-12, 0.0),
        (1.0, 0.0, 1.0, 1.0, 1.0e-12, 0.0),
        (1.0, -1.0, 1.0, 1.0, 1.0e-12, 0.0),
        (1.0, 1.0, 0.0, 1.0, 1.0e-12, 0.0),
        (1.0, 1.0, 1.0, 0.0, 1.0e-12, 0.0),
        (1.0, 1.0, 1.0, 1.0, f64::INFINITY, 0.0),
        (1.0, 1.0, 1.0, 1.0, 1.0e-12, -1.0),
        (1.0, 1.0, 1.0, 1.0, 1.0e-12, f64::NAN),
    ] {
        assert!(
            CoupledQuarticSav::new(ea, tension, mass, length, shift, drift, &bank_v, &bank_h,)
                .is_err()
        );
    }
    let mut exact =
        CoupledQuarticSav::new(1_000_100.0, 100.0, 1.0, 1.0, 1.0e-12, 0.0, &bank_v, &bank_h)
            .expect("exact strain");
    assert!(
        exact
            .set_exact_strain_geometry(f64::NAN, 1.0, 1.0, 1.0, &bank_v, &bank_h)
            .is_err()
    );
    assert!(
        exact
            .set_exact_strain_geometry(0.5, 1.0, 1.0, 1.0, &bank_v, &bank_h)
            .is_err()
    );

    let mut ev = bank_v.clone();
    let mut eh = bank_h.clone();
    ev.set_lossless_audit(true);
    eh.set_lossless_audit(true);
    for k in 0..72 {
        ev.q[k] = if k == 0 { 0.01 } else { 0.01 / (k + 1) as f64 };
        eh.q[k] = 0.007 / (k + 1) as f64;
    }
    ev.p[0] = 0.02;
    exact
        .set_exact_strain_geometry(1_000_100.0, 100.0, 1.0, 1.0, &ev, &eh)
        .expect("exact strain");
    let mut probe = ev.clone();
    probe.q[2] += 1.0e-6;
    let vp = exact.potential(&probe, &eh);
    probe.q[2] -= 2.0e-6;
    let vm = exact.potential(&probe, &eh);
    let mut grad_v = vec![0.0; 72];
    let mut grad_h = vec![0.0; 72];
    assert!(
        exact
            .exact_strain_power_gradient(&ev, &eh, &mut [], &mut grad_h)
            .is_err()
    );
    assert!(
        exact
            .exact_strain_power_gradient(&ev, &eh, &mut grad_v, &mut [])
            .is_err()
    );
    let v_now = exact
        .exact_strain_power_gradient(&ev, &eh, &mut grad_v, &mut grad_h)
        .expect("exact power gradient");
    let r_now = (2.0 * (v_now + exact.shift_c0)).sqrt();
    for &(horizontal, k) in &[(false, 0_usize), (false, 2), (true, 0), (true, 2)] {
        let eps = 1.0e-5;
        let central = |h: f64| {
            let mut plus_v = ev.clone();
            let mut minus_v = ev.clone();
            let mut plus_h = eh.clone();
            let mut minus_h = eh.clone();
            if horizontal {
                plus_h.q[k] += h * eh.omega_prewarped[k];
                minus_h.q[k] -= h * eh.omega_prewarped[k];
            } else {
                plus_v.q[k] += h * ev.omega_prewarped[k];
                minus_v.q[k] -= h * ev.omega_prewarped[k];
            }
            (exact.potential(&plus_v, &plus_h) - exact.potential(&minus_v, &minus_h))
                / (2.0 * h * r_now)
        };
        let fd = (4.0 * central(0.5 * eps) - central(eps)) / 3.0;
        let analytic = if horizontal { grad_h[k] } else { grad_v[k] };
        let rel = (analytic - fd).abs() / fd.abs().max(1.0e-20);
        assert!(
            rel < 1.0e-8,
            "power gradient mismatch at mode {k}: analytic={analytic:.12e}, fd={fd:.12e}, rel={rel:.3e}"
        );
    }
    let mut conv_v = ev.clone();
    let mut conv_h = eh.clone();
    for k in 0..72 {
        let decay = (k + 1) as f64;
        conv_v.q[k] = 1.0e-4 / decay.powi(3);
        conv_h.q[k] = 7.0e-5 / decay.powi(3);
    }
    let v_grid = exact.potential(&conv_v, &conv_h);
    let mut v_512 = 0.0;
    let norm = (2.0_f64).sqrt();
    for l in 0..512 {
        let xi = (l as f64 + 0.5) / 512.0;
        let mut zv = 0.0;
        let mut zh = 0.0;
        for k in 0..72 {
            let n = (k + 1) as f64;
            let rx = norm * n * std::f64::consts::PI * (n * std::f64::consts::PI * xi).cos();
            zv += rx * conv_v.q[k] * conv_v.omega_prewarped[k].recip();
            zh += rx * conv_h.q[k] * conv_h.omega_prewarped[k].recip();
        }
        let z2 = zv * zv + zh * zh;
        let dr = z2 / ((1.0 + z2).sqrt() + 1.0);
        v_512 += 0.5 * 1_000_000.0 * dr * dr / 512.0;
    }
    assert!(
        (v_grid / v_512 - 1.0).abs() < 2.0e-5,
        "strain quadrature did not converge to 512-point reference"
    );
    ev.q[0] = 0.1;
    exact.sync_from_state(&ev, &eh);
    let e0 = ev.hamiltonian_energy_j() + eh.hamiltonian_energy_j() + exact.sav_energy_j();
    for _ in 0..64 {
        exact.step_dual_pol(&mut ev, &mut eh, 1.0 / 48_000.0);
    }
    let e1 = ev.hamiltonian_energy_j() + eh.hamiltonian_energy_j() + exact.sav_energy_j();
    assert!((e1 - e0).abs() / e0.max(1.0e-30) < 1.0e-11);
    assert!(
        (vp - vm).abs() > 1.0e-20,
        "exact strain potential is insensitive to the third mode"
    );
    assert!(
        ev.q[2].abs() > 1.0e-16,
        "exact strain did not excite the third spatial partial"
    );

    // Section 7 approved oracle revision preserves the retired fourth-order KC
    // potential locally as an independent comparison for spatial intermodulation.
    let kc_potential = |bank: &ModalBank| {
        let strain: f64 = (0..4)
            .map(|k| ((k + 1) as f64).powi(2) * (bank.q[k] / bank.omega_prewarped[k]).powi(2))
            .sum();
        0.25 * 100.0 * strain * strain
    };
    let mut kv = bank_v;
    kv.q[0] = 0.01;
    assert!(kc_potential(&kv) > 0.0);
    kv.q[2] = 1.0e-6;
    let kc_plus = kc_potential(&kv);
    kv.q[2] = -1.0e-6;
    let kc_minus = kc_potential(&kv);
    assert_eq!(
        kc_plus, kc_minus,
        "rank-1 KC reference must have zero force in an unexcited mode"
    );
    let exact_minus = exact.potential(&kv, &bank_h);
    kv.q[2] = 1.0e-6;
    let exact_plus = exact.potential(&kv, &bank_h);
    assert!(
        (exact_plus - exact_minus).abs() > 1.0e-20,
        "exact strain must exert third-mode force from a pure fundamental"
    );
    kv.q[2] = 0.0;
    let mut kh = bank_h;
    kv.set_lossless_audit(true);
    kh.set_lossless_audit(true);
    exact.sync_from_state(&kv, &kh);
    for _ in 0..64 {
        exact.step_dual_pol(&mut kv, &mut kh, 1.0 / 48_000.0);
    }
    assert!(
        kv.q[2].abs() > 1.0e-16,
        "exact strain did not generate an initially unexcited third mode"
    );
}
