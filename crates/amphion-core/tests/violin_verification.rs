//! Comprehensive physics, passivity, real-time, expressive CC11/pitchwheel, and preset
//! verification suite for [`ConcertViolin`] (`amphion-core::instruments::chordophones::violin`).

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{ChordophoneGpuBodyTables, ConcertViolin};
use amphion_core::instruments::{Instrument, PassiveBodyBpttPreset, PhysicalCalibrationPreset};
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
        room_mix: 0.0,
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

fn harmonic_peak_mag(samples: &[f32], sr: f64, center_hz: f64) -> f64 {
    let n = samples.len();
    if n < 64 {
        return 0.0;
    }
    let mut best = 0.0_f64;
    // Scan +-35 cents around nominal harmonic frequency to account for physical pitch tuning.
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
fn violin_true_dry_decoupling_zero_echo_leak_and_fdn_invariance() {
    let dry_macros = MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    };

    // 1. Two violins with opposite FDN bounds (short/quiet vs long/wet) must produce bit-exact
    //    identical stereo output and strictly zero FDN energy when `body_mic_distance == 0.0`.
    let mut v_a = ConcertViolin::new(SR_48K).expect("violin a");
    let mut v_b = ConcertViolin::new(SR_48K).expect("violin b");
    let specs = v_a.physical_param_specs().to_vec();
    let mut theta_a = vec![0.0_f64; specs.len()];
    let mut theta_b = vec![0.0_f64; specs.len()];
    v_a.get_physical_params(&mut theta_a);
    v_b.get_physical_params(&mut theta_b);
    for (i, s) in specs.iter().enumerate() {
        if s.name == "room.fdn_rt60_s" || s.name == "room.fdn_wet" {
            theta_a[i] = s.min;
            theta_b[i] = s.max;
        }
    }
    v_a.apply_physical_params(&theta_a).expect("apply a");
    v_b.apply_physical_params(&theta_b).expect("apply b");
    v_a.set_macros(&dry_macros);
    v_b.set_macros(&dry_macros);

    for ch in 0..v_a.corpus().fdn().channels {
        assert_eq!(
            v_a.corpus().fdn().sin_port[ch], 0.0,
            "dry sin_port[{ch}] must be strictly zero"
        );
        assert!(
            (v_a.corpus().fdn().cos_port[ch] - 1.0).abs() < 1e-15,
            "dry cos_port[{ch}] must be 1.0"
        );
    }

    v_a.set_expression(0.85);
    v_b.set_expression(0.85);
    v_a.note_on(62, 0.82);
    v_b.note_on(62, 0.82);
    let (mut la, mut ra) = ([0.0_f32; 128], [0.0_f32; 128]);
    let (mut lb, mut rb) = ([0.0_f32; 128], [0.0_f32; 128]);
    for blk in 0..140 {
        if blk == 80 {
            v_a.note_off(62);
            v_b.note_off(62);
        }
        v_a.process_block(&mut la, &mut ra);
        v_b.process_block(&mut lb, &mut rb);
        assert_eq!(la, lb, "dry left output leaked FDN parameter difference at blk {blk}");
        assert_eq!(ra, rb, "dry right output leaked FDN parameter difference at blk {blk}");
        assert_eq!(
            v_a.corpus().fdn_energy_j(),
            0.0,
            "dry FDN accumulated energy at blk {blk}"
        );
        assert_eq!(
            v_b.corpus().fdn_energy_j(),
            0.0,
            "dry FDN accumulated energy at blk {blk}"
        );
    }

    // 2. Wet -> dry toggle mid-decay: once switched dry, sin_port == 0 and stored FDN energy
    //    decays strictly monotonically with zero re-injection from or into shell_bank.p.
    let mut v_tog = ConcertViolin::new(SR_48K).expect("violin toggle");
    v_tog.set_expression(0.90);
    v_tog.note_on(62, 0.85);
    for _ in 0..48 {
        v_tog.process_block(&mut la, &mut ra);
    }
    let wet_fdn_e = v_tog.corpus().fdn_energy_j();
    assert!(wet_fdn_e > 1e-12, "wet violin should excite studio FDN: {wet_fdn_e:.3e}");

    v_tog.set_macros(&dry_macros);
    for ch in 0..v_tog.corpus().fdn().channels {
        assert_eq!(v_tog.corpus().fdn().sin_port[ch], 0.0);
    }
    let mut prev_fdn_e = v_tog.corpus().fdn_energy_j();
    for blk in 0..40 {
        v_tog.process_block(&mut la, &mut ra);
        let cur_fdn_e = v_tog.corpus().fdn_energy_j();
        assert!(
            cur_fdn_e <= prev_fdn_e + 1e-15,
            "dry FDN gained energy from bowed shell at blk {blk}: {cur_fdn_e:.4e} > {prev_fdn_e:.4e}"
        );
        prev_fdn_e = cur_fdn_e;
    }
}

#[test]
fn violin_high_register_soft_helmholtz_and_string_crossing_smoothness() {
    // 1. Soft post-10s E-string notes (G5 MIDI 79, D6 MIDI 86 at vel=44/127, cc11=78/127)
    //    must sustain in genuine multi-harmonic Helmholtz stick-slip, NOT breathless sine whistles.
    for &(midi, hz) in &[(79_u8, 783.991_f64), (86_u8, 1_174.659_f64)] {
        let mut v = ConcertViolin::new(SR_48K).expect("violin high soft");
        v.set_expression(78.0 / 127.0);
        v.note_on(midi, 44.0 / 127.0);
        let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
        let mut sus_mono = Vec::new();
        for blk in 0..220 {
            v.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            if blk >= 100 {
                for i in 0..128 {
                    sus_mono.push(0.5 * (l[i] + r[i]));
                }
            }
        }
        let rms = rms_stereo(&sus_mono, &sus_mono);
        assert!(
            rms > 1.5e-3,
            "soft high note MIDI {midi} collapsed in amplitude: rms={rms:.4e}"
        );
        let h1 = harmonic_peak_mag(&sus_mono, SR_48K, hz);
        let h2 = harmonic_peak_mag(&sus_mono, SR_48K, 2.0 * hz);
        let h3 = harmonic_peak_mag(&sus_mono, SR_48K, 3.0 * hz);
        assert!(h1 > 1e-6, "MIDI {midi} missing fundamental");
        let h2_db = 20.0 * (h2 / h1).max(1e-12).log10();
        let h3_db = 20.0 * (h3 / h1).max(1e-12).log10();
        assert!(
            h2_db > -16.0 && h3_db > -24.0,
            "MIDI {midi} (vel=44, cc11=78) collapsed into breathless sine whistle: H2={h2_db:.1} dB, H3={h3_db:.1} dB"
        );
    }

    // 2. Live string crossings (D->A: G#4->A4 and A->E: D5->E5) must stay inside Schelleng
    //    corridor without 2x scratch spikes or instability.
    for &(n1, n2) in &[(68_u8, 69_u8), (74_u8, 76_u8)] {
        let mut v = ConcertViolin::new(SR_48K).expect("violin crossing");
        v.set_expression(0.80);
        v.note_on(n1, 0.65);
        let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
        for _ in 0..120 {
            v.process_block(&mut l, &mut r);
        }
        v.note_off(n1);
        v.note_on(n2, 0.65);
        let mut cross_peak = 0.0_f64;
        let mut sus_l = Vec::new();
        let mut sus_r = Vec::new();
        for blk in 0..140 {
            v.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            if blk < 20 {
                for i in 0..128 {
                    cross_peak = cross_peak.max(f64::from(l[i]).abs()).max(f64::from(r[i]).abs());
                }
            } else if blk >= 60 {
                sus_l.extend_from_slice(&l);
                sus_r.extend_from_slice(&r);
            }
        }
        let sus_rms = rms_stereo(&sus_l, &sus_r);
        assert!(sus_rms > 1e-3, "post-crossing MIDI {n2} failed to speak");
        let crest = cross_peak / sus_rms;
        assert!(
            crest < 6.0,
            "string crossing {n1}->{n2} produced scratch overshoot: peak={cross_peak:.4}, sus_rms={sus_rms:.4}, crest={crest:.2}"
        );
    }
}

#[test]
fn violin_bridge_drive_tap_and_bptt_preset_zero_alloc_contract() {
    // 1. Real coupled bridge-slope excitation tap `(drive_v, drive_h)` is finite and active.
    let mut v = ConcertViolin::new(SR_48K).expect("violin tap");
    v.set_expression(0.85);
    v.note_on(69, 0.80);
    let mut dv_sq = 0.0_f64;
    let mut dh_sq = 0.0_f64;
    for _ in 0..2048 {
        let ((l, r), (dv, dh)) = v.step_frame_with_bridge_drive();
        assert!(l.is_finite() && r.is_finite() && dv.is_finite() && dh.is_finite());
        assert_eq!(v.last_bridge_drive(), (dv, dh));
        dv_sq += dv * dv;
        dh_sq += dh * dh;
    }
    assert!(
        (dv_sq / 2048.0).sqrt() > 1e-9 && (dh_sq / 2048.0).sqrt() > 1e-10,
        "bridge drive tap inactive: dv_rms={:.3e}, dh_rms={:.3e}",
        (dv_sq / 2048.0).sqrt(),
        (dh_sq / 2048.0).sqrt()
    );

    // 2. Stage-1 SI + Stage-2 PassiveBodyBpttPreset integration, zero-alloc RT, passivity,
    //    and strict dry decoupling preservation.
    let si_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_calibrated.json");
    let bptt_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_bptt.json");
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(&si_path).expect("read violin_calibrated.json"),
    )
    .expect("parse violin_calibrated.json");
    let bptt_preset: PassiveBodyBpttPreset = serde_json::from_str(
        &std::fs::read_to_string(&bptt_path).expect("read violin_bptt.json"),
    )
    .expect("parse violin_bptt.json");
    bptt_preset.validate().expect("validate violin_bptt.json");

    let base_ref = ConcertViolin::from_preset(SR_48K, &si_preset)
        .expect("violin si preset")
        .body_bptt_baseline()
        .expect("si baseline");
    let mut v_bptt = ConcertViolin::from_presets(SR_48K, &si_preset, Some(&bptt_preset))
        .expect("violin from_presets");
    // Baseline capture must remain idempotent even with BPTT active.
    let base_after = v_bptt.body_bptt_baseline().expect("bptt baseline");
    for (a, b) in base_ref.sigma_s_inv.iter().zip(&base_after.sigma_s_inv) {
        assert!((a - b).abs() <= 1e-6 * a.max(1.0), "baseline sigma drift: {a} vs {b}");
    }

    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    let dry_macros = MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    };
    let wet_macros = MacroParams::default();
    assert_no_alloc(|| {
        v_bptt.set_macros(&dry_macros);
        v_bptt.note_on(76, 0.80);
        v_bptt.set_expression(0.85);
        v_bptt.process_block(&mut l, &mut r);
        v_bptt.set_macros(&wet_macros);
        v_bptt.process_block(&mut l, &mut r);
        v_bptt.note_off(76);
        v_bptt.process_block(&mut l, &mut r);
        v_bptt.reset();
        let _ = v_bptt.prepare(44_100.0, 128);
    });

    // Strict dry decoupling must still hold with Stage-2 BPTT loaded.
    v_bptt.prepare(SR_48K, 128).expect("prepare 48k");
    v_bptt.reset();
    v_bptt.set_macros(&dry_macros);
    for ch in 0..v_bptt.corpus().fdn().channels {
        assert_eq!(v_bptt.corpus().fdn().sin_port[ch], 0.0);
    }
    v_bptt.set_expression(0.85);
    v_bptt.note_on(69, 0.80);
    for _ in 0..32 {
        v_bptt.process_block(&mut l, &mut r);
        assert_eq!(v_bptt.corpus().fdn_energy_j(), 0.0);
    }

    // Gate G2 lossless Hamiltonian conservation (< 1e-10) with Stage-2 BPTT loaded.
    v_bptt.reset();
    v_bptt.set_macros(&wet_macros);
    v_bptt.set_lossless_audit(true);
    v_bptt.set_pedal(1.0);
    v_bptt.set_expression(0.85);
    v_bptt.note_on(69, 0.80);
    v_bptt.process_block(&mut l, &mut r);
    v_bptt.set_expression(0.0);
    v_bptt.note_off(69);
    let e0 = v_bptt.energy_ledger().total_j();
    assert!(e0.is_finite() && e0 > 1e-18);
    let mut max_drift = 0.0_f64;
    for _ in 0..32 {
        v_bptt.process_block(&mut l, &mut r);
        let e = v_bptt.energy_ledger().total_j();
        max_drift = max_drift.max((e - e0).abs() / e0);
    }
    assert!(
        max_drift < 1e-10,
        "BPTT violin lossless drift {max_drift:.3e} exceeded 1e-10"
    );
}

#[test]
fn violin_reset_and_apply_physical_params_bit_exact_determinism() {
    let si_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_calibrated.json");
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(&si_path).expect("read violin_calibrated.json"),
    )
    .expect("parse violin_calibrated.json");

    let custom_macros = MacroParams {
        body_size: 0.62,
        room_mix: 0.35,
        resonator_inharmonicity: 0.58,
        ..MacroParams::default()
    };

    // Fresh reference instance configured directly with preset + macros.
    let mut fresh = ConcertViolin::from_preset(SR_48K, &si_preset).expect("fresh violin");
    fresh.set_macros(&custom_macros);

    // Reused instance polluted by playing stopped high notes across all 4 strings,
    // mutating physical parameters, then restoring the exact preset + macros + reset().
    let mut reused = ConcertViolin::new(SR_48K).expect("reused violin");
    reused.set_macros(&custom_macros);
    let mut tmp_l = [0.0_f32; 128];
    let mut tmp_r = [0.0_f32; 128];
    for &midi in &[58_u8, 66, 73, 86, 88] {
        reused.set_expression(0.92);
        reused.note_on(midi, 0.85);
        for _ in 0..8 {
            reused.process_block(&mut tmp_l, &mut tmp_r);
        }
        reused.note_off(midi);
    }
    let mut theta = vec![0.0_f64; fresh.physical_param_specs().len()];
    fresh.get_physical_params(&mut theta);
    reused
        .apply_physical_params(&theta)
        .expect("reapply theta");
    reused.reset();

    let (mut fl, mut fr) = (vec![0.0_f32; 128], vec![0.0_f32; 128]);
    let (mut rl, mut rr) = (vec![0.0_f32; 128], vec![0.0_f32; 128]);
    fresh.set_expression(0.88);
    reused.set_expression(0.88);
    fresh.note_on(86, 0.75);
    reused.note_on(86, 0.75);
    for blk in 0..24 {
        fresh.process_block(&mut fl, &mut fr);
        reused.process_block(&mut rl, &mut rr);
        assert_eq!(
            fl, rl,
            "left channel diverged after reset+apply_physical_params at block {blk}"
        );
        assert_eq!(
            fr, rr,
            "right channel diverged after reset+apply_physical_params at block {blk}"
        );
    }
}

#[test]
fn violin_bptt_composes_with_params_macros_and_calibrated_high_register() {
    let si_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_calibrated.json");
    let bptt_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_bptt.json");
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(&si_path).expect("read violin_calibrated.json"),
    )
    .expect("parse violin_calibrated.json");
    let bptt_preset: PassiveBodyBpttPreset = serde_json::from_str(
        &std::fs::read_to_string(&bptt_path).expect("read violin_bptt.json"),
    )
    .expect("parse violin_bptt.json");

    let mut v =
        ConcertViolin::from_presets(SR_48K, &si_preset, Some(&bptt_preset)).expect("from_presets");

    // 1. Multiplicative BPTT composition: changing room.fdn_rt60_s and room.fdn_wet via
    //    `apply_physical_params` must update live FDN gains & radiation weights even with BPTT active.
    let g_before = v.corpus().fdn().gain[0];
    let rad_before = v.corpus().fdn().rad_l[0].abs();
    let specs = v.physical_param_specs().to_vec();
    let mut theta = vec![0.0_f64; specs.len()];
    v.get_physical_params(&mut theta);
    let rt_idx = specs
        .iter()
        .position(|b| b.name == "room.fdn_rt60_s")
        .expect("rt60 bound");
    let wet_idx = specs
        .iter()
        .position(|b| b.name == "room.fdn_wet")
        .expect("wet bound");
    theta[rt_idx] = specs[rt_idx].min;
    theta[wet_idx] = specs[wet_idx].min;
    v.apply_physical_params(&theta)
        .expect("apply min room params with BPTT");
    assert!(
        v.corpus().fdn().gain[0] < g_before - 1e-4,
        "BPTT overwrote room.fdn_rt60_s update: before={g_before}, after={}",
        v.corpus().fdn().gain[0]
    );
    assert!(
        v.corpus().fdn().rad_l[0].abs() < rad_before * 0.5,
        "BPTT overwrote room.fdn_wet update: before={rad_before}, after={}",
        v.corpus().fdn().rad_l[0].abs()
    );

    // 2. Dry `body_mic_distance = 0.0` must export zero `fsin` and zero `frad_l/r` in GPU tables.
    v.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    let gpu_dry = v.gpu_body_tables();
    for ch in 0..gpu_dry.fdn_channels {
        let base = ch * 5;
        assert_eq!(gpu_dry.fdn_params_f32[base], 1.0, "dry GPU fcos != 1 on ch {ch}");
        assert_eq!(gpu_dry.fdn_params_f32[base + 1], 0.0, "dry GPU fsin != 0 on ch {ch}");
        assert_eq!(gpu_dry.fdn_params_f32[base + 3], 0.0, "dry GPU frad_l != 0 on ch {ch}");
        assert_eq!(gpu_dry.fdn_params_f32[base + 4], 0.0, "dry GPU frad_r != 0 on ch {ch}");
    }

    // 3. Calibrated Stage-1 + Stage-2 violin sustains multi-harmonic Helmholtz stick-slip on
    //    soft post-10s high-register E-string notes (G5, D6 at vel=44/127, cc11=78/127).
    for &(midi, f0_hz, name) in &[(79_u8, 783.990_872_f64, "G5"), (86_u8, 1_174.659_072_f64, "D6")] {
        let mut vc = ConcertViolin::from_presets(SR_48K, &si_preset, Some(&bptt_preset))
            .expect("calibrated violin");
        vc.set_expression(78.0 / 127.0);
        vc.note_on(midi, 44.0 / 127.0);
        let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
        let mut mono = Vec::new();
        for blk in 0..160 {
            vc.process_block(&mut l, &mut r);
            if blk >= 50 {
                for i in 0..128 {
                    mono.push(0.5 * (l[i] + r[i]));
                }
            }
        }
        let h1 = harmonic_peak_mag(&mono, SR_48K, f0_hz);
        let h2 = harmonic_peak_mag(&mono, SR_48K, 2.0 * f0_hz);
        let h3 = harmonic_peak_mag(&mono, SR_48K, 3.0 * f0_hz);
        let h2_db = 20.0 * (h2 / h1.max(1e-12)).log10();
        let h3_db = 20.0 * (h3 / h1.max(1e-12)).log10();
        assert!(
            h1 > 1e-4 && h2_db > -14.0 && h3_db > -22.0,
            "calibrated+BPTT soft {name} starved: h1={h1:.3e}, H2={h2_db:.1} dB, H3={h3_db:.1} dB"
        );
    }
}

#[test]
fn violin_longitudinal_rosin_port_identity_bptt_symmetry_and_hygiene_fixes() {
    use amphion_core::instruments::PassiveBodyBpttBounds;

    // 1. 3-channel bridge drive tap: active bowing produces finite nonzero longitudinal rosin
    //    traction `drive_l`, while lossless audit and silent rests produce strictly `0.0`.
    let mut v = ConcertViolin::new(SR_48K).expect("violin 3ch");
    v.set_expression(0.85);
    v.note_on(76, 0.82);
    let mut dl_sq = 0.0_f64;
    for _ in 0..2048 {
        let ((l, r), (dv, dh, dl)) = v.step_frame_with_bridge_drive_3ch();
        assert!(l.is_finite() && r.is_finite() && dv.is_finite() && dh.is_finite() && dl.is_finite());
        assert_eq!(v.last_bridge_drive_3ch(), (dv, dh, dl));
        dl_sq += dl * dl;
    }
    assert!(
        (dl_sq / 2048.0).sqrt() > 1e-10,
        "longitudinal rosin bridge impulse was inactive during active bowing"
    );

    v.reset();
    v.set_lossless_audit(true);
    v.note_on(76, 0.80);
    for _ in 0..128 {
        let (_, (_, _, dl)) = v.step_frame_with_bridge_drive_3ch();
        assert_eq!(dl, 0.0, "lossless audit must emit strictly zero longitudinal rosin impulse");
    }

    // 2. Hygiene fix #1: identity PassiveBodyBpttPreset preserves exact FDN gains across all
    //    16 channels (even when room.fdn_rt60_s is at its upper bound 0.30 s!).
    let mut v_id = ConcertViolin::new(SR_48K).expect("violin id");
    let specs = v_id.physical_param_specs().to_vec();
    let mut theta = vec![0.0_f64; specs.len()];
    v_id.get_physical_params(&mut theta);
    let rt_idx = specs
        .iter()
        .position(|b| b.name == "room.fdn_rt60_s")
        .expect("rt60");
    theta[rt_idx] = specs[rt_idx].max;
    v_id.apply_physical_params(&theta).expect("apply max rt60");
    let gains_before = v_id.corpus().fdn().gain.clone();
    let bl_before = v_id.corpus().bridge_l_acc.phi.clone();
    let base = v_id.body_bptt_baseline().expect("baseline");
    let id_preset = PassiveBodyBpttPreset::identity(
        "concert_violin",
        &base,
        24,
        12,
        PassiveBodyBpttBounds::default(),
    )
    .expect("identity preset");
    v_id.apply_body_bptt_preset(&id_preset)
        .expect("apply identity preset");
    for ch in 0..16 {
        let diff = (v_id.corpus().fdn().gain[ch] - gains_before[ch]).abs();
        assert!(
            diff < 1e-12,
            "identity BPTT broke FDN RT60 clamp symmetry on ch {ch}: before={}, after={} (diff={diff:.3e})",
            gains_before[ch],
            v_id.corpus().fdn().gain[ch]
        );
    }
    for (k, (&a, &b)) in bl_before.iter().zip(v_id.corpus().bridge_l_acc.phi.iter()).enumerate() {
        assert!((a - b).abs() < 1e-12, "identity BPTT altered bridge_l_acc[{k}]: {a} vs {b}");
    }

    // 3. Hygiene fix #2 & #3: exciter_position macro `beta_offset` + multi-SR `prepare()`
    //    rebuild Nyquist-safe accesses cleanly with zero audio-thread allocations.
    let mut v_sr = ConcertViolin::new(SR_48K).expect("violin sr");
    v_sr.set_macros(&MacroParams {
        exciter_position: 0.15,
        ..MacroParams::default()
    });
    v_sr.prepare(32_000.0, 128).expect("prepare 32k");
    v_sr.note_on(88, 0.80);
    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    assert_no_alloc(|| {
        for _ in 0..32 {
            v_sr.process_block(&mut l, &mut r);
        }
        let _ = v_sr.prepare(96_000.0, 128);
        for _ in 0..16 {
            v_sr.process_block(&mut l, &mut r);
        }
    });
    assert!(l.iter().chain(&r).all(|x| x.is_finite()));

    // 4. Regression guards:
    //    (a) Lossless string crossing preserves exact Gate-G2 Hamiltonian (< 1e-10).
    //    (b) Dissipative string crossing preserves physical thermal cooling & spatial bow_pos_m
    //        (never flash-freezing to T_amb or resetting bow_pos_m to 0).
    //    (c) Exact two-sided Gate-G3 energy ledger balance (< 1e-10) across 32/48/96/192 kHz
    //        with maximum rosin_long_coupling = 0.95 and extreme dynamic/crossing edges.
    let mut v_lc = ConcertViolin::new(SR_48K).expect("violin lossless crossing");
    v_lc.set_expression(0.90);
    v_lc.note_on(69, 0.85);
    for _ in 0..16 {
        v_lc.process_block(&mut l, &mut r);
    }
    v_lc.set_lossless_audit(true);
    v_lc.note_on(76, 0.80); // crosses A4 -> E5 in lossless mode
    let e_lc0 = v_lc.energy_ledger().total_j();
    assert!(e_lc0 > 1e-12);
    for _ in 0..16 {
        v_lc.process_block(&mut l, &mut r);
        let e_now = v_lc.energy_ledger().total_j();
        let rel = (e_now - e_lc0).abs() / e_lc0;
        assert!(rel < 1e-10, "lossless string crossing leaked energy: {rel:.3e}");
    }

    let mut v_th = ConcertViolin::new(SR_48K).expect("violin thermal crossing");
    v_th.set_expression(0.90);
    v_th.note_on(69, 0.85);
    for _ in 0..64 {
        v_th.process_block(&mut l, &mut r);
    }
    let temp_before = v_th.strings()[2].bow.contact_temp_k;
    let pos_before = v_th.strings()[2].bow.bow_pos_m;
    assert!(temp_before > v_th.strings()[2].bow.t_ambient_k + 0.5);
    assert!(pos_before.abs() > 1e-4);
    v_th.note_on(76, 0.85); // cross A4 -> E5
    v_th.process_block(&mut l, &mut r);
    let temp_after = v_th.strings()[2].bow.contact_temp_k;
    let pos_after = v_th.strings()[2].bow.bow_pos_m;
    assert!(
        temp_after > v_th.strings()[2].bow.t_ambient_k + 0.1 && temp_after < temp_before,
        "string crossing should cool smoothly rather than flash-freeze: before={temp_before:.3}, after={temp_after:.3}"
    );
    assert!(
        (pos_after - pos_before).abs() < 1e-12,
        "string crossing wiped spatial bow_pos_m: before={pos_before:.5}, after={pos_after:.5}"
    );

    for &sr in &[32_000.0_f64, 48_000.0, 96_000.0, 192_000.0] {
        let mut vg = ConcertViolin::new(sr).expect("violin multi-sr G3");
        let specs = vg.physical_param_specs().to_vec();
        let mut theta = vec![0.0_f64; specs.len()];
        vg.get_physical_params(&mut theta);
        if let Some(idx) = specs.iter().position(|b| b.name == "bow.rosin_long_coupling") {
            theta[idx] = 0.95;
        }
        vg.apply_physical_params(&theta).expect("apply max rosin");
        let mut prev_e = vg.energy_ledger().total_j();
        for blk in 0..48 {
            match blk {
                0 => {
                    vg.set_expression(0.95);
                    vg.note_on(69, 1.0);
                }
                16 => {
                    vg.set_expression(0.15);
                    vg.note_on(88, 0.15);
                }
                28 => vg.set_expression(0.0),
                36 => {
                    vg.set_expression(1.2);
                    vg.note_on(55, 1.0);
                }
                _ => {}
            }
            vg.process_block(&mut l, &mut r);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
            let led = vg.energy_ledger();
            let e = led.total_j();
            let res = ((e - prev_e) + led.dissipated_j - led.external_work_j).abs();
            let sc = prev_e
                .max(e)
                .max(led.external_work_j.abs())
                .max(led.dissipated_j.abs())
                .max(1e-9);
            assert!(
                res / sc < 1e-10,
                "two-sided Gate-G3 residual at {sr} Hz blk {blk}: {:.3e}",
                res / sc
            );
            prev_e = e;
        }
    }
}

#[test]
fn bowed_no_velocity_cliff_on_first_cc11_and_cello_pp_speaks() {
    use amphion_core::instruments::chordophones::BowedCello;

    // 1. Violin: calling `set_expression(0.85)` AFTER `note_on(69, 0.25)` must produce
    //    identical sustain level to calling it before (zero GM2 velocity-curve cliff!).
    let mut v_pre = ConcertViolin::new(SR_48K).expect("violin pre");
    let mut v_post = ConcertViolin::new(SR_48K).expect("violin post");
    v_pre.set_expression(0.85);
    v_pre.note_on(69, 0.25);
    v_post.note_on(69, 0.25);
    let (mut l1, mut r1) = ([0.0_f32; 128], [0.0_f32; 128]);
    let (mut l2, mut r2) = ([0.0_f32; 128], [0.0_f32; 128]);
    v_pre.process_block(&mut l1, &mut r1);
    v_post.process_block(&mut l2, &mut r2);
    v_post.set_expression(0.85);
    let (mut t1l, mut t1r, mut t2l, mut t2r) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for blk in 0..96 {
        v_pre.process_block(&mut l1, &mut r1);
        v_post.process_block(&mut l2, &mut r2);
        if blk >= 48 {
            t1l.extend_from_slice(&l1);
            t1r.extend_from_slice(&r1);
            t2l.extend_from_slice(&l2);
            t2r.extend_from_slice(&r2);
        }
    }
    let rms_pre = rms_stereo(&t1l, &t1r);
    let rms_post = rms_stereo(&t2l, &t2r);
    let jump_db = 20.0 * (rms_post / rms_pre.max(1e-12)).abs().log10().abs();
    assert!(
        jump_db < 0.5,
        "first set_expression() caused velocity cliff: pre={rms_pre:.5}, post={rms_post:.5}, diff={jump_db:.2} dB"
    );

    // 2. Calibrated BowedCello (v_min = 0.0092 m/s) at pp must sustain cleanly without premature lift-off.
    let cello_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/cello_calibrated.json");
    let cello_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(&cello_path).expect("read cello_calibrated.json"),
    )
    .expect("parse cello_calibrated.json");
    let mut cello = BowedCello::from_preset(SR_48K, &cello_preset).expect("cello preset");
    cello.set_expression(0.60);
    cello.note_on(50, 0.20);
    let (mut cl, mut cr) = (Vec::new(), Vec::new());
    for blk in 0..160 {
        cello.process_block(&mut l1, &mut r1);
        if blk >= 96 {
            cl.extend_from_slice(&l1);
            cr.extend_from_slice(&r1);
        }
    }
    let pp_rms = rms_stereo(&cl, &cr);
    assert!(
        pp_rms > 1e-4,
        "calibrated BowedCello collapsed at pp (v_min=0.0092): rms={pp_rms:.3e}"
    );
}
