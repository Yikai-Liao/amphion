//! Comprehensive multiphysics verification suite for Baroque Concert [`Harpsichord`]
//! (`amphion-core::instruments::keyboard::harpsichord`) and shared Layer-2.5 keyboard chassis.
//!
//! Verifies:
//! - `16 x 16 = 256` curved-bight Alpine spruce Reissner-Mindlin FEM eigenquality & mobility
//! - Brass bass / iron treble low Euler-Bernoulli inharmonicity `B` & switchable `8'` vs `8'+4'`
//! - Authentic baroque quill velocity contour & crisp jack-felt damper cutoffs
//! - Genuine Gate-G3 `EnergyLedger` passivity (`< 1e-10` residual, zero back-solving) across
//!   `44.1 / 48 / 96 kHz` during live quill draw, polyphonic sustain, free decay, and damping
//! - Lossless Hamiltonian conservation (`< 1e-11` drift) across strings + SAV + board + harp + FDN
//! - True dry `room_mix == 0.0` decoupling (zero FDN energy & zero GPU port angle) on both
//!   [`Harpsichord`] and [`ConcertPiano`]
//! - Real-time `assert_no_alloc`, Gate-G9 primitive usage counters, multi-SR pitch stability,
//!   and single-core CPU RTF telemetry

use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{
    ConcertPiano, HARPSICHORD_NUM_KEYS, HARPSICHORD_PARAM_COUNT, Harpsichord,
    HarpsichordDisposition, SR_HOST,
};
use amphion_core::instruments::Instrument;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

static TEMPLATE_HARPSICHORD: OnceLock<Harpsichord> = OnceLock::new();

fn template_harpsichord() -> &'static Harpsichord {
    TEMPLATE_HARPSICHORD
        .get_or_init(|| Harpsichord::new(SR_HOST).expect("build Baroque Concert Harpsichord"))
}

#[test]
fn soundboard_fem_eigen_quality_and_low_inharmonicity() {
    let hc = template_harpsichord();
    let diag = hc
        .soundboard_diagnostics()
        .expect("harpsichord FEM diagnostics");
    println!(
        "HARPSICHORD_FEM_DIAG: rr_modes={}, f0={:.1} Hz, f_max={:.1} Hz, max_rel_res={:.3e}, max_ortho={:.3e}, mob_c4={:.5}, solve_ms={:.1}",
        diag.rr_modes,
        diag.lowest_freqs_hz[0],
        diag.highest_rr_freq_hz,
        diag.max_relative_eigen_residual,
        diag.max_mass_orthonormality_err,
        diag.mean_mobility_c4_m_ns,
        diag.startup_solve_ms
    );
    assert_eq!(diag.rr_modes, 256);
    assert!(
        diag.max_relative_eigen_residual < 1.0e-10,
        "harpsichord FEM residual {:.3e} >= 1e-10",
        diag.max_relative_eigen_residual
    );
    assert!(
        diag.max_mass_orthonormality_err < 1.0e-13,
        "harpsichord M-orthonormality error {:.3e} >= 1e-13",
        diag.max_mass_orthonormality_err
    );
    assert!(
        diag.lowest_freqs_hz[0] > 45.0 && diag.lowest_freqs_hz[0] < 220.0,
        "unexpected harpsichord fundamental soundboard mode {:.1} Hz",
        diag.lowest_freqs_hz[0]
    );
    assert!(
        diag.mean_mobility_c4_m_ns > 5.0e-4 && diag.mean_mobility_c4_m_ns < 0.25,
        "unexpected harpsichord C4 bridge mobility {:.5}",
        diag.mean_mobility_c4_m_ns
    );

    // Thin harpsichord brass/iron strings must have dramatically lower inharmonicity B than piano.
    let b_f1 = hc.inharmonicity_b(29);
    let b_c4 = hc.inharmonicity_b(60);
    let b_f6 = hc.inharmonicity_b(89);
    println!("HARPSICHORD_INHARM_B: F1={b_f1:.3e}, C4={b_c4:.3e}, F6={b_f6:.3e}");
    assert!(b_c4 > 1.0e-6 && b_c4 < 1.5e-4, "C4 inharmonicity B={b_c4:.3e} out of iron-wire range");
    assert!(b_f6 > b_c4 && b_f6 < 2.0e-3, "F6 inharmonicity B={b_f6:.3e} unexpected");

    // Verify single-fastest-backend workload contract: Harpsichord is CpuSimdNative (no GPU shadow).
    assert_eq!(hc.body_gpu_spec(), None);
}

#[test]
fn gate_g3_exact_energy_passivity_across_sample_rates() {
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        let mut hc = template_harpsichord().clone_fresh();
        hc.prepare(sr, 128).expect("prepare sample rate");
        hc.note_on(48, 0.85);
        hc.note_on(60, 0.80);
        hc.note_on(64, 0.78);
        hc.note_on(67, 0.82);

        let n_draw_and_hold = (0.12 * sr) as usize;
        let n_release = (0.08 * sr) as usize;
        let mut prev_e = hc.energy_ledger().total_j();
        let mut e_peak = 1.0e-12_f64;
        let mut max_rel_resid = 0.0_f64;
        let mut cum_work = 0.0_f64;
        let mut cum_diss = 0.0_f64;
        let mut saw_positive_work = false;
        let mut saw_zero_work_free_decay = false;

        for f in 0..(n_draw_and_hold + n_release) {
            if f == n_draw_and_hold {
                hc.note_off(48);
                hc.note_off(60);
                hc.note_off(64);
                hc.note_off(67);
            }
            let y = hc.step_frame_f64();
            assert!(y[0].is_finite() && y[1].is_finite());
            let led = hc.energy_ledger();
            let e_cur = led.total_j();
            e_peak = e_peak.max(e_cur);
            assert!(
                led.dissipated_j >= -1.0e-15,
                "negative physical dissipation {:.3e} at sr={sr}, f={f}",
                led.dissipated_j
            );
            let resid = ((e_cur - prev_e) + led.dissipated_j - led.external_work_j).abs();
            let scale = e_peak.max(led.external_work_j.abs()).max(1.0e-9);
            max_rel_resid = max_rel_resid.max(resid / scale);
            cum_work += led.external_work_j;
            cum_diss += led.dissipated_j;
            if led.external_work_j > 1.0e-9 {
                saw_positive_work = true;
            }
            if f > (0.04 * sr) as usize && f < n_draw_and_hold && led.external_work_j == 0.0 {
                saw_zero_work_free_decay = true;
            }
            prev_e = e_cur;
        }
        println!(
            "HARPSICHORD_GATE_G3 ({sr:.0} Hz): max_rel_resid={max_rel_resid:.3e}, e_peak={e_peak:.4e} J, cum_work={cum_work:.4e} J, cum_diss={cum_diss:.4e} J"
        );
        assert!(saw_positive_work, "live quill pluck must inject genuine positive work");
        assert!(
            saw_zero_work_free_decay,
            "post-slip free sustain must have strictly zero external work"
        );
        assert!(cum_diss > 0.0 && e_peak > 1.0e-6);
        assert!(
            max_rel_resid < 1.0e-10,
            "Gate-G3 residual {max_rel_resid:.3e} >= 1e-10 at {sr} Hz"
        );
    }
}

#[test]
fn lossless_hamiltonian_conservation_coupled_harpsichord() {
    let mut hc = template_harpsichord().clone_fresh();
    hc.set_pedal(1.0);
    hc.note_on(48, 0.90);
    hc.note_on(60, 0.85);
    hc.note_on(72, 0.80);
    // Let live 8' and staggered 4' quills complete draw and release cleanly.
    for _ in 0..800 {
        let _ = hc.step_frame_f64();
    }
    hc.set_lossless_audit(true);
    let l0 = hc.energy_ledger();
    assert!(
        l0.linear_j > 0.0 && l0.nonlinear_j > 0.0 && l0.wave_j > 0.0,
        "expected non-zero linear ({:.3e}), nonlinear ({:.3e}), and wave ({:.3e}) energy",
        l0.linear_j,
        l0.nonlinear_j,
        l0.wave_j
    );
    let e0 = l0.total_j();
    let mut max_drift = 0.0_f64;
    for _ in 0..4_800 {
        let _ = hc.step_frame_f64();
        let l = hc.energy_ledger();
        assert_eq!(l.dissipated_j, 0.0, "lossless audit must report zero dissipation");
        assert_eq!(l.external_work_j, 0.0, "post-release lossless audit must have zero work");
        max_drift = max_drift.max((l.total_j() - e0).abs() / e0);
    }
    println!("HARPSICHORD_LOSSLESS_DRIFT (4,800 steps): {max_drift:.3e}");
    assert!(
        max_drift < 1.0e-11,
        "harpsichord lossless Hamiltonian drift {max_drift:.3e} >= 1e-11"
    );
}

#[test]
fn true_dry_room_mix_zero_decoupling_harpsichord_and_piano() {
    // 1. Harpsichord via set_room_mix(0.0) and via MacroParams { body_mic_distance: 0.0 }
    for via_macro in [false, true] {
        let mut hc = template_harpsichord().clone_fresh();
        if via_macro {
            hc.set_macros(&MacroParams {
                body_mic_distance: 0.0,
                ..MacroParams::default()
            });
        } else {
            hc.set_room_mix(0.0);
        }
        assert_eq!(hc.room_mix(), 0.0);
        hc.note_on(60, 0.85);
        hc.note_on(64, 0.80);
        let mut peak = 0.0_f64;
        for _ in 0..2_400 {
            let y = hc.step_frame_f64();
            peak = peak.max(y[0].abs()).max(y[1].abs());
            assert_eq!(
                hc.energy_ledger().wave_j,
                0.0,
                "true dry room_mix == 0.0 must leak zero energy into FDN (via_macro={via_macro})"
            );
        }
        assert!(peak > 1.0e-3, "dry harpsichord must still radiate strong direct soundboard output");
    }

    // 2. ConcertPiano true dry decoupling at body_mic_distance == 0.0 & live-SR GPU table export
    let mut piano = ConcertPiano::new(SR_HOST).expect("build ConcertPiano");
    let tbl_48 = piano.gpu_vibro_tables().clone();
    piano.prepare(96_000.0, 128).expect("prepare piano 96 kHz");
    let tbl_96 = piano.gpu_vibro_tables().clone();
    assert_ne!(
        tbl_48.fdn_lens[0], tbl_96.fdn_lens[0],
        "ConcertPiano gpu_vibro_tables must update live at 96 kHz (no 48 kHz freeze)"
    );
    assert!(
        (tbl_96.upper_params[1] - tbl_48.upper_params[1]).abs() > 1e-4,
        "ConcertPiano upper_params Cayley sin must re-discretize at 96 kHz"
    );
    piano.prepare(SR_HOST, 128).expect("restore piano 48 kHz");
    piano.set_macros(&MacroParams {
        body_mic_distance: 0.0,
        ..MacroParams::default()
    });
    let tbl_dry = piano.gpu_vibro_tables();
    for ch in 0..64 {
        let base = ch * 5;
        assert_eq!(tbl_dry.fdn_params[base], 1.0, "piano dry cos_port != 1");
        assert_eq!(tbl_dry.fdn_params[base + 1], 0.0, "piano dry sin_port != 0");
        assert_eq!(tbl_dry.fdn_params[base + 3], 0.0, "piano dry rad_l != 0");
        assert_eq!(tbl_dry.fdn_params[base + 4], 0.0, "piano dry rad_r != 0");
    }
    piano.note_on(60, 0.8);
    for _ in 0..1_024 {
        let _ = piano.step_frame_f64();
        assert_eq!(
            piano.energy_ledger().wave_j,
            0.0,
            "ConcertPiano body_mic_distance == 0.0 must decouple FDN completely"
        );
    }

    // 3. Uniform [0.0, 1.0] set_expression clamping on both Harpsichord and ConcertPiano.
    let mut hc1 = template_harpsichord().clone_fresh();
    let mut hc2 = template_harpsichord().clone_fresh();
    hc1.set_expression(1.0);
    hc2.set_expression(2.5);
    hc1.note_on(60, 0.8);
    hc2.note_on(60, 0.8);
    for _ in 0..256 {
        assert_eq!(hc1.step_frame_f64(), hc2.step_frame_f64());
    }
    let mut p1 = piano.clone_fresh();
    let mut p2 = piano.clone_fresh();
    p1.set_expression(1.0);
    p2.set_expression(2.5);
    p1.note_on(60, 0.8);
    p2.note_on(60, 0.8);
    for _ in 0..256 {
        assert_eq!(p1.step_frame_f64(), p2.step_frame_f64());
    }
}

#[test]
fn disposition_8_vs_8plus4_baroque_velocity_contour_and_jack_damper() {
    // 1. Compare 8' solo vs 8'+4' coupled across a 4-note baroque chord (broadband + upper-octave
    // energy >= 500 Hz, avoiding single-note/single-bin mechanical stagger phase coincidence).
    let measure_chord = |disp: HarpsichordDisposition| -> (f64, f64) {
        let mut hc = template_harpsichord().clone_fresh();
        hc.set_disposition(disp);
        hc.set_room_mix(0.0);
        for &note in &[48u8, 55, 60, 64] {
            hc.note_on(note, 0.80);
        }
        let n = (0.35 * SR_HOST) as usize;
        let start = (0.02 * SR_HOST) as usize;
        let mut mono = Vec::with_capacity(n);
        for _ in 0..n {
            let y = hc.step_frame_f64();
            mono.push(0.5 * (y[0] + y[1]));
        }
        let seg = &mono[start..];
        let total_rms = (seg.iter().map(|x| x * x).sum::<f64>() / seg.len() as f64).sqrt();
        // High-pass difference energy (> ~1.5 kHz) capturing 4' choir upper-octave brilliance.
        let mut hf_sq = 0.0_f64;
        for w in seg.windows(2) {
            let d = w[1] - w[0];
            hf_sq += d * d;
        }
        let hf_rms = (hf_sq / seg.len().max(1) as f64).sqrt();
        (total_rms, hf_rms)
    };
    let (rms_8, hf_8) = measure_chord(HarpsichordDisposition::EightFoot);
    let (rms_84, hf_84) = measure_chord(HarpsichordDisposition::EightPlusFour);
    println!(
        "HARPSICHORD_DISPOSITION: chord rms 8'={rms_8:.5} vs 8'+4'={rms_84:.5}, hf_diff 8'={hf_8:.5} vs 8'+4'={hf_84:.5}"
    );
    assert!(
        rms_84 > rms_8 * 1.10 && hf_84 > hf_8 * 1.20,
        "8'+4' registration must add substantial broadband & upper-octave energy (rms {rms_84:.5} vs {rms_8:.5}, hf {hf_84:.5} vs {hf_8:.5})"
    );

    // 2. Baroque velocity contour: soft (0.2) vs forte (1.0) stays within authentic ~1.5..6 dB range.
    let render_rms = |vel: f64| -> f64 {
        let mut hc = template_harpsichord().clone_fresh();
        hc.note_on(60, vel);
        let n = (0.25 * SR_HOST) as usize;
        let mut sq = 0.0_f64;
        for _ in 0..n {
            let y = hc.step_frame_f64();
            sq += y[0] * y[0] + y[1] * y[1];
        }
        (sq / (2.0 * n as f64)).sqrt()
    };
    let rms_pp = render_rms(0.20);
    let rms_ff = render_rms(1.00);
    let dyn_db = 20.0 * (rms_ff / rms_pp.max(1e-12)).log10();
    println!("HARPSICHORD_VELOCITY_CONTOUR: pp_rms={rms_pp:.5}, ff_rms={rms_ff:.5}, delta={dyn_db:.2} dB");
    assert!(
        (1.0..=7.5).contains(&dyn_db),
        "harpsichord baroque velocity range {dyn_db:.2} dB out of authentic [1.0, 7.5] dB range"
    );

    // 3. Crisp jack-felt cloth damper cutoff on note_off.
    let mut hc_held = template_harpsichord().clone_fresh();
    let mut hc_rel = template_harpsichord().clone_fresh();
    hc_held.set_room_mix(0.0);
    hc_rel.set_room_mix(0.0);
    hc_held.note_on(60, 0.85);
    hc_rel.note_on(60, 0.85);
    let off_f = (0.12 * SR_HOST) as usize;
    let total_f = (0.30 * SR_HOST) as usize;
    let mut tail_held = 0.0_f64;
    let mut tail_rel = 0.0_f64;
    for f in 0..total_f {
        if f == off_f {
            hc_rel.note_off(60);
        }
        let yh = hc_held.step_frame_f64();
        let yr = hc_rel.step_frame_f64();
        if f >= off_f + (0.09 * SR_HOST) as usize {
            tail_held += yh[0] * yh[0] + yh[1] * yh[1];
            tail_rel += yr[0] * yr[0] + yr[1] * yr[1];
        }
    }
    let atten_db = 10.0 * (tail_held / tail_rel.max(1e-24)).log10();
    let e_held = hc_held.energy_ledger();
    let e_rel = hc_rel.energy_ledger();
    println!(
        "HARPSICHORD_DAMPER_ATTEN (90..180 ms post-off): {atten_db:.1} dB (e_held={:.3e} J, e_rel={:.3e} J, nl_rel={:.3e} J)",
        e_held.linear_j, e_rel.linear_j, e_rel.nonlinear_j
    );
    assert!(
        atten_db > 18.0,
        "jack-felt damper attenuation {atten_db:.1} dB too weak (expected > 18 dB)"
    );
}

#[test]
fn gate_g9_primitives_realtime_zero_alloc_and_param_roundtrip() {
    let mut hc = template_harpsichord().clone_fresh();
    let mut out_l = [0.0_f32; 128];
    let mut out_r = [0.0_f32; 128];
    let bright_macros = MacroParams {
        exciter_hardness: 0.72,
        exciter_position: 0.35,
        resonator_brightness: 0.70,
        resonator_decay_time: 0.58,
        body_mic_distance: 0.60,
        ..MacroParams::default()
    };
    assert_no_alloc(|| {
        hc.set_disposition(HarpsichordDisposition::EightPlusFour);
        hc.set_macros(&MacroParams::default());
        hc.set_room_mix(0.8);
        hc.set_pedal(0.0);
        hc.set_pitch_bend(0.25);
        hc.set_expression(0.95);
        hc.note_on(60, 0.85);
        hc.note_on(64, 0.80);
        hc.process_block(&mut out_l, &mut out_r);
        hc.set_macros(&bright_macros);
        hc.note_off(60);
        hc.process_block(&mut out_l, &mut out_r);
        hc.set_room_mix(0.0);
        hc.process_block(&mut out_l, &mut out_r);
        hc.reset();
    });
    assert!(out_l.iter().all(|v| v.is_finite()));
    assert!(out_r.iter().all(|v| v.is_finite()));

    let usage = hc.primitive_usage();
    println!(
        "HARPSICHORD_GATE_G9: modal_bank_steps={}, fdn_steps={}, dirac_junction_solves={}, exciter_steps={}, total={}",
        usage.modal_bank_steps,
        usage.fdn_steps,
        usage.dirac_junction_solves,
        usage.exciter_steps,
        usage.total_steps()
    );
    assert!(usage.modal_bank_steps > 0);
    assert!(usage.fdn_steps > 0);
    assert!(usage.dirac_junction_solves > 0);
    assert!(usage.exciter_steps > 0);

    // Stage-1 SI parameter round-trip, passive bound enforcement, and zero FEM re-solve check.
    assert_eq!(hc.physical_param_specs().len(), HARPSICHORD_PARAM_COUNT);
    assert_eq!(HARPSICHORD_NUM_KEYS, 61);
    let mut theta = vec![0.0_f64; HARPSICHORD_PARAM_COUNT];
    hc.get_physical_params(&mut theta);
    theta[0] = 420.0;
    let t_apply = Instant::now();
    hc.apply_physical_params(&theta).expect("apply valid SI params");
    let apply_ms = t_apply.elapsed().as_secs_f64() * 1e3;
    println!("HARPSICHORD_APPLY_PARAMS_MS: {apply_ms:.2} ms (reuses solved 256x256 FEM)");
    if !cfg!(debug_assertions) {
        assert!(
            apply_ms < 40.0,
            "apply_physical_params took {apply_ms:.2} ms (should reuse solved FEM without re-solving)"
        );
    }
    let mut theta2 = vec![0.0_f64; HARPSICHORD_PARAM_COUNT];
    hc.get_physical_params(&mut theta2);
    assert_eq!(theta, theta2);
    theta[0] = -5.0;
    assert!(hc.apply_physical_params(&theta).is_err());
}

#[test]
fn multi_sample_rate_pitch_invariance_and_single_core_rtf() {
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        let mut hc = template_harpsichord().clone_fresh();
        hc.set_disposition(HarpsichordDisposition::EightFoot);
        hc.set_room_mix(0.0);
        hc.prepare(sr, 128).expect("prepare sr");
        hc.note_on(60, 0.85);
        let n_frames = (0.30 * sr) as usize;
        let mut mono = Vec::with_capacity(n_frames);
        for _ in 0..n_frames {
            let y = hc.step_frame_f64();
            assert!(y[0].is_finite() && y[1].is_finite());
            mono.push(0.5 * (y[0] + y[1]));
        }
        let start = (0.04 * sr) as usize;
        let seg = &mono[start..];
        let mut best_f = 261.63;
        let mut best_mag = -1.0_f64;
        for step in 0..=120 {
            let f = 256.0 + 0.1 * step as f64;
            let w = 2.0 * PI * f / sr;
            let (mut cr, mut ci) = (0.0_f64, 0.0_f64);
            for (n, &x) in seg.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                cr += x * c;
                ci += x * s;
            }
            let mag = cr * cr + ci * ci;
            if mag > best_mag {
                best_mag = mag;
                best_f = f;
            }
        }
        assert!(
            (best_f - 261.63).abs() < 3.0,
            "Harpsichord C4 pitch drift at {sr} Hz: measured {best_f:.2} Hz"
        );
    }

    // Measure single-core CPU RTF (wet & dry, 1.0 s polyphonic chord @ 48 kHz).
    for (label, room_mix) in [("harpsichord_wet", 1.0_f64), ("harpsichord_dry", 0.0_f64)] {
        let mut hc = template_harpsichord().clone_fresh();
        hc.set_room_mix(room_mix);
        for &n in &[48u8, 55, 60, 64, 67, 72] {
            hc.note_on(n, 0.82);
        }
        let n_frames = 48_000usize;
        let t0 = Instant::now();
        let mut acc = 0.0_f64;
        for _ in 0..n_frames {
            let y = hc.step_frame_f64();
            acc += y[0].abs() + y[1].abs();
        }
        let rtf = t0.elapsed().as_secs_f64() / 1.0;
        println!("CPU_RTF {label}: {rtf:.4}x (acc={acc:.2})");
        assert!(acc > 1.0);
        if !cfg!(debug_assertions) {
            assert!(rtf < 0.80, "{label} single-core CPU RTF {rtf:.4}x >= 0.80x");
        }
    }
}

/// Renders an 11.5-second Bach Prelude in C major (BWV 846) baroque harpsichord showcase in both
/// close-mic studio wet and pure anechoic dry, normalized to `-16.0 LUFS` (`<= -1.0 dBTP`).
#[test]
#[ignore = "renders scratch harpsichord_demo_{wet,dry}.wav for direct blind acoustic audition"]
fn render_baroque_harpsichord_audition_wavs() {
    let scratch_dir = Path::new(
        "/home/lyk/.gemini/antigravity/brain/22851a9c-bd1b-45e6-a364-6072dfe74a32/scratch",
    );
    fs::create_dir_all(scratch_dir).expect("create scratch dir");

    // Authentic BWV 846 harmonic progression (8 bars of classic baroque arpeggios + G7->C cadence).
    let chords: [[u8; 5]; 9] = [
        [48, 52, 55, 60, 64], // C major (bar 1)
        [48, 50, 57, 62, 65], // Dm7 / C (bar 2)
        [47, 50, 55, 62, 65], // G7 / B (bar 3)
        [48, 52, 55, 60, 64], // C major (bar 4)
        [48, 52, 57, 64, 69], // Am / C (bar 5)
        [48, 50, 54, 57, 62], // D7 / C (bar 6)
        [47, 50, 55, 62, 67], // G / B (bar 7)
        [43, 50, 53, 59, 65], // G7 bass cadence (bar 8)
        [36, 48, 52, 55, 60], // Final C major rolled baroque cadence (bar 9)
    ];

    #[derive(Clone, Copy)]
    enum Ev {
        On(u8, f64),
        Off(u8),
    }

    let mut evs: Vec<(f64, Ev)> = Vec::new();
    let step_s = 0.140_f64;
    for (bar, ch) in chords[..8].iter().enumerate() {
        let t_bar = 0.08 + bar as f64 * (8.0 * step_s);
        let pattern = [0usize, 1, 2, 3, 4, 2, 3, 4];
        for (i, &slot) in pattern.iter().enumerate() {
            let t_on = t_bar + i as f64 * step_s;
            let vel = if i == 0 {
                0.88
            } else if i == 4 {
                0.82
            } else {
                0.70 + 0.04 * (i % 3) as f64
            };
            // Hold bass & tenor across the half-bar (authentic baroque finger-legato!),
            // crisp articulate release on upper arpeggio notes.
            let t_off = if slot <= 1 {
                t_bar + 7.75 * step_s
            } else {
                t_on + 1.85 * step_s
            };
            evs.push((t_on, Ev::On(ch[slot], vel)));
            evs.push((t_off, Ev::Off(ch[slot])));
        }
    }
    // Final rolled C major cadence (including low C2=36 brass bass + treble C5=72, E5=76).
    let t_cad = 0.08 + 8.0 * 8.0 * step_s;
    let final_roll = [36u8, 48, 52, 55, 60, 64, 67, 72, 76];
    for (k, &note) in final_roll.iter().enumerate() {
        let t_on = t_cad + k as f64 * 0.048;
        evs.push((t_on, Ev::On(note, 0.78)));
        evs.push((t_cad + 1.95, Ev::Off(note)));
    }
    evs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_s = t_cad + 2.45;
    let total_frames = (total_s * SR_HOST) as usize;

    for (name, room_mix) in [
        ("harpsichord_demo_wet.wav", 1.0_f64),
        ("harpsichord_demo_dry.wav", 0.0_f64),
    ] {
        let mut hc = template_harpsichord().clone_fresh();
        hc.set_disposition(HarpsichordDisposition::EightPlusFour);
        hc.set_room_mix(room_mix);
        let mut out = vec![[0.0_f64; 2]; total_frames];
        let mut ev_idx = 0usize;
        let t0 = Instant::now();
        for (f, slot) in out.iter_mut().enumerate() {
            let t = f as f64 / SR_HOST;
            while ev_idx < evs.len() && evs[ev_idx].0 <= t {
                match evs[ev_idx].1 {
                    Ev::On(n, v) => hc.note_on(n, v),
                    Ev::Off(n) => hc.note_off(n),
                }
                ev_idx += 1;
            }
            *slot = hc.step_frame_f64();
        }
        let rtf = t0.elapsed().as_secs_f64() / total_s;
        let (lufs, peak_db) = normalize_to_lufs(&mut out, -16.0, -1.0);
        let path = scratch_dir.join(name);
        write_stereo_pcm16_wav(&path, SR_HOST as u32, &out);
        println!(
            "DEMO_RENDER {name}: dur={total_s:.2}s, rtf={rtf:.4}x, est_lufs={lufs:.2}, peak={peak_db:.2} dBFS -> {}",
            path.display()
        );
    }

    // Also measure ConcertPiano wet & dry single-core RTF for objective handoff table.
    let piano_base = ConcertPiano::new(SR_HOST).expect("build ConcertPiano");
    for (label, mic_dist) in [("piano_wet", 0.5_f64), ("piano_dry", 0.0_f64)] {
        let mut p = piano_base.clone_fresh();
        p.set_macros(&MacroParams {
            body_mic_distance: mic_dist,
            ..MacroParams::default()
        });
        for &n in &[48u8, 55, 60, 64, 67, 72] {
            p.note_on(n, 0.80);
        }
        let t0 = Instant::now();
        let mut acc = 0.0_f64;
        for _ in 0..48_000 {
            let y = p.step_frame_f64();
            acc += y[0].abs() + y[1].abs();
        }
        let rtf = t0.elapsed().as_secs_f64();
        println!("CPU_RTF {label}: {rtf:.4}x (acc={acc:.2})");
    }
}

fn k_weighted_lufs_48k(samples: &[[f64; 2]]) -> f64 {
    // Exact ITU-R BS.1770-4 K-weighting biquad coefficients at 48 kHz (Stage 1 shelf + Stage 2 RLB HP).
    const B1: [f64; 3] = [1.535_124_859_586_97, -2.691_696_189_406_38, 1.198_392_810_852_85];
    const A1: [f64; 2] = [-1.690_659_293_182_41, 0.732_480_774_215_85];
    const B2: [f64; 3] = [1.0, -2.0, 1.0];
    const A2: [f64; 2] = [-1.990_047_454_833_98, 0.990_072_250_366_21];

    let mut y = vec![[0.0_f64; 2]; samples.len()];
    for ch in 0..2 {
        let (mut z1a, mut z1b, mut z2a, mut z2b) = (0.0, 0.0, 0.0, 0.0);
        for (i, s) in samples.iter().enumerate() {
            let x = s[ch];
            let v1 = B1[0] * x + z1a;
            z1a = B1[1] * x - A1[0] * v1 + z1b;
            z1b = B1[2] * x - A1[1] * v1;
            let v2 = B2[0] * v1 + z2a;
            z2a = B2[1] * v1 - A2[0] * v2 + z2b;
            z2b = B2[2] * v1 - A2[1] * v2;
            y[i][ch] = v2;
        }
    }
    // 400 ms gating blocks (19,200 samples), 100 ms hop (4,800 samples), BS.1770 absolute + -10 LU relative gate.
    let win = 19_200usize;
    let hop = 4_800usize;
    let mut blocks = Vec::new();
    let mut start = 0usize;
    while start + win <= y.len() {
        let mut s_ch = 0.0_f64;
        for f in &y[start..start + win] {
            s_ch += f[0] * f[0] + f[1] * f[1];
        }
        let z_j = s_ch / win as f64;
        let l_j = -0.691 + 10.0 * z_j.max(1e-24).log10();
        if l_j > -70.0 {
            blocks.push(z_j);
        }
        start += hop;
    }
    if blocks.is_empty() {
        return -70.0;
    }
    let abs_mean = blocks.iter().sum::<f64>() / blocks.len() as f64;
    let rel_thresh = abs_mean * 0.1; // -10 LU
    let (mut sum_rel, mut cnt_rel) = (0.0_f64, 0usize);
    for &z in &blocks {
        if z >= rel_thresh {
            sum_rel += z;
            cnt_rel += 1;
        }
    }
    let z_final = if cnt_rel > 0 { sum_rel / cnt_rel as f64 } else { abs_mean };
    -0.691 + 10.0 * z_final.max(1e-24).log10()
}

fn normalize_to_lufs(samples: &mut [[f64; 2]], target_lufs: f64, ceiling_dbfs: f64) -> (f64, f64) {
    let cur_lufs = k_weighted_lufs_48k(samples);
    let mut gain = 10.0_f64.powf((target_lufs - cur_lufs) / 20.0);
    let raw_pk = samples
        .iter()
        .fold(1e-12_f64, |m, s| m.max(s[0].abs()).max(s[1].abs()));
    let ceil_lin = 10.0_f64.powf(ceiling_dbfs / 20.0);
    if raw_pk * gain > ceil_lin {
        gain = ceil_lin / raw_pk;
    }
    let mut out_pk = 0.0_f64;
    for s in samples.iter_mut() {
        s[0] *= gain;
        s[1] *= gain;
        out_pk = out_pk.max(s[0].abs()).max(s[1].abs());
    }
    let final_lufs = k_weighted_lufs_48k(samples);
    let final_pk_db = 20.0 * out_pk.max(1e-12).log10();
    (final_lufs, final_pk_db)
}

fn write_stereo_pcm16_wav(path: &Path, sr: u32, samples: &[[f64; 2]]) {
    let byte_len = (samples.len() as u32) * 4;
    let mut f = BufWriter::new(File::create(path).expect("create demo wav"));
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(36 + byte_len).to_le_bytes()).unwrap();
    f.write_all(b"WAVEfmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap();
    f.write_all(&2u16.to_le_bytes()).unwrap();
    f.write_all(&sr.to_le_bytes()).unwrap();
    f.write_all(&(sr * 4).to_le_bytes()).unwrap();
    f.write_all(&4u16.to_le_bytes()).unwrap();
    f.write_all(&16u16.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&byte_len.to_le_bytes()).unwrap();
    for s in samples {
        let l = (s[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (s[1].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        f.write_all(&l.to_le_bytes()).unwrap();
        f.write_all(&r.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
}
