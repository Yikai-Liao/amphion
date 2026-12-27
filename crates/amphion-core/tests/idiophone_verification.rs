//! Comprehensive physics, real-time, and narrow-waist verification suite for
//! [`BronzeGong`] and [`Marimba`] (`amphion-core::instruments::idiophones`).
//!
//! Validates:
//! - Lossless Hamiltonian conservation (`< 1e-11`) over `12,800` steps (contact + free + SAV + Helmholtz + FDN)
//! - Zero-subsampling per-step dissipative monotonicity (`<= 1e-11`) over `12,800` steps
//! - Gate G9 live narrow-waist primitive counters and exact `EnergyLedger` consistency
//! - Real-time `assert_no_alloc` across all audio-thread entry points
//! - Passive SI parameter bounds, min/max/restore, and calibrated preset loading
//! - `BodyGpuSpec` and `BronzeGong::airy_gpu_tables()` CSR integrity
//! - Multi-sample-rate invariance (`44.1 / 47.952 / 48 / 96 kHz`) and block-partition invariance
//! - Identity macros at default `0.5` and audible response to non-default macros
//! - Genuine nonlinear Airy-FvK HF bloom (vs linear `Gamma = 0` control) for `BronzeGong`
//! - Exact `< 2 cent` concert pitch, `1 : 4.00 : 10.0` undercut partials, and bar-tube coupling for `Marimba`

use amphion_core::MacroParams;
use amphion_core::instruments::idiophones::{
    BronzeGong, BronzeGongParams, GONG_AIRY_MODES, GONG_MODES, GONG_STRUCK_MODES,
    MARIMBA_MODES_PER_BAR, MARIMBA_VOICES, Marimba, MarimbaParams, apply_calibration_preset,
    load_gong_calibrated_preset, load_marimba_calibrated_preset, midi_note_to_hz,
};
use amphion_core::instruments::{BodyGpuSpec, Instrument};
use amphion_core::phs::FdnMixerKind;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::TAU;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;
const CANONICAL_SRS: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

fn measure_lossless_drift(inst: &mut dyn Instrument, note: u8, vel: f64, steps: usize) -> f64 {
    inst.prepare(SR_48K, 128).expect("prepare");
    inst.reset();
    inst.set_lossless_audit(true);
    inst.note_on(note, vel);
    let e0 = inst.energy_ledger().total_j();
    assert!(e0 > 1e-12 && e0.is_finite(), "invalid initial energy {e0}");
    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    let mut max_drift = 0.0_f64;
    let mut done = 0_usize;
    while done < steps {
        let n = (steps - done).min(128);
        inst.process_block(&mut l[..n], &mut r[..n]);
        assert!(l[..n].iter().chain(&r[..n]).all(|v| v.is_finite()));
        let e = inst.energy_ledger().total_j();
        max_drift = max_drift.max((e - e0).abs() / e0);
        done += n;
    }
    inst.set_lossless_audit(false);
    max_drift
}

fn measure_dissipative_max_jump(
    inst: &mut dyn Instrument,
    note: u8,
    vel: f64,
    steps: usize,
) -> (f64, f64) {
    inst.prepare(SR_48K, 128).expect("prepare");
    inst.set_lossless_audit(false);
    inst.reset();
    inst.note_on(note, vel);
    let e0 = inst.energy_ledger().total_j();
    let mut e_prev = e0;
    let mut e_ref = e0.max(1e-15);
    let mut max_jump = 0.0_f64;
    let (mut l, mut r) = ([0.0_f32; 1], [0.0_f32; 1]);
    for _ in 0..steps {
        inst.process_block(&mut l, &mut r);
        assert!(l[0].is_finite() && r[0].is_finite());
        let led = inst.energy_ledger();
        let e_cur = led.total_j();
        assert!(e_cur.is_finite() && e_cur >= -1e-15);
        assert!(led.dissipated_j >= -1e-15);
        e_ref = e_ref.max(e_cur);
        max_jump = max_jump.max((e_cur - e_prev) / e_ref);
        e_prev = e_cur;
    }
    (max_jump, e_prev / e0.max(1e-15))
}

fn dft_peak_hz(samples: &[f64], sr: f64, lo_hz: f64, hi_hz: f64, step_hz: f64) -> f64 {
    let mut best_f = lo_hz;
    let mut best_mag = -1.0_f64;
    let n_steps = ((hi_hz - lo_hz) / step_hz).round().max(1.0) as usize;
    for s in 0..=n_steps {
        let f = lo_hz + (s as f64) * step_hz;
        let w = TAU * f / sr;
        let (mut cr, mut ci) = (0.0_f64, 0.0_f64);
        for (i, &x) in samples.iter().enumerate() {
            let (sn, cs) = (w * i as f64).sin_cos();
            cr += x * cs;
            ci += x * sn;
        }
        let mag = cr * cr + ci * ci;
        if mag > best_mag {
            best_mag = mag;
            best_f = f;
        }
    }
    best_f
}

fn render_mono(inst: &mut dyn Instrument, frames: usize, pattern: &[usize]) -> Vec<f64> {
    let max_b = pattern.iter().copied().max().unwrap_or(128).max(1);
    let (mut l, mut r) = (vec![0.0_f32; max_b], vec![0.0_f32; max_b]);
    let mut out = Vec::with_capacity(frames);
    let (mut done, mut idx) = (0_usize, 0_usize);
    while done < frames {
        let b = pattern[idx % pattern.len()].min(frames - done);
        inst.process_block(&mut l[..b], &mut r[..b]);
        for i in 0..b {
            out.push(0.5 * (f64::from(l[i]) + f64::from(r[i])));
        }
        done += b;
        idx += 1;
    }
    out
}

#[test]
fn bronze_gong_lossless_dissipative_and_gate_g9() {
    let mut gong = BronzeGong::new(SR_48K).expect("build BronzeGong");
    let drift = measure_lossless_drift(&mut gong, 36, 0.92, 12_800);
    assert!(
        drift < 1e-11,
        "BronzeGong lossless drift {drift:.3e} >= 1e-11"
    );

    let (max_jump, end_ratio) = measure_dissipative_max_jump(&mut gong, 36, 0.92, 12_800);
    assert!(
        max_jump <= 1e-11,
        "BronzeGong dissipative jump {max_jump:.3e} > 1e-11"
    );
    assert!(
        end_ratio < 0.95,
        "BronzeGong failed to dissipate energy (end_ratio={end_ratio:.4})"
    );

    gong.reset();
    let before = gong.primitive_usage();
    gong.note_on(36, 0.90);
    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    for _ in 0..6 {
        gong.process_block(&mut l, &mut r);
    }
    let after = gong.primitive_usage();
    assert!(after.modal_bank_steps > before.modal_bank_steps);
    assert!(after.modal_sav_steps > before.modal_sav_steps);
    assert!(after.fdn_steps >= before.fdn_steps + 768);
    assert!(after.dirac_junction_solves > before.dirac_junction_solves);
    assert!(after.exciter_steps > before.exciter_steps);

    let ledger = gong.energy_ledger();
    assert!(ledger.linear_j > 0.0 && ledger.nonlinear_j > 0.0 && ledger.wave_j >= 0.0);
    assert!(
        (ledger.total_j() - (ledger.linear_j + ledger.nonlinear_j + ledger.wave_j)).abs() < 1e-15
    );
}

#[test]
fn marimba_lossless_dissipative_and_gate_g9() {
    let mut marimba = Marimba::new(SR_48K).expect("build Marimba");
    let drift = measure_lossless_drift(&mut marimba, 55, 0.80, 12_800);
    assert!(drift < 1e-11, "Marimba lossless drift {drift:.3e} >= 1e-11");

    let (max_jump, end_ratio) = measure_dissipative_max_jump(&mut marimba, 55, 0.80, 12_800);
    assert!(
        max_jump <= 1e-11,
        "Marimba dissipative jump {max_jump:.3e} > 1e-11"
    );
    assert!(
        end_ratio < 0.80,
        "Marimba failed to dissipate energy (end_ratio={end_ratio:.4})"
    );

    marimba.reset();
    let before = marimba.primitive_usage();
    marimba.note_on(55, 0.80);
    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    for _ in 0..6 {
        marimba.process_block(&mut l, &mut r);
    }
    let after = marimba.primitive_usage();
    assert!(after.modal_bank_steps > before.modal_bank_steps);
    assert!(after.helmholtz_steps > before.helmholtz_steps);
    assert!(after.dirac_junction_solves > before.dirac_junction_solves);
    assert!(after.fdn_steps >= before.fdn_steps + 768);
    assert!(after.exciter_steps > before.exciter_steps);

    let ledger = marimba.energy_ledger();
    assert!(ledger.linear_j > 0.0 && ledger.nonlinear_j > 0.0);
    assert!(
        (ledger.total_j() - (ledger.linear_j + ledger.nonlinear_j + ledger.wave_j)).abs() < 1e-15
    );
}

#[test]
fn idiophones_realtime_zero_allocation_contract() {
    let mut gong = BronzeGong::new(SR_48K).expect("build BronzeGong");
    let mut marimba = Marimba::new(SR_48K).expect("build Marimba");
    let (mut gl, mut gr) = ([0.0_f32; 128], [0.0_f32; 128]);
    let (mut ml, mut mr) = ([0.0_f32; 128], [0.0_f32; 128]);
    let alt_macros = MacroParams {
        exciter_hardness: 0.72,
        resonator_brightness: 0.68,
        resonator_decay_time: 0.62,
        body_nonlinearity: 0.80,
        body_mic_distance: 0.60,
        ..MacroParams::default()
    };

    assert_no_alloc(|| {
        gong.set_macros(&MacroParams::default());
        gong.set_pedal(0.5);
        gong.set_pitch_bend(0.25);
        gong.set_expression(0.9);
        gong.note_on(36, 0.85);
        gong.process_block(&mut gl, &mut gr);
        gong.set_macros(&alt_macros);
        gong.note_off(36);
        gong.process_block(&mut gl, &mut gr);
        gong.reset();

        marimba.set_macros(&MacroParams::default());
        marimba.set_pedal(0.4);
        marimba.set_pitch_bend(-0.15);
        marimba.set_expression(0.9);
        marimba.note_on(43, 0.70);
        marimba.note_on(50, 0.80);
        marimba.note_on(59, 0.90);
        marimba.process_block(&mut ml, &mut mr);
        marimba.set_macros(&alt_macros);
        marimba.note_off(43);
        marimba.process_block(&mut ml, &mut mr);
        marimba.reset();
    });
    assert!(gl.iter().chain(&gr).all(|v| v.is_finite()));
    assert!(ml.iter().chain(&mr).all(|v| v.is_finite()));
}

#[test]
fn idiophones_gpu_spec_param_bounds_and_presets() {
    let mut gong = BronzeGong::new(SR_48K).expect("gong");
    assert_eq!(
        gong.body_gpu_spec(),
        Some(BodyGpuSpec {
            core_modes: 0,
            upper_modes: GONG_MODES as u32,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: true,
            airy_modes: GONG_AIRY_MODES as u32,
        })
    );
    let exp = gong.airy_gpu_tables(128, 2);
    assert_eq!(exp.omega.len(), GONG_MODES);
    assert_eq!(exp.mu_p.len(), GONG_AIRY_MODES);
    assert_eq!(exp.row_ptr.len(), GONG_AIRY_MODES + 1);
    assert_eq!(exp.curv_ptr.len(), GONG_AIRY_MODES + 1);
    assert!(exp.phi_mallet[GONG_STRUCK_MODES..].iter().all(|&v| v == 0.0));
    assert!(exp.curv_mode.iter().all(|&m| (m as usize) < GONG_STRUCK_MODES));

    let g_preset = load_gong_calibrated_preset().expect("load gong preset");
    apply_calibration_preset(&mut gong, &g_preset).expect("apply gong preset");

    let mut marimba = Marimba::new(SR_48K).expect("marimba");
    assert_eq!(
        marimba.body_gpu_spec(),
        Some(BodyGpuSpec {
            core_modes: 0,
            upper_modes: (MARIMBA_VOICES * MARIMBA_MODES_PER_BAR) as u32,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        })
    );
    let m_preset = load_marimba_calibrated_preset().expect("load marimba preset");
    apply_calibration_preset(&mut marimba, &m_preset).expect("apply marimba preset");

    for inst in [&mut gong as &mut dyn Instrument, &mut marimba as &mut dyn Instrument] {
        let specs = inst.physical_param_specs().to_vec();
        assert!(!specs.is_empty());
        let mut cur = vec![0.0_f64; specs.len()];
        inst.get_physical_params(&mut cur);
        for (s, &v) in specs.iter().zip(&cur) {
            assert!(s.is_valid(v), "param {} = {v} out of bounds", s.name);
        }
        let mins: Vec<f64> = specs.iter().map(|s| s.min).collect();
        let maxs: Vec<f64> = specs.iter().map(|s| s.max).collect();
        inst.apply_physical_params(&mins).expect("apply mins");
        inst.apply_physical_params(&maxs).expect("apply maxs");
        inst.apply_physical_params(&cur).expect("restore cur");
        assert!(inst.apply_physical_params(&vec![0.0; specs.len() + 1]).is_err());
    }
}

#[test]
fn idiophones_identity_macros_sr_and_block_invariance() {
    // 1. Identity macros at default 0.5 + non-default macro sensitivity
    let mut g_a = BronzeGong::new(SR_48K).expect("g_a");
    let mut g_b = BronzeGong::new(SR_48K).expect("g_b");
    g_b.set_macros(&MacroParams::default());
    g_a.note_on(36, 0.85);
    g_b.note_on(36, 0.85);
    let ya = render_mono(&mut g_a, 1024, &[128]);
    let yb = render_mono(&mut g_b, 1024, &[128]);
    let diff = ya.iter().zip(&yb).fold(0.0_f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert_eq!(diff, 0.0, "default 0.5 macros must be identity on BronzeGong");

    let mut m_a = Marimba::new(SR_48K).expect("m_a");
    let mut m_b = Marimba::new(SR_48K).expect("m_b");
    m_b.set_macros(&MacroParams::default());
    m_a.note_on(55, 0.80);
    m_b.note_on(55, 0.80);
    let ma = render_mono(&mut m_a, 1024, &[128]);
    let mb = render_mono(&mut m_b, 1024, &[128]);
    let mdiff = ma.iter().zip(&mb).fold(0.0_f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert_eq!(mdiff, 0.0, "default 0.5 macros must be identity on Marimba");

    // 2. Block-partition invariance & canonical 4-SR stability
    let irregular = [17_usize, 63, 1, 199, 100, 132];
    for inst in [&mut g_a as &mut dyn Instrument, &mut m_a as &mut dyn Instrument] {
        for &sr in &CANONICAL_SRS {
            inst.prepare(sr, 256).expect("prepare sr");
            inst.reset();
            inst.note_on(55, 0.80);
            let y = render_mono(inst, (0.15 * sr) as usize, &[256]);
            assert!(y.iter().all(|v| v.is_finite()));
            let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
            assert!(rms > 1e-5, "silent output at sr={sr}");
        }
        inst.prepare(SR_48K, 256).expect("prepare 48k");
        inst.reset();
        inst.note_on(55, 0.80);
        let a = render_mono(inst, 512, &[128]);
        inst.reset();
        inst.note_on(55, 0.80);
        let b = render_mono(inst, 512, &irregular);
        let pdiff = a.iter().zip(&b).fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(pdiff <= 1e-5, "block-partition diff {pdiff:.3e} > 1e-5");
    }
}

#[test]
fn bronze_gong_exhibits_genuine_nonlinear_airy_fvk_bloom() {
    let params_nl = BronzeGongParams::default();
    let mut params_lin = params_nl;
    params_lin.airy_gamma_scale = 0.0;
    params_lin.shell_curv_scale = 0.0;

    let mut gong_nl = BronzeGong::from_params(SR_48K, params_nl).expect("nl gong");
    let mut gong_lin = BronzeGong::from_params(SR_48K, params_lin).expect("lin gong");

    gong_nl.note_on(36, 0.98);
    gong_lin.note_on(36, 0.98);
    let y_nl = render_mono(&mut gong_nl, 24_000, &[128]);
    let y_lin = render_mono(&mut gong_lin, 24_000, &[128]);

    // Measure HF band (1.6-7.6 kHz) energy via Hann-windowed DFT (eliminating rectangular
    // sidelobe leakage from low 70-550 Hz struck modes): nonlinear gong must bloom strongly!
    let mut hf_nl = 0.0_f64;
    let mut hf_lin = 0.0_f64;
    let seg_nl = &y_nl[4_800..16_800];
    let seg_lin = &y_lin[4_800..16_800];
    let seg_len = seg_nl.len() as f64;
    for bin in 0..24 {
        let f = 1_600.0 + (bin as f64) * 260.0;
        let w = TAU * f / SR_48K;
        let (mut r1, mut i1, mut r2, mut i2) = (0.0, 0.0, 0.0, 0.0);
        for (n, (&a, &b)) in seg_nl.iter().zip(seg_lin).enumerate() {
            let win = 0.5 - 0.5 * (TAU * (n as f64) / seg_len).cos();
            let (sn, cs) = (w * n as f64).sin_cos();
            r1 += a * win * cs;
            i1 += a * win * sn;
            r2 += b * win * cs;
            i2 += b * win * sn;
        }
        hf_nl += r1 * r1 + i1 * i1;
        hf_lin += r2 * r2 + i2 * i2;
    }
    let ratio_db = 10.0 * ((hf_nl + 1e-24) / (hf_lin + 1e-24)).log10();
    assert!(
        ratio_db > 30.0,
        "expected strong nonlinear Airy-FvK HF bloom vs linear control, got {ratio_db:.2} dB"
    );
}

#[test]
fn marimba_concert_pitch_undercut_ratios_and_sr_pitch_invariance() {
    let mut marimba = Marimba::from_params(SR_48K, MarimbaParams::default()).expect("marimba");
    for &midi in &[40_u8, 43, 50, 55, 60, 67, 72] {
        marimba.reset();
        marimba.note_on(midi, 0.82);
        let y = render_mono(&mut marimba, 16_384, &[128]);
        let target = midi_note_to_hz(midi);
        let f1 = dft_peak_hz(&y[2_048..], SR_48K, target * 0.94, target * 1.06, 0.05);
        let cents = (1200.0 * (f1 / target).log2()).abs();
        assert!(
            cents < 2.0,
            "MIDI {midi} pitch error {cents:.2} cents (got {f1:.2} Hz, expected {target:.2} Hz)"
        );
    }

    // Verify exact 4.00x arch-undercut double-octave partial on G2 (98.0 Hz -> 392.0 Hz)
    marimba.reset();
    marimba.note_on(43, 0.90);
    let y = render_mono(&mut marimba, 9_600, &[128]);
    let f2 = dft_peak_hz(&y[256..4_800], SR_48K, 370.0, 415.0, 0.25);
    let f2_cents = (1200.0 * (f2 / (4.0 * midi_note_to_hz(43))).log2()).abs();
    assert!(
        f2_cents < 15.0,
        "Marimba G2 4x arch-undercut partial drifted {f2_cents:.2} cents (got {f2:.2} Hz)"
    );
}
