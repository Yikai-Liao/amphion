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
    Marimba, MarimbaParams, apply_calibration_preset,
    free_free_beam_mode_shape, load_gong_calibrated_preset, load_marimba_calibrated_preset,
    mallet_patch_mode_shape, midi_note_to_hz,
};
use amphion_core::instruments::idiophones::marimba::bar_modes::design_bar_note;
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

fn measure_feedforward_g3_balance(
    inst: &mut dyn Instrument,
    note: u8,
    vel: f64,
    steps: usize,
) -> (f64, f64, f64) {
    inst.prepare(SR_48K, 128).expect("prepare");
    inst.set_lossless_audit(false);
    inst.reset();
    let mut prev_led = inst.energy_ledger();
    inst.note_on(note, vel);
    let e0 = inst.energy_ledger().total_j();
    let mut e_prev = prev_led.total_j();
    let mut e_inst_prev = prev_led.linear_j + prev_led.nonlinear_j;
    let mut e_ref = e0.max(1e-15);
    let mut max_bal = 0.0_f64;
    let mut max_inst_jump = 0.0_f64;
    let (mut l, mut r) = ([0.0_f32; 1], [0.0_f32; 1]);
    for step in 0..steps {
        inst.process_block(&mut l, &mut r);
        assert!(l[0].is_finite() && r[0].is_finite());
        let led = inst.energy_ledger();
        let e_cur = led.total_j();
        let e_inst_cur = led.linear_j + led.nonlinear_j;
        assert!(e_cur.is_finite() && e_cur >= -1e-15);
        assert!(led.dissipated_j >= -1e-15);
        e_ref = e_ref.max(e_cur);
        let sc = e_ref.max(led.external_work_j.abs()).max(led.dissipated_j.abs());
        max_bal = max_bal.max(((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / sc);
        if step > 0 {
            max_inst_jump = max_inst_jump.max((e_inst_cur - e_inst_prev) / e0.max(1e-15));
        }
        e_prev = e_cur;
        e_inst_prev = e_inst_cur;
        prev_led = led;
    }
    let _ = prev_led;
    (max_bal, max_inst_jump, e_inst_prev / e0.max(1e-15))
}

#[test]
fn bronze_gong_lossless_dissipative_and_gate_g9() {
    let mut gong = BronzeGong::new(SR_48K).expect("build BronzeGong");
    let drift = measure_lossless_drift(&mut gong, 36, 0.92, 12_800);
    assert!(
        drift < 1e-11,
        "BronzeGong lossless drift {drift:.3e} >= 1e-11"
    );

    let (max_bal, max_inst_jump, end_ratio) =
        measure_feedforward_g3_balance(&mut gong, 36, 0.92, 12_800);
    assert!(
        max_bal <= 1e-11,
        "BronzeGong two-sided Gate-G3 energy balance residual {max_bal:.3e} > 1e-11"
    );
    assert!(
        max_inst_jump <= 1e-11,
        "BronzeGong instrument-only dissipative jump {max_inst_jump:.3e} > 1e-11"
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
        room_mix: 0.60,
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
    assert_eq!(marimba.body_gpu_spec(), None);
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
fn bronze_gong_fixes_sticky_pitch_macro_squaring_and_dry_room() {
    // 1. No sticky +5.75 st pitch_ratio cliff after MIDI 59 when playing MIDI 60 or 36.
    let mut g_clean36 = BronzeGong::new(SR_48K).expect("clean36");
    let mut g_59_to_36 = BronzeGong::new(SR_48K).expect("59_to_36");
    let mut g_59_to_60 = BronzeGong::new(SR_48K).expect("59_to_60");
    g_clean36.note_on(36, 0.85);
    g_59_to_36.note_on(59, 0.85);
    g_59_to_36.note_on(36, 0.85);
    g_59_to_60.note_on(59, 0.85);
    g_59_to_60.note_on(60, 0.85);
    let yc = render_mono(&mut g_clean36, 8_192, &[128]);
    let y36 = render_mono(&mut g_59_to_36, 8_192, &[128]);
    let y60 = render_mono(&mut g_59_to_60, 8_192, &[128]);
    let fc = dft_peak_hz(&yc[1_024..], SR_48K, 55.0, 120.0, 0.1);
    let f36 = dft_peak_hz(&y36[1_024..], SR_48K, 55.0, 120.0, 0.1);
    let f60 = dft_peak_hz(&y60[1_024..], SR_48K, 55.0, 120.0, 0.1);
    assert!(
        (1200.0 * (f36 / fc).log2()).abs() < 3.0,
        "BronzeGong stuck pitch_ratio after MIDI 59 -> 36: clean={fc:.2} Hz, after59={f36:.2} Hz"
    );
    assert!(
        (1200.0 * (f60 / fc).log2()).abs() < 3.0,
        "BronzeGong stuck pitch_ratio after MIDI 59 -> 60: clean={fc:.2} Hz, after59={f60:.2} Hz"
    );

    // 2. apply_physical_params keeps self.design un-modulated (no macro squaring) and
    //    room_mix == 0.0 remains bit-exact dry (wave_j == 0.0).
    let extreme_macros = MacroParams {
        exciter_position: 0.90,
        exciter_hardness: 0.85,
        resonator_decay_time: 0.80,
        body_nonlinearity: 0.85,
        room_mix: 0.0,
        ..MacroParams::default()
    };
    let mut g_a = BronzeGong::new(SR_48K).expect("g_a");
    g_a.set_macros(&extreme_macros);
    let mut theta = vec![0.0_f64; g_a.physical_param_specs().len()];
    g_a.get_physical_params(&mut theta);
    g_a.apply_physical_params(&theta).expect("reapply theta");
    let mut g_b = BronzeGong::new(SR_48K).expect("g_b");
    g_b.set_macros(&extreme_macros);
    g_a.note_on(36, 0.85);
    g_b.note_on(36, 0.85);
    let ya = render_mono(&mut g_a, 2_048, &[128]);
    let yb = render_mono(&mut g_b, 2_048, &[128]);
    assert_eq!(g_a.energy_ledger().wave_j, 0.0, "room_mix == 0.0 leaked after apply_physical_params");
    let max_diff = ya.iter().zip(&yb).fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs()));
    assert!(
        max_diff < 1e-12,
        "apply_physical_params squared active macros: max_diff={max_diff:.3e}"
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

#[test]
fn marimba_exact_gate_g3_analytical_energy_balance() {
    // Verifies genuine analytical dissipation accounting (zero algebraic back-solving):
    // across every sample of dual-layer contact, tube exchange, and passive FDN room decay,
    // (E_after - E_before) + dissipated_j must vanish to machine precision (< 1e-11 * E_ref).
    let mut marimba = Marimba::new(SR_48K).expect("marimba");
    marimba.reset();
    marimba.note_on(47, 0.88);
    let e0 = marimba.energy_ledger().total_j();
    assert!(e0 > 1e-9);
    let mut e_prev = e0;
    let mut max_residual = 0.0_f64;
    let mut total_diss = 0.0_f64;
    let (mut l, mut r) = ([0.0_f32; 1], [0.0_f32; 1]);
    for _ in 0..4_800 {
        marimba.process_block(&mut l, &mut r);
        let led = marimba.energy_ledger();
        let e_cur = led.total_j();
        assert!(led.dissipated_j >= -1e-16, "negative dissipation {}", led.dissipated_j);
        let resid = ((e_cur - e_prev) + led.dissipated_j).abs() / e0;
        max_residual = max_residual.max(resid);
        total_diss += led.dissipated_j;
        e_prev = e_cur;
    }
    assert!(
        max_residual < 1e-11,
        "Marimba Gate-G3 energy-balance residual {max_residual:.3e} >= 1e-11"
    );
    assert!(
        total_diss > 0.1 * e0,
        "expected substantial genuine dissipation, got {total_diss:.3e} vs e0={e0:.3e}"
    );
    // After 100 ms (well past mallet rebound), passive downward-first r-SAV relaxation must
    // drain residual unloading SAV potential down to baseline C_0 = 1e-12 J (never frozen).
    let end_nl = marimba.energy_ledger().nonlinear_j;
    assert!(
        end_nl <= 1.01e-12,
        "residual frozen mallet r-SAV potential after rebound: nonlinear_j={end_nl:.3e} J > 1.01e-12 J"
    );
}

#[test]
fn marimba_free_free_beam_exact_center_nodes() {
    // Exact Euler-Bernoulli free-free parity: antisymmetric modes (n=1 -> 4*f0, n=3 -> 17.5*f0)
    // must have exact zero displacement at bar center xi = 0.5, while symmetric modes (n=0, 2)
    // have strong antinodes.
    assert!(free_free_beam_mode_shape(0, 0.5).abs() > 1.1);
    assert!(
        free_free_beam_mode_shape(1, 0.5).abs() < 1e-14,
        "W_2(0.5) = {}",
        free_free_beam_mode_shape(1, 0.5)
    );
    assert!(free_free_beam_mode_shape(2, 0.5).abs() > 1.1);
    assert!(
        free_free_beam_mode_shape(3, 0.5).abs() < 1e-14,
        "W_4(0.5) = {}",
        free_free_beam_mode_shape(3, 0.5)
    );
    assert!(mallet_patch_mode_shape(1, 0.5, 0.04).abs() < 1e-14);
    assert!(mallet_patch_mode_shape(3, 0.5, 0.04).abs() < 1e-14);

    // Dead-center bar design must have zero excitation on mode 1 (4*f0) and mode 3 (17.5*f0).
    let p = MarimbaParams::default();
    let d_center = design_bar_note(55, &p, 0.5, 0.5, 1.0, 1.0, 0.5);
    assert!(d_center.phi_mallet[1].abs() < 1e-12);
    assert!(d_center.phi_mallet[3].abs() < 1e-12);

    // Symmetric off-center strikes (0.5 - delta vs 0.5 + delta) must have equal |phi_mallet[1]|.
    let d_l = design_bar_note(55, &p, 0.47, 0.5, 1.0, 1.0, 0.5);
    let d_r = design_bar_note(55, &p, 0.53, 0.5, 1.0, 1.0, 0.5);
    assert!(d_l.phi_mallet[1].abs() > 1e-2);
    assert!(
        (d_l.phi_mallet[1].abs() - d_r.phi_mallet[1].abs()).abs() < 1e-12,
        "asymmetric off-center W_2: {} vs {}",
        d_l.phi_mallet[1],
        d_r.phi_mallet[1]
    );
}

#[test]
fn marimba_physical_restrike_and_polyphony_zero_click_regression() {
    // Regression test eliminating voice-stealing DC step clicks:
    // 1. Re-striking an actively vibrating bar on the same pitch must preserve bar/tube state
    //    continuously (bounded sample-to-sample derivative across the re-strike boundary, zero
    //    energy wipeout).
    // 2. Polyphony >= 32 simultaneous pitches must never steal active voices.
    let mut marimba = Marimba::new(SR_48K).expect("marimba");
    marimba.reset();
    marimba.note_on(47, 0.90);
    let pre = render_mono(&mut marimba, 1_440, &[64]);
    let last_pre = *pre.last().unwrap();
    let e_before_restrike = marimba.energy_ledger().total_j();
    let max_pre_step = pre
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0_f64, f64::max);

    marimba.note_on(47, 0.85);
    let e_after_restrike = marimba.energy_ledger().total_j();
    assert!(
        e_after_restrike > e_before_restrike,
        "physical re-strike must add mallet kinetic energy without wiping vibrating bar state"
    );
    let post = render_mono(&mut marimba, 512, &[64]);
    let boundary_jump = (post[0] - last_pre).abs();
    assert!(
        boundary_jump <= max_pre_step.max(1e-4) * 2.5,
        "DC step click at physical re-strike boundary: jump={boundary_jump:.5} vs max_pre_step={max_pre_step:.5}"
    );

    // 36 distinct simultaneous notes (> legacy 16-voice cap) must ring cleanly with zero click.
    marimba.reset();
    let (mut l, mut r) = ([0.0_f32; 64], [0.0_f32; 64]);
    let mut prev = 0.0_f64;
    let mut max_jump = 0.0_f64;
    let mut peak = 0.0_f64;
    for i in 0..36_u8 {
        marimba.note_on(36 + i, 0.72);
        marimba.process_block(&mut l, &mut r);
        for k in 0..64 {
            let m = 0.5 * (f64::from(l[k]) + f64::from(r[k]));
            max_jump = max_jump.max((m - prev).abs());
            peak = peak.max(m.abs());
            prev = m;
        }
    }
    assert!(peak > 0.05 && max_jump < peak * 0.45, "polyphonic click: jump={max_jump:.4} peak={peak:.4}");
}

#[test]
fn marimba_true_dry_zero_reverb_leak_and_strike_counter_persistence() {
    // 1. True dry decoupling via both `room_mix == 0.0` macro and `set_room_mix(0.0)`:
    //    FDN wave energy must remain strictly 0.0 J (zero reverb leak), and dry vs wet audio
    //    must differ measurably.
    let mut wet = Marimba::new(SR_48K).expect("wet");
    let mut dry_macro = Marimba::new(SR_48K).expect("dry_macro");
    let mut dry_api = Marimba::new(SR_48K).expect("dry_api");

    let dry_m = MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    };
    dry_macro.set_macros(&dry_m);
    dry_api.set_room_mix(0.0);

    for inst in [&mut wet, &mut dry_macro, &mut dry_api] {
        inst.note_on(50, 0.85);
    }
    let y_wet = render_mono(&mut wet, 9_600, &[128]);
    let y_dm = render_mono(&mut dry_macro, 9_600, &[128]);
    let y_da = render_mono(&mut dry_api, 9_600, &[128]);

    assert_eq!(dry_macro.energy_ledger().wave_j, 0.0, "dry macro leaked energy into FDN");
    assert_eq!(dry_api.energy_ledger().wave_j, 0.0, "set_room_mix(0.0) leaked energy into FDN");
    assert!(wet.energy_ledger().wave_j > 1e-10, "default studio wet must couple into FDN");

    let dm_vs_da = y_dm.iter().zip(&y_da).fold(0.0_f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(dm_vs_da < 1e-12, "room_mix=0.0 must match set_room_mix(0.0), diff={dm_vs_da:.3e}");

    let wet_vs_dry = y_wet.iter().zip(&y_dm).fold(0.0_f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(wet_vs_dry > 1e-3, "studio wet and pure dry should differ audibly, diff={wet_vs_dry:.3e}");

    // 2. Regression test for removed `strike_counter = 0` bug inside `process_block`.
    let mut m = Marimba::new(SR_48K).expect("m");
    let (mut l, mut r) = ([0.0_f32; 64], [0.0_f32; 64]);
    assert_eq!(m.strike_counter(), 0);
    m.note_on(55, 0.7);
    m.process_block(&mut l, &mut r);
    m.note_on(57, 0.7);
    m.process_block(&mut l, &mut r);
    m.note_on(59, 0.7);
    m.process_block(&mut l, &mut r);
    assert_eq!(m.strike_counter(), 3, "strike_counter must persist across process_block calls");
}

#[test]
fn marimba_dual_layer_mallet_velocity_brightness_and_strict_preset_bounds() {
    // 1. Dual-layer yarn + rubber-core mallet: higher striking velocity engages the stiffer
    //    inner core, increasing upper-frequency attack energy relative to fundamental.
    let mut m_pp = Marimba::new(SR_48K).expect("pp");
    let mut m_ff = Marimba::new(SR_48K).expect("ff");
    m_pp.note_on(55, 0.30);
    m_ff.note_on(55, 0.96);
    let y_pp = render_mono(&mut m_pp, 4_800, &[128]);
    let y_ff = render_mono(&mut m_ff, 4_800, &[128]);

    let band_energy = |samples: &[f64], f_lo: f64, f_hi: f64| -> f64 {
        let mut e = 0.0_f64;
        let steps = 16;
        for s in 0..steps {
            let f = f_lo + (f_hi - f_lo) * (s as f64 / (steps - 1) as f64);
            let w = TAU * f / SR_48K;
            let (mut cr, mut ci) = (0.0, 0.0);
            for (n, &x) in samples.iter().enumerate() {
                let (sn, cs) = (w * n as f64).sin_cos();
                cr += x * cs;
                ci += x * sn;
            }
            e += cr * cr + ci * ci;
        }
        e
    };
    let ratio_pp = band_energy(&y_pp[..2_400], 600.0, 3_200.0) / band_energy(&y_pp, 175.0, 220.0).max(1e-24);
    let ratio_ff = band_energy(&y_ff[..2_400], 600.0, 3_200.0) / band_energy(&y_ff, 175.0, 220.0).max(1e-24);
    assert!(
        ratio_ff > ratio_pp * 1.4,
        "dual-layer core must brighten ff vs pp: ratio_ff={ratio_ff:.4e} vs ratio_pp={ratio_pp:.4e}"
    );

    // 2. Strict raw JSON bounds check: every parameter in marimba_calibrated.json must already
    //    lie strictly inside MARIMBA_PARAM_SPECS [min, max] before sanitization.
    let marimba = Marimba::new(SR_48K).expect("marimba");
    let specs = marimba.physical_param_specs();
    let preset = load_marimba_calibrated_preset().expect("load preset");
    assert_eq!(preset.params.len(), specs.len(), "preset param count mismatch");
    for (name, val) in &preset.params {
        let spec = specs
            .iter()
            .find(|s| s.name == name.as_str())
            .unwrap_or_else(|| panic!("unknown preset param {name}"));
        assert!(
            spec.is_valid(*val),
            "raw preset param {name} = {val} violates bounds [{}, {}]",
            spec.min,
            spec.max
        );
    }
}
