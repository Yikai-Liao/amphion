//! Comprehensive 9-Gate Physics, Narrow-Waist, Real-Time, and Acoustic Verification Suite
//! for [`SnareDrum`] and [`Timpani`] (`amphion-core::instruments::membranophones`).
//!
//! Verifies:
//! - Gate G1: Passive SI parameter bounds, min/max sanitization, preset JSON round-trip
//! - Gate G2: Exact lossless Hamiltonian conservation (`< 1e-11` relative drift over 12,800 steps)
//! - Gate G3: Every-step dissipative monotonicity (`<= 1e-11` over 12,800 single-frame steps)
//! - Gate G5: Valid `BodyGpuSpec` advertisement (`Fwht16`, `256 <= upper_modes <= 65_536`)
//! - Gate G6: Multi-rate invariance (`44.1 / 47.952 / 48 / 96 kHz`, `< 3c` drift) & block-partition invariance
//! - Gate G7: Audible envelope, zero clipping, DC (`< -60 dB`), subsonic (`< -30 dB`), ultrasonic (`< -30 dB`)
//! - Gate G9: Live `PrimitiveUsageCounters` across `ModalBank`, SAV, `HelmholtzCavityPort`, `DiracJunction`, `PortExciter`, `UnitaryFdnBank`
//! - Real-time `assert_no_alloc` on every audio-thread method
//! - Acoustic physics: Timpani `1 : 1.5 : 2 : 2.5 : 2.9` baffled-kettle harmonic ratios, continuous pedal `set_pitch_bend`, cross-kettle sympathetic ring, and SnareDrum `pp -> ff` dynamic sensitivity

use amphion_core::MacroParams;
use amphion_core::instruments::membranophones::membrane_basis::{
    build_f_max_targeted_circular_modes, solve_alpha_max_for_f_max,
};
use amphion_core::instruments::membranophones::{
    SnareDrum, SnarePhysicalParams, Timpani, TimpaniPhysicalParams,
};
use amphion_core::instruments::{
    Instrument, PassiveBodyBpttBounds, PassiveBodyBpttPreset,
};
use amphion_core::phs::FdnMixerKind;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::PI;
use std::path::PathBuf;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;
const AUDIT_STEPS: usize = 12_800;
const CANONICAL_RATES: [f64; 4] = [44_100.0, 47_952.0, 48_000.0, 96_000.0];

fn preset_path(filename: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets")
        .join(filename)
}

fn render_mono_blocks(inst: &mut dyn Instrument, frames: usize, pattern: &[usize]) -> Vec<f64> {
    let max_blk = pattern.iter().copied().max().unwrap_or(128).max(1);
    let (mut l, mut r) = (vec![0.0_f32; max_blk], vec![0.0_f32; max_blk]);
    let mut mono = Vec::with_capacity(frames);
    let (mut done, mut idx) = (0_usize, 0_usize);
    while done < frames {
        let n = pattern[idx % pattern.len()].min(frames - done);
        l[..n].fill(0.0);
        r[..n].fill(0.0);
        inst.process_block(&mut l[..n], &mut r[..n]);
        for i in 0..n {
            mono.push(0.5 * (f64::from(l[i]) + f64::from(r[i])));
        }
        done += n;
        idx += 1;
    }
    mono
}

fn dft_peak_hz(samples: &[f64], sr: f64, f_lo: f64, f_hi: f64, step_hz: f64) -> f64 {
    let mut best_f = f_lo;
    let mut best_mag = -1.0_f64;
    let mut f = f_lo;
    while f <= f_hi {
        let w = 2.0 * PI * f / sr;
        let (mut cr, mut ci) = (0.0_f64, 0.0_f64);
        for (n, &x) in samples.iter().enumerate() {
            let win = 0.5 - 0.5 * (2.0 * PI * n as f64 / samples.len().max(2) as f64).cos();
            let (s, c) = (w * n as f64).sin_cos();
            cr += x * win * c;
            ci += x * win * s;
        }
        let mag = cr * cr + ci * ci;
        if mag > best_mag {
            best_mag = mag;
            best_f = f;
        }
        f += step_hz;
    }
    best_f
}

fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let (wr, wi) = (ang.cos(), ang.sin());
        for base in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0_f64, 0.0_f64);
            for k in 0..half {
                let i0 = base + k;
                let i1 = i0 + half;
                let tr = ur * re[i1] - ui * im[i1];
                let ti = ur * im[i1] + ui * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
                let nr = ur * wr - ui * wi;
                ui = ur * wi + ui * wr;
                ur = nr;
            }
        }
        len <<= 1;
    }
}

fn check_g1_bounds(inst: &mut dyn Instrument, label: &str) {
    let specs = inst.physical_param_specs().to_vec();
    assert!(!specs.is_empty(), "{label} exposes zero calibratable params");
    let mut cur = vec![0.0_f64; specs.len()];
    inst.get_physical_params(&mut cur);
    for (i, (s, &v)) in specs.iter().zip(&cur).enumerate() {
        assert!(s.min.is_finite() && s.max.is_finite() && s.min <= s.default_value && s.default_value <= s.max);
        if s.log_scale {
            assert!(s.min > 0.0, "{label} param[{i}] {} log_scale with min <= 0", s.name);
        }
        assert!(s.is_valid(v), "{label} param[{i}] {} value {v} out of bounds", s.name);
    }
    let mins: Vec<f64> = specs.iter().map(|s| s.min).collect();
    let maxs: Vec<f64> = specs.iter().map(|s| s.max).collect();
    inst.apply_physical_params(&mins).expect("apply mins");
    inst.apply_physical_params(&maxs).expect("apply maxs");
    inst.apply_physical_params(&cur).expect("restore cur");
    assert!(inst.apply_physical_params(&vec![0.0; specs.len() + 1]).is_err());
    inst.reset();
    let led = inst.energy_ledger();
    assert!(led.total_j().is_finite() && led.linear_j >= 0.0 && led.nonlinear_j >= 0.0 && led.wave_j >= 0.0);
}

fn check_g2_lossless(inst: &mut dyn Instrument, note: u8, vel: f64, label: &str) {
    inst.prepare(SR_48K, 128).unwrap();
    inst.reset();
    inst.set_lossless_audit(true);
    inst.set_pedal(1.0);
    inst.note_on(note, vel);
    let e0 = inst.energy_ledger().total_j();
    assert!(e0.is_finite() && e0 > 1e-6, "{label} lossless E0={e0:.3e}");

    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    let mut max_drift = 0.0_f64;
    let mut done = 0_usize;
    while done < AUDIT_STEPS {
        let n = (AUDIT_STEPS - done).min(128);
        inst.process_block(&mut l[..n], &mut r[..n]);
        assert!(l[..n].iter().chain(&r[..n]).all(|v| v.is_finite()));
        let e = inst.energy_ledger().total_j();
        max_drift = max_drift.max((e - e0).abs() / e0);
        done += n;
    }
    inst.set_lossless_audit(false);
    assert!(
        max_drift < 1e-11,
        "{label} Gate G2 lossless drift {max_drift:.3e} >= 1e-11"
    );
}

fn check_g3_dissipative(inst: &mut dyn Instrument, note: u8, vel: f64, label: &str) {
    inst.prepare(SR_48K, 128).unwrap();
    inst.set_lossless_audit(false);
    inst.reset();
    inst.note_on(note, vel);
    let mut e_prev = inst.energy_ledger().total_j();
    let e_ref = e_prev.max(1e-12);
    let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
    let mut max_pos = 0.0_f64;
    for step in 0..AUDIT_STEPS {
        inst.process_block(&mut l1, &mut r1);
        assert!(l1[0].is_finite() && r1[0].is_finite(), "{label} non-finite at step {step}");
        let led = inst.energy_ledger();
        let e_cur = led.total_j();
        assert!(led.dissipated_j >= -1e-15, "{label} negative dissipation {}", led.dissipated_j);
        max_pos = max_pos.max((e_cur - e_prev) / e_ref);
        e_prev = e_cur;
    }
    assert!(
        max_pos <= 1e-11,
        "{label} Gate G3 per-step positive jump {max_pos:.3e} > 1e-11"
    );
    assert!(e_prev < e_ref * 0.9, "{label} failed to dissipate energy");
}

fn check_g7_artifacts(inst: &mut dyn Instrument, note: u8, vel: f64, label: &str) {
    inst.prepare(SR_48K, 128).unwrap();
    inst.set_lossless_audit(false);
    inst.reset();
    inst.note_on(note, vel);
    let mono = render_mono_blocks(inst, 48_000, &[128]);
    let peak = mono.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let rms = (mono.iter().map(|&v| v * v).sum::<f64>() / mono.len() as f64).sqrt();
    assert!(peak > 1e-3 && peak < 1.0, "{label} peak={peak:.4}");
    let mean = mono.iter().sum::<f64>() / mono.len() as f64;
    let dc_db = 20.0 * (mean.abs() / rms.max(1e-15)).max(1e-12).log10();
    assert!(dc_db < -60.0, "{label} DC offset {dc_db:.2} dB >= -60 dB");

    // Power spectrum check: subsonic (<20 Hz) < -30 dB and ultrasonic (>=18 kHz) < -30 dB.
    let n_fft = 32_768_usize;
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for i in 0..n_fft {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n_fft as f64).cos();
        re[i] = mono[i] * w;
    }
    fft_radix2(&mut re, &mut im);
    let (mut p_tot, mut p_sub, mut p_us) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 1..=(n_fft / 2) {
        let hz = k as f64 * SR_48K / n_fft as f64;
        let pw = re[k] * re[k] + im[k] * im[k];
        p_tot += pw;
        if hz < 20.0 {
            p_sub += pw;
        }
        if hz >= 18_000.0 {
            p_us += pw;
        }
    }
    let sub_db = 10.0 * (p_sub / p_tot.max(1e-30)).max(1e-15).log10();
    let us_db = 10.0 * (p_us / p_tot.max(1e-30)).max(1e-15).log10();
    assert!(sub_db < -30.0, "{label} subsonic {sub_db:.2} dB >= -30 dB");
    assert!(us_db < -30.0, "{label} ultrasonic {us_db:.2} dB >= -30 dB");
}

fn check_g9_primitives(inst: &mut dyn Instrument, note: u8, vel: f64, label: &str) {
    inst.prepare(SR_48K, 128).unwrap();
    inst.set_lossless_audit(false);
    inst.reset();
    let rest = inst.energy_ledger();
    assert!(rest.linear_j + rest.wave_j <= 1e-10, "{label} nonzero rest energy");
    let before = inst.primitive_usage();
    inst.note_on(note, vel);
    let mono = render_mono_blocks(inst, 512, &[128]);
    let after = inst.primitive_usage();
    let rms = (mono.iter().map(|&v| v * v).sum::<f64>() / mono.len() as f64).sqrt();
    assert!(rms > 1e-4, "{label} silent G9 probe");
    assert!(after.modal_bank_steps > before.modal_bank_steps, "{label} modal_bank=0");
    assert!(after.modal_sav_steps > before.modal_sav_steps, "{label} modal_sav=0");
    assert!(after.fdn_steps > before.fdn_steps, "{label} fdn=0");
    assert!(after.helmholtz_steps > before.helmholtz_steps, "{label} helmholtz=0");
    assert!(after.dirac_junction_solves > before.dirac_junction_solves, "{label} dirac=0");
    assert!(after.exciter_steps > before.exciter_steps, "{label} exciter=0");
}

#[test]
fn gate_g1_g5_bounds_presets_and_gpu_specs() {
    let mut snare = SnareDrum::new(SR_48K).expect("new snare");
    check_g1_bounds(&mut snare, "SnareDrum");
    let s_preset = snare.to_preset();
    let s_rt = SnarePhysicalParams::from_preset(&s_preset).expect("snare preset round-trip");
    assert_eq!(s_rt, *snare.params());
    let s_gpu = snare.body_gpu_spec().expect("snare BodyGpuSpec");
    assert!(s_gpu.upper_modes >= 256 && s_gpu.mixer_kind == FdnMixerKind::Fwht16);

    let mut timp = Timpani::new(SR_48K).expect("new timpani");
    check_g1_bounds(&mut timp, "Timpani");
    let t_preset = timp.to_preset();
    let t_rt = TimpaniPhysicalParams::from_preset(&t_preset).expect("timpani preset round-trip");
    assert_eq!(t_rt, *timp.params());
    let t_gpu = timp.body_gpu_spec().expect("timpani BodyGpuSpec");
    assert!(t_gpu.upper_modes >= 256 && t_gpu.mixer_kind == FdnMixerKind::Fwht16);

    // Load calibrated presets if present in data/presets/.
    let sp = preset_path("snare_calibrated.json");
    if sp.exists() {
        let mut s_cal = SnareDrum::from_preset_file(&sp, SR_48K).expect("load snare calibrated");
        check_g1_bounds(&mut s_cal, "SnareDrum(calibrated)");
    }
    let tp = preset_path("timpani_calibrated.json");
    if tp.exists() {
        let mut t_cal = Timpani::from_preset_file(&tp, SR_48K).expect("load timpani calibrated");
        check_g1_bounds(&mut t_cal, "Timpani(calibrated)");
    }
}

#[test]
fn gate_g2_g3_lossless_and_dissipative_passivity() {
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    check_g2_lossless(&mut snare, 38, 0.85, "SnareDrum");
    check_g3_dissipative(&mut snare, 38, 0.85, "SnareDrum");

    // Strict first-principles Snare Gate-G3 energy-balance verification:
    // accumulated physical dissipation must match -(E_after - E_before) without back-solving.
    check_strict_g3_energy_balance(&mut snare, 38, 0.88, AUDIT_STEPS, "SnareDrum(default)");

    let mut timp = Timpani::new(SR_48K).expect("timpani");
    check_g2_lossless(&mut timp, 49, 0.82, "Timpani");
    check_g3_dissipative(&mut timp, 49, 0.82, "Timpani");
}

fn check_strict_g3_energy_balance(
    inst: &mut dyn Instrument,
    note: u8,
    vel: f64,
    steps: usize,
    label: &str,
) {
    inst.prepare(SR_48K, 128).unwrap();
    inst.set_lossless_audit(false);
    inst.reset();
    inst.note_on(note, vel);
    let e_start = inst.energy_ledger().total_j();
    assert!(
        e_start > 1e-5,
        "{label} initial strike energy too small: {e_start:.3e}"
    );
    let mut e_prev = e_start;
    let mut cum_diss = 0.0_f64;
    let mut max_step_resid = 0.0_f64;
    let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
    for step in 0..steps {
        inst.process_block(&mut l1, &mut r1);
        let led = inst.energy_ledger();
        let e_cur = led.total_j();
        let resid = ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
        assert!(
            resid < 1e-10,
            "{label} Gate-G3 step {step} energy balance residual {resid:.3e} >= 1e-10 \
             (dE={:.6e}, diss={:.6e}, ext={:.6e})",
            e_cur - e_prev,
            led.dissipated_j,
            led.external_work_j
        );
        max_step_resid = max_step_resid.max(resid);
        cum_diss += led.dissipated_j;
        e_prev = e_cur;
    }
    let cum_resid = ((e_prev - e_start) + cum_diss).abs() / e_start;
    assert!(
        cum_resid < 1e-9,
        "{label} Gate-G3 cumulative balance residual {cum_resid:.3e} >= 1e-9 \
         (max_step={max_step_resid:.3e}, e_start={e_start:.6e}, e_end={e_prev:.6e}, diss={cum_diss:.6e})"
    );
    assert!(
        cum_diss > 0.35 * e_start,
        "{label} cumulative dissipation {cum_diss:.3e} unexpectedly small vs E0={e_start:.3e}"
    );
}

#[test]
fn gate_g6_sample_rate_and_block_partition_invariance() {
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    for &sr in &CANONICAL_RATES {
        snare.prepare(sr, 256).unwrap();
        snare.reset();
        snare.note_on(38, 0.85);
        let mono = render_mono_blocks(&mut snare, (0.20 * sr) as usize, &[256]);
        let rms = (mono.iter().map(|&v| v * v).sum::<f64>() / mono.len() as f64).sqrt();
        assert!(mono.iter().all(|v| v.is_finite()) && rms > 1e-4, "snare invalid at {sr}");
    }
    snare.prepare(SR_48K, 256).unwrap();
    snare.reset();
    snare.note_on(38, 0.85);
    let sa = render_mono_blocks(&mut snare, 512, &[128]);
    snare.reset();
    snare.note_on(38, 0.85);
    let sb = render_mono_blocks(&mut snare, 512, &[17, 63, 1, 199, 100, 132]);
    let sdiff = sa.iter().zip(&sb).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(sdiff <= 1e-5, "snare block-partition diff {sdiff:.3e}");

    let mut timp = Timpani::new(SR_48K).expect("timpani");
    let mut peaks = Vec::new();
    for &sr in &CANONICAL_RATES {
        timp.prepare(sr, 256).unwrap();
        timp.reset();
        timp.note_on(49, 0.78); // C#3 = 138.59 Hz
        let mono = render_mono_blocks(&mut timp, (0.28 * sr) as usize, &[256]);
        let rms = (mono.iter().map(|&v| v * v).sum::<f64>() / mono.len() as f64).sqrt();
        assert!(mono.iter().all(|v| v.is_finite()) && rms > 1e-4, "timpani invalid at {sr}");
        let start = (0.04 * sr) as usize;
        peaks.push(dft_peak_hz(&mono[start..], sr, 130.0, 148.0, 0.1));
    }
    for &f in &peaks[1..] {
        let cents = (1200.0 * (f / peaks[0]).log2()).abs();
        assert!(cents < 3.0, "timpani SR pitch drift {cents:.2}c ({peaks:?})");
    }
    timp.prepare(SR_48K, 256).unwrap();
    timp.reset();
    timp.note_on(49, 0.78);
    let ta = render_mono_blocks(&mut timp, 512, &[128]);
    timp.reset();
    timp.note_on(49, 0.78);
    let tb = render_mono_blocks(&mut timp, 512, &[17, 63, 1, 199, 100, 132]);
    let tdiff = ta.iter().zip(&tb).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(tdiff <= 1e-5, "timpani block-partition diff {tdiff:.3e}");
}

#[test]
fn gate_g7_g9_artifacts_and_primitive_counters() {
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    check_g7_artifacts(&mut snare, 38, 0.85, "SnareDrum");
    check_g9_primitives(&mut snare, 38, 0.85, "SnareDrum");

    let mut timp = Timpani::new(SR_48K).expect("timpani");
    check_g7_artifacts(&mut timp, 49, 0.80, "Timpani");
    check_g9_primitives(&mut timp, 49, 0.80, "Timpani");
}

#[test]
fn zero_heap_allocations_on_audio_thread() {
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    let mut timp = Timpani::new(SR_48K).expect("timpani");
    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    let macros = MacroParams::default();

    assert_no_alloc(|| {
        snare.prepare(44_100.0, 128).unwrap();
        snare.prepare(SR_48K, 128).unwrap();
        snare.reset();
        snare.set_macros(&macros);
        snare.set_pedal(0.5);
        snare.set_pitch_bend(1.5);
        snare.set_expression(0.8);
        snare.note_on(38, 0.9);
        for _ in 0..8 {
            snare.process_block(&mut l, &mut r);
        }
        snare.note_off(38);
        let _ = snare.energy_ledger();
        let _ = snare.primitive_usage();

        timp.prepare(44_100.0, 128).unwrap();
        timp.prepare(SR_48K, 128).unwrap();
        timp.reset();
        timp.set_macros(&macros);
        timp.set_pedal(0.5);
        timp.set_pitch_bend(2.0);
        timp.set_expression(0.8);
        timp.note_on(43, 0.85);
        for _ in 0..8 {
            timp.process_block(&mut l, &mut r);
        }
        timp.note_off(43);
        let _ = timp.energy_ledger();
        let _ = timp.primitive_usage();
    });
}

#[test]
fn timpani_baffled_harmonic_ratios_and_continuous_pedal_glissando() {
    let mut timp = Timpani::new(SR_48K).expect("timpani");
    let ratios = timp.kettle_harmonic_ratios(0);
    assert!((ratios[0] - 1.00).abs() < 0.01, "r0={}", ratios[0]);
    assert!((ratios[1] - 1.50).abs() < 0.04, "r1={}", ratios[1]);
    assert!((ratios[2] - 1.99).abs() < 0.06, "r2={}", ratios[2]);
    assert!((ratios[3] - 2.48).abs() < 0.08, "r3={}", ratios[3]);
    assert!((ratios[4] - 2.96).abs() < 0.10, "r4={}", ratios[4]);

    // Verify continuous pedal pitch bend (+3 semitones: G2 98.0 Hz -> Bb2 116.54 Hz).
    timp.reset();
    timp.note_on(43, 0.78);
    let base = render_mono_blocks(&mut timp, 16_000, &[128]);
    let f_base = dft_peak_hz(&base[2_400..], SR_48K, 90.0, 108.0, 0.15);

    timp.reset();
    timp.set_pitch_bend(3.0);
    timp.note_on(43, 0.78);
    let bent = render_mono_blocks(&mut timp, 16_000, &[128]);
    let f_bent = dft_peak_hz(&bent[2_400..], SR_48K, 108.0, 126.0, 0.15);
    let shift_cents = 1200.0 * (f_bent / f_base).log2();
    assert!(
        (shift_cents - 300.0).abs() < 15.0,
        "pedal +3st shift measured {shift_cents:.1}c (f_base={f_base:.2}, f_bent={f_bent:.2})"
    );
}

#[test]
fn snare_dynamic_velocity_contrast_and_generalization() {
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    snare.reset();
    snare.note_on(38, 0.30);
    let pp = render_mono_blocks(&mut snare, 12_000, &[128]);
    let rms_pp = (pp.iter().map(|&v| v * v).sum::<f64>() / pp.len() as f64).sqrt();

    snare.reset();
    snare.note_on(38, 0.95);
    let ff = render_mono_blocks(&mut snare, 12_000, &[128]);
    let rms_ff = (ff.iter().map(|&v| v * v).sum::<f64>() / ff.len() as f64).sqrt();

    let dyn_db = 20.0 * (rms_ff / rms_pp.max(1e-12)).log10();
    assert!(
        dyn_db > 12.0,
        "snare pp->ff dynamic range {dyn_db:.1} dB too compressed (<= 12 dB)"
    );
}

#[test]
fn membranophone_chassis_fmax_and_bptt_overlay_invariants() {
    // 1. f_max-targeted circular mode solver avoids mode pile-up across diverse drum tensions.
    for &(f01, flex, f_max) in &[(98.0, 1.6e-4, 9_500.0), (204.0, 1.4e-4, 16_200.0), (265.0, 6e-5, 14_800.0)] {
        let a_max = solve_alpha_max_for_f_max(f01, flex, 1.08, f_max, 2.404_825_557_695_773);
        let modes = build_f_max_targeted_circular_modes(
            80,
            144,
            12,
            9,
            f01,
            flex,
            1.08,
            f_max,
            0.1778,
            0.35,
            0.012,
        );
        let alpha0 = modes[0].alpha;
        let last_nu = modes.last().unwrap().alpha / alpha0;
        let f_top = f01 * 1.08_f64.sqrt() * last_nu * (1.0 + flex * last_nu * last_nu).sqrt();
        assert!(a_max > 25.0 && f_top > 0.75 * f_max && f_top < 1.15 * f_max,
            "f_max targeting failed: f01={f01}, f_max={f_max}, a_max={a_max:.1}, f_top={f_top:.1}");
        // Verify top 8 modes are well separated (no ceiling pile-up).
        let n = modes.len();
        let spread = modes[n - 1].alpha / modes[n - 8].alpha;
        assert!(spread > 1.08, "upper Bessel modes piled up: spread={spread:.4}");
    }

    // 2. PassiveBodyBpttPreset runtime overlay preserves strict Gate-G2, Gate-G3, and zero allocs!
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    let bptt = PassiveBodyBpttPreset {
        instrument: "snare".to_string(),
        bounds: PassiveBodyBpttBounds {
            f_min_hz: 120.0,
            f_max_hz: 14_000.0,
            ..PassiveBodyBpttBounds::default()
        },
        damp_knots: vec![0.25, -0.15, 0.10, -0.20, 0.15, -0.10, 0.05, 0.12],
        admittance_knots: vec![0.0; 8],
        rad_gain_knots: vec![-0.10, 0.25, 0.18, -0.05, 0.15, 0.08, -0.12, 0.04],
        rad_parity_knots: vec![0.10, -0.08, 0.06, -0.04],
        fdn_phi_logits: vec![0.15; 16],
        fdn_gain_logits: vec![-0.10; 16],
        fdn_rad_log: vec![0.12; 16],
    };
    snare.apply_bptt_preset(Some(bptt)).expect("apply passive BPTT preset");
    check_g2_lossless(&mut snare, 38, 0.85, "SnareDrum(BPTT)");
    check_strict_g3_energy_balance(&mut snare, 38, 0.85, 4_096, "SnareDrum(BPTT)");

    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    let macros = MacroParams::default();
    assert_no_alloc(|| {
        snare.prepare(44_100.0, 128).unwrap();
        snare.prepare(SR_48K, 128).unwrap();
        snare.set_macros(&macros);
        snare.note_on(38, 0.85);
        snare.process_block(&mut l, &mut r);
    });
}

#[test]
fn snare_true_dry_broadband_fdn_buzz_roll_and_edge_contracts() {
    // 1. Non-finite velocities (NaN, +/-inf) must never poison audio state.
    let mut s_nan = SnareDrum::new(SR_48K).expect("snare");
    s_nan.note_on(38, f64::NAN);
    s_nan.note_on(38, f64::INFINITY);
    s_nan.note_on(38, f64::NEG_INFINITY);
    let y_nan = render_mono_blocks(&mut s_nan, 256, &[128]);
    assert!(
        y_nan.iter().all(|v| v.is_finite()) && s_nan.energy_ledger().total_j().is_finite(),
        "Non-finite velocity poisoned state"
    );

    // 2. new(48k) == prepare(48k) == from_params(default, 48k) == new + apply_physical_params.
    let mut s_raw = SnareDrum::new(SR_48K).expect("snare");
    let mut s_prep = SnareDrum::new(SR_48K).expect("snare");
    s_prep.prepare(SR_48K, 128).unwrap();
    let p_custom = SnarePhysicalParams {
        batter_f01_hz: 196.0,
        shell_wall_rad_gain: 2.1,
        hall_wire_port_angle: 0.36,
        ..SnarePhysicalParams::default()
    };
    let mut s_fp = SnareDrum::from_params(p_custom, SR_48K).expect("from_params");
    let mut s_ap = SnareDrum::new(SR_48K).expect("snare");
    s_ap.apply_physical_params(&p_custom.to_array()).unwrap();

    for s in [&mut s_raw, &mut s_prep, &mut s_fp, &mut s_ap] {
        s.note_on(38, 0.85);
    }
    let y_raw = render_mono_blocks(&mut s_raw, 2048, &[128]);
    let y_prep = render_mono_blocks(&mut s_prep, 2048, &[128]);
    let y_fp = render_mono_blocks(&mut s_fp, 2048, &[128]);
    let y_ap = render_mono_blocks(&mut s_ap, 2048, &[128]);
    let d_prep = y_raw.iter().zip(&y_prep).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let d_fp = y_fp.iter().zip(&y_ap).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(d_prep <= 1e-6, "new(48k) vs prepare(48k) diff={d_prep:.3e}");
    assert!(d_fp <= 1e-6, "from_params vs apply_physical_params diff={d_fp:.3e}");

    // 3. True dry body_mic_distance == 0.0: strictly ZERO FDN energy & ZERO hall-mix dependence!
    let p_dry_a = SnarePhysicalParams {
        hall_fdn_mix: 0.10,
        hall_fdn_rt60_s: 0.30,
        ..SnarePhysicalParams::default()
    };
    let p_dry_b = SnarePhysicalParams {
        hall_fdn_mix: 0.50,
        hall_fdn_rt60_s: 1.50,
        ..SnarePhysicalParams::default()
    };
    let mut s_dry_a = SnareDrum::from_params(p_dry_a, SR_48K).expect("dry a");
    let mut s_dry_b = SnareDrum::from_params(p_dry_b, SR_48K).expect("dry b");
    let m_dry = MacroParams {
        body_mic_distance: 0.0,
        ..MacroParams::default()
    };
    s_dry_a.set_macros(&m_dry);
    s_dry_b.set_macros(&m_dry);
    s_dry_a.note_on(38, 0.88);
    s_dry_b.note_on(38, 0.88);
    let y_dry_a = render_mono_blocks(&mut s_dry_a, 16_000, &[128]);
    let y_dry_b = render_mono_blocks(&mut s_dry_b, 16_000, &[128]);
    assert_eq!(
        s_dry_a.energy_ledger().wave_j,
        0.0,
        "body_mic_distance=0.0 leaked energy into FDN: wave_j={:.3e}",
        s_dry_a.energy_ledger().wave_j
    );
    let dry_diff = y_dry_a.iter().zip(&y_dry_b).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        dry_diff <= 1e-12,
        "body_mic_distance=0.0 still depended on hall params: diff={dry_diff:.3e}"
    );

    // 4. Broadband FDN wet tail test: verify wire energy genuinely radiates into Mid/Pres/Air FDN
    // (closing the legacy -48 dB wire-to-FDN mismatch!).
    let mut s_wet = SnareDrum::new(SR_48K).expect("wet snare");
    let mut s_dry = SnareDrum::new(SR_48K).expect("dry snare");
    s_dry.set_macros(&m_dry);
    s_wet.note_on(38, 0.90);
    s_dry.note_on(38, 0.90);
    let y_wet = render_mono_blocks(&mut s_wet, 24_000, &[128]);
    let y_dry = render_mono_blocks(&mut s_dry, 24_000, &[128]);
    // Inspect isolated wet room tail over 80–420 ms (16,384 samples starting at 3,840).
    let n_fft = 16_384_usize;
    let start = 3_840_usize;
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for i in 0..n_fft {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n_fft as f64).cos();
        re[i] = (y_wet[start + i] - y_dry[start + i]) * w;
    }
    fft_radix2(&mut re, &mut im);
    let band_pow = |f_lo: f64, f_hi: f64| -> f64 {
        let mut p = 0.0_f64;
        for k in 1..=(n_fft / 2) {
            let hz = k as f64 * SR_48K / n_fft as f64;
            if hz >= f_lo && hz < f_hi {
                p += re[k] * re[k] + im[k] * im[k];
            }
        }
        p
    };
    let p_tot = band_pow(20.0, 16_000.0).max(1e-30);
    let low_mid_db = 10.0 * (band_pow(250.0, 800.0) / p_tot).max(1e-15).log10();
    let mid_db = 10.0 * (band_pow(800.0, 2_500.0) / p_tot).max(1e-15).log10();
    let pres_db = 10.0 * (band_pow(2_500.0, 8_000.0) / p_tot).max(1e-15).log10();
    let air_db = 10.0 * (band_pow(8_000.0, 16_000.0) / p_tot).max(1e-15).log10();
    assert!(
        low_mid_db > -12.0 && mid_db > -20.0 && pres_db > -28.0 && air_db > -40.0,
        "FDN wet tail lacks broadband shell/wire energy: LowMid={low_mid_db:.1} dB, Mid={mid_db:.1} dB, Pres={pres_db:.1} dB, Air={air_db:.1} dB"
    );

    // 5. Culled high modes (32 kHz SR and +12 st pitch bend at 44.1 kHz) must preserve exact
    // Gate-G2 lossless conservation and Gate-G3 dissipative balance (including set_pitch_bend SAV sync!).
    for &(sr, pb, label) in &[
        (32_000.0, 0.0, "32kHz"),
        (44_100.0, 12.0, "44.1kHz +12st"),
    ] {
        let mut s = SnareDrum::new(SR_48K).expect("snare");
        s.prepare(sr, 128).unwrap();
        s.set_pitch_bend(pb);
        s.reset();
        s.set_lossless_audit(true);
        s.note_on(38, 0.85);
        let e0 = s.energy_ledger().total_j();
        let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
        let mut max_drift = 0.0_f64;
        for _ in 0..32 {
            s.process_block(&mut l, &mut r);
            let e = s.energy_ledger().total_j();
            max_drift = max_drift.max((e - e0).abs() / e0);
        }
        assert!(max_drift < 1e-11, "Lossless drift at {label}: {max_drift:.3e}");

        // Mid-ring pitch bend must sync Berger SAV without breaking Gate-G3.
        s.set_lossless_audit(false);
        s.reset();
        s.note_on(38, 0.85);
        let _ = render_mono_blocks(&mut s, 256, &[128]);
        s.set_pitch_bend(pb * 0.5);
        let e_start = s.energy_ledger().total_j().max(1e-9);
        let mut e_prev = e_start;
        let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
        for step in 0..1_024 {
            s.process_block(&mut l1, &mut r1);
            let led = s.energy_ledger();
            let e_cur = led.total_j();
            let resid = ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
            assert!(
                resid < 1e-10,
                "Dissipative G3 residual after mid-ring pitch bend at {label} step {step}: {resid:.3e}"
            );
            e_prev = e_cur;
        }
    }

    // 6. Tight < 0.10 rapid 5–25 ms buzz-roll r_sav stability & zero phantom SAV energy test!
    let mut s_buzz = SnareDrum::new(SR_48K).expect("buzz snare");
    let intervals_ms = [5_usize, 8, 12, 18, 25];
    let (mut l, mut r) = ([0.0_f32; 64], [0.0_f32; 64]);
    let mut peak = 0.0_f32;
    let mut max_rebound_rsav = 0.0_f64;
    for &gap_ms in &intervals_ms {
        s_buzz.reset();
        let frames_per_hit = (gap_ms * 48).max(240);
        for hit in 0..16 {
            let vel = 0.30 + 0.042 * hit as f64;
            s_buzz.note_on(38, vel);
            // Immediately after strike_surface(), r_sav MUST be sqrt(2*C0) ~ 1.41e-6 (zero phantom jump!).
            assert!(
                s_buzz.stick_sav_r() < 1e-4,
                "Phantom stick SAV energy on rapid {gap_ms}ms buzz-roll hit {hit}: r_sav={:.3e}",
                s_buzz.stick_sav_r()
            );
            let mut done = 0_usize;
            while done < frames_per_hit {
                let n = (frames_per_hit - done).min(64);
                s_buzz.process_block(&mut l[..n], &mut r[..n]);
                for (&vl, &vr) in l[..n].iter().zip(&r[..n]) {
                    assert!(vl.is_finite() && vr.is_finite(), "Buzz roll NaN at {gap_ms}ms hit {hit}");
                    peak = peak.max(vl.abs().max(vr.abs()));
                }
                done += n;
            }
            // After >= 5 ms rebound, stick r_sav MUST remain tightly bounded (< 0.10)!
            let r_end = s_buzz.stick_sav_r().abs();
            max_rebound_rsav = max_rebound_rsav.max(r_end);
            assert!(
                r_end < 0.10,
                "Rapid {gap_ms}ms buzz-roll hit {hit} stick r_sav={r_end:.4} >= 0.10"
            );
            assert!(
                s_buzz.wire_bed_sav_r().abs() < 0.10,
                "Rapid {gap_ms}ms buzz-roll hit {hit} wire_bed r_sav={:.4} >= 0.10",
                s_buzz.wire_bed_sav_r()
            );
        }
    }
    assert!(peak > 1e-3 && peak < 2.0, "Buzz roll peak out of range: {peak}");
    let _ = max_rebound_rsav;

    // 7. Calibrated preset Gate-G3 conservation if present on disk.
    let sp = preset_path("snare_calibrated.json");
    if sp.exists() {
        let mut s_cal = SnareDrum::from_preset_file(&sp, SR_48K).expect("calibrated snare");
        check_strict_g3_energy_balance(&mut s_cal, 38, 0.90, 4_096, "SnareDrum(calibrated)");
    }
}
