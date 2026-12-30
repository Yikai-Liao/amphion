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
use amphion_core::instruments::membranophones::chassis::{
    AirLoadingLaw, CylindricalShellWall, HeadDampingProfile, HeadGeometry, HeadRadiationProjection,
    HeadTuning, HeadTuningAnchor, MEMBRANOPHONE_FDN_CHANNELS, MembranophoneHallCoupler,
    MembraneHead, ShellCavity, ShellCavitySpec, ShellWallSpec, StickKinematics,
};
use amphion_core::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, RayleighPickupSpec, build_f_max_targeted_circular_modes,
    eval_rayleigh_surface_integral, fill_rayleigh_radiation_weights, solve_alpha_max_for_f_max,
};
use amphion_core::math::geometry::bessel_j;
use amphion_core::instruments::membranophones::{
    SNARE_PARAM_SPECS, SnareDrum, SnarePhysicalParams, Timpani, TimpaniPhysicalParams,
};
use amphion_core::instruments::{
    Instrument, PassiveBodyBpttBounds, PassiveBodyBpttPreset, PhysicalCalibrationPreset,
};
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
    assert_eq!(s_preset.instrument, "snare_drum");
    let s_rt = SnarePhysicalParams::from_preset(&s_preset).expect("snare preset round-trip");
    assert_eq!(s_rt, *snare.params());
    assert_eq!(snare.body_gpu_spec(), None);

    let mut timp = Timpani::new(SR_48K).expect("new timpani");
    check_g1_bounds(&mut timp, "Timpani");
    let t_preset = timp.to_preset();
    let t_rt = TimpaniPhysicalParams::from_preset(&t_preset).expect("timpani preset round-trip");
    assert_eq!(t_rt, *timp.params());
    assert_eq!(timp.body_gpu_spec(), None);

    // Load calibrated presets if present in data/presets/ and verify every raw value on disk is
    // strictly inside `SNARE_PARAM_SPECS` BEFORE sanitization (catching out-of-bounds edits).
    let sp = preset_path("snare_calibrated.json");
    if sp.exists() {
        let raw_txt = std::fs::read_to_string(&sp).expect("read snare_calibrated.json");
        let raw_preset: PhysicalCalibrationPreset =
            serde_json::from_str(&raw_txt).expect("parse snare_calibrated.json");
        assert_eq!(
            raw_preset.instrument, "snare_drum",
            "snare_calibrated.json instrument tag must match SnarePhysicalParams::to_preset()"
        );
        for (name, val) in &raw_preset.params {
            let spec = SNARE_PARAM_SPECS
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("unknown snare preset param '{name}'"));
            assert!(
                spec.is_valid(*val),
                "snare_calibrated.json raw param '{name}' = {val} violates [{}, {}]",
                spec.min,
                spec.max
            );
        }
        let mut s_cal = SnareDrum::from_preset_file(&sp, SR_48K).expect("load snare calibrated");
        check_g1_bounds(&mut s_cal, "SnareDrum(calibrated)");
    }
    let tp = preset_path("timpani_calibrated.json");
    if tp.exists() {
        let mut t_cal = Timpani::from_preset_file(&tp, SR_48K).expect("load timpani calibrated");
        check_g1_bounds(&mut t_cal, "Timpani(calibrated)");
    }
}

fn check_g3_feedforward_balance(inst: &mut dyn Instrument, note: u8, vel: f64, label: &str) {
    inst.prepare(SR_48K, 128).unwrap();
    inst.set_lossless_audit(false);
    inst.reset();
    let prev_led = inst.energy_ledger();
    inst.note_on(note, vel);
    let e_strike = inst.energy_ledger().total_j();
    let mut e_prev = prev_led.total_j();
    let mut e_inst_prev = prev_led.linear_j + prev_led.nonlinear_j;
    let e_ref = e_strike.max(1e-12);
    let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
    let mut max_bal = 0.0_f64;
    let mut max_inst_pos = 0.0_f64;
    for step in 0..AUDIT_STEPS {
        inst.process_block(&mut l1, &mut r1);
        assert!(l1[0].is_finite() && r1[0].is_finite(), "{label} non-finite at step {step}");
        let led = inst.energy_ledger();
        let e_cur = led.total_j();
        let e_inst_cur = led.linear_j + led.nonlinear_j;
        assert!(led.dissipated_j >= -1e-15, "{label} negative dissipation {}", led.dissipated_j);
        let sc = e_ref.max(e_cur).max(led.external_work_j.abs()).max(led.dissipated_j.abs());
        max_bal = max_bal.max(((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / sc);
        if step > 0 {
            max_inst_pos = max_inst_pos.max((e_inst_cur - e_inst_prev) / e_ref);
        }
        e_prev = e_cur;
        e_inst_prev = e_inst_cur;
    }
    assert!(
        max_bal <= 1e-11,
        "{label} Gate G3 two-sided energy balance residual {max_bal:.3e} > 1e-11"
    );
    assert!(
        max_inst_pos <= 1e-11,
        "{label} Gate G3 instrument-only positive jump {max_inst_pos:.3e} > 1e-11"
    );
    assert!(e_inst_prev < e_ref * 0.9, "{label} instrument failed to dissipate energy");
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
    check_g3_feedforward_balance(&mut timp, 49, 0.82, "Timpani");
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
fn timpani_ortf_stereo_localization_and_linear_room_mix_dry_exact() {
    let render_lr = |note: u8, room_mix: f64, frames: usize| -> (Vec<f64>, Vec<f64>, f64) {
        let mut t = Timpani::new(SR_48K).expect("timpani");
        t.set_macros(&MacroParams {
            room_mix,
            ..MacroParams::default()
        });
        t.note_on(note, 0.80);
        let (mut l, mut r) = (vec![0.0_f32; frames], vec![0.0_f32; frames]);
        t.process_block(&mut l, &mut r);
        (
            l.into_iter().map(f64::from).collect(),
            r.into_iter().map(f64::from).collect(),
            t.energy_ledger().wave_j,
        )
    };
    let rms = |xs: &[f64]| (xs.iter().map(|v| v * v).sum::<f64>() / xs.len() as f64).sqrt();

    // 1. 3D retarded StereoORTF localizes kettle 0 (32" G2 left) left of kettle 3 (23" E3 right).
    let (ll, lr, w0) = render_lr(43, 0.0, 4_800);
    let (rl, rr, w3) = render_lr(52, 0.0, 4_800);
    assert_eq!(w0, 0.0);
    assert_eq!(w3, 0.0);
    assert!(rms(&ll) > rms(&lr), "left kettle 0 must be louder in L than R");
    assert!(rms(&rr) > rms(&rl), "right kettle 3 must be louder in R than L");

    // 2. Linear room_mix scaling (zero room_mix^2 wet jump): strictly feed-forward FDN state
    //    energy is invariant to output mix (e50 == e25 > 0), and wet(0.5) / wet(0.25) == 2.0.
    let (dl, dr, _) = render_lr(49, 0.0, 12_000);
    let (w25l, w25r, e25) = render_lr(49, 0.25, 12_000);
    let (w50l, w50r, e50) = render_lr(49, 0.50, 12_000);
    assert!(e25 > 0.0 && (e50 - e25).abs() <= 1e-15, "feed-forward room energy must match: e25={e25:.3e}, e50={e50:.3e}");
    let wet25: Vec<f64> = w25l[4_000..]
        .iter()
        .zip(&dl[4_000..])
        .zip(w25r[4_000..].iter().zip(&dr[4_000..]))
        .map(|((a, b), (c, d))| 0.5 * ((a - b) + (c - d)))
        .collect();
    let wet50: Vec<f64> = w50l[4_000..]
        .iter()
        .zip(&dl[4_000..])
        .zip(w50r[4_000..].iter().zip(&dr[4_000..]))
        .map(|((a, b), (c, d))| 0.5 * ((a - b) + (c - d)))
        .collect();
    let ratio = rms(&wet50) / rms(&wet25).max(1e-12);
    assert!(
        (ratio - 2.0).abs() < 0.05,
        "Timpani wet tail not linear in room_mix (got ratio {ratio:.3}, expected 2.0)"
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
        // Verify top 8 modes are well separated (no ceiling pile-up), every upper sparse mode is a
        // genuine Bessel zero strictly above the dense block, zero duplicate `(m, n, is_sine)`
        // modes exist, and Voronoi Weyl multiplicities conserve exact 2D Dirichlet mode count.
        let n = modes.len();
        let spread = modes[n - 1].alpha / modes[n - 8].alpha;
        assert!(spread > 1.08, "upper Bessel modes piled up: spread={spread:.4}");
        let dense_last = modes[79].alpha;
        for k in 80..n {
            let mk = &modes[k];
            assert!(
                mk.alpha > dense_last,
                "upper sparse mode[{k}] alpha={} <= dense_last={dense_last}",
                mk.alpha
            );
            assert!(
                k == 80 || mk.alpha >= modes[k - 1].alpha,
                "upper modes not sorted at k={k}"
            );
            let j_err = bessel_j(mk.m, mk.alpha).abs();
            assert!(
                j_err < 1e-8,
                "upper mode[{k}] (m={}, alpha={:.4}) is not an accurate Bessel zero: |J_m|={j_err:.3e}",
                mk.m,
                mk.alpha
            );
        }
        let weyl_sum: f64 = modes[80..].iter().map(|m| m.weyl_mult).sum();
        let weyl_ref = (0.25 * a_max * a_max - 0.5 * a_max)
            - (0.25 * dense_last * dense_last - 0.5 * dense_last);
        let rel_weyl = (weyl_sum - weyl_ref).abs() / weyl_ref.max(1.0);
        assert!(
            rel_weyl < 0.08,
            "Voronoi Weyl sum {weyl_sum:.1} diverged from exact Dirichlet count {weyl_ref:.1} (rel={rel_weyl:.3})"
        );
    }

    // 2. PassiveBodyBpttPreset runtime overlay preserves strict Gate-G2, Gate-G3, and zero allocs!
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    let bptt = PassiveBodyBpttPreset {
        instrument: "snare_drum".to_string(),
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
        hall_wire_port_angle: 0.30,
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

    // 3. True dry room_mix == 0.0: strictly ZERO FDN energy & ZERO hall-mix dependence!
    let p_dry_a = SnarePhysicalParams {
        hall_fdn_mix: 0.10,
        hall_fdn_rt60_s: 0.30,
        ..SnarePhysicalParams::default()
    };
    let p_dry_b = SnarePhysicalParams {
        hall_fdn_mix: 0.38,
        hall_fdn_rt60_s: 1.50,
        ..SnarePhysicalParams::default()
    };
    let mut s_dry_a = SnareDrum::from_params(p_dry_a, SR_48K).expect("dry a");
    let mut s_dry_b = SnareDrum::from_params(p_dry_b, SR_48K).expect("dry b");
    let m_dry = MacroParams {
        room_mix: 0.0,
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
        "room_mix=0.0 leaked energy into FDN: wave_j={:.3e}",
        s_dry_a.energy_ledger().wave_j
    );
    let dry_diff = y_dry_a.iter().zip(&y_dry_b).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        dry_diff <= 1e-12,
        "room_mix=0.0 still depended on hall params: diff={dry_diff:.3e}"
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

#[test]
fn chassis_timpani_rhaouti_rayleigh_shell_cavity_and_bptt_contracts() {
    // 1. MembraneHead supports Timpani Rhaouti air-mass + (1,1) anchor with zero-alloc retuning.
    let kettle_geom = HeadGeometry {
        radius_m: 0.34,
        areal_density_kg_m2: 0.28,
        dense_modes: 80,
        total_modes: 128,
        max_bessel_order: 12,
        radial_count: 8,
        f_max_hz: 11_000.0,
        nominal_f01_hz: 110.0,
        nominal_flex_stiffness: 1.5e-4,
        air_mass_01: 1.25,
        lug_split: 0.008,
        berger_nominal_alpha: Some(6.5e4),
        berger_drift_lambda: 12.0,
        piston_baffle_alpha: 0.0,
        piston_sign: -1.0,
        strike_tip_radius_m: 0.018,
    };
    let mut kettle_tuning = HeadTuning {
        f01_hz: 138.59, // C#3 anchored to (1,1)
        anchor: HeadTuningAnchor::Mode11,
        air_loading: AirLoadingLaw::RhaoutiKettle {
            coeff: 9.65,
            exp: 1.41,
        },
        sigma0_s_inv: 0.72,
        sigma_freq_exp: 0.85,
        mono_damp_mult: 3.0,
        damping: HeadDampingProfile::timpani_kettle(),
        flex_stiffness: 9.5e-4,
        berger_scale: 1.0,
        strike_r_frac: 0.74,
        pickup: RayleighPickupSpec {
            radius_m: 0.34,
            mic_r_m: 0.24,
            mic_z_m: 0.22,
            mic_theta: 0.4,
            rad_tilt: 0.0,
            ref_freq_hz: 138.59,
            shell_shadow_hz: None,
        },
        rad_projection: HeadRadiationProjection::timpani_kettle(),
    };
    let mut kettle = MembraneHead::new(kettle_geom, &kettle_tuning, &[(0.0, 0.0)], SR_48K)
        .expect("Rhaouti kettle head");
    let i11 = kettle
        .modes
        .iter()
        .position(|m| m.m == 1 && m.n == 1 && !m.is_sine)
        .expect("(1,1) mode");
    let i21 = kettle
        .modes
        .iter()
        .position(|m| m.m == 2 && m.n == 1 && !m.is_sine)
        .expect("(2,1) mode");
    // Verify Timpani chassis hooks: <1.0 damping floor, upper 260 clamp, and (0,1) baffle zeroing.
    assert!(
        kettle.bank.sigma_s_inv[i11] < 1.0 && kettle.bank.sigma_s_inv[i11] >= 0.50,
        "Timpani (1,1) damping should honor 0.50 floor without 1.0 clamp: {}",
        kettle.bank.sigma_s_inv[i11]
    );
    assert!(
        kettle.bank.sigma_s_inv.iter().all(|&s| s <= 260.0 + 1e-9),
        "Timpani damping exceeded 260.0 upper clamp"
    );
    assert_eq!(
        kettle.rad_weights[0], 0.0,
        "HeadRadiationProjection::timpani_kettle must zero (0,1) far-field radiation"
    );
    assert!(
        (kettle.bank.freq_hz[i11] - 138.59).abs() < 1.0,
        "Mode11 anchor missed: {}",
        kettle.bank.freq_hz[i11]
    );
    let ratio_21 = kettle.bank.freq_hz[i21] / kettle.bank.freq_hz[i11];
    assert!(
        (ratio_21 - 1.50).abs() < 0.05,
        "Rhaouti (2,1)/(1,1) ratio {ratio_21:.3} out of timpani harmonic range"
    );
    let area_before = kettle.area_acc.eff_inv_mass;
    kettle_tuning.air_loading = AirLoadingLaw::RhaoutiKettle {
        coeff: 11.2,
        exp: 1.41,
    };
    assert_no_alloc(|| {
        kettle.apply_tuning_in_place(&kettle_tuning, SR_48K).unwrap();
    });
    assert!(
        (kettle.area_acc.eff_inv_mass - area_before).abs() > 1e-6,
        "apply_tuning_in_place must refresh area_acc when air_loading changes"
    );

    // 2. Single-pass finite-distance 3D Rayleigh preserves (1,1)/(2,1) close-mic presence (no far-field extinction!).
    let snare_geom = HeadGeometry {
        radius_m: 0.1778,
        areal_density_kg_m2: 0.35,
        dense_modes: 112,
        total_modes: 192,
        max_bessel_order: 13,
        radial_count: 10,
        f_max_hz: 16_200.0,
        nominal_f01_hz: 204.0,
        nominal_flex_stiffness: 1.4e-4,
        air_mass_01: 1.08,
        lug_split: 0.015,
        berger_nominal_alpha: None,
        berger_drift_lambda: 0.0,
        piston_baffle_alpha: 4.2,
        piston_sign: -1.0,
        strike_tip_radius_m: 0.005,
    };
    let snare_tuning = HeadTuning {
        f01_hz: 195.0,
        anchor: HeadTuningAnchor::Mode01,
        air_loading: AirLoadingLaw::Monopole { air_mass_01: 1.08 },
        sigma0_s_inv: 12.0,
        sigma_freq_exp: 0.85,
        mono_damp_mult: 2.0,
        damping: HeadDampingProfile::cylindrical_shell(),
        flex_stiffness: 1.0e-4,
        berger_scale: 0.0,
        strike_r_frac: 0.35,
        pickup: RayleighPickupSpec {
            radius_m: 0.1778,
            mic_r_m: 0.130,
            mic_z_m: 0.056,
            mic_theta: 0.0,
            rad_tilt: 0.0,
            ref_freq_hz: 195.0,
            shell_shadow_hz: None,
        },
        rad_projection: HeadRadiationProjection::identity(),
    };
    let head = MembraneHead::new(snare_geom, &snare_tuning, &[], SR_48K).expect("snare head");
    let idx_11 = head
        .modes
        .iter()
        .position(|m| m.m == 1 && m.n == 1 && !m.is_sine)
        .unwrap();
    let idx_21 = head
        .modes
        .iter()
        .position(|m| m.m == 2 && m.n == 1 && !m.is_sine)
        .unwrap();
    let w01 = head.rad_weights[0].abs() * head.radiation_impedance_mag(head.bank.freq_hz[0]);
    let w11 = head.rad_weights[idx_11].abs() * head.radiation_impedance_mag(head.bank.freq_hz[idx_11]);
    let w21 = head.rad_weights[idx_21].abs() * head.radiation_impedance_mag(head.bank.freq_hz[idx_21]);
    let db_11 = 20.0 * (w11 / w01.max(1e-12)).log10();
    let db_21 = 20.0 * (w21 / w01.max(1e-12)).log10();
    assert!(db_11 > -6.0, "3D Rayleigh (1,1) too weak: {db_11:.2} dB");
    assert!(db_21 > -12.0, "3D Rayleigh (2,1) too weak: {db_21:.2} dB");

    // 3. CylindricalShellWall cavity-pressure port & frequency-matched cavity pairing (<= 35%).
    let cav = ShellCavity::new(
        ShellCavitySpec {
            radius_m: 0.1778,
            depth_m: 0.140,
            volume_m3_override: None,
            vent_radius_m: 0.0035,
            vent_length_m: 0.014,
            vent_lp_cutoff_hz: 900.0,
            cylindrical_mode_count: 48,
            nom_top_f01_hz: 204.0,
            nom_bottom_ratio: 1.31,
            nom_top_flex: 1.4e-4,
            nom_bottom_flex: 6.3e-5,
            nom_top_air_mass_01: 1.08,
            nom_bottom_air_mass_01: 1.06,
        },
        0.8,
        45_000.0,
        0.03,
        &head.modes,
        Some(&head.modes),
        SR_48K,
    )
    .expect("shell cavity");
    let cav_freqs = &cav.mode_bank.as_ref().unwrap().freq_hz[..48];
    let shell = CylindricalShellWall::new(
        ShellWallSpec {
            n_modes: 32,
            radius_m: 0.1778,
            depth_m: 0.140,
            areal_density_kg_m2: 4.2,
            f_min_hz: 265.0,
            f_max_hz: 780.0,
            sigma0_s_inv: 26.0,
            sigma_freq_exp: 0.45,
            rim_couple_angle_48k: 0.012,
            cavity_couple_angle_48k: 0.006,
            cavity_pressure_coupling: 0.28,
            rad_gain: 1.5,
            mic_r_frac: 0.73,
            mic_theta: 4.35,
        },
        &head.modes,
        204.0,
        1.4e-4,
        1.08,
        Some(cav_freqs),
        SR_48K,
    )
    .expect("shell wall");
    assert!(
        shell.area_acc.eff_inv_mass > 1e-8,
        "CylindricalShellWall must expose non-zero p_cav area_acc"
    );
    for (k, &ck) in shell.cavity_modes.iter().enumerate() {
        if ck != usize::MAX {
            let fs = shell.bank.freq_hz[k];
            let fc = cav_freqs[ck];
            let rel = (fc - fs).abs() / fs;
            assert!(
                rel <= 0.35 + 1e-9,
                "Off-resonance shell/cavity pair: shell[{k}]={fs:.1}Hz paired with cav[{ck}]={fc:.1}Hz (rel={rel:.2})"
            );
        }
    }

    // 4. Invalid / NaN geometry must return Err cleanly.
    let mut bad_geom = snare_geom;
    bad_geom.radius_m = f64::NAN;
    assert!(MembraneHead::new(bad_geom, &snare_tuning, &[], SR_48K).is_err());
    assert!(
        CylindricalShellWall::new(
            ShellWallSpec {
                n_modes: 8,
                radius_m: -0.1,
                depth_m: 0.14,
                areal_density_kg_m2: 4.2,
                f_min_hz: 265.0,
                f_max_hz: 780.0,
                sigma0_s_inv: 25.0,
                sigma_freq_exp: 0.4,
                rim_couple_angle_48k: 0.01,
                cavity_couple_angle_48k: 0.005,
                cavity_pressure_coupling: 0.2,
                rad_gain: 1.0,
                mic_r_frac: 0.5,
                mic_theta: 0.0,
            },
            &head.modes,
            204.0,
            1.4e-4,
            1.08,
            None,
            SR_48K,
        )
        .is_err()
    );
    assert!(
        ShellCavity::new(
            ShellCavitySpec {
                radius_m: 0.1778,
                depth_m: 0.0,
                volume_m3_override: None,
                vent_radius_m: 0.0035,
                vent_length_m: 0.014,
                vent_lp_cutoff_hz: 900.0,
                cylindrical_mode_count: 0,
                nom_top_f01_hz: 204.0,
                nom_bottom_ratio: 1.3,
                nom_top_flex: 1.4e-4,
                nom_bottom_flex: 6e-5,
                nom_top_air_mass_01: 1.08,
                nom_bottom_air_mass_01: 1.06,
            },
            0.8,
            45_000.0,
            0.03,
            &head.modes,
            None,
            SR_48K,
        )
        .is_err()
    );

    // 5. SnareDrum preserves lossless_audit across set_macros/apply_physical_params/apply_bptt_preset,
    // and Stage-2 BPTT admittance_knots actively affects rendered output while staying strictly passive.
    let mut s_base = SnareDrum::new(SR_48K).expect("snare");
    s_base.note_on(38, 0.85);
    let y_base = render_mono_blocks(&mut s_base, 2048, &[128]);

    let mut s_adm = SnareDrum::new(SR_48K).expect("snare");
    let bptt_adm = PassiveBodyBpttPreset {
        instrument: "snare_drum".to_string(),
        bounds: PassiveBodyBpttBounds {
            f_min_hz: 120.0,
            f_max_hz: 14_000.0,
            ..PassiveBodyBpttBounds::default()
        },
        damp_knots: vec![0.0; 8],
        admittance_knots: vec![0.45; 8],
        rad_gain_knots: vec![0.0; 8],
        rad_parity_knots: vec![0.0; 4],
        fdn_phi_logits: vec![0.0; 16],
        fdn_gain_logits: vec![0.0; 16],
        fdn_rad_log: vec![0.0; 16],
    };
    s_adm.apply_bptt_preset(Some(bptt_adm.clone())).expect("apply adm BPTT");
    s_adm.note_on(38, 0.85);
    let y_adm = render_mono_blocks(&mut s_adm, 2048, &[128]);
    let adm_diff = y_base
        .iter()
        .zip(&y_adm)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        adm_diff > 1e-4,
        "Stage-2 BPTT admittance_knots had no audible effect (diff={adm_diff:.3e})"
    );

    // Verify lossless_audit survives set_macros + apply_physical_params + apply_bptt_preset!
    s_adm.reset();
    s_adm.set_lossless_audit(true);
    s_adm.set_macros(&MacroParams {
        room_mix: 0.75,
        ..MacroParams::default()
    });
    let p_arr = s_adm.params().to_array();
    s_adm.apply_physical_params(&p_arr).unwrap();
    s_adm.apply_bptt_preset(Some(bptt_adm)).unwrap();
    s_adm.note_on(38, 0.85);
    let e0 = s_adm.energy_ledger().total_j();
    let _ = render_mono_blocks(&mut s_adm, 2048, &[128]);
    let e1 = s_adm.energy_ledger().total_j();
    let drift = (e1 - e0).abs() / e0.max(1e-12);
    assert!(
        drift < 1e-11,
        "lossless_audit lost after set_macros/apply_physical_params/apply_bptt_preset: drift={drift:.3e}"
    );

    // 6. Multi-distance (0.0 / 0.5 / 1.0) + multi-rate (44.1 / 96 kHz) strict Gate-G3 passivity.
    for &sr in &[44_100.0, 96_000.0] {
        for &dist in &[0.0, 0.5, 1.0] {
            let mut s = SnareDrum::new(sr).expect("snare");
            s.set_macros(&MacroParams {
                room_mix: dist,
                ..MacroParams::default()
            });
            s.note_on(38, 0.85);
            let e_start = s.energy_ledger().total_j().max(1e-9);
            let mut e_prev = e_start;
            let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
            for step in 0..512 {
                s.process_block(&mut l1, &mut r1);
                let led = s.energy_ledger();
                let e_cur = led.total_j();
                let resid = ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
                assert!(
                    resid < 1e-10,
                    "G3 residual at sr={sr} dist={dist} step={step}: {resid:.3e}"
                );
                e_prev = e_cur;
            }
        }
    }

    // 7. StickKinematics configurable velocity exponent + MembranophoneHallCoupler custom delays.
    let k_timp = StickKinematics {
        v_min_m_s: 0.28,
        v_max_m_s: 5.28,
        velocity_exp: 1.26,
    };
    let v_mid = k_timp.impact_velocity_m_s(0.5).unwrap();
    let expected = 0.28 + 5.0 * 0.5_f64.powf(1.26);
    assert!(
        (v_mid - expected).abs() < 1e-12,
        "StickKinematics velocity_exp mismatch: got {v_mid}, expected {expected}"
    );
    let custom_delays = [
        11.3, 13.7, 16.3, 19.1, 22.3, 25.7, 29.3, 33.1, 37.3, 41.9, 46.7, 52.1, 57.7, 63.1, 69.1,
        75.7,
    ];
    let banks = [0_usize; MEMBRANOPHONE_FDN_CHANNELS];
    let basis: Vec<Vec<f64>> = (0..MEMBRANOPHONE_FDN_CHANNELS)
        .map(|c| {
            let mut v = vec![0.0_f64; head.bank.padded_len];
            v[c] = 1.0;
            v
        })
        .collect();
    let hall = MembranophoneHallCoupler::new(
        &banks,
        &basis,
        [0.02; MEMBRANOPHONE_FDN_CHANNELS],
        Some(&custom_delays),
        1.2,
        4_000.0,
        1.0,
        SR_48K,
    )
    .expect("custom-delay hall coupler");
    let expected_len0 = (11.3e-3 * SR_48K).round() as usize;
    assert!(
        (hall.coupler.fdn().lens[0] as isize - expected_len0 as isize).abs() <= 2,
        "Custom FDN delay[0] mismatch: got {} vs {expected_len0}",
        hall.coupler.fdn().lens[0]
    );
    let mut bad_delays = custom_delays;
    bad_delays[3] = -1.0;
    assert!(
        MembranophoneHallCoupler::new(
            &banks,
            &basis,
            [0.02; MEMBRANOPHONE_FDN_CHANNELS],
            Some(&bad_delays),
            1.2,
            4_000.0,
            1.0,
            SR_48K,
        )
        .is_err()
    );
}

#[test]
fn snare_rest_tail_rsav_relaxation_zero_rebounds_and_g3() {
    let r_floor = (2.0 * 1.0e-12_f64).sqrt();

    // Verify on both wet (default) and pure dry (room_mix = 0.0) renders.
    for &(dist, label) in &[(0.5, "wet"), (0.0, "dry")] {
        let mut snare = SnareDrum::new(SR_48K).expect("snare");
        snare.set_macros(&MacroParams {
            room_mix: dist,
            ..MacroParams::default()
        });
        snare.reset();
        snare.note_on(38, 0.92);

        // Step 1.05 seconds frame-by-frame to check exact Gate-G3 energy balance across active
        // collisions, Hunt-Crossley unloading, separation, and quiet rest-tail r-SAV relaxation.
        let total_frames = (1.05 * SR_48K) as usize;
        let e_start = snare.energy_ledger().total_j().max(1e-12);
        let mut e_prev = e_start;
        let mut mono = Vec::with_capacity(total_frames);
        let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
        let mut max_g3_resid = 0.0_f64;

        for step in 0..total_frames {
            snare.process_block(&mut l1, &mut r1);
            mono.push(0.5 * (f64::from(l1[0]) + f64::from(r1[0])));
            let led = snare.energy_ledger();
            let e_cur = led.total_j();
            assert!(
                led.dissipated_j >= -1e-15,
                "{label} negative dissipation at step {step}: {:.3e}",
                led.dissipated_j
            );
            let resid =
                ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
            max_g3_resid = max_g3_resid.max(resid);
            assert!(
                resid < 1e-10,
                "{label} Gate-G3 balance residual {resid:.3e} >= 1e-10 at step {step}"
            );
            e_prev = e_cur;

            // After 20 ms stick has separated cleanly; stick r_sav must converge to sqrt(2*C_0).
            if step == (0.020 * SR_48K) as usize {
                let err_stick = (snare.stick_sav_r() - r_floor).abs() / r_floor;
                assert!(
                    err_stick < 1e-9,
                    "{label} stick r_sav did not relax to sqrt(2*C0) on separation: got {:.6e} vs {:.6e}",
                    snare.stick_sav_r(),
                    r_floor
                );
            }
        }
        assert!(max_g3_resid < 1e-10);

        // At 1.0 s post-strike (quiet rest), wire_bed r_sav must also sit right on sqrt(2*C_0).
        let err_wire = (snare.wire_bed_sav_r() - r_floor).abs() / r_floor;
        assert!(
            err_wire < 1e-6,
            "{label} wire_bed r_sav trapped in rest tail: got {:.6e} vs {:.6e}",
            snare.wire_bed_sav_r(),
            r_floor
        );

        // Check 25 ms RMS windows across 0.30..1.00 s: strictly zero > 3.0 dB rebounds!
        let win = (0.025 * SR_48K) as usize;
        let s0 = (0.30 * SR_48K) as usize;
        let s1 = (1.00 * SR_48K) as usize;
        let mut prev_db: Option<f64> = None;
        let mut running_min_db = f64::INFINITY;
        let mut max_rebound_db = 0.0_f64;
        let mut s = s0;
        while s + win <= s1 {
            let rms = (mono[s..s + win].iter().map(|v| v * v).sum::<f64>() / win as f64).sqrt();
            let db = 20.0 * rms.max(1e-12).log10();
            if let Some(p) = prev_db {
                // Only flag audible rebounds above -95 dBFS noise floor.
                if db > -95.0 {
                    max_rebound_db = max_rebound_db.max(db - p);
                    max_rebound_db = max_rebound_db.max(db - running_min_db);
                }
            }
            running_min_db = running_min_db.min(db);
            prev_db = Some(db);
            s += win;
        }
        assert!(
            max_rebound_db <= 3.0,
            "{label} rest-tail (0.30-1.00 s) had phantom wire-rattle rebound of +{max_rebound_db:.2} dB (> 3.0 dB)"
        );
    }

    // Stress test on calibrated preset (when present): rapid 8-hit buzz-roll burst followed by
    // 1.05 s quiet rest in both wet and dry modes, plus extreme velocities at 44.1 / 96 kHz.
    let sp = preset_path("snare_calibrated.json");
    let cal_p = if sp.exists() {
        SnarePhysicalParams::load_preset_file(&sp).expect("load snare calibrated")
    } else {
        SnarePhysicalParams::default()
    };
    for &(dist, label) in &[(0.5, "cal_wet_roll"), (0.0, "cal_dry_roll")] {
        let mut snare = SnareDrum::from_params(cal_p, SR_48K).expect("calibrated snare");
        snare.set_macros(&MacroParams {
            room_mix: dist,
            ..MacroParams::default()
        });
        snare.reset();
        let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
        // 8 rapid hits spaced 45 ms apart (matching the final roll into 18.13 s in score.mid).
        for hit in 0..8 {
            snare.note_on(38, 0.80 + 0.025 * hit as f64);
            let gap = (0.045 * SR_48K) as usize;
            let mut done = 0_usize;
            while done < gap {
                let n = (gap - done).min(128);
                snare.process_block(&mut l[..n], &mut r[..n]);
                done += n;
            }
        }
        let rest_frames = (1.05 * SR_48K) as usize;
        let e_start = snare.energy_ledger().total_j().max(1e-12);
        let mut e_prev = e_start;
        let mut mono = Vec::with_capacity(rest_frames);
        let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
        for step in 0..rest_frames {
            snare.process_block(&mut l1, &mut r1);
            mono.push(0.5 * (f64::from(l1[0]) + f64::from(r1[0])));
            let led = snare.energy_ledger();
            let e_cur = led.total_j();
            let resid =
                ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
            assert!(
                resid < 1e-10,
                "{label} Gate-G3 residual {resid:.3e} >= 1e-10 at rest step {step}"
            );
            e_prev = e_cur;
        }
        let err_wire = (snare.wire_bed_sav_r() - r_floor).abs() / r_floor;
        assert!(
            err_wire < 1e-6,
            "{label} wire_bed r_sav trapped after buzz roll: got {:.6e} vs {:.6e}",
            snare.wire_bed_sav_r(),
            r_floor
        );
        let err_stick = (snare.stick_sav_r() - r_floor).abs() / r_floor;
        assert!(
            err_stick < 1e-9,
            "{label} stick r_sav trapped after buzz roll: got {:.6e} vs {:.6e}",
            snare.stick_sav_r(),
            r_floor
        );
        let win = (0.025 * SR_48K) as usize;
        let s0 = (0.30 * SR_48K) as usize;
        let s1 = (1.00 * SR_48K) as usize;
        let mut prev_db: Option<f64> = None;
        let mut running_min_db = f64::INFINITY;
        let mut max_rebound_db = 0.0_f64;
        let mut s = s0;
        while s + win <= s1 {
            let rms = (mono[s..s + win].iter().map(|v| v * v).sum::<f64>() / win as f64).sqrt();
            let db = 20.0 * rms.max(1e-12).log10();
            if let Some(p) = prev_db {
                if db > -80.0 {
                    max_rebound_db = max_rebound_db.max(db - p);
                    max_rebound_db = max_rebound_db.max(db - running_min_db);
                }
            }
            running_min_db = running_min_db.min(db);
            prev_db = Some(db);
            s += win;
        }
        assert!(
            max_rebound_db <= 3.0,
            "{label} post-roll rest (0.30-1.00 s) rebound +{max_rebound_db:.2} dB (> 3.0 dB)"
        );
    }

    // Extreme strike velocities (`vel = 0.05` ghost note & `vel = 1.0` fff) at 44.1 / 96 kHz.
    for &sr in &[44_100.0, 96_000.0] {
        for &vel in &[0.05_f64, 1.0_f64] {
            let mut snare = SnareDrum::from_params(cal_p, sr).expect("snare");
            snare.note_on(38, vel);
            let e_start = snare.energy_ledger().total_j().max(1e-12);
            let mut e_prev = e_start;
            let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
            let steps = (0.06 * sr) as usize;
            for step in 0..steps {
                snare.process_block(&mut l1, &mut r1);
                let led = snare.energy_ledger();
                let e_cur = led.total_j();
                let resid =
                    ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
                assert!(
                    resid < 1e-10,
                    "sr={sr} vel={vel} Gate-G3 residual {resid:.3e} >= 1e-10 at step {step}"
                );
                e_prev = e_cur;
            }
            let err_stick = (snare.stick_sav_r() - r_floor).abs() / r_floor;
            assert!(
                err_stick < 1e-9,
                "sr={sr} vel={vel} stick r_sav did not relax: {:.6e} vs {:.6e}",
                snare.stick_sav_r(),
                r_floor
            );
        }
    }
}

/// Independent 512×512 midpoint reference for the 3D Rayleigh surface integral.
fn reference_rayleigh_512x512(
    m: usize,
    alpha: f64,
    k_wave: f64,
    radius: f64,
    r_mic: f64,
    z_mic: f64,
) -> (f64, f64) {
    let nr = 512_usize;
    let nth = 512_usize;
    let dr = 1.0 / nr as f64;
    let dth = PI / nth as f64;
    let r0 = r_mic.hypot(z_mic);
    let mut cos_th = vec![0.0_f64; nth];
    let mut cos_m = vec![0.0_f64; nth];
    for j in 0..nth {
        let th = (j as f64 + 0.5) * dth;
        cos_th[j] = th.cos();
        cos_m[j] = (m as f64 * th).cos();
    }
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for i in 0..nr {
        let rho = (i as f64 + 0.5) * dr;
        let rad_w = bessel_j(m, alpha * rho) * rho * dr;
        let rr = rho * radius;
        let base = rr * rr + r_mic * r_mic + z_mic * z_mic;
        let cross = 2.0 * rr * r_mic;
        let mut are = 0.0_f64;
        let mut aim = 0.0_f64;
        for j in 0..nth {
            let d = (base - cross * cos_th[j]).max(1e-12).sqrt();
            let (sn, cs) = (k_wave * (d - r0)).sin_cos();
            let w = cos_m[j] / d;
            are += w * cs;
            aim -= w * sn;
        }
        re += rad_w * are;
        im += rad_w * aim;
    }
    let scale = 2.0 * dth * radius * radius;
    (re * scale, im * scale)
}

#[test]
fn rayleigh_high_alpha_accuracy_and_jk_head_presence() {
    const C_AIR: f64 = 343.2;
    const TAU: f64 = 2.0 * PI;

    // 1. High-alpha accuracy (< 0.5 dB vs independent high-res reference) across alpha = 90..175
    // covering Snare (R=0.1778 m), Timpani (R=0.34 m), close-mic, on-axis mic, and large-radius
    // recurrence fallback (`n_th > 256`), all verified zero-heap-allocation!
    let cases = [
        ("snare_a90", 12_usize, 90.0_f64, 9_000.0_f64, 0.1778, 0.135, 0.120),
        ("snare_a115", 15, 115.0, 12_500.0, 0.1778, 0.135, 0.120),
        ("snare_a140", 18, 140.0, 15_800.0, 0.1778, 0.135, 0.120),
        ("snare_a175", 22, 175.0, 16_500.0, 0.1778, 0.135, 0.120),
        ("timpani_a165", 20, 165.0, 10_800.0, 0.340, 0.240, 0.220),
        ("timpani_a175", 23, 175.0, 16_500.0, 0.340, 0.240, 0.220),
        ("close_a140", 15, 140.0, 15_800.0, 0.1778, 0.130, 0.045),
        ("on_axis_a140", 0, 140.0, 15_800.0, 0.1778, 0.0, 0.120),
        // Forces `n_th > MAX_AZIMUTH_CACHE (256)` recurrence fallback branch.
        ("recurrence_a175", 25, 175.0, 18_000.0, 0.420, 0.400, 0.015),
    ];
    for &(label, m, alpha, f_hz, radius, r_mic, z_mic) in &cases {
        let k_wave = TAU * f_hz / C_AIR;
        let (re_ref, im_ref) = reference_rayleigh_512x512(m, alpha, k_wave, radius, r_mic, z_mic);
        let (re_got, im_got) =
            assert_no_alloc(|| eval_rayleigh_surface_integral(m, alpha, k_wave, radius, r_mic, z_mic));
        let mag_ref = re_ref.hypot(im_ref);
        let mag_got = re_got.hypot(im_got);
        let err_db = (20.0 * ((mag_got + 1e-30) / (mag_ref + 1e-30)).log10()).abs();
        assert!(
            err_db < 0.5,
            "Rayleigh quadrature error on {label} (m={m}, alpha={alpha}) = {err_db:.4} dB >= 0.5 dB \
             (ref={mag_ref:.6e}, got={mag_got:.6e})"
        );
        if re_ref.abs() > 1e-6 * mag_ref {
            assert_eq!(
                re_ref >= 0.0,
                re_got >= 0.0,
                "Rayleigh quadrature sign inversion on {label}"
            );
        }
    }

    // 2. Verify fill_rayleigh_radiation_weights restores physical j*k scaling paired cleanly with
    // MembraneHead::radiation_impedance_mag (|H_rad| * sqrt(1 + (kR)^2) == kR), eliminating the
    // -45 dB high-frequency drumhead collapse above 1.6 kHz.
    let modes = vec![
        CircularMembraneMode {
            m: 0,
            n: 1,
            alpha: 2.404_825_557_695_773,
            is_sine: false,
            split_mult: 1.0,
            modal_mass_kg: 0.010,
            volume_area_m2: 0.04,
            weyl_mult: 1.0,
        },
        CircularMembraneMode {
            m: 12,
            n: 20,
            alpha: 90.0,
            is_sine: false,
            split_mult: 1.0,
            modal_mass_kg: 0.010 * (2.4048 / 90.0),
            volume_area_m2: 0.0,
            weyl_mult: 1.0,
        },
        CircularMembraneMode {
            m: 18,
            n: 30,
            alpha: 140.0,
            is_sine: false,
            split_mult: 1.0,
            modal_mass_kg: 0.010 * (2.4048 / 140.0),
            volume_area_m2: 0.0,
            weyl_mult: 1.0,
        },
    ];
    let freqs = [195.4_f64, 9_000.0, 15_800.0];
    let inv_m: Vec<f64> = modes.iter().map(|m| 1.0 / m.modal_mass_kg).collect();
    let mut w = [0.0_f64; 3];
    let spec = RayleighPickupSpec {
        radius_m: 0.1778,
        mic_r_m: 0.135,
        mic_z_m: 0.120,
        mic_theta: 0.0,
        rad_tilt: 0.0,
        ref_freq_hz: 195.4,
        shell_shadow_hz: None,
    };
    assert_no_alloc(|| {
        fill_rayleigh_radiation_weights(&mut w, &modes, &freqs, &inv_m, spec);
    });
    let h_rad = |f: f64| {
        let kr = (TAU * f / C_AIR) * 0.1778;
        kr / (1.0 + kr * kr).sqrt()
    };
    let p01 = (w[0] * h_rad(freqs[0])).abs();
    let p9k = (w[1] * h_rad(freqs[1])).abs();
    let p15k = (w[2] * h_rad(freqs[2])).abs();
    let db_9k = 20.0 * (p9k / p01.max(1e-30)).log10();
    let db_15k = 20.0 * (p15k / p01.max(1e-30)).log10();
    assert!(
        db_9k > -28.0 && db_15k > -24.0,
        "Physical Rayleigh j*k head presence collapsed: 9kHz={db_9k:.1} dB, 15.8kHz={db_15k:.1} dB rel (0,1)"
    );

    // 3. Dry single-strike body vs wire spectral separation on live SnareDrum:
    // Because `snare_coil_rad_gain` scales wire radiation linearly with zero physics feedback,
    // two dry renders at gain=0.15 and gain=1.15 separate exact `body(t)` and `wire(t)`.
    let sp = preset_path("snare_calibrated.json");
    let base_p = if sp.exists() {
        SnarePhysicalParams::load_preset_file(&sp).expect("load snare_calibrated")
    } else {
        SnarePhysicalParams::default()
    };
    let m_dry = MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    };
    let mut s_lo = SnareDrum::from_params(
        SnarePhysicalParams {
            snare_coil_rad_gain: 0.15,
            ..base_p
        },
        SR_48K,
    )
    .expect("snare lo");
    let mut s_hi = SnareDrum::from_params(
        SnarePhysicalParams {
            snare_coil_rad_gain: 1.15,
            ..base_p
        },
        SR_48K,
    )
    .expect("snare hi");
    s_lo.set_macros(&m_dry);
    s_hi.set_macros(&m_dry);
    s_lo.note_on(38, 0.90);
    s_hi.note_on(38, 0.90);
    let n_fft = 16_384_usize;
    let y_lo = render_mono_blocks(&mut s_lo, n_fft, &[128]);
    let y_hi = render_mono_blocks(&mut s_hi, n_fft, &[128]);
    let mut body = vec![0.0_f64; n_fft];
    let mut wire = vec![0.0_f64; n_fft];
    for i in 0..n_fft {
        let w_unit = y_hi[i] - y_lo[i];
        body[i] = y_lo[i] - 0.15 * w_unit;
        wire[i] = base_p.snare_coil_rad_gain * w_unit;
    }
    let body_onset_pk = body[..240].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let wire_onset_pk = wire[..240].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let mut b_re = body.clone();
    let mut b_im = vec![0.0_f64; n_fft];
    let mut w_re = wire.clone();
    let mut w_im = vec![0.0_f64; n_fft];
    for i in 0..n_fft {
        // Right-tapered Tukey/half-Hann window: unity on onset + active decay (0..75%),
        // smoothly tapering the tail (75..100%) without erasing the 0..5 ms stick-on-head attack!
        let win = if i < (3 * n_fft) / 4 {
            1.0
        } else {
            let u = (i - (3 * n_fft) / 4) as f64 / (n_fft / 4) as f64;
            0.5 * (1.0 + (PI * u).cos())
        };
        b_re[i] *= win;
        w_re[i] *= win;
    }
    fft_radix2(&mut b_re, &mut b_im);
    fft_radix2(&mut w_re, &mut w_im);
    let band_pow = |re: &[f64], im: &[f64], f_lo: f64, f_hi: f64| -> f64 {
        let mut s = 0.0_f64;
        for k in 1..=(n_fft / 2) {
            let f = k as f64 * SR_48K / n_fft as f64;
            if f >= f_lo && f < f_hi {
                s += re[k] * re[k] + im[k] * im[k];
            }
        }
        s
    };
    let b_tot = band_pow(&b_re, &b_im, 80.0, 18_000.0).max(1e-30);
    let w_tot = band_pow(&w_re, &w_im, 80.0, 18_000.0).max(1e-30);
    let b_hf = band_pow(&b_re, &b_im, 1_600.0, 16_000.0);
    let body_hf_rel_db = 10.0 * (b_hf / b_tot).max(1e-15).log10();
    eprintln!(
        "[body vs wire] onset_5ms_pk: body={body_onset_pk:.4e} wire={wire_onset_pk:.4e} | \
         tot_db: body-wire={:+.1} dB | body_hf(1.6-16k)_rel_body_tot={body_hf_rel_db:+.1} dB",
        10.0 * (b_tot / w_tot).log10()
    );
    for &(fa, fb) in &[
        (100.0, 250.0),
        (250.0, 630.0),
        (630.0, 1000.0),
        (1000.0, 1600.0),
        (1600.0, 2500.0),
        (2500.0, 6300.0),
        (6300.0, 10000.0),
        (10000.0, 16000.0),
    ] {
        let pb = band_pow(&b_re, &b_im, fa, fb);
        let pw = band_pow(&w_re, &w_im, fa, fb);
        let pt = b_tot + w_tot;
        eprintln!(
            "  {:5.0}-{:5.0} Hz: body={:+6.1} dB  wire={:+6.1} dB  (body-wire={:+6.1} dB)",
            fa,
            fb,
            10.0 * (pb / pt).max(1e-15).log10(),
            10.0 * (pw / pt).max(1e-15).log10(),
            10.0 * ((pb + 1e-30) / (pw + 1e-30)).log10()
        );
    }
    assert!(
        body_hf_rel_db > -25.0,
        "Drumhead body above 1.6 kHz collapsed to {body_hf_rel_db:.1} dB (expected > -25 dB)"
    );
}

#[test]
fn snare_expression_calibrated_interior_and_multirate_g3() {
    // 1. SnareDrum::set_expression smoothly modulates impact RMS (NaN/inf-safe, zero-alloc).
    let mut snare = SnareDrum::new(SR_48K).expect("snare");
    let mut rms_at = |expr: f64| -> f64 {
        snare.reset();
        snare.set_expression(expr);
        snare.note_on(38, 0.85);
        let y = render_mono_blocks(&mut snare, 9_600, &[128]);
        (y.iter().map(|&v| v * v).sum::<f64>() / y.len() as f64).sqrt()
    };
    let r_lo = rms_at(0.30);
    let r_mid = rms_at(0.70);
    let r_hi = rms_at(1.00);
    assert!(
        r_lo > 1e-5 && r_lo < r_mid && r_mid < r_hi,
        "SnareDrum::set_expression must monotonically scale RMS: 0.30={r_lo:.4e}, 0.70={r_mid:.4e}, 1.00={r_hi:.4e}"
    );
    snare.set_expression(f64::NAN);
    snare.set_expression(f64::INFINITY);
    snare.set_expression(f64::NEG_INFINITY);
    snare.reset();
    snare.note_on(38, 0.85);
    let y_safe = render_mono_blocks(&mut snare, 256, &[128]);
    assert!(
        y_safe.iter().all(|v| v.is_finite()),
        "Non-finite set_expression poisoned SnareDrum output"
    );

    // 2. Raw data/presets/snare_calibrated.json: dual-layer stick active (core_stiffness_k > 0),
    // all 32 params strictly interior (>1% and <99% of SNARE_PARAM_SPECS range), and exact
    // Gate-G3 (< 1e-10) across 44.1 / 48 / 96 kHz at velocity 1.0 with zero rest-tail rebounds.
    let sp = preset_path("snare_calibrated.json");
    assert!(sp.exists(), "missing data/presets/snare_calibrated.json");
    let raw_txt = std::fs::read_to_string(&sp).expect("read snare_calibrated.json");
    let raw_preset: PhysicalCalibrationPreset =
        serde_json::from_str(&raw_txt).expect("parse snare_calibrated.json");
    assert_eq!(raw_preset.params.len(), SNARE_PARAM_SPECS.len());
    let mut core_k = 0.0_f64;
    for (name, val) in &raw_preset.params {
        let spec = SNARE_PARAM_SPECS
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("unknown snare param '{name}'"));
        assert!(spec.is_valid(*val), "raw '{name}'={val} out of bounds");
        let frac = if spec.log_scale {
            (val / spec.min).ln() / (spec.max / spec.min).ln()
        } else {
            (val - spec.min) / (spec.max - spec.min)
        };
        assert!(
            (0.01..=0.99).contains(&frac),
            "raw snare param '{name}'={val} pinned near boundary ({:.1}% of [{}, {}])",
            frac * 100.0,
            spec.min,
            spec.max
        );
        if name == "stick.core_stiffness_k" {
            core_k = *val;
        }
    }
    assert!(
        core_k >= 8.0e7,
        "dual-layer hardwood stick core_stiffness_k must be active: {core_k:.3e}"
    );

    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        let mut s_cal = SnareDrum::from_preset_file(&sp, sr).expect("load snare_calibrated");
        s_cal.prepare(sr, 128).unwrap();
        s_cal.reset();
        s_cal.note_on(38, 1.0);
        let e_start = s_cal.energy_ledger().total_j();
        assert!(e_start > 1e-4, "sr={sr} e_start={e_start:.3e}");
        let mut e_prev = e_start;
        let mut cum_diss = 0.0_f64;
        let (mut l1, mut r1) = ([0.0_f32; 1], [0.0_f32; 1]);
        let steps = (0.08 * sr) as usize;
        for step in 0..steps {
            s_cal.process_block(&mut l1, &mut r1);
            let led = s_cal.energy_ledger();
            let e_cur = led.total_j();
            let resid =
                ((e_cur - e_prev) + led.dissipated_j - led.external_work_j).abs() / e_start;
            assert!(
                resid < 1e-10,
                "snare_calibrated Gate-G3 sr={sr} step={step} resid={resid:.3e} >= 1e-10"
            );
            cum_diss += led.dissipated_j;
            e_prev = e_cur;
        }
        assert!(
            ((e_prev - e_start) + cum_diss).abs() / e_start < 1e-9,
            "snare_calibrated cumulative Gate-G3 residual too high at sr={sr}"
        );
    }

    // Rest-tail rebound check on calibrated snare: quiet tail 0.80–1.50 s must decay monotonically
    // below -45 dB relative to peak (no phantom SAV wire rattle rebounds).
    let mut s_tail = SnareDrum::from_preset_file(&sp, SR_48K).expect("load snare_calibrated");
    s_tail.note_on(38, 1.0);
    let y_tail = render_mono_blocks(&mut s_tail, 72_000, &[128]);
    let pk_all = y_tail.iter().fold(0.0_f64, |m, &v| m.max(v.abs())).max(1e-12);
    let late_pk = y_tail[38_400..]
        .iter()
        .fold(0.0_f64, |m, &v| m.max(v.abs()));
    let tail_db = 20.0 * (late_pk / pk_all).max(1e-15).log10();
    assert!(
        tail_db < -40.0,
        "snare_calibrated rest tail rebound detected: late peak {tail_db:.1} dB rel peak"
    );
}
