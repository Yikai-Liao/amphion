//! Deterministic physical behavior checks across real Layer-3 instruments.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{ConcertPiano, Harpsichord};
use amphion_core::instruments::{Instrument, InstrumentId};
use std::sync::OnceLock;

static BASE_PIANO: OnceLock<ConcertPiano> = OnceLock::new();
static BASE_HARPSICHORD: OnceLock<Harpsichord> = OnceLock::new();

fn make_inst(id: InstrumentId, rate: f64) -> Box<dyn Instrument> {
    match id {
        InstrumentId::ConcertPiano => {
            let mut p = BASE_PIANO
                .get_or_init(|| ConcertPiano::new(48_000.0).unwrap())
                .clone_fresh();
            if (rate - 48_000.0).abs() > 1e-6 {
                p.prepare(rate, 256).unwrap();
            }
            Box::new(p)
        }
        InstrumentId::Harpsichord => {
            let mut h = BASE_HARPSICHORD
                .get_or_init(|| Harpsichord::new(48_000.0).unwrap())
                .clone_fresh();
            if (rate - 48_000.0).abs() > 1e-6 {
                h.prepare(rate, 256).unwrap();
            }
            Box::new(h)
        }
        other => other.create(rate).unwrap(),
    }
}

fn render_mono(inst: &mut dyn Instrument, count: usize) -> Vec<f64> {
    let mut output = Vec::with_capacity(count);
    let mut left = [0.0_f32; 256];
    let mut right = [0.0_f32; 256];
    let mut remaining = count;
    while remaining > 0 {
        let frames = remaining.min(left.len());
        inst.process_block(&mut left[..frames], &mut right[..frames]);
        output.extend(
            left[..frames]
                .iter()
                .zip(&right[..frames])
                .map(|(l, r)| 0.5 * (f64::from(*l) + f64::from(*r))),
        );
        remaining -= frames;
    }
    output
}

fn rms(signal: &[f64]) -> f64 {
    (signal.iter().map(|s| s * s).sum::<f64>() / signal.len().max(1) as f64).sqrt()
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let lm = left.iter().sum::<f64>() / left.len() as f64;
    let rm = right.iter().sum::<f64>() / right.len() as f64;
    let num: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a - lm) * (b - rm))
        .sum();
    let le: f64 = left.iter().map(|x| (x - lm).powi(2)).sum();
    let re: f64 = right.iter().map(|x| (x - rm).powi(2)).sum();
    num / (le * re).sqrt().max(1e-30)
}

fn spectral_power(signal: &[f64], frequency: f64, rate: f64) -> f64 {
    let (step_sin, step_cos) = (std::f64::consts::TAU * frequency / rate).sin_cos();
    let (win_sin, win_cos) = (std::f64::consts::TAU / signal.len() as f64).sin_cos();
    let (mut sine, mut cosine) = (0.0, 1.0);
    let (mut ws, mut wc) = (0.0, 1.0);
    let (mut re, mut im) = (0.0, 0.0);
    for sample in signal {
        let w = sample * (0.5 - 0.5 * wc);
        re += w * cosine;
        im += w * sine;
        (sine, cosine) = (
            sine * step_cos + cosine * step_sin,
            cosine * step_cos - sine * step_sin,
        );
        (ws, wc) = (ws * win_cos + wc * win_sin, wc * win_cos - ws * win_sin);
    }
    re * re + im * im
}

fn band_power(signal: &[f64], rate: f64, low_hz: f64, high_hz: f64) -> f64 {
    let n = signal.len();
    let mut sum = 0.0;
    let step = (n / 1024).max(1);
    let mut bin = 1usize;
    while bin <= n / 2 {
        let freq = bin as f64 * rate / n as f64;
        if (low_hz..=high_hz).contains(&freq) {
            sum += spectral_power(signal, freq, rate);
        }
        bin += step;
    }
    sum
}

#[test]
fn piano_nonlinear_felt_and_restrike_phase_physics() {
    // 1. Nonlinear felt hammer velocity response does not scale quadratically like a linear impulse.
    let mut soft = make_inst(InstrumentId::ConcertPiano, 48_000.0);
    let mut hard = make_inst(InstrumentId::ConcertPiano, 48_000.0);
    soft.note_on(60, 0.35);
    hard.note_on(60, 0.70);
    let soft_e = rms(&render_mono(soft.as_mut(), 4096)).powi(2);
    let hard_e = rms(&render_mono(hard.as_mut(), 4096)).powi(2);
    assert!(hard_e > soft_e * 2.0);
    assert!((hard_e / soft_e.max(1e-30) - 4.0).abs() > 0.02);

    // 2. Same-note restrike interacts with live vibrating string phase.
    let strike_after = |delay: usize| -> Vec<f64> {
        let mut p = make_inst(InstrumentId::ConcertPiano, 48_000.0);
        p.note_on(60, 0.7);
        let _ = render_mono(p.as_mut(), delay);
        p.note_on(60, 0.7);
        render_mono(p.as_mut(), 2048)
    };
    let early = strike_after(503);
    let late = strike_after(911);
    assert!(correlation(&early, &late) < 0.96);
}

#[test]
fn bowed_cello_sustains_releases_and_maintains_low_dc() {
    let mut cello = make_inst(InstrumentId::BowedCello, 48_000.0);
    cello.note_on(48, 0.82);
    let signal = render_mono(cello.as_mut(), 48_000);
    let initial_rms = rms(&signal[4_800..16_000]);
    let sustained_rms = rms(&signal[24_000..48_000]);
    let mean = signal.iter().sum::<f64>() / signal.len() as f64;
    assert!(sustained_rms > initial_rms * 0.25 && sustained_rms > 1e-4);
    assert!(mean.abs() < 0.005, "cello DC offset {mean}");

    cello.note_off(48);
    let release = render_mono(cello.as_mut(), 36_000);
    assert!(rms(&release[24_000..]) < sustained_rms * 0.6);
}

#[test]
fn bronze_gong_note_off_rings_freely_and_blooms_nonlinearly() {
    let rate = 48_000.0;
    let mut held = make_inst(InstrumentId::BronzeGong, rate);
    let mut released = make_inst(InstrumentId::BronzeGong, rate);
    held.note_on(45, 0.95);
    released.note_on(45, 0.95);
    let mut h_sig = render_mono(held.as_mut(), 2_880);
    let mut r_sig = render_mono(released.as_mut(), 2_880);
    released.note_off(45);
    h_sig.extend(render_mono(held.as_mut(), 16_000));
    r_sig.extend(render_mono(released.as_mut(), 16_000));

    let tail_h = rms(&h_sig[12_000..]);
    let tail_r = rms(&r_sig[12_000..]);
    let retention = tail_r / tail_h.max(1e-12);
    assert!(retention >= 0.95, "note_off choked gong: retention={retention}");

    let mut soft = make_inst(InstrumentId::BronzeGong, rate);
    soft.note_on(45, 0.15);
    let s_sig = render_mono(soft.as_mut(), 18_880);
    let bright = |sig: &[f64]| {
        band_power(sig, rate, 450.0, 6_000.0) / band_power(sig, rate, 45.0, 450.0).max(1e-30)
    };
    assert!(
        bright(&h_sig[2_400..]) > bright(&s_sig[2_400..]) * 1.15,
        "fortissimo gong should exhibit stronger nonlinear upper-mode bloom than pianissimo"
    );
}

#[test]
fn snare_drum_has_broadband_wire_transient_and_fast_decay() {
    let rate = 48_000.0;
    let mut snare = make_inst(InstrumentId::SnareDrum, rate);
    snare.note_on(38, 0.88);
    let sig = render_mono(snare.as_mut(), 24_000);
    let transient = &sig[..3_840];
    let tail = &sig[16_800..21_600];
    let wire_share =
        band_power(transient, rate, 1_200.0, 8_500.0) / band_power(transient, rate, 60.0, 12_000.0).max(1e-30);
    let decay_db = 20.0 * (rms(transient) / rms(tail).max(1e-15)).log10();
    assert!(wire_share >= 0.12, "snare wire share too low: {wire_share}");
    assert!(decay_db >= 14.0, "snare decay too slow: {decay_db} dB");
}

#[test]
fn all_families_remain_finite_and_bounded_at_macro_extremes() {
    let samples = [
        (InstrumentId::ConcertPiano, 60),
        (InstrumentId::Harpsichord, 60),
        (InstrumentId::BowedCello, 48),
        (InstrumentId::BronzeGong, 45),
        (InstrumentId::SnareDrum, 38),
    ];
    for (id, note) in samples {
        for value in [0.0, 1.0] {
            let mut inst = make_inst(id, 48_000.0);
            inst.set_macros(&MacroParams {
                exciter_hardness: value,
                exciter_position: value,
                exciter_friction: value,
                resonator_inharmonicity: value,
                resonator_decay_time: value,
                resonator_brightness: value,
                resonator_detune_stereo: value,
                body_coupling: value,
                body_size: value,
                body_nonlinearity: value,
                room_mix: value,
                perf_damping_pedal: value,
            });
            inst.note_on(note, 0.95);
            let sig = render_mono(inst.as_mut(), 9_600);
            let peak = sig.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
            assert!(
                sig.iter().all(|s| s.is_finite()) && peak < 16.0,
                "{} unstable at macro extreme {value}: peak={peak}",
                id.slug()
            );
        }
    }
}
