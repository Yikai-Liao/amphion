//! Tier-1 pure-Rust anti-sawtooth, anti-buzz, decay-monotonicity, and stereo-field hygiene tests.
//!
//! Synthetic falsification tests verify that `amphion_eval::metrics::hygiene` reliably catches
//! ideal sawtooth waves, square waves, frozen-HF BLIT pulse trains, dead-mono stereo, ultrasonic
//! attack hash, and impulsive sustain crest, while passing a warm decaying acoustic bell with
//! decorrelated stereo. Live tests verify clean controls (`ConcertPiano`, `Marimba`) and
//! plucked-string regression gates (`Guzheng`, `Pipa`, `ClassicalGuitar`, `Harpsichord`).

use amphion_core::MacroParams;
use amphion_core::instruments::InstrumentId;
use amphion_eval::metrics::hygiene::{
    attack_ultrasonic_ratio_db, partial_decay_rates_db_per_s, spectral_centroid_over_f0,
    stereo_field_hygiene, sustain_harmonic_hygiene, unpitched_hf_sustain_crest,
};
use std::f64::consts::TAU;

const SR: u32 = 48_000;

fn synth_harmonic_series(
    sr: u32,
    dur_s: f64,
    f0: f64,
    amps: impl Fn(usize) -> f64,
    t60_s: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let n = (f64::from(sr) * dur_s).round() as usize;
    let nyq_lim = 0.45 * f64::from(sr);
    let max_k = (nyq_lim / f0).floor().max(1.0) as usize;
    let mut out = vec![0.0_f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let t = i as f64 / f64::from(sr);
        let att = (t / 0.004).min(1.0);
        let mut s = 0.0_f64;
        for k in 1..=max_k {
            let a = amps(k);
            if a.abs() <= 1e-12 {
                continue;
            }
            let decay = (-6.907_755_278_982_137 * t / t60_s(k).max(1e-3)).exp();
            s += a * decay * (TAU * f0 * k as f64 * t).sin();
        }
        *slot = 0.25 * att * s;
    }
    out
}

fn render_instrument(id: InstrumentId, note: u8, vel: f64, dur_s: f64, room_mix: f64) -> (Vec<f64>, Vec<f64>) {
    let mut inst = id.create(f64::from(SR)).expect("create instrument");
    inst.set_macros(&MacroParams {
        room_mix,
        ..MacroParams::default()
    });
    let total = (f64::from(SR) * dur_s).round() as usize;
    let block = 128_usize;
    let mut left = Vec::with_capacity(total);
    let mut right = Vec::with_capacity(total);
    let mut l_blk = [0.0_f32; 128];
    let mut r_blk = [0.0_f32; 128];

    inst.note_on(note, vel);
    let mut done = 0_usize;
    while done < total {
        let take = block.min(total - done);
        inst.process_block(&mut l_blk[..take], &mut r_blk[..take]);
        left.extend(l_blk[..take].iter().map(|&v| f64::from(v)));
        right.extend(r_blk[..take].iter().map(|&v| f64::from(v)));
        done += take;
    }
    (left, right)
}

fn mono_mix(left: &[f64], right: &[f64]) -> Vec<f64> {
    left.iter()
        .zip(right)
        .map(|(&l, &r)| 0.5 * (l + r))
        .collect()
}

fn simple_noise(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn sawtooth_wave_caught_by_hygiene_detectors() {
    let f0 = 261.625_6;
    let saw = synth_harmonic_series(
        SR,
        0.6,
        f0,
        |k| {
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            sign / k as f64
        },
        |_| 100.0,
    );
    let h = sustain_harmonic_hygiene(&saw, SR, f0, 0.14, 0.42);
    assert!(
        h.cycle_saw_minus_sine > 0.08,
        "expected sawtooth flip > 0.08, got {h:?}"
    );
    assert!(
        h.h4_plus_over_h1_3_db > -10.0,
        "expected sawtooth H4+ > -10 dB, got {h:?}"
    );
    assert!(
        h.hf_wave_ncc > 0.85,
        "expected sawtooth HF periodicity > 0.85, got {h:?}"
    );
}

#[test]
fn square_wave_caught_by_hygiene_detectors() {
    let f0 = 261.625_6;
    let sq = synth_harmonic_series(
        SR,
        0.6,
        f0,
        |k| if k % 2 == 1 { 1.0 / k as f64 } else { 0.0 },
        |_| 100.0,
    );
    let h = sustain_harmonic_hygiene(&sq, SR, f0, 0.14, 0.42);
    assert!(
        h.odd_over_even_db > 15.0,
        "expected square odd/even skew > 15 dB, got {h:?}"
    );
    assert!(
        h.h4_plus_over_h1_3_db > -11.5,
        "expected square H4+ > -11.5 dB (theoretical -10.85 dB), got {h:?}"
    );
}

#[test]
fn frozen_hf_blit_pulse_train_caught_by_hygiene_detectors() {
    let f0 = 220.0;
    let blit = synth_harmonic_series(SR, 0.8, f0, |_| 1.0, |_| 100.0);
    let h = sustain_harmonic_hygiene(&blit, SR, f0, 0.14, 0.48);
    assert!(
        h.hf_wave_ncc > 0.90,
        "expected BLIT HF NCC > 0.90, got {h:?}"
    );
    assert!(
        h.h4_plus_over_h1_3_db > -3.0,
        "expected BLIT H4+ > -3 dB, got {h:?}"
    );
    let slopes = partial_decay_rates_db_per_s(&blit, SR, f0, 6, 0.10, 0.65);
    assert!(
        slopes[5].abs() < 1.5 && slopes[5] > -1.5,
        "expected frozen H6 decay near 0 dB/s, got {slopes:?}"
    );
}

#[test]
fn dead_mono_stereo_caught_by_hygiene_detectors() {
    let f0 = 261.625_6;
    let mono = synth_harmonic_series(SR, 0.5, f0, |k| 1.0 / (k * k) as f64, |k| 2.0 / k as f64);
    let st = stereo_field_hygiene(&mono, &mono, SR);
    assert!(
        st.iacc_mid_0_5_4k > 0.999 && st.iacc_hi_4_12k > 0.999,
        "expected dead-mono IACC ~ 1.0, got {st:?}"
    );
    assert!(
        st.side_over_mid_db < -60.0,
        "expected dead-mono S/M < -60 dB, got {st:?}"
    );
}

#[test]
fn warm_decaying_acoustic_bell_with_decorrelated_stereo_passes() {
    let f0 = 261.625_6;
    let n = (f64::from(SR) * 0.9).round() as usize;
    let bell = synth_harmonic_series(
        SR,
        0.9,
        f0,
        |k| 1.0 / (k as f64).powi(2),
        |k| 2.4 / (k as f64).powf(0.85),
    );
    // Add decorrelated low-level hall/body air so stereo IACC < 0.5 across both bands.
    let n_l = simple_noise(0x1111_2222_3333_4444, n);
    let n_r = simple_noise(0x5555_6666_7777_8888, n);
    let mut left = vec![0.0_f64; n];
    let mut right = vec![0.0_f64; n];
    for i in 0..n {
        let t = i as f64 / f64::from(SR);
        let env = (-2.0 * t).exp();
        left[i] = 0.5 * bell[i] + 0.08 * env * n_l[i];
        right[i] = 0.5 * bell[i] + 0.08 * env * n_r[i];
    }

    let h = sustain_harmonic_hygiene(&bell, SR, f0, 0.14, 0.42);
    assert!(
        h.cycle_saw_minus_sine < 0.0,
        "warm bell should be sine-like (<0), got {h:?}"
    );
    assert!(
        h.h4_plus_over_h1_3_db < -15.0,
        "warm bell H4+ should be < -15 dB, got {h:?}"
    );
    let slopes = partial_decay_rates_db_per_s(&bell, SR, f0, 5, 0.06, 0.70);
    for k in 0..4 {
        assert!(
            slopes[k + 1] < slopes[k],
            "expected T60(k) decreasing (more negative slope) at k={}, got {slopes:?}",
            k + 1
        );
    }
    let st = stereo_field_hygiene(&n_l, &n_r, SR);
    assert!(
        st.iacc_mid_0_5_4k < 0.5 && st.iacc_hi_4_12k < 0.5 && st.side_over_mid_db > -6.0,
        "decorrelated stereo should pass, got {st:?}"
    );
    let c_early = spectral_centroid_over_f0(&bell, SR, f0, 0.02, 0.12);
    let c_late = spectral_centroid_over_f0(&bell, SR, f0, 0.35, 0.75);
    assert!(
        c_late < c_early,
        "expected falling centroid: early={c_early:.3}, late={c_late:.3}"
    );
    assert!(
        h.hir_db > 15.0,
        "clean bell should have high HIR (>15 dB), got {h:?}"
    );
}

#[test]
fn attack_ultrasonic_and_hf_sustain_crest_detectors_work() {
    let n = (f64::from(SR) * 0.7).round() as usize;
    let mut ultra = vec![0.0_f64; n];
    let mut clean = vec![0.0_f64; n];
    for i in 0..n {
        let t = i as f64 / f64::from(SR);
        clean[i] = 0.3 * (TAU * 440.0 * t).sin() * (-2.0 * t).exp();
        let burst = if t < 0.020 {
            0.3 * (TAU * 16_500.0 * t).sin()
        } else {
            0.0
        };
        ultra[i] = clean[i] + burst;
    }
    assert!(attack_ultrasonic_ratio_db(&ultra, SR) > -10.0);
    assert!(attack_ultrasonic_ratio_db(&clean, SR) < -40.0);

    let smooth_noise = simple_noise(0xABCD_1234_5678_90EF, n);
    let smooth_crest = unpitched_hf_sustain_crest(&smooth_noise, SR);
    let mut spiky = vec![0.0_f64; n];
    spiky[0] = 1.0;
    for k in (5_000..n).step_by(3_500) {
        spiky[k] = 0.8;
    }
    let spiky_crest = unpitched_hf_sustain_crest(&spiky, SR);
    assert!(
        smooth_crest > 2.0 && smooth_crest < 6.0,
        "expected smooth broadband crest in (2, 6), got {smooth_crest}"
    );
    assert!(
        spiky_crest > 8.0,
        "expected impulsive sustain crest > 8, got {spiky_crest}"
    );
}

#[test]
fn concert_piano_passes_stereo_decay_and_non_sawtooth_hygiene() {
    let f0 = 261.625_6;
    let (left, right) = render_instrument(InstrumentId::ConcertPiano, 60, 0.90, 0.65, 0.28);
    let mono = mono_mix(&left, &right);

    let st = stereo_field_hygiene(&left, &right, SR);
    assert!(
        st.iacc_hi_4_12k <= 0.85,
        "ConcertPiano stereo IACC_hi too mono: {st:?}"
    );
    assert!(
        st.side_over_mid_db >= -12.0,
        "ConcertPiano S/M too narrow: {st:?}"
    );

    let c_early = spectral_centroid_over_f0(&mono, SR, f0, 0.005, 0.08);
    let c_late = spectral_centroid_over_f0(&mono, SR, f0, 0.30, 0.62);
    assert!(
        c_late < c_early,
        "ConcertPiano centroid should fall: early={c_early:.3}, late={c_late:.3}"
    );

    let h = sustain_harmonic_hygiene(&mono, SR, f0, 0.14, 0.42);
    assert!(
        h.cycle_saw_minus_sine < 0.05,
        "ConcertPiano should not be sawtooth-like: {h:?}"
    );
    assert!(
        attack_ultrasonic_ratio_db(&mono, SR) < -20.0,
        "ConcertPiano attack >14 kHz hash too high"
    );
}

#[test]
fn marimba_has_zero_sawtooth_buzz_and_clean_ultrasonic_attack() {
    let f0 = 261.625_6;
    let (left, right) = render_instrument(InstrumentId::Marimba, 60, 0.80, 0.75, 0.25);
    let mono = mono_mix(&left, &right);
    let h = sustain_harmonic_hygiene(&mono, SR, f0, 0.10, 0.36);
    assert!(
        h.h4_plus_over_h1_3_db < -12.0,
        "Marimba H4+ should be clean (< -12 dB), got {h:?}"
    );
    assert!(
        h.cycle_saw_minus_sine < 0.0,
        "Marimba should be sine/bell-like (< 0), got {h:?}"
    );
    let c_early = spectral_centroid_over_f0(&mono, SR, f0, 0.005, 0.08);
    let c_late = spectral_centroid_over_f0(&mono, SR, f0, 0.22, 0.65);
    assert!(
        c_late < c_early,
        "Marimba centroid should fall: early={c_early:.3}, late={c_late:.3}"
    );
    assert!(
        attack_ultrasonic_ratio_db(&mono, SR) < -20.0,
        "Marimba attack >14 kHz hash too high"
    );
}

#[test]
fn plucked_free_decay_centroid_falls() {
    let f0 = 261.625_6;
    for id in [
        InstrumentId::Guzheng,
        InstrumentId::Pipa,
        InstrumentId::ClassicalGuitar,
        InstrumentId::Harpsichord,
    ] {
        let (l, r) = render_instrument(id, 60, 0.75, 1.0, 0.0);
        let mono = mono_mix(&l, &r);
        let c_early = spectral_centroid_over_f0(&mono, SR, f0, 0.02, 0.14);
        let c_late = spectral_centroid_over_f0(&mono, SR, f0, 0.40, 0.90);
        assert!(
            c_late < c_early,
            "{}: centroid should fall during free decay (early={c_early:.3}, late={c_late:.3})",
            id.slug()
        );
    }
}

#[test]
fn plucked_no_1sample_attack_hash() {
    for id in [
        InstrumentId::Guzheng,
        InstrumentId::Pipa,
        InstrumentId::ClassicalGuitar,
        InstrumentId::Harpsichord,
    ] {
        let (l, r) = render_instrument(id, 60, 0.85, 0.4, 0.0);
        let mono = mono_mix(&l, &r);
        let u_db = attack_ultrasonic_ratio_db(&mono, SR);
        assert!(
            u_db < -25.0,
            "{}: 0-20 ms >14 kHz attack hash {u_db:.2} dB >= -25.0 dB",
            id.slug()
        );
    }
}

#[test]
fn plucked_partial_t60_ordering() {
    let f0 = 261.625_6;
    for id in [
        InstrumentId::Guzheng,
        InstrumentId::Pipa,
        InstrumentId::ClassicalGuitar,
    ] {
        let (l, r) = render_instrument(id, 60, 0.75, 1.1, 0.0);
        let mono = mono_mix(&l, &r);
        let slopes = partial_decay_rates_db_per_s(&mono, SR, f0, 6, 0.08, 0.95);
        assert!(
            slopes[0].is_finite() && slopes[0] < 0.0,
            "{}: invalid H1 decay slope {slopes:?}",
            id.slug()
        );
        for (idx, &slope) in slopes.iter().enumerate().skip(2) {
            if slope.is_finite() {
                assert!(
                    slope < slopes[0],
                    "{}: partial H{} decay slope {slope:.2} dB/s not steeper than H1 {:.2} dB/s",
                    id.slug(),
                    idx + 1,
                    slopes[0]
                );
            }
        }
    }
}

#[test]
fn plucked_bend_continuity() {
    let mut inst = InstrumentId::Guzheng
        .create(f64::from(SR))
        .expect("create guzheng");
    inst.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    let mut l_blk = [0.0_f32; 64];
    let mut r_blk = [0.0_f32; 64];
    let mut mono = Vec::with_capacity(64 * 200);
    inst.note_on(60, 0.75);
    for blk in 0..200_usize {
        if blk == 100 {
            inst.set_pitch_bend(2.0);
        }
        inst.process_block(&mut l_blk, &mut r_blk);
        mono.extend(
            l_blk
                .iter()
                .zip(&r_blk)
                .map(|(&l, &r)| 0.5 * (f64::from(l) + f64::from(r))),
        );
    }
    let bend_idx = 100 * 64;
    let pre_max_step = mono[bend_idx - 256..bend_idx]
        .windows(2)
        .fold(0.0_f64, |m, w| m.max((w[1] - w[0]).abs()));
    let at_step = (mono[bend_idx] - mono[bend_idx - 1]).abs();
    assert!(
        at_step <= pre_max_step.max(1e-4) * 3.0,
        "Guzheng pitch-bend zipper step: at_step={at_step:.6} vs pre_max_step={pre_max_step:.6}"
    );
}

#[test]
fn plucked_stereo_field_hygiene_passes() {
    for id in [
        InstrumentId::Guzheng,
        InstrumentId::Pipa,
        InstrumentId::ClassicalGuitar,
    ] {
        let (left, right) = render_instrument(id, 60, 0.82, 0.75, 0.25);
        let st = stereo_field_hygiene(&left, &right, SR);
        eprintln!(
            "{}: stereo iacc_mid={:.3}, iacc_hi={:.3}, side_over_mid={:.2} dB",
            id.slug(),
            st.iacc_mid_0_5_4k,
            st.iacc_hi_4_12k,
            st.side_over_mid_db
        );
        assert!(
            st.iacc_hi_4_12k <= 0.85,
            "{}: stereo IACC_hi too mono: {st:?}",
            id.slug()
        );
        assert!(
            st.side_over_mid_db >= -14.0,
            "{}: stereo S/M too narrow: {st:?}",
            id.slug()
        );
    }
}
