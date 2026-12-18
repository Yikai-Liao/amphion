//! Deterministic physical behavior checks through the public synth interface.

use amphion_core::{AmphionSynth, Archetype, MacroParams, NullProbe, PatchState};

fn make_synth(archetype: Archetype, rate: f64) -> AmphionSynth {
    AmphionSynth::new(
        rate,
        256,
        PatchState {
            archetype,
            params: MacroParams::default(),
        },
    )
    .unwrap()
}

fn render(synth: &mut AmphionSynth, count: usize) -> Vec<f64> {
    let mut output = Vec::with_capacity(count);
    let mut left = [0.0_f32; 256];
    let mut right = [0.0_f32; 256];
    let mut remaining = count;
    while remaining > 0 {
        let frames = remaining.min(left.len());
        synth.process_block(&mut left[..frames], &mut right[..frames], &mut NullProbe);
        output.extend(
            left[..frames]
                .iter()
                .zip(&right[..frames])
                .map(|(l, r)| (f64::from(*l) + f64::from(*r)) * 0.5),
        );
        remaining -= frames;
    }
    output
}

fn rms(signal: &[f64]) -> f64 {
    (signal.iter().map(|sample| sample * sample).sum::<f64>() / signal.len() as f64).sqrt()
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    let numerator = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a - left_mean) * (b - right_mean))
        .sum::<f64>();
    let left_energy = left.iter().map(|x| (x - left_mean).powi(2)).sum::<f64>();
    let right_energy = right.iter().map(|x| (x - right_mean).powi(2)).sum::<f64>();
    numerator / (left_energy * right_energy).sqrt().max(1e-30)
}

#[test]
fn nonlinear_strikes_do_not_superpose_linearly() {
    let mut first = make_synth(Archetype::ConcertPiano, 48_000.0);
    let mut second = make_synth(Archetype::ConcertPiano, 48_000.0);
    let mut combined = make_synth(Archetype::ConcertPiano, 48_000.0);
    first.note_on(60, 0.8);
    second.note_on(64, 0.8);
    combined.note_on(60, 0.8);
    combined.note_on(64, 0.8);
    let first = render(&mut first, 4096);
    let second = render(&mut second, 4096);
    let combined = render(&mut combined, 4096);
    let error = combined
        .iter()
        .zip(first.iter().zip(&second))
        .map(|(sum, (a, b))| (sum - a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let reference = combined
        .iter()
        .map(|sample| sample * sample)
        .sum::<f64>()
        .sqrt();
    assert!(error / reference.max(1e-30) > 0.01);

    let mut soft = make_synth(Archetype::ConcertPiano, 48_000.0);
    let mut hard = make_synth(Archetype::ConcertPiano, 48_000.0);
    soft.note_on(60, 0.4);
    hard.note_on(60, 0.8);
    let soft_energy = rms(&render(&mut soft, 4096)).powi(2);
    let hard_energy = rms(&render(&mut hard, 4096)).powi(2);
    assert!((hard_energy / soft_energy - 4.0).abs() > 0.02);
}

#[test]
fn same_note_restrike_depends_on_live_phase() {
    fn strike_after(delay: usize) -> Vec<f64> {
        let mut synth = make_synth(Archetype::ConcertPiano, 48_000.0);
        synth.note_on(60, 0.7);
        let _ = render(&mut synth, delay);
        synth.note_on(60, 0.7);
        render(&mut synth, 2048)
    }

    let early = strike_after(503);
    let late = strike_after(911);
    let early_energy = early
        .iter()
        .take(512)
        .map(|sample| sample * sample)
        .sum::<f64>();
    let late_energy = late
        .iter()
        .take(512)
        .map(|sample| sample * sample)
        .sum::<f64>();
    assert!((early_energy - late_energy).abs() > 1e-12);
    assert!(correlation(&early, &late) < 0.96);
}

#[test]
fn sympathetic_response_favors_related_harmonics() {
    fn response(note: Option<u8>) -> (f64, f64) {
        let mut synth = make_synth(Archetype::ConcertPiano, 48_000.0);
        if let Some(note) = note {
            synth.note_on(note, 1e-9);
        }
        synth.note_on(48, 0.85);
        let _ = render(&mut synth, 24_000);
        synth.note_off(48);
        let tail = render(&mut synth, 24_000);
        let frequency = 440.0 * 2.0_f64.powf((f64::from(note.unwrap_or(67)) - 69.0) / 12.0);
        let phase_step = 2.0 * std::f64::consts::PI * frequency / 48_000.0;
        let (sine, cosine) = tail
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(sine, cosine), (i, x)| {
                let phase = phase_step * i as f64;
                (sine + x * phase.sin(), cosine + x * phase.cos())
            });
        (sine, cosine)
    }

    let baseline = response(None);
    let consonant_pair = response(Some(67));
    let dissonant_pair = response(Some(66));
    let consonant =
        ((consonant_pair.0 - baseline.0).powi(2) + (consonant_pair.1 - baseline.1).powi(2)).sqrt();
    let dissonant =
        ((dissonant_pair.0 - baseline.0).powi(2) + (dissonant_pair.1 - baseline.1).powi(2)).sqrt();
    assert!(
        consonant / dissonant.max(1e-30) > 10.0,
        "consonant={consonant}, dissonant={dissonant}, ratio={}",
        consonant / dissonant.max(1e-30)
    );
}

#[test]
fn bowed_cello_sustains_and_releases_smoothly() {
    let mut synth = make_synth(Archetype::BowedCello, 48_000.0);
    synth.note_on(48, 0.8);
    let signal = render(&mut synth, 96_000);
    let initial_rms = rms(&signal[9_600..24_000]);
    let sustained_rms = rms(&signal[48_000..96_000]);
    assert!(sustained_rms > initial_rms * 0.2);
    synth.note_off(48);
    let release = render(&mut synth, 48_000);
    assert!(rms(&release[24_000..]) < sustained_rms);
}

#[test]
fn velocity_response_is_continuous_and_bounded() {
    let mut previous_energy = None;
    let mut largest_ratio = 1.0_f64;
    for velocity in 1..=127 {
        let mut synth = make_synth(Archetype::ConcertPiano, 48_000.0);
        synth.note_on(60, f64::from(velocity) / 127.0);
        let energy = rms(&render(&mut synth, 1024)).powi(2);
        assert!(energy.is_finite() && energy > 0.0);
        if let Some(previous) = previous_energy {
            let ratio = energy.max(previous) / energy.min(previous).max(1e-30);
            largest_ratio = largest_ratio.max(ratio);
        }
        previous_energy = Some(energy);
    }
    assert!(
        largest_ratio < 4.5,
        "velocity continuity ratio {largest_ratio}"
    );
}

#[test]
fn common_sample_rates_render_finite_physics() {
    for rate in [44_100.0, 47_952.0, 48_000.0, 96_000.0] {
        let mut synth = make_synth(Archetype::ConcertPiano, rate);
        synth.note_on(60, 0.75);
        let signal = render(&mut synth, 8192);
        assert!(signal.iter().all(|sample| sample.is_finite()));
        assert!(rms(&signal) > 1e-7);
    }
}
