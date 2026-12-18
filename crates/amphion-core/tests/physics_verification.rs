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
    fn response(receiver: u8) -> f64 {
        let mut reference = make_synth(Archetype::ConcertPiano, 48_000.0);
        let mut coupled = make_synth(Archetype::ConcertPiano, 48_000.0);
        // A vanishingly soft launch lifts the receiver's dampers without
        // obscuring the bridge-induced motion with an audible hammer strike.
        coupled.note_on(receiver, 1e-18);
        reference.note_on(48, 0.85);
        coupled.note_on(48, 0.85);
        let reference = render(&mut reference, 48_000);
        let coupled = render(&mut coupled, 48_000);
        let difference: Vec<_> = coupled.iter().zip(reference).map(|(a, b)| a - b).collect();
        let frequency = 440.0 * 2.0_f64.powf((f64::from(receiver) - 69.0) / 12.0);
        spectral_power(&difference, frequency).sqrt()
    }
    let consonant = response(67);
    let dissonant = response(66);
    assert!(
        consonant > 1e-6,
        "inaudible sympathetic measurement {consonant}"
    );
    assert!(
        consonant / dissonant.max(1e-30) > 10.0,
        "consonant={consonant}, dissonant={dissonant}"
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

/// Measures a Hann-windowed Fourier component without bin quantization.
fn spectral_power(signal: &[f64], frequency: f64) -> f64 {
    let (step_sin, step_cos) = (std::f64::consts::TAU * frequency / 48_000.0).sin_cos();
    let (window_sin, window_cos) = (std::f64::consts::TAU / signal.len() as f64).sin_cos();
    let (mut sine, mut cosine) = (0.0, 1.0);
    let (mut ws, mut wc) = (0.0, 1.0);
    let (mut real, mut imaginary) = (0.0, 0.0);
    for sample in signal {
        let windowed = sample * (0.5 - 0.5 * wc);
        real += windowed * cosine;
        imaginary += windowed * sine;
        (sine, cosine) = (
            sine * step_cos + cosine * step_sin,
            cosine * step_cos - sine * step_sin,
        );
        (ws, wc) = (
            ws * window_cos + wc * window_sin,
            wc * window_cos - ws * window_sin,
        );
    }
    real * real + imaginary * imaginary
}

#[test]
fn bar1_bach_sixteen_note_arpeggio_has_100_percent_note_onsets() {
    let mut synth = make_synth(Archetype::ConcertPiano, 48_000.0);
    synth.control_change(64, 127);
    // BWV 846, bar one, at 120 quarter notes per minute.
    let notes = [
        60, 64, 67, 72, 76, 67, 72, 76, 60, 64, 67, 72, 76, 67, 72, 76,
    ];
    let mut previous_tail = 0.0;
    for (slot, note) in notes.into_iter().enumerate() {
        synth.note_on(note, 0.8);
        let signal = render(&mut synth, 6_000);
        let onset = rms(&signal[..1_024]);
        println!("Bach slot {slot} onset {onset:.6} previous {previous_tail:.6}");
        assert!(onset > 0.003, "slot {slot} is below audible onset level");
        assert!(
            onset > previous_tail * 1.01,
            "slot {slot} has no positive energy onset"
        );
        previous_tail = rms(&signal[4_976..]);
        synth.note_off(note);
    }
}

#[test]
fn sixteen_repeated_hammer_strikes_all_have_positive_energy_onsets() {
    let mut synth = make_synth(Archetype::ConcertPiano, 48_000.0);
    synth.control_change(64, 127);
    for strike in 0..16 {
        // Reconstruct the identical live string state with the final hammer
        // omitted. This separates fresh impact energy from phase cancellation
        // against the ringing fundamental at the microphone.
        let mut unstruck = make_synth(Archetype::ConcertPiano, 48_000.0);
        unstruck.control_change(64, 127);
        for _ in 0..strike {
            unstruck.note_on(60, 0.8);
            render(&mut unstruck, 6_000);
        }
        let baseline = render(&mut unstruck, 1_024);
        synth.note_on(60, 0.8);
        let signal = render(&mut synth, 6_000);
        let fresh_impact: Vec<_> = signal.iter().zip(baseline).map(|(a, b)| a - b).collect();
        let onset = rms(&fresh_impact);
        println!("repeated strike {strike} fresh onset {onset:.6}");
        assert!(onset > 0.015, "dropped repeated strike {strike}");
        assert!(rms(&signal[..1_024]) > 0.003);
    }
}

#[test]
fn sustained_bowed_cello_has_less_than_minus_sixty_dbfs_dc() {
    let mut synth = make_synth(Archetype::BowedCello, 48_000.0);
    synth.note_on(48, 0.85);
    let signal = render(&mut synth, 96_000);
    let mean = signal.iter().sum::<f64>() / signal.len() as f64;
    println!("cello DC {mean}, RMS {}", rms(&signal));
    assert!(rms(&signal[48_000..]) > 0.003, "cello sustain is inaudible");
    assert!(mean.abs() < 0.001, "DC exceeds -60 dBFS at {mean}");
}

/// Finds the fundamental near equal temperament with sub-cent resolution.
fn fundamental_cents(signal: &[f64], note: u8) -> f64 {
    let fundamental = 440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0);
    let power = |cents: f64| spectral_power(signal, fundamental * 2.0_f64.powf(cents / 1_200.0));
    let (mut low, mut high) = (-4.0, 4.0);
    for _ in 0..32 {
        let left = low + (high - low) / 3.0;
        let right = high - (high - low) / 3.0;
        if power(left) > power(right) {
            high = right;
        } else {
            low = left;
        }
    }
    (low + high) * 0.5
}

#[test]
fn sustain_pedal_chords_pull_pitch_by_less_than_one_cent() {
    let mut isolated = make_synth(Archetype::ConcertPiano, 48_000.0);
    let mut chord = make_synth(Archetype::ConcertPiano, 48_000.0);
    isolated.note_on(72, 0.8);
    chord.note_on(72, 0.8);
    for note in [48, 60, 64, 67] {
        chord.note_on(note, 0.7);
    }
    for pedal in 0..=127 {
        isolated.control_change(64, pedal);
        chord.control_change(64, pedal);
        render(&mut isolated, 128);
        render(&mut chord, 128);
    }
    let isolated = render(&mut isolated, 48_000);
    let chord = render(&mut chord, 48_000);
    let solo_pitch = fundamental_cents(&isolated, 72);
    let chord_pitch = fundamental_cents(&chord, 72);
    println!("solo {solo_pitch:.4} cents, chord {chord_pitch:.4} cents");
    assert!((solo_pitch - chord_pitch).abs() < 1.0);
    assert!(
        chord
            .iter()
            .all(|sample| sample.is_finite() && sample.abs() < 4.0)
    );
}

fn spectral_brightness(signal: &[f64]) -> f64 {
    let difference_energy = signal
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).powi(2))
        .sum::<f64>();
    difference_energy
        / signal
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>()
            .max(1e-30)
}

#[test]
fn bronze_gong_fortissimo_blooms_into_upper_modes() {
    fn gong(velocity: f64, nonlinearity: f64) -> Vec<f64> {
        let mut synth = make_synth(Archetype::BronzeGong, 48_000.0);
        synth.set_macro_param(amphion_core::param_id("body.nonlinearity"), nonlinearity);
        synth.note_on(43, velocity);
        render(&mut synth, 24_000)
    }
    let soft = gong(0.15, 0.9);
    let loud = gong(0.95, 0.9);
    let linear = gong(0.95, 0.0);
    let soft_brightness = spectral_brightness(&soft[2_400..]);
    let loud_brightness = spectral_brightness(&loud[2_400..]);
    let linear_brightness = spectral_brightness(&linear[2_400..]);
    println!(
        "gong brightness pp={soft_brightness}, ff={loud_brightness}, linear={linear_brightness}"
    );
    assert!(
        loud_brightness > soft_brightness * 1.4,
        "no velocity-dependent bronze bloom"
    );
    assert!(
        loud_brightness > linear_brightness * 1.2,
        "no nonlinear upper-mode transfer"
    );
}

#[test]
fn released_notes_and_pedal_changes_are_independent_of_block_partitioning() {
    let mut whole = make_synth(Archetype::ConcertPiano, 48_000.0);
    let mut split = make_synth(Archetype::ConcertPiano, 48_000.0);
    whole.note_on(60, 0.8);
    split.note_on(60, 0.8);
    for event in 0..200 {
        if event == 2 {
            whole.note_off(60);
            split.note_off(60);
        }
        if event == 3 {
            whole.control_change(64, 127);
            split.control_change(64, 127);
        }
        if event == 20 {
            whole.control_change(64, 0);
            split.control_change(64, 0);
        }
        let expected = render(&mut whole, 256);
        let mut actual = Vec::new();
        for size in [17, 19, 31, 67, 122] {
            actual.extend(render(&mut split, size));
        }
        assert_eq!(
            expected, actual,
            "partition-dependent audio at event {event}"
        );
    }
}

#[test]
fn all_physical_families_remain_bounded_at_control_extremes() {
    for archetype in [
        Archetype::ConcertPiano,
        Archetype::BowedCello,
        Archetype::BronzeGong,
        Archetype::SnareMembrane,
    ] {
        for value in [0.0, 1.0] {
            let mut synth = make_synth(archetype, 48_000.0);
            for metadata in amphion_core::PARAM_METADATA {
                synth.set_macro_param(metadata.param_id(), value);
            }
            for note in [24, 48, 72, 96] {
                synth.note_on(note, 1.0);
            }
            let signal = render(&mut synth, 48_000);
            let peak = signal.iter().map(|sample| sample.abs()).fold(0.0, f64::max);
            println!("{archetype:?} controls={value} peak={peak}");
            assert!(signal.iter().all(|sample| sample.is_finite()));
            assert!(
                peak < 8.0,
                "{archetype:?} became unstable at controls {value}"
            );
        }
    }
}

#[test]
fn piano_choir_has_a_two_stage_decay() {
    let mut synth = make_synth(Archetype::ConcertPiano, 48_000.0);
    synth.note_on(60, 0.8);
    let signal = render(&mut synth, 480_000);
    // Schroeder integration measures the energy envelope without confusing
    // beating minima with the sustained decay of the unison choir.
    let mut integrated: Vec<_> = signal.iter().map(|sample| sample * sample).collect();
    for index in (0..integrated.len() - 1).rev() {
        integrated[index] += integrated[index + 1];
    }
    let crossing = |db: f64| {
        integrated
            .iter()
            .position(|energy| *energy < integrated[0] * 10.0_f64.powf(db / 10.0))
            .unwrap() as f64
            / 48_000.0
    };
    let edt = crossing(-10.0) * 6.0;
    let t60 = crossing(-60.0);
    println!("piano EDT={edt}, T60={t60}, ratio={}", t60 / edt);
    assert!(t60 / edt > 1.35);
}
