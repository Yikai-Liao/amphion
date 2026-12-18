//! Time-aligned acoustic measurements for PCM, reference recordings, and MIDI scores.

use crate::midi::{Event, Kind};
use serde_json::{Value, json};
use std::{borrow::Cow, f64::consts::PI};

fn fft(real: &mut [f64], imag: &mut [f64]) {
    let n = real.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            real.swap(i, j);
            imag.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -2.0 * PI / len as f64;
        let wr = angle.cos();
        let wi = angle.sin();
        for start in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0, 0.0);
            for k in 0..len / 2 {
                let a = start + k;
                let b = a + len / 2;
                let tr = ur * real[b] - ui * imag[b];
                let ti = ur * imag[b] + ui * real[b];
                real[b] = real[a] - tr;
                imag[b] = imag[a] - ti;
                real[a] += tr;
                imag[a] += ti;
                let next = ur * wr - ui * wi;
                ui = ur * wi + ui * wr;
                ur = next;
            }
        }
        len *= 2;
    }
}
fn spectrum(samples: &[f32]) -> Vec<f64> {
    const FRAME: usize = 4096;
    const HOP: usize = 2048;
    let starts: Vec<usize> = if samples.is_empty() {
        vec![0]
    } else {
        (0..samples.len()).step_by(HOP).collect()
    };
    let rms_for = |start: usize| {
        let end = (start + FRAME).min(samples.len());
        (samples[start..end]
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum::<f64>()
            / FRAME as f64)
            .sqrt()
    };
    let active: Vec<usize> = starts
        .iter()
        .copied()
        .filter(|start| rms_for(*start) > 1e-4)
        .collect();
    let frames = if active.is_empty() { &starts } else { &active };
    let mut average = vec![0.0; FRAME / 2 + 1];
    for &start in frames {
        let mut re = vec![0.0; FRAME];
        let mut im = vec![0.0; FRAME];
        for (index, value) in re.iter_mut().enumerate() {
            let sample = samples.get(start + index).copied().unwrap_or(0.0);
            let window = 0.5 - 0.5 * (2.0 * PI * index as f64 / (FRAME - 1) as f64).cos();
            *value = f64::from(sample) * window;
        }
        fft(&mut re, &mut im);
        for (power, (real, imag)) in average.iter_mut().zip(re.into_iter().zip(im)) {
            *power += real * real + imag * imag;
        }
    }
    for power in &mut average {
        *power /= frames.len().max(1) as f64;
    }
    average
}
pub fn high_frequency_energy_db(samples: &[f32], rate: u32) -> f64 {
    let powers = spectrum(samples);
    let bin_hz = f64::from(rate) / ((powers.len() - 1) * 2) as f64;
    let energy = powers
        .iter()
        .enumerate()
        .filter(|(index, _)| *index as f64 * bin_hz >= 2_000.0)
        .map(|(_, power)| *power)
        .sum::<f64>();
    10.0 * energy.max(1e-30).log10()
}

fn erb_bands(samples: &[f32], rate: u32) -> Vec<f64> {
    let p = spectrum(samples);
    let n = (p.len() - 1) * 2;
    let hz = rate as f64 / n as f64;
    let erb = |f: f64| 21.4 * (1.0 + 0.00437 * f).ln();
    let inv = |e: f64| (e / 21.4).exp_m1() / 0.00437;
    let lo = erb(50.0);
    let hi = erb(16_000.0_f64.min(rate as f64 * 0.49));
    let mut bands: Vec<f64> = (0..24)
        .map(|band| {
            let a = inv(lo + (hi - lo) * band as f64 / 24.0);
            let b = inv(lo + (hi - lo) * (band + 1) as f64 / 24.0);
            let start = (a / hz).floor() as usize;
            let end = (b / hz).ceil() as usize;
            let sum = p
                .iter()
                .enumerate()
                .filter(|(i, _)| *i >= start && *i < end)
                .map(|(_, v)| *v)
                .sum::<f64>();
            10.0 * (sum.max(1e-24)).log10()
        })
        .collect();
    let mean = bands.iter().sum::<f64>() / bands.len() as f64;
    for value in &mut bands {
        *value -= mean;
    }
    bands
}
fn decay(samples: &[f32], rate: u32) -> Vec<Value> {
    let bands = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    bands
        .iter()
        .map(|f| {
            let mut filtered = Vec::with_capacity(samples.len());
            let omega = 2.0 * PI * f / rate as f64;
            let alpha = omega.sin() / 1.414;
            let a0 = 1.0 + alpha;
            let b0 = alpha / a0;
            let b2 = -b0;
            let a1 = -2.0 * omega.cos() / a0;
            let a2 = (1.0 - alpha) / a0;
            let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
            for sample in samples {
                let x = f64::from(*sample);
                let y = b0 * x + b2 * x2 - a1 * y1 - a2 * y2;
                filtered.push(y);
                x2 = x1;
                x1 = x;
                y2 = y1;
                y1 = y;
            }
            let mut energy: Vec<f64> = filtered.iter().map(|x| x * x).collect();
            let total = energy.iter().sum::<f64>().max(1e-30);
            let mut acc = 0.0;
            for v in energy.iter_mut().rev() {
                acc += *v;
                *v = 10.0 * (acc / total).max(1e-12).log10();
            }
            let crossing = |threshold: f64| {
                energy
                    .iter()
                    .position(|v| *v <= threshold)
                    .map(|i| i as f64 / rate as f64)
            };
            let t30 = crossing(-30.0).unwrap_or(0.0);
            let edt = crossing(-10.0).unwrap_or(0.0);
            json!({"center_hz":f,"t60_seconds":t30*2.0,"t30_seconds":t30,"edt_seconds":edt*6.0})
        })
        .collect()
}
pub fn true_peak(l: &[f32], r: &[f32]) -> f64 {
    l.iter()
        .zip(r)
        .map(|(a, b)| f64::from(a.abs().max(b.abs())))
        .chain(l.windows(2).zip(r.windows(2)).map(|(a, b)| {
            let la = (a[0] + a[1]) * 0.5;
            let rb = (b[0] + b[1]) * 0.5;
            f64::from(la.abs().max(rb.abs()))
        }))
        .fold(0.0, f64::max)
}
pub fn integrated_lufs(l: &[f32], r: &[f32], _rate: u32) -> f64 {
    if l.is_empty() {
        return f64::NEG_INFINITY;
    }
    // BS.1770 channel weighting with a simple first-order high-pass K-weight approximation.
    let mut energy = 0.0;
    let mut hp = [0.0f64; 2];
    let mut prev = [0.0f64; 2];
    for (a, b) in l.iter().zip(r) {
        for (i, x) in [a, b].iter().enumerate() {
            let x = f64::from(**x);
            hp[i] = 0.995 * (hp[i] + x - prev[i]);
            prev[i] = x;
            energy += hp[i] * hp[i];
        }
    }
    -0.691 + 10.0 * (energy / (l.len() * 2) as f64).max(1e-30).log10()
}
fn early_steady_high_frequency_ratio(samples: &[f32], rate: u32) -> f64 {
    let early_end = samples.len().min((rate as usize * 20) / 1000);
    let steady_start = (rate as usize * 100) / 1000;
    let steady_end = samples.len().min((rate as usize * 400) / 1000);
    let (mut previous, mut early_energy, mut steady_energy) = (0.0, 0.0, 0.0);
    for (index, sample) in samples.iter().enumerate() {
        let current = f64::from(*sample);
        let high = current - previous;
        previous = current;
        if index < early_end {
            early_energy += high * high;
        }
        if (steady_start..steady_end).contains(&index) {
            steady_energy += high * high;
        }
    }
    (early_energy / early_end.max(1) as f64)
        / (steady_energy / steady_end.saturating_sub(steady_start).max(1) as f64).max(1e-30)
}

/// Measure audio on its original timeline. References are band-limited and
/// resampled to the candidate rate when needed. The caller validates finite PCM
/// and positive rates at the WAV boundary. Missing frames are silence. There is
/// no gain fitting or time shifting.
pub fn analyze(
    samples: &[f32],
    rate: u32,
    reference: Option<(&[f32], u32)>,
    score: Option<&[Event]>,
) -> Value {
    let reference = reference.map(|(samples, source_rate)| resample(samples, source_rate, rate));
    let reference = reference.as_deref();
    let bands = erb_bands(samples, rate);
    let distance = reference.map(|reference| reference_distance(samples, reference, rate));
    let pitch = pitch_fidelity(samples, rate, reference, score);
    let window = (rate as usize / 1000).max(1);
    let rms: Vec<f64> = samples
        .chunks(window)
        .map(|c| (c.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / c.len() as f64).sqrt())
        .collect();
    let peak = rms.iter().copied().fold(0.0, f64::max);
    let t10 = rms.iter().position(|v| *v >= peak * 0.1).unwrap_or(0);
    let t90 = rms.iter().position(|v| *v >= peak * 0.9).unwrap_or(t10);
    let lat = ((t90.saturating_sub(t10)).max(1) as f64 * window as f64 / rate as f64).log10();
    let mean = rms.iter().map(|v| v * v).sum::<f64>() / rms.len().max(1) as f64;
    let crest = peak * peak / mean.max(1e-30);
    let decay = decay(samples, rate);
    let ratio = decay
        .first()
        .map(|d| {
            d["t60_seconds"].as_f64().unwrap_or(0.0)
                / d["edt_seconds"].as_f64().unwrap_or(1.0).max(1e-12)
        })
        .unwrap_or(0.0);
    json!({
        "sample_rate":rate,
        "frames":samples.len(),
        "integrated_lufs":integrated_lufs(samples,samples,rate),
        "true_peak":samples.iter().map(|x|f64::from(x.abs())).fold(0.0,f64::max),
        "erb_envelope_db":bands,
        "erb_mae_db":distance.as_ref().map(|d| d["erb_mae_db"].clone()),
        "mr_stft":distance,
        "onsets":score.map(|events| onset_metrics(samples, rate, events)),
        "pitch_fidelity":pitch,
        "artifacts":artifact_metrics(samples,rate),
        "harmonic_richness_and_centroid_evolution":score.map(|events| note_evolution(samples,rate,events)),
        "log_attack_time":lat,
        "attack_crest_factor":crest,
        "early_to_steady_high_frequency_ratio":early_steady_high_frequency_ratio(samples,rate),
        "decay_bands":decay,
        "two_stage_decay_curvature_ratio":ratio
    })
}
const POWER_FLOOR: f64 = 1e-12;
const ONSET_POWER_FLOOR: f64 = 1e-9;
const FRAME_HOP_SECONDS: f64 = 0.05;

/// Windowed-sinc conversion keeps reference timestamps and amplitude unchanged.
/// A lower cutoff when downsampling prevents ultrasound from aliasing into music.
fn resample(samples: &[f32], source_rate: u32, target_rate: u32) -> Cow<'_, [f32]> {
    if source_rate == target_rate {
        return Cow::Borrowed(samples);
    }
    let ratio = f64::from(target_rate) / f64::from(source_rate);
    let cutoff = ratio.min(1.0) * 0.95;
    let radius = (32.0 / cutoff).ceil() as isize;
    let length = (samples.len() as f64 * ratio).round() as usize;
    Cow::Owned(
        (0..length)
            .map(|index| {
                let position = index as f64 / ratio;
                let center = position.floor() as isize;
                let mut output = 0.0;
                let mut total_weight = 0.0;
                for tap in center - radius..=center + radius {
                    let distance = position - tap as f64;
                    if distance.abs() > radius as f64 {
                        continue;
                    }
                    let phase = PI * distance * cutoff;
                    let sinc = if phase.abs() < 1e-12 {
                        1.0
                    } else {
                        phase.sin() / phase
                    };
                    let window = 0.5 + 0.5 * (PI * distance / radius as f64).cos();
                    let weight = cutoff * sinc * window;
                    total_weight += weight;
                    if tap >= 0 {
                        output +=
                            f64::from(samples.get(tap as usize).copied().unwrap_or(0.0)) * weight;
                    }
                }
                (output / total_weight.max(1e-30)) as f32
            })
            .collect(),
    )
}

fn frequency(note: u8) -> f64 {
    440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0)
}

/// A centered Hann-windowed power spectrum, normalized to mean-square units.
/// Zero padding preserves boundaries. Both DC and the Nyquist bin are retained.
fn frame_power(samples: &[f32], center: isize, size: usize) -> Vec<f64> {
    let mut re = vec![0.0; size];
    let mut im = vec![0.0; size];
    let mut window_energy = 0.0;
    for (index, value) in re.iter_mut().enumerate() {
        let window = 0.5 - 0.5 * (2.0 * PI * index as f64 / size as f64).cos();
        let position = center - size as isize / 2 + index as isize;
        *value = if position >= 0 {
            f64::from(samples.get(position as usize).copied().unwrap_or(0.0)) * window
        } else {
            0.0
        };
        window_energy += window * window;
    }
    fft(&mut re, &mut im);
    (0..=size / 2)
        .map(|index| {
            let weight = if index == 0 || index == size / 2 {
                1.0
            } else {
                2.0
            };
            weight * (re[index].powi(2) + im[index].powi(2)) / (size as f64 * window_energy)
        })
        .collect()
}

fn energy_between(power: &[f64], rate: u32, low: f64, high: f64) -> f64 {
    let bin_hz = f64::from(rate) / ((power.len() - 1) * 2) as f64;
    power
        .iter()
        .enumerate()
        .filter(|(bin, _)| (*bin as f64 * bin_hz) >= low && (*bin as f64 * bin_hz) <= high)
        .map(|(_, value)| value)
        .sum()
}

fn frame_erb(power: &[f64], rate: u32) -> [f64; 24] {
    let erb = |hz: f64| (1.0 + 0.00437 * hz).ln();
    let low = erb(50.0);
    let high = erb(16_000.0_f64.min(f64::from(rate) * 0.5));
    std::array::from_fn(|band| {
        let start = ((low + (high - low) * band as f64 / 24.0).exp() - 1.0) / 0.00437;
        let end = ((low + (high - low) * (band + 1) as f64 / 24.0).exp() - 1.0) / 0.00437;
        10.0 * energy_between(power, rate, start, end)
            .max(POWER_FLOOR)
            .log10()
    })
}

fn reference_distance(samples: &[f32], reference: &[f32], rate: u32) -> Value {
    let length = samples.len().max(reference.len());
    let mut scales = Vec::new();
    let mut erb_error = 0.0;
    let mut erb_count = 0;
    for size in [512, 1024, 4096] {
        let hop = size / 4;
        let (mut difference, mut reference_energy, mut log_error, mut bins) = (0.0, 0.0, 0.0, 0);
        for center in (0..length.max(1)).step_by(hop) {
            let actual = frame_power(samples, center as isize, size);
            let expected = frame_power(reference, center as isize, size);
            for (a, b) in actual.iter().zip(&expected) {
                difference += (a.sqrt() - b.sqrt()).powi(2);
                reference_energy += b;
                // A fixed -120 dBFS floor retains silence and level errors.
                log_error +=
                    (10.0 * a.max(POWER_FLOOR).log10() - 10.0 * b.max(POWER_FLOOR).log10()).abs();
                bins += 1;
            }
            if size == 4096 {
                erb_error += frame_erb(&actual, rate)
                    .iter()
                    .zip(frame_erb(&expected, rate))
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
                erb_count += 24;
            }
        }
        scales.push(json!({
            "window_samples":size, "hop_samples":hop,
            "log_magnitude_mae_db":log_error / bins.max(1) as f64,
            "spectral_convergence":(difference / reference_energy.max(POWER_FLOOR)).sqrt()
        }));
    }
    json!({
        "scales":scales,
        "mean_log_magnitude_mae_db":scales.iter().map(|s|s["log_magnitude_mae_db"].as_f64().unwrap()).sum::<f64>()/3.0,
        "mean_spectral_convergence":scales.iter().map(|s|s["spectral_convergence"].as_f64().unwrap()).sum::<f64>()/3.0,
        "erb_mae_db":erb_error / erb_count.max(1) as f64
    })
}

fn db_ratio(numerator: f64, denominator: f64) -> f64 {
    10.0 * (numerator.max(1e-30) / denominator.max(1e-30)).log10()
}

fn artifact_metrics(samples: &[f32], rate: u32) -> Value {
    // A long window resolves sub-20 Hz energy, including slow baseline sag.
    let size = 16384;
    let mut low = 0.0;
    let mut audible = 0.0;
    let mut musical = 0.0;
    let mut ultrasonic = 0.0;
    for center in (0..samples.len().max(1)).step_by(size / 2) {
        let power = frame_power(samples, center as isize, size);
        low += energy_between(&power, rate, 0.0, 20.0);
        audible += energy_between(&power, rate, 20.0, 18_000.0);
        musical += energy_between(&power, rate, 50.0, 16_000.0);
        ultrasonic += energy_between(&power, rate, 18_000.0, f64::from(rate) / 2.0);
    }
    let dc = db_ratio(low, audible);
    let ultrasound = db_ratio(ultrasonic, musical);
    json!({
        "dc_offset_db":dc,
        "dc_gate_pass":dc < -30.0,
        "ultrasonic_nyquist_ratio_db":(rate > 36_000).then_some(ultrasound),
        "ultrasonic_gate_pass":(rate > 36_000).then_some(ultrasound < -30.0),
        "audible_signal_present":audible > ONSET_POWER_FLOOR,
        "dc_limit_db":-30.0, "ultrasonic_limit_db":-30.0
    })
}

#[derive(Clone, Debug)]
struct ScoreNote {
    seconds: f64,
    end: f64,
    note: u8,
    velocity: u8,
    channel: u8,
}

/// Interpret note lifetimes once for chroma and per-note evolution. Sustain
/// keeps released notes active, while a same-key re-strike closes its predecessor.
fn score_notes(events: &[Event], duration: f64) -> Vec<ScoreNote> {
    let mut notes: Vec<ScoreNote> = Vec::new();
    let mut held = Vec::<bool>::new();
    let mut pedal = [false; 16];
    for event in events {
        match event.kind {
            Kind::On(channel, note, velocity) if velocity > 0 => {
                for previous in &mut notes {
                    if previous.channel == channel
                        && previous.note == note
                        && previous.end.is_infinite()
                    {
                        previous.end = event.seconds;
                    }
                }
                notes.push(ScoreNote {
                    seconds: event.seconds,
                    end: f64::INFINITY,
                    note,
                    velocity,
                    channel,
                });
                held.push(true);
            }
            Kind::Off(channel, note) | Kind::On(channel, note, 0) => {
                for (previous, down) in notes.iter_mut().zip(&mut held) {
                    if previous.channel == channel
                        && previous.note == note
                        && previous.end.is_infinite()
                    {
                        *down = false;
                        if !pedal[usize::from(channel)] {
                            previous.end = event.seconds;
                        }
                    }
                }
            }
            Kind::Control(channel, 64, value) => {
                pedal[usize::from(channel)] = value >= 64;
                if value < 64 {
                    for (previous, down) in notes.iter_mut().zip(&held) {
                        if previous.channel == channel && !down && previous.end.is_infinite() {
                            previous.end = event.seconds;
                        }
                    }
                }
            }
            Kind::Control(channel, 120 | 123, _) => {
                for (previous, down) in notes.iter_mut().zip(&mut held) {
                    if previous.channel == channel && previous.end.is_infinite() {
                        previous.end = event.seconds;
                        *down = false;
                    }
                }
            }
            _ => {}
        }
    }
    for note in &mut notes {
        note.end = note.end.min(duration);
    }
    notes
}

fn harmonic_energy(power: &[f64], rate: u32, fundamental: f64) -> f64 {
    let bin_hz = f64::from(rate) / ((power.len() - 1) * 2) as f64;
    power
        .iter()
        .enumerate()
        .filter(|(bin, _)| {
            let hz = *bin as f64 * bin_hz;
            let harmonic = (hz / fundamental).round();
            (1.0..=8.0).contains(&harmonic)
                && (hz - harmonic * fundamental).abs() <= (bin_hz * 1.5).max(fundamental * 0.025)
        })
        .map(|(_, value)| value)
        .sum()
}

fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && values[order[start]] == values[order[end]] {
            end += 1;
        }
        for &index in &order[start..end] {
            ranks[index] = (start + end - 1) as f64 / 2.0;
        }
        start = end;
    }
    ranks
}

fn correlation(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() < 2 {
        return None;
    }
    let mean_a = a.iter().sum::<f64>() / a.len() as f64;
    let mean_b = b.iter().sum::<f64>() / b.len() as f64;
    let numerator = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - mean_a) * (b - mean_b))
        .sum::<f64>();
    let denominator = (a.iter().map(|a| (a - mean_a).powi(2)).sum::<f64>()
        * b.iter().map(|b| (b - mean_b).powi(2)).sum::<f64>())
    .sqrt();
    (denominator > 1e-20).then(|| (numerator / denominator).clamp(-1.0, 1.0))
}

/// Require both a positive local harmonic-energy rise and positive broadband
/// spectral flux above an absolute audibility floor. Every MIDI NoteOn counts,
/// including attacks beyond EOF. Search is bounded by the next distinct onset.
fn onset_metrics(samples: &[f32], rate: u32, events: &[Event]) -> Value {
    let duration = samples.len() as f64 / f64::from(rate);
    let notes = score_notes(events, duration);
    let default_size = ((f64::from(rate) * 0.03) as usize).next_power_of_two();
    let mut details = Vec::new();
    let mut velocities = Vec::new();
    let mut energies = Vec::new();
    let mut detected = 0;
    for note in &notes {
        let next = notes
            .iter()
            .filter(|other| other.seconds > note.seconds + 1e-6)
            .map(|other| other.seconds)
            .min_by(f64::total_cmp)
            .unwrap_or(f64::INFINITY);
        let available = (next - note.seconds).min(0.10);
        // Fast passages need shorter windows so that the next attack cannot
        // explain the current one. Chords share their simultaneous onset.
        let mut size = default_size;
        while size > 2 && size as f64 / f64::from(rate) > available {
            size /= 2;
        }
        let half_window = size as f64 / f64::from(rate) / 2.0;
        let before = frame_power(
            samples,
            ((note.seconds - half_window) * f64::from(rate)).round() as isize,
            size,
        );
        let pre = harmonic_energy(&before, rate, frequency(note.note));
        let mut best_jump: f64 = 0.0;
        let mut best_flux: f64 = 0.0;
        let mut heard = false;
        for delay in [0.0, 0.02, 0.04, 0.06] {
            let center = note.seconds + half_window + delay;
            if center + half_window > note.seconds + available + 1e-6 {
                continue;
            }
            let after = frame_power(samples, (center * f64::from(rate)).round() as isize, size);
            let post = harmonic_energy(&after, rate, frequency(note.note));
            let flux = before
                .iter()
                .zip(&after)
                .map(|(a, b)| (b - a).max(0.0))
                .sum::<f64>();
            let pre_total = before.iter().sum::<f64>();
            let jump = (post - pre).max(0.0);
            best_jump = best_jump.max(jump);
            best_flux = best_flux.max(flux);
            heard |= post > ONSET_POWER_FLOOR
                && jump > ONSET_POWER_FLOOR.max(pre * 0.15)
                && flux > ONSET_POWER_FLOOR.max(pre_total * 0.10);
        }
        detected += usize::from(heard);
        velocities.push(f64::from(note.velocity));
        energies.push(best_jump);
        details.push(
            json!({"seconds":note.seconds,"note":note.note,"velocity":note.velocity,
            "detected":heard,"harmonic_energy_jump":best_jump,"positive_spectral_flux":best_flux}),
        );
    }
    json!({
        "expected_note_count":notes.len(), "detected_note_count":detected,
        "missed_note_count":notes.len()-detected,
        "onset_recall_rate":if notes.is_empty(){0.0}else{detected as f64/notes.len() as f64},
        "velocity_to_onset_rank_correlation":correlation(&ranks(&velocities),&ranks(&energies)),
        "notes":details
    })
}

fn spectral_peaks(power: &[f64], rate: u32) -> Vec<(f64, f64)> {
    let bin_hz = f64::from(rate) / ((power.len() - 1) * 2) as f64;
    let maximum = power.iter().copied().fold(0.0, f64::max);
    power
        .windows(3)
        .enumerate()
        .filter_map(|(index, bins)| {
            let bin = index + 1;
            let hz = bin as f64 * bin_hz;
            if !(40.0..=8_000.0).contains(&hz)
                || bins[1] <= maximum * 0.001
                || bins[1] < ONSET_POWER_FLOOR
                || bins[1] <= bins[0]
                || bins[1] <= bins[2]
            {
                return None;
            }
            let [left, middle, right] = [
                bins[0].max(1e-30).ln(),
                bins[1].ln(),
                bins[2].max(1e-30).ln(),
            ];
            let offset = (0.5 * (left - right) / (left - 2.0 * middle + right)).clamp(-0.5, 0.5);
            Some(((bin as f64 + offset) * bin_hz, bins[1]))
        })
        .collect()
}

fn chroma(peaks: &[(f64, f64)]) -> [f64; 12] {
    let mut result = [0.0; 12];
    for &(hz, power) in peaks {
        let pitch = 69.0 + 12.0 * (hz / 440.0).log2();
        let lower = pitch.floor();
        let fraction = pitch - lower;
        let index = (lower as i32).rem_euclid(12) as usize;
        result[index] += power * (1.0 - fraction);
        result[(index + 1) % 12] += power * fraction;
    }
    result
}

fn cosine(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let denominator =
        (a.iter().map(|x| x * x).sum::<f64>() * b.iter().map(|x| x * x).sum::<f64>()).sqrt();
    if denominator <= 1e-30 {
        0.0
    } else {
        (a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>() / denominator).clamp(0.0, 1.0)
    }
}

fn percentile90(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    (!values.is_empty())
        .then(|| values[((values.len() as f64 * 0.9).ceil() as usize).saturating_sub(1)])
}

fn pitch_fidelity(
    samples: &[f32],
    rate: u32,
    reference: Option<&[f32]>,
    score: Option<&[Event]>,
) -> Value {
    let duration = (samples.len().max(reference.map_or(0, <[f32]>::len)) as f64 / f64::from(rate))
        .max(
            score
                .and_then(|events| events.last())
                .map_or(0.0, |e| e.seconds),
        );
    let notes = score.map(|events| score_notes(events, duration));
    // Roughly 170 ms gives usable low-register frequency resolution at all rates.
    let size = ((f64::from(rate) * 0.17) as usize).next_power_of_two();
    let mut reference_similarities = Vec::new();
    let mut score_similarities = Vec::new();
    let mut cents = Vec::new();
    let mut frames = 0;
    while frames as f64 * FRAME_HOP_SECONDS < duration {
        let seconds = (frames as f64 + 0.5) * FRAME_HOP_SECONDS;
        let center = (seconds * f64::from(rate)).round() as isize;
        let peaks = spectral_peaks(&frame_power(samples, center, size), rate);
        let actual = chroma(&peaks);
        if let Some(reference) = reference {
            let expected = chroma(&spectral_peaks(&frame_power(reference, center, size), rate));
            if expected.iter().sum::<f64>() > 0.0 || actual.iter().sum::<f64>() > 0.0 {
                reference_similarities.push(cosine(&actual, &expected));
            }
        }
        if let Some(notes) = &notes {
            let mut expected = [0.0; 12];
            for note in notes
                .iter()
                .filter(|n| n.seconds <= seconds && n.end > seconds)
            {
                expected[usize::from(note.note % 12)] += (f64::from(note.velocity) / 127.0).powi(2);
                let fundamental = frequency(note.note);
                if let Some((hz, _)) = peaks
                    .iter()
                    .filter(|(hz, _)| (1200.0 * (hz / fundamental).log2()).abs() < 80.0)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    cents.push((1200.0 * (hz / fundamental).log2()).abs());
                }
            }
            if expected.iter().sum::<f64>() > 0.0 || actual.iter().sum::<f64>() > 0.0 {
                score_similarities.push(cosine(&actual, &expected));
            }
        } else {
            // Without a score, report tuning of observed spectral peaks to 12-TET.
            for &(hz, _) in &peaks {
                let pitch = 69.0 + 12.0 * (hz / 440.0).log2();
                cents.push(100.0 * (pitch - pitch.round()).abs());
            }
        }
        frames += 1;
    }
    let mean = |values: &[f64]| {
        (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
    };
    let p90 = percentile90(&mut cents);
    let score_similarity = mean(&score_similarities);
    let reference_similarity = mean(&reference_similarities);
    json!({"hop_seconds":FRAME_HOP_SECONDS,"frame_count":frames,
        "mean_frame_chroma_cosine_similarity":reference_similarity.or(score_similarity),
        "reference_chroma_cosine_similarity":reference_similarity,
        "score_chroma_cosine_similarity":score_similarity,
        "pitch_cent_error_p90":p90,"tuning_observation_count":cents.len(),
        "tuning_gate_pass":p90.map(|value|value <= 15.0),
        "chroma_gate_pass":reference_similarity.or(score_similarity).map(|value|value >= 0.85)})
}

fn spectral_shape(power: &[f64], rate: u32, fundamental: f64) -> (f64, f64, f64, usize) {
    let bin_hz = f64::from(rate) / ((power.len() - 1) * 2) as f64;
    let audible = energy_between(power, rate, 50.0, 16_000.0);
    let centroid = power
        .iter()
        .enumerate()
        .filter(|(bin, _)| (50.0..=16_000.0).contains(&(*bin as f64 * bin_hz)))
        .map(|(bin, power)| bin as f64 * bin_hz * power)
        .sum::<f64>()
        / audible.max(1e-30);
    let harmonic = harmonic_energy(power, rate, fundamental).min(audible);
    let count = (1..=8)
        .filter(|harmonic| {
            energy_between(
                power,
                rate,
                fundamental * *harmonic as f64 - bin_hz * 1.5,
                fundamental * *harmonic as f64 + bin_hz * 1.5,
            ) > audible * 0.001
        })
        .count();
    (
        centroid,
        harmonic,
        db_ratio(harmonic, (audible - harmonic).max(1e-30)),
        count,
    )
}

fn note_evolution(samples: &[f32], rate: u32, events: &[Event]) -> Value {
    let notes = score_notes(events, samples.len() as f64 / f64::from(rate));
    let size = ((f64::from(rate) * 0.04) as usize).next_power_of_two();
    let details: Vec<Value> = notes.iter().map(|note| {
        let duration = note.end-note.seconds;
        if duration < 0.10 {
            return json!({"seconds":note.seconds,"note":note.note,"measurable":false});
        }
        let early = note.seconds+0.03;
        let late = note.seconds+(duration*0.75).min(0.5);
        let shape = |time: f64|spectral_shape(
            &frame_power(samples,(time*f64::from(rate)).round() as isize,size),
            rate,frequency(note.note));
        let (early_centroid,early_energy,_,_) = shape(early);
        let (late_centroid,late_energy,hnr,count) = shape(late);
        json!({"seconds":note.seconds,"note":note.note,"measurable":true,
            "early_centroid_hz":early_centroid,"late_centroid_hz":late_centroid,
            "early_to_late_centroid_ratio":(late_centroid>0.0).then(||early_centroid/late_centroid),
            "steady_harmonic_energy_retention":(early_energy>ONSET_POWER_FLOOR).then(||late_energy/early_energy),
            "steady_harmonic_to_noise_db":hnr,"steady_harmonic_count":count})
    }).collect();
    json!({"notes":details,"polyphonic_windows_may_contain_other_notes":true})
}

/// Diversity is admissible only after every one of the twelve 10 Hz attacks
/// passes the energy gate. Compare all pairs to catch a periodically reused sample.
pub fn repeated_note_metrics(samples: &[f32], rate: u32, events: &[Event]) -> Value {
    let onsets = onset_metrics(samples, rate, events);
    let notes = score_notes(events, samples.len() as f64 / f64::from(rate));
    let onset_pass = notes.len() == 12 && onsets["missed_note_count"] == 0;
    let mut rho_max: f64 = 0.0;
    if onset_pass {
        let count = (f64::from(rate) * 0.021333).round() as usize;
        for (index, a) in notes.iter().enumerate() {
            for b in &notes[index + 1..] {
                let start_a = (a.seconds * f64::from(rate)).round() as usize;
                let start_b = (b.seconds * f64::from(rate)).round() as usize;
                let (mut cross, mut energy_a, mut energy_b) = (0.0, 0.0, 0.0);
                for offset in 0..count {
                    let a = f64::from(samples.get(start_a + offset).copied().unwrap_or(0.0));
                    let b = f64::from(samples.get(start_b + offset).copied().unwrap_or(0.0));
                    cross += a * b;
                    energy_a += a * a;
                    energy_b += b * b;
                }
                rho_max = rho_max.max(cross.abs() / (energy_a * energy_b).sqrt().max(1e-30));
            }
        }
    }
    json!({"onsets":onsets,"onset_gate_pass":onset_pass,
        "rho_max":onset_pass.then_some(rho_max),
        "diversity_gate_pass":onset_pass.then_some((0.10..=0.94).contains(&rho_max)),
        "pass":onset_pass && (0.10..=0.94).contains(&rho_max)})
}

#[cfg(test)]
mod tests {
    use super::*;
    const RATE: u32 = 48_000;

    fn event(seconds: f64, kind: Kind) -> Event {
        Event {
            tick: 0,
            seconds,
            order: 0,
            kind,
        }
    }

    fn score(count: usize, repeated: bool, spacing: f64) -> Vec<Event> {
        let mut events = Vec::new();
        for index in 0..count {
            let note = if repeated {
                60
            } else {
                [60, 64, 67][index % 3]
            };
            let seconds = index as f64 * spacing;
            events.push(event(seconds, Kind::On(0, note, 100)));
            events.push(event(seconds + spacing * 0.9, Kind::Off(0, note)));
        }
        events
    }

    fn synthesize(events: &[Event], duration: f64, count: usize, detune: f64) -> Vec<f32> {
        let mut samples = vec![0.0; (duration * f64::from(RATE)).round() as usize];
        for event in events
            .iter()
            .filter(|e| matches!(e.kind, Kind::On(_, _, _)))
            .take(count)
        {
            let Kind::On(_, note, velocity) = event.kind else {
                unreachable!()
            };
            let start = (event.seconds * f64::from(RATE)).round() as usize;
            for (index, sample) in samples.iter_mut().skip(start).enumerate() {
                let seconds = index as f64 / f64::from(RATE);
                let phase = 2.0 * PI * frequency(note) * 2.0_f64.powf(detune / 1200.0) * seconds;
                *sample += ((phase.sin() + 0.25 * (2.0 * phase).sin())
                    * (-35.0 * seconds).exp()
                    * f64::from(velocity)
                    / 127.0
                    * 0.4) as f32;
            }
        }
        samples
    }

    fn number(value: &Value, field: &str) -> f64 {
        value[field].as_f64().unwrap()
    }

    #[test]
    fn omitted_arpeggio_attacks_fail_time_aligned_metrics() {
        let events = score(16, false, 0.15);
        let complete = synthesize(&events, 2.4, 16, 0.0);
        let missing = synthesize(&events, 2.4, 5, 0.0);
        let good = onset_metrics(&complete, RATE, &events);
        let bad = onset_metrics(&missing, RATE, &events);
        assert_eq!(number(&good, "onset_recall_rate"), 1.0, "{good}");
        assert!(number(&bad, "onset_recall_rate") < 0.5, "{bad}");
        assert_eq!(bad["missed_note_count"], 11);
        let distance = reference_distance(&missing, &complete, RATE);
        assert!(
            number(&distance, "mean_spectral_convergence") > 0.6,
            "{distance}"
        );
        assert!(
            number(&distance, "mean_log_magnitude_mae_db") > 3.0,
            "{distance}"
        );
        assert!(number(&distance, "erb_mae_db") > 5.0, "{distance}");
        let pitch = pitch_fidelity(&missing, RATE, Some(&complete), Some(&events));
        assert!(
            number(&pitch, "reference_chroma_cosine_similarity") < 0.5,
            "{pitch}"
        );
        let self_distance = reference_distance(&complete, &complete, RATE);
        assert_eq!(number(&self_distance, "mean_spectral_convergence"), 0.0);
        assert_eq!(number(&self_distance, "mean_log_magnitude_mae_db"), 0.0);
        let self_pitch = pitch_fidelity(&complete, RATE, Some(&complete), None);
        assert!(number(&self_pitch, "reference_chroma_cosine_similarity") > 0.999);
        // Truncation must count missing frames and score events as failures.
        let truncated = &complete[..(0.75 * f64::from(RATE)) as usize];
        assert!(
            number(
                &onset_metrics(truncated, RATE, &events),
                "onset_recall_rate"
            ) < 0.5
        );
        assert!(
            number(
                &reference_distance(truncated, &complete, RATE),
                "mean_spectral_convergence"
            ) > 0.6
        );
    }

    #[test]
    fn reference_resampling_preserves_timing_and_rejects_aliases() {
        let low: Vec<f32> = (0..RATE)
            .map(|i| (2.0 * PI * 440.0 * f64::from(i) / f64::from(RATE)).sin() as f32 * 0.2)
            .collect();
        let high: Vec<f32> = (0..RATE)
            .map(|i| {
                ((2.0 * PI * 440.0 * f64::from(i) / f64::from(RATE)).sin()
                    + 0.5 * (2.0 * PI * 19_000.0 * f64::from(i) / f64::from(RATE)).sin())
                    as f32
                    * 0.2
            })
            .collect();
        let down = resample(&high, RATE, 24_000);
        let down_clean = resample(&low, RATE, 24_000);
        let alias_energy = down
            .iter()
            .zip(down_clean.iter())
            .map(|(a, b)| f64::from(*a - *b).powi(2))
            .sum::<f64>();
        let source_energy = down_clean
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>();
        assert!(db_ratio(alias_energy, source_energy) < -40.0);
        let reference_metrics = analyze(&low, 48_000, Some((&low, 48_000)), None);
        let converted_metrics = analyze(&low, 48_000, Some((&down_clean, 24_000)), None);
        assert!(number(&reference_metrics["mr_stft"], "mean_spectral_convergence") < 1e-8);
        assert!(number(&converted_metrics["mr_stft"], "mean_spectral_convergence") < 0.01);
        assert!(
            number(
                &converted_metrics["pitch_fidelity"],
                "reference_chroma_cosine_similarity"
            ) > 0.99
        );
    }

    #[test]
    fn nyquist_dc_and_slow_sag_fail_artifact_gates() {
        let clean: Vec<f32> = (0..RATE)
            .map(|i| (0.2 * (2.0 * PI * 440.0 * f64::from(i) / f64::from(RATE)).sin()) as f32)
            .collect();
        let report = artifact_metrics(&clean, RATE);
        assert_eq!(report["dc_gate_pass"], true, "{report}");
        assert_eq!(report["ultrasonic_gate_pass"], true, "{report}");
        let nyquist: Vec<f32> = clean
            .iter()
            .enumerate()
            .map(|(i, x)| x + if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect();
        let dc: Vec<f32> = clean.iter().map(|x| x + 0.5).collect();
        let sag: Vec<f32> = clean
            .iter()
            .enumerate()
            .map(|(i, x)| x + (0.4 * (2.0 * PI * 3.0 * i as f64 / f64::from(RATE)).sin()) as f32)
            .collect();
        let report = artifact_metrics(&nyquist, RATE);
        assert_eq!(report["ultrasonic_gate_pass"], false, "{report}");
        assert!(number(&report, "ultrasonic_nyquist_ratio_db") > 0.0);
        assert_eq!(artifact_metrics(&dc, RATE)["dc_gate_pass"], false);
        assert_eq!(artifact_metrics(&sag, RATE)["dc_gate_pass"], false);
    }

    fn chord(notes: &[u8], detune: f64) -> Vec<f32> {
        (0..RATE)
            .map(|i| {
                notes
                    .iter()
                    .map(|note| {
                        (2.0 * PI * frequency(*note) * 2.0_f64.powf(detune / 1200.0) * f64::from(i)
                            / f64::from(RATE))
                        .sin()
                            * 0.15
                    })
                    .sum::<f64>() as f32
            })
            .collect()
    }

    #[test]
    fn detuned_and_wrong_chords_fail_pitch_fidelity() {
        let events: Vec<Event> = [60, 64, 67]
            .into_iter()
            .map(|note| event(0.0, Kind::On(0, note, 100)))
            .collect();
        let reference = chord(&[60, 64, 67], 0.0);
        let correct = pitch_fidelity(&reference, RATE, Some(&reference), Some(&events));
        assert_eq!(correct["tuning_gate_pass"], true, "{correct}");
        assert_eq!(correct["chroma_gate_pass"], true, "{correct}");
        let detuned = pitch_fidelity(
            &chord(&[60, 64, 67], 35.0),
            RATE,
            Some(&reference),
            Some(&events),
        );
        assert_eq!(detuned["tuning_gate_pass"], false, "{detuned}");
        assert!(
            (30.0..40.0).contains(&number(&detuned, "pitch_cent_error_p90")),
            "{detuned}"
        );
        let pulled = pitch_fidelity(&chord(&[60, 64, 67], -20.0), RATE, None, Some(&events));
        assert_eq!(pulled["tuning_gate_pass"], false, "{pulled}");
        let wrong = pitch_fidelity(
            &chord(&[61, 65, 68], 0.0),
            RATE,
            Some(&reference),
            Some(&events),
        );
        assert_eq!(wrong["chroma_gate_pass"], false, "{wrong}");
        assert!(
            number(&wrong, "score_chroma_cosine_similarity") < 0.2,
            "{wrong}"
        );
    }

    #[test]
    fn static_samples_and_dead_restrikes_fail_separate_gates() {
        let events = score(12, true, 0.1);
        let strike = synthesize(&events[..1], 0.1, 1, 0.0);
        let pasted = strike.repeat(12);
        let static_report = repeated_note_metrics(&pasted, RATE, &events);
        assert_eq!(static_report["onset_gate_pass"], true, "{static_report}");
        assert!(number(&static_report, "rho_max") > 0.98, "{static_report}");
        assert_eq!(static_report["pass"], false);
        let dead = synthesize(&events, 1.2, 1, 0.0);
        let dead_report = repeated_note_metrics(&dead, RATE, &events);
        assert_eq!(dead_report["onset_gate_pass"], false, "{dead_report}");
        assert_eq!(
            dead_report["onsets"]["detected_note_count"], 1,
            "{dead_report}"
        );
        assert!(dead_report["rho_max"].is_null(), "{dead_report}");
        assert_eq!(dead_report["pass"], false);
        let silence = repeated_note_metrics(&vec![0.0; RATE as usize * 2], RATE, &events);
        assert_eq!(silence["onsets"]["detected_note_count"], 0);
        assert_eq!(silence["pass"], false);
    }

    #[test]
    fn velocity_rank_tracking_detects_reversed_dynamics_and_ties() {
        let mut events = score(8, true, 0.2);
        let mut reverse = events.clone();
        for (index, (forward, backward)) in
            events.iter_mut().zip(&mut reverse).step_by(2).enumerate()
        {
            forward.kind = Kind::On(0, 60, 30 + index as u8 * 12);
            backward.kind = Kind::On(0, 60, 114 - index as u8 * 12);
        }
        let forward = onset_metrics(&synthesize(&events, 1.6, 8, 0.0), RATE, &events);
        let backward = onset_metrics(&synthesize(&reverse, 1.6, 8, 0.0), RATE, &events);
        assert!(
            number(&forward, "velocity_to_onset_rank_correlation") > 0.99,
            "{forward}"
        );
        assert!(
            number(&backward, "velocity_to_onset_rank_correlation") < -0.99,
            "{backward}"
        );
        assert_eq!(ranks(&[2.0, 1.0, 2.0]), vec![1.5, 0.0, 1.5]);
        assert_eq!(correlation(&[1.0, 1.0], &[2.0, 3.0]), None);
    }

    #[test]
    fn repaired_waveguide_retriggers_every_note_without_ultrasound() {
        use amphion_core::{Archetype, MacroParams, PatchState};
        let events = score(16, true, 0.1);
        let mut left = vec![0.0; RATE as usize * 2];
        let mut right = left.clone();
        crate::midi::render_naive(
            &events,
            &mut left,
            &mut right,
            RATE,
            &PatchState {
                archetype: Archetype::ConcertPiano,
                params: MacroParams::default(),
            },
        );
        let mono: Vec<f32> = left
            .iter()
            .zip(&right)
            .map(|(l, r)| (l + r) * 0.5)
            .collect();
        let onsets = onset_metrics(&mono, RATE, &events);
        assert_eq!(number(&onsets, "onset_recall_rate"), 1.0, "{onsets}");
        let artifacts = artifact_metrics(&mono, RATE);
        assert!(
            number(&artifacts, "ultrasonic_nyquist_ratio_db") < -30.0,
            "{artifacts}"
        );
        let mut second_left = vec![0.0; left.len()];
        let mut second_right = vec![0.0; right.len()];
        crate::midi::render_naive(
            &events,
            &mut second_left,
            &mut second_right,
            RATE,
            &PatchState {
                archetype: Archetype::ConcertPiano,
                params: MacroParams::default(),
            },
        );
        assert_eq!(left, second_left);
        assert_eq!(right, second_right);
    }

    #[test]
    fn repaired_waveguide_is_tuned_within_two_cents() {
        use amphion_core::{Archetype, MacroParams, PatchState};
        for rate in [44_100, 48_000, 96_000] {
            for note in [36, 48, 60, 69, 84] {
                let mut left = vec![0.0; rate as usize];
                let mut right = left.clone();
                crate::midi::render_naive(
                    &[event(0.0, Kind::On(0, note, 100))],
                    &mut left,
                    &mut right,
                    rate,
                    &PatchState {
                        archetype: Archetype::ConcertPiano,
                        params: MacroParams::default(),
                    },
                );
                let size = (rate as usize / 4).next_power_of_two();
                let power = frame_power(&left, (rate / 8) as isize, size);
                let target = frequency(note);
                let peaks = spectral_peaks(&power, rate);
                let (hz, _) = peaks
                    .iter()
                    .filter(|(hz, _)| (hz / target - 1.0).abs() < 0.1)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or_else(|| {
                        panic!("missing fundamental note {note}, rate {rate}, peaks {peaks:?}")
                    });
                let cents = 1200.0 * (hz / target).log2();
                assert!(cents.abs() < 2.0, "note {note}, rate {rate}, cents {cents}");
            }
        }
    }

    #[test]
    fn audible_varied_strikes_pass_diversity_gate() {
        let events = score(12, true, 0.1);
        let mut audio = Vec::new();
        for strike in 0..12 {
            for index in 0..4800 {
                let seconds = index as f64 / f64::from(RATE);
                let phase = 2.0 * PI * frequency(60) * seconds;
                audio.push(
                    ((phase.sin() + (phase * (strike + 2) as f64).sin())
                        * (-35.0 * seconds).exp()
                        * 0.2) as f32,
                );
            }
        }
        let metrics = repeated_note_metrics(&audio, RATE, &events);
        assert_eq!(metrics["pass"], true, "{metrics}");
    }

    #[test]
    fn evolution_distinguishes_sustain_decay_and_harmonic_density() {
        let events = [
            event(0.0, Kind::On(0, 60, 100)),
            event(1.0, Kind::Off(0, 60)),
        ];
        let sustained: Vec<f32> = (0..RATE)
            .map(|i| {
                let phase = 2.0 * PI * frequency(60) * f64::from(i) / f64::from(RATE);
                (1..=8)
                    .map(|h| (phase * h as f64).sin() * 0.1 / h as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        let struck: Vec<f32> = (0..RATE)
            .map(|i| {
                let seconds = f64::from(i) / f64::from(RATE);
                let phase = 2.0 * PI * frequency(60) * seconds;
                (1..=8)
                    .map(|h| {
                        (phase * h as f64).sin() * 0.1 / h as f64
                            * (-seconds * (h * h) as f64 * 2.0).exp()
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        let steady = note_evolution(&sustained, RATE, &events);
        let decaying = note_evolution(&struck, RATE, &events);
        let steady = &steady["notes"][0];
        let decaying = &decaying["notes"][0];
        assert!(
            number(steady, "steady_harmonic_energy_retention") > 0.95,
            "{steady}"
        );
        assert!(
            number(decaying, "steady_harmonic_energy_retention") < 0.2,
            "{decaying}"
        );
        assert!(
            number(decaying, "early_to_late_centroid_ratio") > 1.2,
            "{decaying}"
        );
        assert!(
            steady["steady_harmonic_count"].as_u64().unwrap() >= 6,
            "{steady}"
        );
        let mut seed = 0x1234_5678_9abc_def0u64;
        let noise: Vec<f32> = (0..RATE)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as f32 / 8_388_608.0 - 1.0) * 0.2
            })
            .collect();
        let noisy = note_evolution(&noise, RATE, &events);
        assert!(
            number(steady, "steady_harmonic_to_noise_db")
                > number(&noisy["notes"][0], "steady_harmonic_to_noise_db") + 10.0
        );
    }

    #[test]
    fn fast_passages_use_local_windows() {
        let events = score(16, false, 0.03);
        let audio = synthesize(&events, 0.5, 16, 0.0);
        let metrics = onset_metrics(&audio, RATE, &events);
        assert!(number(&metrics, "onset_recall_rate") > 0.9, "{metrics}");
    }

    #[test]
    fn score_lifetimes_follow_sustain_and_same_key_restrikes() {
        let events = [
            event(0.0, Kind::On(0, 60, 100)),
            event(0.1, Kind::Control(0, 64, 127)),
            event(0.2, Kind::Off(0, 60)),
            event(0.3, Kind::On(0, 60, 80)),
            event(0.4, Kind::Off(0, 60)),
            event(0.5, Kind::Control(0, 64, 0)),
        ];
        let notes = score_notes(&events, 1.0);
        assert_eq!(notes.len(), 2);
        assert_eq!(notes[0].end, 0.3);
        assert_eq!(notes[1].end, 0.5);
    }

    #[test]
    fn empty_audio_is_finite_and_cannot_pass_audibility() {
        let report = analyze(&[], RATE, Some((&[], RATE)), Some(&[]));
        assert_eq!(report["artifacts"]["audible_signal_present"], false);
        assert_eq!(report["onsets"]["onset_recall_rate"], 0.0);
        assert!(report["pitch_fidelity"]["pitch_cent_error_p90"].is_null());
        assert_eq!(report["mr_stft"]["mean_spectral_convergence"], 0.0);
        assert!(serde_json::to_string(&report).is_ok());
    }

    #[test]
    fn welch_spectrum_includes_late_track_frames() {
        let mut samples = vec![0.0f32; 8192];
        for (index, sample) in samples[..4096].iter_mut().enumerate() {
            *sample = (2.0 * PI * 220.0 * index as f64 / 48_000.0).sin() as f32;
        }
        for (index, sample) in samples[4096..].iter_mut().enumerate() {
            *sample = (2.0 * PI * 6_000.0 * index as f64 / 48_000.0).sin() as f32;
        }
        let powers = spectrum(&samples);
        let high_bin = (6_000.0_f64 * 4096.0 / 48_000.0).round() as usize;
        let low_bin = (220.0_f64 * 4096.0 / 48_000.0).round() as usize;
        assert!(powers[high_bin] > powers[low_bin] * 0.1);
    }

    #[test]
    fn fft_and_erb_are_finite() {
        let s = vec![0.25f32; 4096];
        let v = erb_bands(&s, 48000);
        assert_eq!(v.len(), 24);
        assert!(v.iter().all(|x| x.is_finite()));
        let d = decay(&s, 48000);
        assert_eq!(d.len(), 6);
    }
}
