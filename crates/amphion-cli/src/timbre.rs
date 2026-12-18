//! Deterministic spectral, transient, and decay measurements for PCM signals.

use serde_json::{Value, json};
use std::f64::consts::PI;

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
    let mut average = vec![0.0; FRAME / 2];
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
    let bin_hz = f64::from(rate) / (powers.len() * 2) as f64;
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
    let n = p.len() * 2;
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

pub fn analyze(samples: &[f32], rate: u32, reference: Option<(&[f32], u32)>) -> Value {
    let bands = erb_bands(samples, rate);
    let refbands = reference.map(|(s, r)| erb_bands(s, r));
    let mae = refbands.as_ref().map(|rb| {
        bands
            .iter()
            .zip(rb)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / 24.0
    });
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
    json!({"sample_rate":rate,"frames":samples.len(),"integrated_lufs":integrated_lufs(samples,samples,rate),"true_peak":samples.iter().map(|x|f64::from(x.abs())).fold(0.0,f64::max),"erb_envelope_db":bands,"erb_mae_db":mae,"log_attack_time":lat,"attack_crest_factor":crest,"early_to_steady_high_frequency_ratio":early_steady_high_frequency_ratio(samples,rate),"decay_bands":decay,"two_stage_decay_curvature_ratio":ratio})
}
#[cfg(test)]
mod tests {
    use super::*;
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
