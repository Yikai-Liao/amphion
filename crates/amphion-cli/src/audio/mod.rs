//! Synthesis setup, waveform reconstruction, and loudness normalization.
use crate::Result;
use amphion_core::{AmphionSynth, Archetype, PatchState};
use amphion_gpu::{GpuBodyCoProcessor, GpuDirectBodySolver};

pub fn condition(left: &mut Vec<f32>, right: &mut Vec<f32>, target: f64) -> f64 {
    for samples in [&mut *left, &mut *right] {
        let source = samples.clone();
        for (index, sample) in samples.iter_mut().enumerate() {
            let mut value = 0.0;
            let mut weight = 0.0;
            for (tap, coefficient) in [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0]
                .into_iter()
                .enumerate()
            {
                let position = index as isize + tap as isize - 3;
                if let Some(sample) = source.get(position as usize) {
                    value += f64::from(*sample) * coefficient;
                    weight += coefficient;
                }
            }
            *sample = (value / weight) as f32;
        }
        let mean = samples.iter().map(|s| f64::from(*s)).sum::<f64>() / samples.len().max(1) as f64;
        for sample in samples {
            *sample = (f64::from(*sample) - mean) as f32;
        }
    }
    let loudness = integrated_lufs(left, right);
    if loudness.is_finite() {
        let gain = 10.0f64
            .powf((target - loudness) / 20.0)
            .min(10.0f64.powf(-1.0 / 20.0) / true_peak(left, right).max(1e-9));
        for sample in left.iter_mut().chain(&mut *right) {
            *sample = (f64::from(*sample) * gain) as f32;
        }
    }
    loudness
}
pub fn true_peak(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .chain(right)
        .map(|sample| f64::from(sample.abs()))
        .fold(0.0, f64::max)
}
fn integrated_lufs(left: &[f32], right: &[f32]) -> f64 {
    if left.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut energy = 0.0;
    let mut high_pass = [0.0; 2];
    let mut previous = [0.0; 2];
    for (left, right) in left.iter().zip(right) {
        for (index, sample) in [left, right].into_iter().enumerate() {
            let sample = f64::from(*sample);
            high_pass[index] = 0.995 * (high_pass[index] + sample - previous[index]);
            previous[index] = sample;
            energy += high_pass[index] * high_pass[index];
        }
    }
    -0.691 + 10.0 * (energy / (left.len() * 2) as f64).max(1e-30).log10()
}

pub fn synths(
    rate: u32,
    patch: PatchState,
    ensemble: bool,
    backend: &str,
) -> Result<Vec<AmphionSynth>> {
    let archetypes = if ensemble {
        vec![
            Archetype::ConcertPiano,
            Archetype::BowedCello,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ]
    } else {
        vec![patch.archetype]
    };
    let mut synths = Vec::new();
    for archetype in archetypes {
        let patch = PatchState {
            archetype,
            params: patch.params,
        };
        let mut synth =
            AmphionSynth::new(f64::from(rate), 256, patch).map_err(|error| error.to_string())?;
        match backend {
            "gpu" => {
                synth.set_body_coprocessor(Some(Box::new(
                    GpuDirectBodySolver::new().map_err(|error| error.to_string())?,
                )));
            }
            "gpu-async" => {
                synth.set_body_coprocessor(Some(Box::new(GpuBodyCoProcessor::new())));
            }
            _ => {}
        }
        synths.push(synth);
    }
    Ok(synths)
}
