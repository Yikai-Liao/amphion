//! Synthesis setup and scalar-only BS.1770-4 loudness normalization.
use crate::Result;
use amphion_core::{AmphionSynth, Archetype, PatchState};
use amphion_gpu::{GpuBodyCoProcessor, GpuDirectBodySolver};
use ebur128_stream::{AnalyzerBuilder, Channel, Mode};

pub struct Levels {
    pub integrated_lufs: Option<f64>,
    pub true_peak: f64,
    pub dc_mean: [f64; 2],
}

pub fn measure(left: &[f32], right: &[f32], rate: u32) -> Result<Levels> {
    let mut analyzer = AnalyzerBuilder::new()
        .sample_rate(rate)
        .channels(&[Channel::Left, Channel::Right])
        .modes(Mode::Integrated | Mode::TruePeak)
        .build()?;
    analyzer.push_planar(&[left, right])?;
    let report = analyzer.finalize();
    Ok(Levels {
        integrated_lufs: report.integrated_lufs(),
        true_peak: report
            .true_peak_dbtp()
            .map_or(0.0, |db| 10.0_f64.powf(db / 20.0)),
        dc_mean: [left, right].map(|samples| {
            samples.iter().map(|s| f64::from(*s)).sum::<f64>() / samples.len().max(1) as f64
        }),
    })
}

pub fn condition(left: &mut [f32], right: &mut [f32], rate: u32, target: f64) -> Result<Levels> {
    let levels = measure(left, right, rate)?;
    let peak_gain = 10.0_f64.powf(-1.0 / 20.0) / levels.true_peak.max(1e-9);
    let gain = levels
        .integrated_lufs
        .map_or(1.0, |lufs| 10.0_f64.powf((target - lufs) / 20.0))
        .min(peak_gain);
    for sample in left.iter_mut().chain(right.iter_mut()) {
        *sample = (f64::from(*sample) * gain) as f32;
    }
    measure(left, right, rate)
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
            "auto" => {
                if let Ok(gpu) = GpuDirectBodySolver::new() {
                    synth.set_body_coprocessor(Some(Box::new(gpu)));
                }
            }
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
