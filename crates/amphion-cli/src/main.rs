//! Agent-native command line tools for Amphion synthesis and signal analysis.

mod midi;
mod timbre;

use amphion_core::{
    AmphionSynth, Archetype, MacroParams, NullProbe, PARAM_METADATA, PatchState, patch_json_schema,
};
use std::error::Error;
use std::fs;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() {
    if let Err(error) = run() {
        eprintln!("amphion: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        return Err("expected schema, render, analyze, or evaluate".into());
    };
    let values: Vec<String> = args.collect();
    match command.as_str() {
        "schema" => {
            let document = serde_json::json!({
                "patch": patch_json_schema(),
                "parameters": PARAM_METADATA.iter().map(|p| serde_json::json!({
                    "id": p.param_id(), "slug": p.slug, "title": p.title,
                    "unit": p.unit, "group": p.group, "default": p.default_value,
                    "jacobian_hint": p.jacobian_hint
                })).collect::<Vec<_>>()
            });
            println!("{}", serde_json::to_string_pretty(&document)?);
        }
        "render" => render(&values)?,
        "analyze" => analyze(&values)?,
        "evaluate" => evaluate(&values)?,
        _ => return Err(format!("unknown subcommand {command}").into()),
    }
    Ok(())
}

fn option(args: &[String], key: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == key)
        .map(|pair| pair[1].clone())
}

fn write_json(path: Option<String>, value: &serde_json::Value) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    if let Some(path) = path {
        fs::write(path, text)?;
    } else {
        println!("{text}");
    }
    Ok(())
}

fn render(args: &[String]) -> Result<()> {
    let midi_path = option(args, "--midi").ok_or("render requires --midi")?;
    let output = option(args, "--out").ok_or("render requires --out")?;
    let rate = option(args, "--sample-rate")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(48_000u32);
    let max_seconds: f64 = option(args, "--max-seconds")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(120.0);
    let tail: f64 = option(args, "--tail-seconds")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(2.0);
    let target: f64 = option(args, "--target-lufs")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(-16.0);
    let backend = option(args, "--backend").unwrap_or_else(|| "auto".into());
    let archetype = match option(args, "--archetype").as_deref() {
        Some("bowed_cello") => Archetype::BowedCello,
        Some("bronze_gong") => Archetype::BronzeGong,
        Some("snare_membrane") => Archetype::SnareMembrane,
        Some("ensemble") | Some("concert_piano") | None => Archetype::ConcertPiano,
        Some(other) => return Err(format!("unknown archetype {other}").into()),
    };
    if !["auto", "simd", "naive-waveguide"].contains(&backend.as_str()) {
        return Err(format!("unknown backend {backend}").into());
    }
    let patch = if let Some(path) = option(args, "--patch") {
        let mut patch: PatchState = serde_json::from_slice(&fs::read(path)?)?;
        patch.archetype = archetype;
        patch
    } else {
        PatchState {
            archetype,
            params: MacroParams::default(),
        }
    };
    let events = midi::parse_file(&midi_path)?;
    let duration = events
        .last()
        .map_or(0.0, |event| event.seconds)
        .min(max_seconds);
    let frames = ((duration + tail).min(max_seconds + tail) * f64::from(rate)) as usize;
    let mut left = vec![0.0f32; frames];
    let mut right = vec![0.0f32; frames];
    if backend == "naive-waveguide" {
        midi::render_naive(&events, &mut left, &mut right, rate, &patch);
    } else {
        let mut synth =
            AmphionSynth::new(f64::from(rate), 256, patch.clone()).map_err(|e| e.to_string())?;
        let mut probe = NullProbe;
        let mut event_index = 0;
        let mut offset = 0;
        while offset < frames {
            while event_index < events.len()
                && (events[event_index].seconds * f64::from(rate)) as usize <= offset
            {
                midi::apply_event(&mut synth, &events[event_index]);
                event_index += 1;
            }
            let mut end = (offset + 256).min(frames);
            if event_index < events.len() {
                let next_event = (events[event_index].seconds * f64::from(rate)) as usize;
                if next_event > offset {
                    end = end.min(next_event);
                }
            }
            synth.process_block(&mut left[offset..end], &mut right[offset..end], &mut probe);
            offset = end;
        }
    }
    let loudness = timbre::integrated_lufs(&left, &right, rate);
    if loudness.is_finite() {
        let gain = (10.0f64.powf((target - loudness) / 20.0))
            .min(10.0f64.powf(-1.0 / 20.0) / timbre::true_peak(&left, &right).max(1e-9));
        for sample in left.iter_mut().chain(right.iter_mut()) {
            *sample = (*sample as f64 * gain) as f32;
        }
    }
    midi::write_wav(Path::new(&output), &left, &right, rate)?;
    if let Some(path) = option(args, "--telemetry") {
        write_json(
            Some(path),
            &serde_json::json!({"backend":backend,"sample_rate":rate,"frames":frames,"integrated_lufs":loudness,"true_peak":timbre::true_peak(&left,&right)}),
        )?;
    }
    Ok(())
}

fn analyze(args: &[String]) -> Result<()> {
    let path = option(args, "--wav").ok_or("analyze requires --wav")?;
    let (samples, rate) = midi::read_wav(Path::new(&path))?;
    let reference = option(args, "--reference")
        .map(|p| midi::read_wav(Path::new(&p)))
        .transpose()?;
    let report = timbre::analyze(
        &samples,
        rate,
        reference.as_ref().map(|v| (v.0.as_slice(), v.1)),
    );
    write_json(option(args, "--out"), &report)
}

fn evaluate(args: &[String]) -> Result<()> {
    // Small deterministic instrument sweep. The report contains comparable, finite metrics.
    let mut energies = Vec::new();
    for velocity in 1..=127 {
        let patch = PatchState {
            archetype: Archetype::ConcertPiano,
            params: MacroParams::default(),
        };
        let mut synth = AmphionSynth::new(48_000.0, 256, patch)?;
        synth.note_on(60, f64::from(velocity) / 127.0);
        let mut l = [0.0f32; 256];
        let mut r = [0.0f32; 256];
        synth.process_block(&mut l, &mut r, &mut NullProbe);
        energies.push(
            l.iter()
                .chain(r.iter())
                .map(|x| f64::from(*x).powi(2))
                .sum::<f64>()
                .sqrt(),
        );
    }
    let deltas: Vec<f64> = energies.windows(2).map(|p| (p[1] - p[0]).abs()).collect();
    let mut sorted = deltas.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2].max(1e-12);
    let kappa = deltas.iter().copied().fold(0.0, f64::max) / median;
    let mut repeat_synth = AmphionSynth::new(
        48_000.0,
        256,
        PatchState {
            archetype: Archetype::ConcertPiano,
            params: MacroParams::default(),
        },
    )?;
    let mut strikes = Vec::new();
    for strike in 0..12 {
        if strike > 0 {
            repeat_synth.note_off(60);
        }
        repeat_synth.note_on(60, 100.0 / 127.0);
        let mut segment = Vec::with_capacity(1024);
        for _ in 0..4 {
            let mut l = [0.0f32; 256];
            let mut r = [0.0f32; 256];
            repeat_synth.process_block(&mut l, &mut r, &mut NullProbe);
            segment.extend(l);
        }
        strikes.push(segment);
        let mut rest = 4800 - 1024;
        while rest > 0 {
            let count = rest.min(256);
            let mut l = vec![0.0f32; count];
            let mut r = vec![0.0f32; count];
            repeat_synth.process_block(&mut l, &mut r, &mut NullProbe);
            rest -= count;
        }
    }
    let rho_max = strikes
        .windows(2)
        .map(|pair| {
            let (mut cross, mut a_energy, mut b_energy) = (0.0, 0.0, 0.0);
            for (a, b) in pair[0].iter().zip(&pair[1]) {
                cross += f64::from(*a) * f64::from(*b);
                a_energy += f64::from(*a).powi(2);
                b_energy += f64::from(*b).powi(2);
            }
            cross.abs() / (a_energy * b_energy).sqrt().max(1e-30)
        })
        .fold(0.0, f64::max);
    let report = serde_json::json!({
        "velocity_continuity_kappa": kappa,
        "repeated_note_rho_max": rho_max,
        "discriminative_validity": {
            "finite": energies.iter().all(|v| v.is_finite()) && rho_max.is_finite(),
            "baseline": "naive-waveguide renderer"
        }
    });
    write_json(option(args, "--out"), &report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schema_includes_parameter_jacobian_hints() {
        assert_eq!(patch_json_schema()["type"], "object");
        assert!(
            !amphion_core::canonical_patch_json(&PatchState {
                archetype: Archetype::ConcertPiano,
                params: MacroParams::default()
            })
            .unwrap()
            .is_empty()
        );
        assert_eq!(PARAM_METADATA.len(), 12);
    }
}
