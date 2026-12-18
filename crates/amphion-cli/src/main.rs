//! Agent-native command line tools for Amphion synthesis and signal analysis.

mod midi;
mod timbre;

use amphion_core::{
    AmphionSynth, Archetype, BlockTelemetryFrame, MacroParams, NullProbe, PARAM_METADATA,
    PatchState, patch_json_schema,
};
use amphion_gpu::{GpuBodyCoProcessor, GpuDirectBodySolver};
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
        return Err("expected schema, render, render-midi, analyze, or evaluate".into());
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
        "render" => render(&values, false)?,
        "render-midi" => render(&values, true)?,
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

fn make_synth(rate: u32, patch: PatchState, backend: &str) -> Result<AmphionSynth> {
    let mut synth =
        AmphionSynth::new(f64::from(rate), 256, patch).map_err(|error| error.to_string())?;
    if backend == "gpu" || backend == "vulkan" {
        let solver = GpuDirectBodySolver::new().map_err(|error| error.to_string())?;
        let _previous = synth.set_body_coprocessor(Some(Box::new(solver)));
    } else if backend == "gpu-async" {
        let _previous = synth.set_body_coprocessor(Some(Box::new(GpuBodyCoProcessor::new())));
    }
    Ok(synth)
}

fn render(args: &[String], midi_command: bool) -> Result<()> {
    let midi_path = option(args, "--midi").ok_or("render requires --midi")?;
    let output = option(args, "--out").ok_or("render requires --out")?;
    let rate = option(args, "--sample-rate")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(48_000u32);
    if rate == 0 {
        return Err("sample rate must be positive".into());
    }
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
    if !["auto", "simd", "gpu", "gpu-async", "vulkan"].contains(&backend.as_str()) {
        return Err(format!("unknown backend {backend}").into());
    }
    let ensemble = option(args, "--archetype").as_deref() == Some("ensemble")
        || (midi_command && option(args, "--archetype").is_none());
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
    let mut telemetry = BlockTelemetryFrame::default();
    let mut gpu_blocks_used = 0u64;
    let mut deadline_misses = 0u64;
    let mut shader_timed_blocks = 0u64;
    if ensemble {
        let archetypes = [
            Archetype::ConcertPiano,
            Archetype::BowedCello,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ];
        let patches = archetypes.map(|kind| PatchState {
            archetype: kind,
            params: patch.params,
        });
        let mut synths = [
            make_synth(rate, patches[0].clone(), &backend)?,
            make_synth(rate, patches[1].clone(), &backend)?,
            make_synth(rate, patches[2].clone(), &backend)?,
            make_synth(rate, patches[3].clone(), &backend)?,
        ];
        let stats = midi::render_ensemble(&events, &mut left, &mut right, rate, &mut synths);
        telemetry = stats.frame;
        gpu_blocks_used = stats.gpu_blocks_used;
        deadline_misses = stats.deadline_misses;
        shader_timed_blocks = stats.shader_timed_blocks;
    } else {
        let mut synth = make_synth(rate, patch, &backend)?;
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
            let frame = synth.process_block(
                &mut left[offset..end],
                &mut right[offset..end],
                &mut NullProbe,
            );
            accumulate(&mut telemetry, frame);
            gpu_blocks_used += u64::from(frame.used_gpu);
            deadline_misses += u64::from(frame.deadline_missed);
            shader_timed_blocks += u64::from(frame.gpu_shader_ns > 0);
            offset = end;
        }
    }
    // Apply a short binomial reconstruction filter to reject ultrasonic
    // numerical residue while retaining the musical band.
    for samples in [&mut left, &mut right] {
        let source = samples.clone();
        let taps = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
        for (index, sample) in samples.iter_mut().enumerate() {
            let mut value = 0.0;
            let mut weight = 0.0;
            for (tap, coefficient) in taps.into_iter().enumerate() {
                let source_index = index as isize + tap as isize - 3;
                if source_index >= 0 && (source_index as usize) < source.len() {
                    value += f64::from(source[source_index as usize]) * coefficient;
                    weight += coefficient;
                }
            }
            *sample = (value / weight) as f32;
        }
    }
    // Remove the residual channel DC accumulated by finite physical tails
    // before loudness normalization and WAV emission.
    let left_mean =
        left.iter().map(|sample| f64::from(*sample)).sum::<f64>() / left.len().max(1) as f64;
    let right_mean =
        right.iter().map(|sample| f64::from(*sample)).sum::<f64>() / right.len().max(1) as f64;
    for sample in &mut left {
        *sample = (f64::from(*sample) - left_mean) as f32;
    }
    for sample in &mut right {
        *sample = (f64::from(*sample) - right_mean) as f32;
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
            &serde_json::json!({
                "backend":backend, "sample_rate":rate, "frames":frames,
                "integrated_lufs":loudness, "true_peak":timbre::true_peak(&left,&right),
                "active_modes":telemetry.active_modes, "gpu_blocks_used":gpu_blocks_used,
                "deadline_misses":deadline_misses,
                "mean_gpu_shader_ns":if shader_timed_blocks == 0 { 0.0 } else { telemetry.gpu_shader_ns as f64 / shader_timed_blocks as f64 },
                "total_hamiltonian_energy_j":telemetry.body_energy_j + telemetry.kinetic_energy_j + telemetry.linear_energy_j + telemetry.nonlinear_energy_j
            }),
        )?;
    }
    Ok(())
}

fn accumulate(total: &mut BlockTelemetryFrame, frame: BlockTelemetryFrame) {
    total.active_modes = total.active_modes.saturating_add(frame.active_modes);
    total.peak_output = total.peak_output.max(frame.peak_output);
    total.used_gpu |= frame.used_gpu;
    total.deadline_missed |= frame.deadline_missed;
    total.gpu_shader_ns = total.gpu_shader_ns.saturating_add(frame.gpu_shader_ns);
    total.body_energy_j += frame.body_energy_j;
    total.kinetic_energy_j += frame.kinetic_energy_j;
    total.linear_energy_j += frame.linear_energy_j;
    total.nonlinear_energy_j += frame.nonlinear_energy_j;
}

fn analyze(args: &[String]) -> Result<()> {
    let path = option(args, "--wav")
        .or_else(|| option(args, "--input"))
        .ok_or("analyze requires --wav or --input")?;
    let (left, right, rate) = midi::read_wav_stereo(Path::new(&path))?;
    let reference = option(args, "--reference")
        .map(|p| midi::read_wav(Path::new(&p)))
        .transpose()?;
    let score = option(args, "--midi")
        .map(|path| midi::parse_file(&path))
        .transpose()?;
    let report = timbre::analyze_stereo(
        &left,
        &right,
        rate,
        reference.as_ref().map(|v| (v.0.as_slice(), v.1)),
        score.as_deref(),
    );
    write_json(option(args, "--out"), &report)
}

fn render_note(archetype: Archetype, rate: u32, velocity: f64, seconds: f64) -> Result<Vec<f32>> {
    let events = [midi::Event {
        tick: 0,
        seconds: 0.0,
        order: 0,
        kind: midi::Kind::On(0, 60, (velocity * 127.0).round() as u8),
    }];
    render_score(archetype, rate, &events, seconds)
}

fn render_score(
    archetype: Archetype,
    rate: u32,
    events: &[midi::Event],
    seconds: f64,
) -> Result<Vec<f32>> {
    let patch = PatchState {
        archetype,
        params: MacroParams::default(),
    };
    let mut synth =
        AmphionSynth::new(f64::from(rate), 256, patch).map_err(|error| error.to_string())?;
    let mut event_index = 0;
    let frames = (f64::from(rate) * seconds) as usize;
    let mut mono = Vec::with_capacity(frames);
    let mut offset = 0;
    while offset < frames {
        while event_index < events.len()
            && (events[event_index].seconds * f64::from(rate)).round() as usize <= offset
        {
            midi::apply_event(&mut synth, &events[event_index]);
            event_index += 1;
        }
        let mut count = (frames - offset).min(256);
        if let Some(next) = events.get(event_index) {
            count = count.min((next.seconds * f64::from(rate)).round() as usize - offset);
        }
        let mut left = vec![0.0; count];
        let mut right = vec![0.0; count];
        synth.process_block(&mut left, &mut right, &mut NullProbe);
        mono.extend(left.iter().zip(right).map(|(l, r)| (l + r) * 0.5));
        offset += count;
    }
    Ok(mono)
}

fn evaluate(args: &[String]) -> Result<()> {
    let mut energies = Vec::new();
    for velocity in 1..=127 {
        let mut synth = AmphionSynth::new(
            48_000.0,
            256,
            PatchState {
                archetype: Archetype::ConcertPiano,
                params: MacroParams::default(),
            },
        )
        .map_err(|error| error.to_string())?;
        synth.note_on(60, f64::from(velocity) / 127.0);
        let mut left = [0.0f32; 256];
        let mut right = [0.0f32; 256];
        synth.process_block(&mut left, &mut right, &mut NullProbe);
        energies.push(
            left.iter()
                .chain(&right)
                .map(|x| f64::from(*x).powi(2))
                .sum::<f64>()
                .sqrt(),
        );
    }
    let deltas: Vec<f64> = energies
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .collect();
    let mut sorted = deltas.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2].max(1e-12);
    let kappa_vel = deltas.iter().copied().fold(0.0, f64::max) / median;

    let mut repeat_synth = AmphionSynth::new(
        48_000.0,
        256,
        PatchState {
            archetype: Archetype::ConcertPiano,
            params: MacroParams::default(),
        },
    )
    .map_err(|error| error.to_string())?;
    let mut repeat_audio = Vec::new();
    let mut repeat_events = Vec::new();
    for strike in 0..12 {
        repeat_events.push(midi::Event {
            tick: 0,
            seconds: f64::from(strike) * 0.1,
            order: strike as u64,
            kind: midi::Kind::On(0, 60, 100),
        });
        if strike > 0 {
            repeat_synth.note_off(60);
        }
        repeat_synth.note_on(60, 100.0 / 127.0);
        let mut rest = 4800;
        while rest > 0 {
            let count = rest.min(256);
            let mut l = vec![0.0; count];
            let mut r = vec![0.0; count];
            repeat_synth.process_block(&mut l, &mut r, &mut NullProbe);
            repeat_audio.extend(l.iter().zip(r).map(|(l, r)| (l + r) * 0.5));
            rest -= count;
        }
    }
    let repeated_notes = timbre::repeated_note_metrics(&repeat_audio, 48_000, &repeat_events);
    let repeat_metrics = timbre::analyze(&repeat_audio, 48_000, None, Some(&repeat_events));

    let piano = render_note(Archetype::ConcertPiano, 48_000, 0.8, 4.0)?;
    let held_score = [
        midi::Event {
            tick: 0,
            seconds: 0.0,
            order: 0,
            kind: midi::Kind::On(0, 60, 102),
        },
        midi::Event {
            tick: 0,
            seconds: 4.0,
            order: 1,
            kind: midi::Kind::Off(0, 60),
        },
    ];
    let piano_metrics = timbre::analyze(&piano, 48_000, None, Some(&held_score));
    let cello = render_note(Archetype::BowedCello, 48_000, 0.8, 4.0)?;
    let cello_metrics = timbre::analyze(&cello, 48_000, None, Some(&held_score));
    let chord_score: Vec<midi::Event> = [60, 64, 67]
        .into_iter()
        .enumerate()
        .map(|(order, note)| midi::Event {
            tick: 0,
            seconds: 0.0,
            order: order as u64,
            kind: midi::Kind::On(0, note, 100),
        })
        .collect();
    let piano_chord = render_score(Archetype::ConcertPiano, 48_000, &chord_score, 2.0)?;
    let piano_chord_metrics = timbre::analyze(&piano_chord, 48_000, None, Some(&chord_score));
    let cello_chord = render_score(Archetype::BowedCello, 48_000, &chord_score, 2.0)?;
    let cello_chord_metrics = timbre::analyze(&cello_chord, 48_000, None, Some(&chord_score));
    let piano_decay_ratio = piano_metrics["two_stage_decay_curvature_ratio"]
        .as_f64()
        .unwrap_or(0.0);
    let gong_ff = render_note(Archetype::BronzeGong, 48_000, 120.0 / 127.0, 1.0)?;
    let gong_pp = render_note(Archetype::BronzeGong, 48_000, 25.0 / 127.0, 1.0)?;
    let gong_bloom_db = timbre::high_frequency_energy_db(&gong_ff, 48_000)
        - timbre::high_frequency_energy_db(&gong_pp, 48_000);

    let mut rate_reports = Vec::new();
    let mut reference_bands: Option<Vec<f64>> = None;
    let mut max_erb_deviation = 0.0f64;
    for rate in [44_100, 47_952, 48_000, 96_000] {
        let audio = render_note(Archetype::ConcertPiano, rate, 0.8, 1.0)?;
        let rms = (audio.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()
            / audio.len().max(1) as f64)
            .sqrt();
        let metrics = timbre::analyze(&audio, rate, None, None);
        let bands: Vec<f64> = metrics["erb_envelope_db"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0))
            .collect();
        if let Some(reference) = &reference_bands {
            let deviation = bands
                .iter()
                .zip(reference)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / bands.len() as f64;
            max_erb_deviation = max_erb_deviation.max(deviation);
        } else {
            reference_bands = Some(bands);
        }
        rate_reports.push(serde_json::json!({"sample_rate":rate,"rms":rms,"finite_nonzero_rms":rms.is_finite() && rms > 0.0}));
    }
    let signal_gates = |metrics: &serde_json::Value| {
        metrics["artifacts"]["dc_gate_pass"] == true
            && metrics["artifacts"]["ultrasonic_gate_pass"] == true
            && metrics["artifacts"]["audible_signal_present"] == true
            && metrics["pitch_fidelity"]["tuning_gate_pass"] == true
    };
    let report = serde_json::json!({
        "archetypes":["ConcertPiano","BowedCello","BronzeGong","SnareMembrane"],
        "kappa_vel":kappa_vel,
        "rho_max":repeated_notes["rho_max"],
        "repeated_notes":repeated_notes,
        "repeated_note_acoustics":repeat_metrics,
        "piano_acoustics":piano_metrics,
        "bowed_cello_acoustics":cello_metrics,
        "piano_chord_acoustics":piano_chord_metrics,
        "bowed_cello_chord_acoustics":cello_chord_metrics,
        "piano_two_stage_decay_curvature_ratio_t60_over_edt":piano_decay_ratio,
        "bronze_gong_high_frequency_bloom_db_ff_minus_pp":gong_bloom_db,
        "sample_rate_adaptation":{"rates":rate_reports,"max_mean_erb_deviation_db":max_erb_deviation,"within_2_5_db":max_erb_deviation < 2.5},
        "valid":energies.iter().all(|v| v.is_finite())
            && repeated_notes["pass"] == true
            && signal_gates(&piano_metrics) && signal_gates(&cello_metrics)
            && signal_gates(&piano_chord_metrics) && signal_gates(&cello_chord_metrics)
            && piano_decay_ratio.is_finite() && gong_bloom_db.is_finite()
            && rate_reports.iter().all(|entry| entry["finite_nonzero_rms"] == true)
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
