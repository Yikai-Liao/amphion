//! Command line tools for Amphion synthesis over the unified [`InstrumentId`] registry.
#![forbid(unsafe_code)]

mod audio;
mod midi;

use amphion_core::instruments::InstrumentId;
use amphion_core::{MacroParams, PARAM_METADATA, macro_params_json_schema};
use clap::{Args, Parser, Subcommand};
use std::{error::Error, fs, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const VALID_INSTRUMENT_FLAGS: &[&str] = &[
    "concert_piano",
    "harpsichord",
    "concert_violin",
    "bowed_cello",
    "erhu",
    "classical_guitar",
    "guzheng",
    "pipa",
    "snare_drum",
    "snare_membrane",
    "timpani",
    "marimba",
    "bronze_gong",
    "ensemble",
];

#[derive(Parser)]
#[command(name = "amphion")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Schema,
    Render(Render),
    RenderMidi(Render),
}

#[derive(Args)]
struct Render {
    #[arg(long)]
    midi: String,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 48_000, value_parser = clap::value_parser!(u32).range(1..))]
    sample_rate: u32,
    #[arg(long, default_value_t = 120.0)]
    max_seconds: f64,
    #[arg(long, default_value_t = 2.0)]
    tail_seconds: f64,
    #[arg(long, default_value_t = -16.0, allow_hyphen_values = true)]
    target_lufs: f64,
    #[arg(long, default_value = "auto", value_parser = ["auto", "simd", "gpu", "gpu-async"])]
    backend: String,
    #[arg(
        long,
        alias = "archetype",
        value_parser = clap::builder::PossibleValuesParser::new(VALID_INSTRUMENT_FLAGS)
    )]
    instrument: Option<String>,
    #[arg(long)]
    preset: Option<PathBuf>,
    #[arg(long, alias = "patch")]
    macros: Option<PathBuf>,
    #[arg(long)]
    room_mix: Option<f64>,
    #[arg(long)]
    telemetry: Option<PathBuf>,
}

fn parse_cli_instrument(flag: Option<&str>) -> InstrumentId {
    match flag {
        // Legacy CLI-edge alias kept strictly outside amphion-core.
        Some("snare_membrane") => InstrumentId::SnareDrum,
        Some(slug) => InstrumentId::from_slug(slug).unwrap_or(InstrumentId::ConcertPiano),
        None => InstrumentId::ConcertPiano,
    }
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("amphion: {error}");
        std::process::exit(2);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Schema => {
            let document = serde_json::json!({
                "schema": macro_params_json_schema(),
                "instruments": InstrumentId::all().iter().map(|&id| {
                    let d = id.descriptor();
                    serde_json::json!({
                        "slug": d.slug,
                        "display_name": d.display_name,
                        "family": d.family,
                        "workload_class": d.workload_class,
                        "default_room_mix": d.default_room_mix,
                    })
                }).collect::<Vec<_>>(),
                "parameters": PARAM_METADATA.iter().map(|p| serde_json::json!({
                    "id": p.param_id(),
                    "slug": p.slug,
                    "title": p.title,
                    "unit": p.unit,
                    "group": p.group,
                    "default": p.default_value,
                    "jacobian_hint": p.jacobian_hint,
                })).collect::<Vec<_>>()
            });
            println!("{}", serde_json::to_string_pretty(&document)?);
            Ok(())
        }
        Command::Render(args) => render(args, false),
        Command::RenderMidi(args) => render(args, true),
    }
}

fn render(args: Render, midi_command: bool) -> Result<()> {
    let rate = args.sample_rate;
    let ensemble = args.instrument.as_deref() == Some("ensemble")
        || (midi_command && args.instrument.is_none());
    let instrument_id = parse_cli_instrument(args.instrument.as_deref());
    let mut macros = match args.macros {
        Some(path) => serde_json::from_slice::<MacroParams>(&fs::read(path)?)?,
        None => MacroParams::default(),
    };
    if let Some(rm) = args.room_mix {
        if !rm.is_finite() || !(0.0..=1.0).contains(&rm) {
            return Err("room_mix must be finite and within [0.0, 1.0]".into());
        }
        macros.room_mix = rm;
    }
    let preset_json = match args.preset {
        Some(path) => Some(fs::read_to_string(path)?),
        None => None,
    };

    let mut instruments = audio::build_instruments(
        rate,
        instrument_id,
        macros,
        preset_json.as_deref(),
        ensemble,
        &args.backend,
    )?;
    let events = midi::parse_file(&args.midi)?;
    let duration = events
        .last()
        .map_or(0.0, |event| event.seconds)
        .min(args.max_seconds);
    let frames = ((duration + args.tail_seconds).min(args.max_seconds + args.tail_seconds)
        * f64::from(rate)) as usize;
    let mut left = vec![0.0_f32; frames];
    let mut right = vec![0.0_f32; frames];
    let stats = midi::render(&events, &mut left, &mut right, rate, &mut instruments)?;
    let levels = audio::condition(&mut left, &mut right, rate, args.target_lufs)?;
    midi::write_wav(&args.out, &left, &right, rate)?;

    if let Some(path) = args.telemetry {
        let document = serde_json::json!({
            "backend": args.backend,
            "instrument": if ensemble { "ensemble" } else { instrument_id.slug() },
            "sample_rate": rate,
            "frames": frames,
            "integrated_lufs": levels.integrated_lufs,
            "true_peak": levels.true_peak,
            "dc_mean": levels.dc_mean,
            "gpu_blocks_used": stats.gpu_blocks_used,
            "deadline_misses": stats.deadline_misses,
            "mean_gpu_shader_ns": if stats.shader_timed_blocks == 0 {
                0.0
            } else {
                stats.gpu_shader_ns as f64 / stats.shader_timed_blocks as f64
            },
            "total_hamiltonian_energy_j": stats.total_hamiltonian_energy_j,
            "primitive_steps": stats.primitive_steps,
        });
        fs::write(path, serde_json::to_string_pretty(&document)?)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/support/audio.rs"]
mod audio_tests;
#[cfg(test)]
#[path = "../tests/support/schema.rs"]
mod tests;
