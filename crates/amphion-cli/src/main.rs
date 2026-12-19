//! Command line tools for Amphion synthesis.
mod audio;
mod midi;
use amphion_core::{Archetype, MacroParams, PARAM_METADATA, PatchState, patch_json_schema};
use clap::{Args, Parser, Subcommand};
use std::{error::Error, fs, path::PathBuf};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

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
    #[arg(long, value_parser = ["concert_piano", "bowed_cello", "bronze_gong", "snare_membrane", "ensemble"])]
    archetype: Option<String>,
    #[arg(long)]
    patch: Option<PathBuf>,
    #[arg(long)]
    telemetry: Option<PathBuf>,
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
                "patch": patch_json_schema(),
                "parameters": PARAM_METADATA.iter().map(|p| serde_json::json!({
                    "id": p.param_id(), "slug": p.slug, "title": p.title,
                    "unit": p.unit, "group": p.group, "default": p.default_value,
                    "jacobian_hint": p.jacobian_hint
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
    let ensemble =
        args.archetype.as_deref() == Some("ensemble") || (midi_command && args.archetype.is_none());
    let archetype = match args.archetype.as_deref() {
        Some("bowed_cello") => Archetype::BowedCello,
        Some("bronze_gong") => Archetype::BronzeGong,
        Some("snare_membrane") => Archetype::SnareMembrane,
        _ => Archetype::ConcertPiano,
    };
    let mut patch = match args.patch {
        Some(path) => serde_json::from_slice(&fs::read(path)?)?,
        None => PatchState {
            archetype,
            params: MacroParams::default(),
        },
    };
    patch.archetype = archetype;
    let mut synths = audio::synths(rate, patch, ensemble, &args.backend)?;
    let events = midi::parse_file(&args.midi)?;
    let duration = events
        .last()
        .map_or(0.0, |event| event.seconds)
        .min(args.max_seconds);
    let frames = ((duration + args.tail_seconds).min(args.max_seconds + args.tail_seconds)
        * f64::from(rate)) as usize;
    let mut left = vec![0.0; frames];
    let mut right = vec![0.0; frames];
    let stats = midi::render(&events, &mut left, &mut right, rate, &mut synths);
    let levels = audio::condition(&mut left, &mut right, rate, args.target_lufs)?;
    midi::write_wav(&args.out, &left, &right, rate)?;
    if let Some(path) = args.telemetry {
        let telemetry = stats.frame;
        let document = serde_json::json!({
            "backend":args.backend, "sample_rate":rate, "frames":frames,
            "integrated_lufs":levels.integrated_lufs, "true_peak":levels.true_peak,
            "dc_mean":levels.dc_mean,
            "active_modes":telemetry.active_modes, "gpu_blocks_used":stats.gpu_blocks_used,
            "deadline_misses":stats.deadline_misses,
            "mean_gpu_shader_ns":if stats.shader_timed_blocks == 0 { 0.0 } else { telemetry.gpu_shader_ns as f64 / stats.shader_timed_blocks as f64 },
            "total_hamiltonian_energy_j":telemetry.body_energy_j + telemetry.kinetic_energy_j + telemetry.linear_energy_j + telemetry.nonlinear_energy_j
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
