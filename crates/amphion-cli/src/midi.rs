//! MIDI tempo conversion, RPN `(0, 0)` pitch-bend decoding, sample-accurate synthesis
//! scheduling, and 24-bit WAV I/O.

use crate::Result;
use crate::audio::{CLI_GPU_BLOCK_FRAMES, CliInstrument};
use midly::{
    MetaMessage::Tempo,
    MidiMessage::*,
    Smf, Timing,
    TrackEventKind::{self as Kind, Meta, Midi},
};
use std::{fs, path::Path};

pub struct Event {
    pub seconds: f64,
    pub kind: Kind<'static>,
}

#[inline]
fn event_sample_index(seconds: f64, rate: u32) -> usize {
    (seconds * f64::from(rate)).round().max(0.0) as usize
}

pub fn parse_file(path: &str) -> Result<Vec<Event>> {
    parse(&fs::read(path)?)
}

pub fn parse(data: &[u8]) -> Result<Vec<Event>> {
    let smf = Smf::parse(data)?;
    let Timing::Metrical(ppq) = smf.header.timing else {
        return Err("only PPQ MIDI files are supported".into());
    };
    if ppq.as_int() == 0 || smf.header.format == midly::Format::Sequential {
        return Err("only Format 0 and 1 MIDI files with positive PPQ are supported".into());
    }
    let mut timed = Vec::new();
    for track in smf.tracks {
        let mut tick = 0u64;
        for event in track {
            tick += u64::from(event.delta.as_int());
            if matches!(
                event.kind,
                Midi {
                    message: NoteOn { .. }
                        | NoteOff { .. }
                        | Controller { .. }
                        | PitchBend { .. }
                        | ProgramChange { .. },
                    ..
                } | Meta(Tempo(_))
            ) {
                timed.push((tick, event.kind.to_static()));
            }
        }
    }
    timed.sort_by_key(|(tick, _)| *tick);
    let (mut previous, mut seconds, mut tempo) = (0, 0.0, 500_000);
    Ok(timed
        .into_iter()
        .map(|(tick, kind)| {
            seconds +=
                (tick - previous) as f64 * f64::from(tempo) / 1_000_000.0 / f64::from(ppq.as_int());
            previous = tick;
            if let Meta(Tempo(value)) = kind
                && value.as_int() > 0
            {
                tempo = value.as_int();
            }
            Event { seconds, kind }
        })
        .collect())
}

fn route(channel: u8, note: u8, programs: &[Option<u8>; 16], any_program: bool) -> usize {
    if channel == 9 {
        return 3 - usize::from(matches!(note, 49 | 51 | 52 | 53 | 55 | 57 | 59));
    }
    if !any_program {
        return usize::from(matches!(channel, 1..=3));
    }
    match programs[channel as usize].unwrap_or(0) {
        40..=79 => 1,
        14 | 112..=115 | 119 => 2,
        116..=118 => 3,
        _ => 0,
    }
}

#[derive(Default)]
pub struct RenderStats {
    pub gpu_blocks_used: u64,
    pub deadline_misses: u64,
    pub gpu_shader_ns: u64,
    pub shader_timed_blocks: u64,
    pub total_hamiltonian_energy_j: f64,
    pub primitive_steps: u64,
}

pub fn render(
    events: &[Event],
    left: &mut [f32],
    right: &mut [f32],
    rate: u32,
    instruments: &mut [CliInstrument],
) -> Result<RenderStats> {
    let any_program = events.iter().any(|event| {
        matches!(
            event.kind,
            Midi {
                message: ProgramChange { .. },
                ..
            }
        )
    });
    let single = instruments.len() == 1;
    let mut programs = [None; 16];
    let mut rpn_msb = [127_u8; 16];
    let mut rpn_lsb = [127_u8; 16];
    let mut bend_semi_msb = [2_u8; 16];
    let mut bend_semi_lsb = [0_u8; 16];
    let mut bend_range_semi = [2.0_f64; 16];
    let mut pending = events.iter().peekable();
    let mut stats = RenderStats::default();
    let total_frames = left.len().min(right.len());

    let mut block_start = 0usize;
    while block_start < total_frames {
        let block_end = (block_start + CLI_GPU_BLOCK_FRAMES).min(total_frames);
        let mut cursor = block_start;
        while cursor < block_end {
            while pending
                .peek()
                .is_some_and(|event| event_sample_index(event.seconds, rate) <= cursor)
            {
                if let Midi { channel, message } = pending.next().unwrap().kind {
                    let channel = channel.as_int();
                    let ch = usize::from(channel.min(15));
                    if let ProgramChange { program } = message {
                        programs[ch] = Some(program.as_int());
                    }
                    if let Controller { controller, value } = message {
                        match controller.as_int() {
                            101 => {
                                rpn_msb[ch] = value.as_int();
                                continue;
                            }
                            100 => {
                                rpn_lsb[ch] = value.as_int();
                                continue;
                            }
                            6 if rpn_msb[ch] == 0 && rpn_lsb[ch] == 0 => {
                                bend_semi_msb[ch] = value.as_int();
                                bend_range_semi[ch] = (f64::from(bend_semi_msb[ch])
                                    + f64::from(bend_semi_lsb[ch]) / 100.0)
                                    .clamp(0.5, 24.0);
                                continue;
                            }
                            38 if rpn_msb[ch] == 0 && rpn_lsb[ch] == 0 => {
                                bend_semi_lsb[ch] = value.as_int();
                                bend_range_semi[ch] = (f64::from(bend_semi_msb[ch])
                                    + f64::from(bend_semi_lsb[ch]) / 100.0)
                                    .clamp(0.5, 24.0);
                                continue;
                            }
                            _ => {}
                        }
                    }
                    for (index, inst) in instruments.iter_mut().enumerate() {
                        let selected =
                            |note| route(channel, note, &programs, any_program) == index;
                        match message {
                            NoteOn { key, vel } if single || selected(key.as_int()) => {
                                if vel.as_int() == 0 {
                                    inst.note_off_channel(channel, key.as_int());
                                } else {
                                    inst.note_on_channel(
                                        channel,
                                        key.as_int(),
                                        f64::from(vel.as_int()) / 127.0,
                                    );
                                }
                            }
                            NoteOff { key, .. } if single || selected(key.as_int()) => {
                                inst.note_off_channel(channel, key.as_int());
                            }
                            Controller { controller, value }
                                if single || (0..128).any(selected) =>
                            {
                                inst.control_change(channel, controller.as_int(), value.as_int())?;
                            }
                            PitchBend { bend } if single || (0..128).any(selected) => {
                                inst.set_channel_pitch_bend(
                                    channel,
                                    bend.as_f64() * bend_range_semi[ch],
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }

            let next = pending
                .peek()
                .map_or(block_end, |event| event_sample_index(event.seconds, rate))
                .clamp(cursor, block_end);
            if next > cursor {
                for inst in instruments.iter_mut() {
                    if inst.is_gpu_split() {
                        for frame in cursor..next {
                            inst.step_gpu_core_frame(frame - block_start);
                        }
                    } else {
                        inst.render_cpu_span(&mut left[cursor..next], &mut right[cursor..next]);
                    }
                }
            }
            cursor = next;
        }

        let valid = block_end - block_start;
        for inst in instruments.iter_mut() {
            if inst.is_gpu_split() {
                let m = inst.flush_gpu_block(
                    valid,
                    &mut left[block_start..block_end],
                    &mut right[block_start..block_end],
                )?;
                stats.gpu_blocks_used = stats.gpu_blocks_used.saturating_add(m.gpu_blocks);
                stats.deadline_misses = stats.deadline_misses.saturating_add(m.deadline_misses);
                stats.gpu_shader_ns = stats.gpu_shader_ns.saturating_add(m.gpu_shader_ns);
                stats.shader_timed_blocks = stats
                    .shader_timed_blocks
                    .saturating_add(m.shader_timed_blocks);
            }
        }
        block_start = block_end;
    }

    for inst in instruments.iter() {
        stats.total_hamiltonian_energy_j += inst.total_hamiltonian_energy_j();
        stats.primitive_steps = stats.primitive_steps.saturating_add(inst.primitive_steps());
    }
    Ok(stats)
}

pub fn write_wav(path: &Path, left: &[f32], right: &[f32], rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: rate,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for (&left, &right) in left.iter().zip(right) {
        for sample in [left, right] {
            writer.write_sample((sample.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32)?;
        }
    }
    Ok(writer.finalize()?)
}

#[cfg(test)]
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate == 0
        || !matches!(
            (spec.sample_format, spec.bits_per_sample),
            (hound::SampleFormat::Int, 16 | 24 | 32) | (hound::SampleFormat::Float, 32)
        )
    {
        return Err("unsupported WAV format or sample rate".into());
    }
    let scale = 2.0f32.powi(i32::from(spec.bits_per_sample) - 1);
    let samples: Box<dyn Iterator<Item = hound::Result<f32>> + '_> = match spec.sample_format {
        hound::SampleFormat::Float => Box::new(reader.samples::<f32>()),
        hound::SampleFormat::Int => {
            Box::new(reader.samples::<i32>().map(|s| s.map(|s| s as f32 / scale)))
        }
    };
    let mut mono = Vec::new();
    let mut sum = 0.0;
    for (index, sample) in samples.enumerate() {
        let sample = sample?;
        if !sample.is_finite() {
            return Err("WAV contains non-finite PCM samples".into());
        }
        sum += sample;
        if (index + 1) % usize::from(spec.channels) == 0 {
            mono.push(sum / f32::from(spec.channels));
            sum = 0.0;
        }
    }
    if mono.iter().any(|sample| !sample.is_finite()) {
        return Err("WAV channel mix is non-finite".into());
    }
    Ok((mono, spec.sample_rate))
}

#[cfg(test)]
#[path = "../tests/support/midi.rs"]
mod tests;
