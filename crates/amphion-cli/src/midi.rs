//! Standard MIDI File parsing, sample-time conversion, and WAV utilities.

use amphion_core::{AmphionSynth, Archetype, BlockTelemetryFrame, NullProbe, PatchState};
use std::{error::Error, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Debug)]
pub enum Kind {
    On(u8, u8, u8),
    Off(u8, u8),
    Control(u8, u8, u8),
    Bend(u8, f64),
    Program(u8, u8),
    Tempo(u32),
}
#[derive(Clone, Debug)]
pub struct Event {
    pub tick: u64,
    pub seconds: f64,
    pub order: u64,
    pub kind: Kind,
}

fn var(data: &[u8], pos: &mut usize) -> Result<u32> {
    let mut value = 0u32;
    for _ in 0..4 {
        let b = *data.get(*pos).ok_or("truncated variable-length quantity")?;
        *pos += 1;
        value = (value << 7) | u32::from(b & 0x7f);
        if b & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("invalid variable-length quantity".into())
}

pub fn parse_file(path: &str) -> Result<Vec<Event>> {
    parse(&fs::read(path)?)
}

pub fn parse(data: &[u8]) -> Result<Vec<Event>> {
    if data.len() < 14 || &data[..4] != b"MThd" {
        return Err("invalid MIDI header".into());
    }
    let header_len = u32::from_be_bytes(data[4..8].try_into()?) as usize;
    if header_len < 6 || data.len() < 8 + header_len {
        return Err("truncated MIDI header".into());
    }
    let format = u16::from_be_bytes(data[8..10].try_into()?);
    let tracks = u16::from_be_bytes(data[10..12].try_into()?) as usize;
    let division = u16::from_be_bytes(data[12..14].try_into()?);
    if format > 1 || division & 0x8000 != 0 || division == 0 {
        return Err("only PPQ Format 0 and 1 MIDI files are supported".into());
    }
    let mut pos = 8 + header_len;
    let mut events = Vec::new();
    let mut order = 0u64;
    for _ in 0..tracks {
        if data.get(pos..pos + 4) != Some(b"MTrk") {
            return Err("missing MIDI track chunk".into());
        }
        let len = u32::from_be_bytes(data[pos + 4..pos + 8].try_into()?) as usize;
        pos += 8;
        let track = data.get(pos..pos + len).ok_or("truncated MIDI track")?;
        pos += len;
        let mut p = 0;
        let mut tick = 0u64;
        let mut running = 0u8;
        while p < track.len() {
            tick += u64::from(var(track, &mut p)?);
            let mut status = *track.get(p).ok_or("truncated MIDI event")?;
            if status & 0x80 != 0 {
                p += 1;
                if status < 0xf0 {
                    running = status;
                }
            } else if running != 0 {
                status = running;
            } else {
                return Err("MIDI running status without status byte".into());
            }
            if status == 0xff {
                let meta = *track.get(p).ok_or("truncated meta event")?;
                p += 1;
                let n = var(track, &mut p)? as usize;
                let bytes = track.get(p..p + n).ok_or("truncated meta payload")?;
                p += n;
                if meta == 0x51 && bytes.len() == 3 {
                    events.push(Event {
                        tick,
                        seconds: 0.0,
                        order,
                        kind: Kind::Tempo(
                            (u32::from(bytes[0]) << 16)
                                | (u32::from(bytes[1]) << 8)
                                | u32::from(bytes[2]),
                        ),
                    });
                    order += 1;
                }
                if meta == 0x2f {
                    break;
                }
                continue;
            } else if status == 0xf0 || status == 0xf7 {
                let n = var(track, &mut p)? as usize;
                p = p
                    .checked_add(n)
                    .filter(|x| *x <= track.len())
                    .ok_or("truncated sysex payload")?;
                continue;
            }
            let high = status & 0xf0;
            let channel = status & 0x0f;
            let a = *track.get(p).ok_or_else(|| {
                format!("truncated channel message at track position {p}, status {status:#x}")
            })?;
            p += 1;
            let one = matches!(high, 0xc0 | 0xd0);
            let b = if one {
                0
            } else {
                let v = *track.get(p).ok_or_else(|| {
                    format!("truncated channel message at track position {p}, status {status:#x}")
                })?;
                p += 1;
                v
            };
            let kind = match high {
                0x80 => Some(Kind::Off(channel, a)),
                0x90 if b == 0 => Some(Kind::Off(channel, a)),
                0x90 => Some(Kind::On(channel, a, b)),
                0xb0 => Some(Kind::Control(channel, a, b)),
                0xc0 => Some(Kind::Program(channel, a.min(127))),
                0xe0 => Some(Kind::Bend(
                    channel,
                    ((i16::from(b) << 7 | i16::from(a)) - 8192) as f64 / 8192.0,
                )),
                _ => None,
            };
            if let Some(kind) = kind {
                events.push(Event {
                    tick,
                    seconds: 0.0,
                    order,
                    kind,
                });
                order += 1;
            }
        }
    }
    events.sort_by_key(|e| (e.tick, e.order));
    let mut tempo = 500_000u32;
    let mut previous = 0u64;
    let mut seconds = 0.0;
    for e in &mut events {
        seconds +=
            (e.tick - previous) as f64 * f64::from(tempo) / 1_000_000.0 / f64::from(division);
        previous = e.tick;
        e.seconds = seconds;
        if let Kind::Tempo(t) = e.kind {
            if t > 0 {
                tempo = t;
            }
        }
    }
    Ok(events)
}

pub fn apply_event(synth: &mut AmphionSynth, event: &Event) {
    match event.kind {
        Kind::On(channel, n, v) => {
            let _ = channel;
            synth.note_on(n, f64::from(v) / 127.0);
        }
        Kind::Off(channel, n) => {
            let _ = channel;
            synth.note_off(n);
        }
        Kind::Control(channel, c, v) => {
            let _ = channel;
            synth.control_change(c, v);
        }
        Kind::Bend(channel, v) => {
            let _ = channel;
            synth.set_pitch_bend(v);
        }
        Kind::Program(_, _) | Kind::Tempo(_) => {}
    }
}

#[derive(Clone)]
struct WaveguideVoice {
    buffer: Vec<f32>,
    cursor: usize,
    fractional_coefficient: f32,
    fractional_input: f32,
    fractional_output: f32,
    excitation_seed: u64,
    note: u8,
    channel: u8,
    gain: f32,
    filter: f32,
    active: bool,
    key_down: bool,
    pan: f32,
}
impl WaveguideVoice {
    fn new(capacity: usize) -> Self {
        Self {
            buffer: vec![0.0; capacity],
            cursor: 0,
            fractional_coefficient: 1.0,
            fractional_input: 0.0,
            fractional_output: 0.0,
            excitation_seed: 0x9e37_79b9_7f4a_7c15,
            note: 60,
            channel: 0,
            gain: 0.0,
            filter: 0.0,
            active: false,
            key_down: false,
            pan: 0.5,
        }
    }
    fn excite(&mut self, channel: u8, note: u8, velocity: u8, rate: u32) {
        self.channel = channel;
        self.note = note;
        self.gain = f32::from(velocity) / 127.0;
        let fundamental = 440.0 * 2.0f64.powf((f64::from(note) - 69.0) / 12.0);
        // The two-point loop lowpass contributes exactly half a sample of delay.
        // Tune the fractional allpass at the fundamental, including its phase.
        let delay = (f64::from(rate) / fundamental - 0.5).max(2.0);
        let integer = delay.floor() as usize;
        let fraction = delay - integer as f64;
        let omega = std::f64::consts::TAU * fundamental / f64::from(rate);
        let tangent = (omega * 0.5).tan();
        let fractional_tangent = (omega * fraction * 0.5).tan();
        self.fractional_coefficient =
            ((tangent - fractional_tangent) / (tangent + fractional_tangent)) as f32;
        self.buffer.resize(integer, 0.0);
        self.pan = (f32::from(note) / 127.0 * 0.8 + 0.1).clamp(0.0, 1.0);
        self.cursor = 0;
        self.filter = 0.0;
        self.active = true;
        self.key_down = true;
        let length = self.buffer.len();
        let mut noise = vec![0.0; length];
        for sample in &mut noise {
            self.excitation_seed ^= self.excitation_seed << 13;
            self.excitation_seed ^= self.excitation_seed >> 7;
            self.excitation_seed ^= self.excitation_seed << 17;
            *sample = (self.excitation_seed >> 40) as f32 / 8_388_608.0 - 1.0;
        }
        let pick = (length / 5).max(1);
        for (index, sample) in self.buffer.iter_mut().enumerate() {
            *sample = noise[index] - noise[(index + length - pick) % length];
        }
        // Circular smoothing avoids an excitation discontinuity at the loop seam.
        // Softer velocities use a wider lowpass and therefore a rounder attack.
        let width = ((length as f32 * (0.06 + 0.08 * (1.0 - self.gain))) as usize).max(2);
        for _ in 0..3 {
            noise.copy_from_slice(&self.buffer);
            for (index, sample) in self.buffer.iter_mut().enumerate() {
                *sample = (0..width)
                    .map(|tap| noise[(index + tap) % length])
                    .sum::<f32>()
                    / width as f32;
            }
        }
        let mean = self.buffer.iter().sum::<f32>() / length as f32;
        let rms = (self.buffer.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / length as f32)
            .sqrt()
            .max(1e-9);
        for sample in &mut self.buffer {
            *sample = (*sample - mean) * 0.35 / rms;
        }
        self.fractional_input = self.buffer[length - 1];
        self.fractional_output = self.fractional_input;
        self.filter = self.fractional_input;
    }
    fn step(&mut self, damping: f32, sustained: bool) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let length = self.buffer.len();
        let input = self.buffer[self.cursor];
        let sample = self.fractional_coefficient * input + self.fractional_input
            - self.fractional_coefficient * self.fractional_output;
        self.fractional_input = input;
        self.fractional_output = sample;
        let coefficient = if self.key_down || sustained {
            damping
        } else {
            damping * 0.992
        };
        let feedback = (sample + self.filter) * 0.5 * coefficient;
        self.filter = sample;
        self.buffer[self.cursor] = feedback;
        self.cursor = (self.cursor + 1) % length;
        // A zero crossing cannot establish that the entire delay line is silent.
        if !self.key_down
            && !sustained
            && self.cursor == 0
            && self.buffer.iter().all(|value| value.abs() < 1e-5)
        {
            self.active = false;
        }
        let out = sample * self.gain * 0.12;
        (out * (1.0 - self.pan), out * self.pan)
    }
}

pub fn render_naive(
    events: &[Event],
    left: &mut [f32],
    right: &mut [f32],
    rate: u32,
    patch: &PatchState,
) {
    let mut voices: Vec<_> = (0..32)
        .map(|_| WaveguideVoice::new((rate / 20).max(64) as usize))
        .collect();
    let mut sustain = [false; 16];
    let mut event_index = 0;
    let damping = (0.999 - 0.03 * patch.params.resonator_brightness as f32).clamp(0.9, 0.9999);
    for frame in 0..left.len().min(right.len()) {
        while event_index < events.len()
            && (events[event_index].seconds * f64::from(rate)) as usize <= frame
        {
            match events[event_index].kind {
                Kind::On(channel, note, velocity) => {
                    if velocity > 0 {
                        let slot = voices
                            .iter()
                            .position(|voice| {
                                voice.active && voice.channel == channel && voice.note == note
                            })
                            .or_else(|| voices.iter().position(|voice| !voice.active))
                            .unwrap_or_else(|| {
                                voices
                                    .iter()
                                    .enumerate()
                                    .min_by(|(_, a), (_, b)| a.gain.total_cmp(&b.gain))
                                    .map_or(0, |(index, _)| index)
                            });
                        voices[slot].excite(channel, note, velocity, rate);
                    }
                }
                Kind::Off(channel, note) => {
                    for voice in &mut voices {
                        if voice.active && voice.channel == channel && voice.note == note {
                            voice.key_down = false;
                        }
                    }
                }
                Kind::Control(channel, 64, value) => {
                    if channel < 16 {
                        sustain[channel as usize] = value >= 64;
                    }
                }
                Kind::Control(channel, 120, _) => {
                    for voice in &mut voices {
                        if voice.channel == channel {
                            voice.active = false;
                        }
                    }
                }
                Kind::Control(channel, 123, _) => {
                    for voice in &mut voices {
                        if voice.channel == channel {
                            voice.key_down = false;
                        }
                    }
                }
                _ => {}
            }
            event_index += 1;
        }
        let (mut l, mut r) = (0.0f32, 0.0f32);
        for voice in &mut voices {
            let (vl, vr) = voice.step(damping, sustain[voice.channel as usize]);
            l += vl;
            r += vr;
        }
        left[frame] = l;
        right[frame] = r;
    }
}

fn percussion_archetype(note: u8) -> Archetype {
    if matches!(note, 49 | 51 | 52 | 53 | 55 | 57 | 59) {
        Archetype::BronzeGong
    } else {
        Archetype::SnareMembrane
    }
}
fn program_archetype(program: u8) -> Archetype {
    match program {
        40..=79 => Archetype::BowedCello,
        14 | 112..=115 | 119 => Archetype::BronzeGong,
        116..=118 => Archetype::SnareMembrane,
        _ => Archetype::ConcertPiano,
    }
}
fn route(channel: u8, note: u8, programs: &[Option<u8>; 17], any_program: bool) -> usize {
    let archetype = if channel == 9 {
        percussion_archetype(note)
    } else if !any_program {
        match channel {
            1..=3 => Archetype::BowedCello,
            _ => Archetype::ConcertPiano,
        }
    } else {
        programs[channel as usize]
            .map(program_archetype)
            .unwrap_or(Archetype::ConcertPiano)
    };
    match archetype {
        Archetype::ConcertPiano => 0,
        Archetype::BowedCello => 1,
        Archetype::BronzeGong => 2,
        Archetype::SnareMembrane => 3,
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub frame: BlockTelemetryFrame,
    pub gpu_blocks_used: u64,
    pub deadline_misses: u64,
    pub shader_timed_blocks: u64,
}

pub fn render_ensemble(
    events: &[Event],
    left: &mut [f32],
    right: &mut [f32],
    rate: u32,
    synths: &mut [AmphionSynth; 4],
) -> RenderStats {
    let any_program = events
        .iter()
        .any(|event| matches!(event.kind, Kind::Program(_, _)));
    let mut programs = [None; 17];
    let mut event_index = 0;
    let mut stats = RenderStats::default();
    let mut offset = 0;
    while offset < left.len().min(right.len()) {
        while event_index < events.len()
            && (events[event_index].seconds * f64::from(rate)) as usize <= offset
        {
            let event = &events[event_index];
            match event.kind {
                Kind::Program(channel, program) if channel < 17 => {
                    programs[channel as usize] = Some(program)
                }
                Kind::On(channel, note, _) | Kind::Off(channel, note) => {
                    let target = route(channel, note, &programs, any_program);
                    apply_event(&mut synths[target], event);
                }
                Kind::Control(channel, controller, value) => {
                    for (index, synth) in synths.iter_mut().enumerate() {
                        if (0..128)
                            .any(|note| route(channel, note, &programs, any_program) == index)
                        {
                            synth.control_change(controller, value);
                        }
                    }
                }
                Kind::Bend(channel, bend) => {
                    for (index, synth) in synths.iter_mut().enumerate() {
                        if (0..128)
                            .any(|note| route(channel, note, &programs, any_program) == index)
                        {
                            synth.set_pitch_bend(bend);
                        }
                    }
                }
                _ => {}
            }
            event_index += 1;
        }
        let mut end = (offset + 256).min(left.len()).min(right.len());
        if event_index < events.len() {
            let next = (events[event_index].seconds * f64::from(rate)) as usize;
            if next > offset {
                end = end.min(next);
            }
        }
        for synth in synths.iter_mut() {
            let mut l = vec![0.0; end - offset];
            let mut r = vec![0.0; end - offset];
            let frame = synth.process_block(&mut l, &mut r, &mut NullProbe);
            for sample in 0..l.len() {
                left[offset + sample] += l[sample];
                right[offset + sample] += r[sample];
            }
            accumulate_frame(&mut stats.frame, frame);
            stats.gpu_blocks_used += u64::from(frame.used_gpu);
            stats.deadline_misses += u64::from(frame.deadline_missed);
            stats.shader_timed_blocks += u64::from(frame.gpu_shader_ns > 0);
        }
        stats.frame.peak_output = stats.frame.peak_output.max(
            left[offset..end]
                .iter()
                .chain(&right[offset..end])
                .map(|sample| f64::from(sample.abs()))
                .fold(0.0, f64::max),
        );
        offset = end;
    }
    stats
}

fn accumulate_frame(total: &mut BlockTelemetryFrame, frame: BlockTelemetryFrame) {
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

pub fn write_wav(path: &Path, left: &[f32], right: &[f32], rate: u32) -> Result<()> {
    let frames = left.len().min(right.len());
    let data_len = frames.checked_mul(6).ok_or("WAV too large")? as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 6).to_le_bytes());
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..frames {
        for sample in [left[i], right[i]] {
            let v = (sample.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
            let b = v.to_le_bytes();
            out.extend_from_slice(&b[..3]);
        }
    }
    fs::write(path, out)?;
    Ok(())
}

pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let b = fs::read(path)?;
    if b.len() < 44 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("invalid WAV".into());
    }
    let mut pos = 12;
    let mut rate = 0;
    let mut channels = 0;
    let mut bits = 0;
    let mut format = 0;
    let mut data = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let n = u32::from_le_bytes(b[pos + 4..pos + 8].try_into()?) as usize;
        pos += 8;
        if pos + n > b.len() {
            return Err("truncated WAV chunk".into());
        }
        if id == b"fmt " {
            if n < 16 {
                return Err("truncated WAV fmt chunk".into());
            }
            format = u16::from_le_bytes(b[pos..pos + 2].try_into()?);
            channels = u16::from_le_bytes(b[pos + 2..pos + 4].try_into()?);
            rate = u32::from_le_bytes(b[pos + 4..pos + 8].try_into()?);
            bits = u16::from_le_bytes(b[pos + 14..pos + 16].try_into()?);
            if format == 0xfffe {
                if n < 40 {
                    return Err("truncated extensible WAV fmt chunk".into());
                }
                format = u16::from_le_bytes(b[pos + 24..pos + 26].try_into()?);
            }
        }
        if id == b"data" {
            data = Some(&b[pos..pos + n]);
        }
        pos += n + (n & 1);
    }
    let bytes = usize::from(bits / 8);
    if rate == 0 {
        return Err("WAV sample rate must be positive".into());
    }
    if channels == 0 || !matches!((format, bits), (1, 16 | 24 | 32) | (3, 32)) {
        return Err("WAV must be integer PCM 16, 24, or 32 bit or IEEE float 32 bit".into());
    }
    let d = data.ok_or("WAV has no data chunk")?;
    let frames = d.len() / (bytes * usize::from(channels));
    let mut mono = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut sum = 0.0;
        for ch in 0..usize::from(channels) {
            let p = (frame * usize::from(channels) + ch) * bytes;
            let val = match (format, bits) {
                (3, 32) => f32::from_le_bytes(d[p..p + 4].try_into()?),
                (1, 16) => i16::from_le_bytes([d[p], d[p + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let raw =
                        i32::from(d[p]) | i32::from(d[p + 1]) << 8 | i32::from(d[p + 2]) << 16;
                    ((raw << 8) >> 8) as f32 / 8_388_608.0
                }
                _ => i32::from_le_bytes(d[p..p + 4].try_into()?) as f32 / 2_147_483_648.0,
            };
            if !val.is_finite() {
                return Err("WAV contains non-finite PCM samples".into());
            }
            sum += val;
        }
        let sample = sum / f32::from(channels);
        if !sample.is_finite() {
            return Err("WAV channel mix is non-finite".into());
        }
        mono.push(sample);
    }
    Ok((mono, rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_wav_fixture(fmt: &[u8], samples: &[u8], name: &str) -> Result<(Vec<f32>, u32)> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        let riff_len = 20 + fmt.len() + (fmt.len() & 1) + samples.len() + (samples.len() & 1);
        wav.extend_from_slice(&(riff_len as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        wav.extend_from_slice(fmt);
        if fmt.len() & 1 != 0 {
            wav.push(0);
        }
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        wav.extend_from_slice(samples);
        if samples.len() & 1 != 0 {
            wav.push(0);
        }
        let path =
            std::env::temp_dir().join(format!("amphion-wav-{}-{name}.wav", std::process::id()));
        fs::write(&path, wav)?;
        let result = read_wav(&path);
        fs::remove_file(path)?;
        result
    }

    fn wav_format(format: u16, bits: u16, subformat: u16) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&format.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&48_000u32.to_le_bytes());
        fmt.extend_from_slice(&(48_000 * 2 * u32::from(bits / 8)).to_le_bytes());
        fmt.extend_from_slice(&(2 * (bits / 8)).to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        if format == 0xfffe {
            fmt.extend_from_slice(&22u16.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&3u32.to_le_bytes());
            fmt.extend_from_slice(&u32::from(subformat).to_le_bytes());
            fmt.extend_from_slice(&[0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
        }
        fmt
    }

    #[test]
    fn reads_extensible_pcm_and_ieee_float_wav() {
        for (format, subformat) in [(1, 1), (3, 3), (0xfffe, 1), (0xfffe, 3)] {
            let widths: &[u16] = if subformat == 1 { &[16, 24, 32] } else { &[32] };
            for &bits in widths {
                let mut samples = Vec::new();
                for value in [-1.0f32, 0.5, 0.5, 0.0] {
                    if subformat == 3 {
                        samples.extend_from_slice(&value.to_le_bytes());
                    } else {
                        let integer = (f64::from(value) * 2.0f64.powi(i32::from(bits) - 1)) as i32;
                        samples.extend_from_slice(&integer.to_le_bytes()[..usize::from(bits / 8)]);
                    }
                }
                let fmt = wav_format(format, bits, subformat);
                let (mono, rate) = decode_wav_fixture(&fmt, &samples, "supported").unwrap();
                assert_eq!(rate, 48_000);
                assert_eq!(
                    mono,
                    [-0.25, 0.25],
                    "format {format}, subformat {subformat}, bits {bits}"
                );
            }
        }
    }

    #[test]
    fn rejects_truncated_or_unsupported_wav_formats() {
        let fmt = wav_format(0xfffe, 24, 1);
        for len in [0, 15, 16, 24, 26, 39] {
            assert!(decode_wav_fixture(&fmt[..len], &[0; 12], "truncated").is_err());
        }
        for (format, bits, subformat) in [(3, 16, 3), (0xfffe, 24, 3), (0xfffe, 32, 6), (6, 32, 6)]
        {
            let fmt = wav_format(format, bits, subformat);
            assert!(decode_wav_fixture(&fmt, &[0; 12], "unsupported").is_err());
        }
    }

    #[test]
    fn rejects_zero_rate_and_non_finite_float_pcm() {
        let mut fmt = wav_format(3, 32, 3);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let samples = [value.to_le_bytes(), 0.0f32.to_le_bytes()].concat();
            assert!(decode_wav_fixture(&fmt, &samples, "non-finite").is_err());
        }
        fmt[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_wav_fixture(&fmt, &[0; 8], "zero-rate").is_err());
    }

    #[test]
    fn parses_running_status_channel_messages() {
        let track = [
            0, 0x90, 60, 100, // NoteOn with explicit status
            1, 61, 90, // running-status NoteOn
            1, 61, 0, // velocity-zero NoteOn becomes NoteOff
            1, 0xb0, 7, 100, // ControlChange with explicit status
            1, 10, 64, // running-status ControlChange
            0, 0xff, 0x2f, 0,
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MThd");
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&1u16.to_be_bytes());
        bytes.extend_from_slice(&480u16.to_be_bytes());
        bytes.extend_from_slice(b"MTrk");
        bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&track);

        let events = parse(&bytes).unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Kind::On(0, 60, 100)))
        );
        assert!(events.iter().any(|e| matches!(e.kind, Kind::On(0, 61, 90))));
        assert!(events.iter().any(|e| matches!(e.kind, Kind::Off(0, 61))));
        assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Kind::Control(0, 7, 100)))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Kind::Control(0, 10, 64)))
        );

        let fixture = "/home/lyk/gdrive/10_code/amphion/fixtures/maestro_concert_piano.mid";
        if Path::new(fixture).exists() {
            assert!(!parse_file(fixture).unwrap().is_empty());
        }
    }

    #[test]
    fn parses_format_one_tempo_changes_and_velocity_zero() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MThd");
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&1u16.to_be_bytes());
        bytes.extend_from_slice(&2u16.to_be_bytes());
        bytes.extend_from_slice(&480u16.to_be_bytes());
        let first = [
            0, 0xc0, 42, 0, 0xff, 0x51, 3, 7, 0xa1, 0x20, 0, 0x90, 60, 100, 0x83, 0x60, 0x90, 60,
            0, 0x83, 0x60, 0x90, 62, 80, 0, 0xff, 0x2f, 0,
        ];
        let second = [
            0x83, 0x60, 0xff, 0x51, 3, 3, 0xd0, 0x90, 0x83, 0x60, 0xff, 0x2f, 0,
        ];
        for track in [&first[..], &second[..]] {
            bytes.extend_from_slice(b"MTrk");
            bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
            bytes.extend_from_slice(track);
        }
        let events = parse(&bytes).unwrap();
        let note62 = events
            .iter()
            .find(|e| matches!(e.kind, Kind::On(_, 62, _)))
            .unwrap();
        assert!((note62.seconds - 0.75).abs() < 1e-9);
        assert!(events.iter().any(|e| matches!(e.kind, Kind::Off(_, 60))));
        assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, Kind::Program(0, 42)))
        );
    }
}
