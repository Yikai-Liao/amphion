//! Standard MIDI File parsing, sample-time conversion, and WAV utilities.

use amphion_core::{AmphionSynth, PatchState};
use std::{error::Error, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Debug)]
pub enum Kind {
    On(u8, u8, u8),
    Off(u8, u8),
    Control(u8, u8, u8),
    Bend(u8, f64),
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
                p += 1;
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
        Kind::Tempo(_) => {}
    }
}

pub fn render_naive(
    events: &[Event],
    left: &mut [f32],
    right: &mut [f32],
    rate: u32,
    patch: &PatchState,
) {
    let mut delay = vec![0.0f32; (rate / 440).max(2) as usize];
    let mut cursor = 0usize;
    let mut note = 60u8;
    let mut held = false;
    let mut gain = 0.0f32;
    let mut idx = 0;
    for i in 0..left.len() {
        while idx < events.len() && (events[idx].seconds * f64::from(rate)) as usize <= i {
            match events[idx].kind {
                Kind::On(_, n, v) => {
                    note = n;
                    held = true;
                    gain = f32::from(v) / 127.0;
                    for (j, x) in delay.iter_mut().enumerate() {
                        *x = if (j + usize::from(n)) % 2 == 0 {
                            gain
                        } else {
                            -gain
                        };
                    }
                }
                Kind::Off(_, _) => held = false,
                _ => {}
            }
            idx += 1;
        }
        let period = ((f64::from(rate) / (440.0 * 2.0f64.powf((f64::from(note) - 69.0) / 12.0)))
            as usize)
            .clamp(2, delay.len());
        let a = delay[cursor];
        let b = delay[(cursor + 1) % period];
        let damping = 0.996 - 0.03 * patch.params.resonator_brightness as f32;
        let value = (a + b) * 0.5 * damping;
        delay[cursor] = value;
        cursor = (cursor + 1) % period;
        let out = if held { a * gain } else { a * 0.2 };
        left[i] = out;
        right[i] = out;
    }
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
            format = u16::from_le_bytes(b[pos..pos + 2].try_into()?);
            channels = u16::from_le_bytes(b[pos + 2..pos + 4].try_into()?);
            rate = u32::from_le_bytes(b[pos + 4..pos + 8].try_into()?);
            bits = u16::from_le_bytes(b[pos + 14..pos + 16].try_into()?);
        }
        if id == b"data" {
            data = Some(&b[pos..pos + n]);
        }
        pos += n + (n & 1);
    }
    let bytes = usize::from(bits / 8);
    if format != 1 || channels == 0 || !matches!(bits, 16 | 24 | 32) {
        return Err("WAV must be integer PCM 16, 24, or 32 bit".into());
    }
    let d = data.ok_or("WAV has no data chunk")?;
    let frames = d.len() / (bytes * usize::from(channels));
    let mut mono = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut sum = 0.0;
        for ch in 0..usize::from(channels) {
            let p = (frame * usize::from(channels) + ch) * bytes;
            let val = match bits {
                16 => i16::from_le_bytes([d[p], d[p + 1]]) as f32 / 32768.0,
                24 => {
                    let raw =
                        i32::from(d[p]) | i32::from(d[p + 1]) << 8 | i32::from(d[p + 2]) << 16;
                    ((raw << 8) >> 8) as f32 / 8_388_608.0
                }
                _ => i32::from_le_bytes(d[p..p + 4].try_into()?) as f32 / 2_147_483_648.0,
            };
            sum += val;
        }
        mono.push(sum / f32::from(channels));
    }
    Ok((mono, rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_format_one_tempo_changes_and_velocity_zero() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MThd");
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&1u16.to_be_bytes());
        bytes.extend_from_slice(&2u16.to_be_bytes());
        bytes.extend_from_slice(&480u16.to_be_bytes());
        let first = [
            0, 0xff, 0x51, 3, 7, 0xa1, 0x20, 0, 0x90, 60, 100, 0x83, 0x60, 0x90, 60, 0, 0x83, 0x60,
            0x90, 62, 80, 0, 0xff, 0x2f, 0,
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
    }
}
