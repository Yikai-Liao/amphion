//! Pure-Rust WAV audio I/O, SMF MIDI score parsing, and generic instrument rendering.
//!
//! # Information Hiding & Contract
//! - **Hides**: `hound` sample format decoding (16/24/32-bit PCM & 32-bit float),
//!   `midly` Format 0/1 tempo-map integration, sustain-pedal note-lifetime resolution,
//!   and event-splitting block scheduling across arbitrary `block_size`.
//! - **Contract**: All returned audio buffers contain strictly finite `f64` samples in
//!   normalized `[-1, 1]` scale; rendering invokes `Instrument::prepare` and `reset`.
//! - **Failure**: Returns descriptive `Err(String)` on invalid/unreadable WAV/MIDI files
//!   or non-finite PCM data.

use amphion_core::instruments::Instrument;
use midly::{
    Format, MetaMessage, MidiMessage, Smf, Timing,
    TrackEventKind::{Meta, Midi},
};
use std::fs;
use std::path::Path;

/// Stereo and downmixed mono audio buffer in `f64` precision.
#[derive(Clone, Debug)]
pub struct AudioBuffer {
    /// Left channel samples.
    pub left: Vec<f64>,
    /// Right channel samples.
    pub right: Vec<f64>,
    /// Mono average `0.5 * (left + right)` samples.
    pub mono: Vec<f64>,
    /// Sample rate in hertz.
    pub sample_rate_hz: u32,
    /// Original source channel count before mono/stereo normalization.
    pub channels_original: u16,
}

impl AudioBuffer {
    /// Constructs a dual-mono [`AudioBuffer`] from a mono sample vector.
    pub fn from_mono(mono: Vec<f64>, sample_rate_hz: u32) -> Self {
        Self {
            left: mono.clone(),
            right: mono.clone(),
            mono,
            sample_rate_hz,
            channels_original: 1,
        }
    }

    /// Constructs a stereo [`AudioBuffer`] and computes its mono downmix.
    pub fn from_stereo(left: Vec<f64>, right: Vec<f64>, sample_rate_hz: u32) -> Self {
        let len = left.len().min(right.len());
        let left = left[..len].to_vec();
        let right = right[..len].to_vec();
        let mono = left
            .iter()
            .zip(&right)
            .map(|(&l, &r)| 0.5 * (l + r))
            .collect();
        Self {
            left,
            right,
            mono,
            sample_rate_hz,
            channels_original: 2,
        }
    }

    /// Returns frame count.
    #[inline]
    pub fn len(&self) -> usize {
        self.mono.len()
    }

    /// Returns `true` when the buffer contains zero frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mono.is_empty()
    }

    /// Returns audio duration in seconds.
    #[inline]
    pub fn duration_s(&self) -> f64 {
        self.mono.len() as f64 / f64::from(self.sample_rate_hz.max(1))
    }

    /// Returns a scaled copy multiplied by `linear_gain`.
    pub fn scaled(&self, linear_gain: f64) -> Self {
        Self {
            left: self.left.iter().map(|&v| v * linear_gain).collect(),
            right: self.right.iter().map(|&v| v * linear_gain).collect(),
            mono: self.mono.iter().map(|&v| v * linear_gain).collect(),
            sample_rate_hz: self.sample_rate_hz,
            channels_original: self.channels_original,
        }
    }
}

/// Resolved note lifetime extracted from a MIDI score (respecting tempo and CC64 sustain).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreNote {
    /// Note onset time in seconds.
    pub start_s: f64,
    /// Note release time in seconds (clamped to evaluation duration).
    pub end_s: f64,
    /// MIDI note number `0..=127`.
    pub note: u8,
    /// MIDI velocity `1..=127`.
    pub velocity: u8,
    /// Zero-based MIDI channel `0..=15` (`9` = GM percussion).
    pub channel: u8,
}

/// Instrument-driving MIDI event payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MidiEventKind {
    /// Note-on event with MIDI key `0..=127` and velocity `1..=127`.
    NoteOn {
        /// MIDI key number.
        note: u8,
        /// MIDI velocity (`1..=127`).
        velocity: u8,
    },
    /// Note-off event for MIDI key `0..=127`.
    NoteOff {
        /// MIDI key number.
        note: u8,
    },
    /// Sustain pedal (CC64) normalized in `[0.0, 1.0]`.
    Pedal {
        /// Normalized pedal position.
        value: f64,
    },
    /// Sostenuto pedal (CC66) normalized in `[0.0, 1.0]`.
    SostenutoPedal {
        /// Normalized sostenuto pedal position.
        value: f64,
    },
    /// Una corda / soft pedal (CC67) normalized in `[0.0, 1.0]`.
    UnaCordaPedal {
        /// Normalized una corda pedal position.
        value: f64,
    },
    /// Expression / breath / bow pressure (CC11 or CC2) normalized in `[0.0, 1.0]`.
    Expression {
        /// Normalized expression level.
        value: f64,
    },
    /// Pitch bend offset in semitones (default `±2.0` semitone range; scaled via RPN 0,0).
    PitchBend {
        /// Semitone offset.
        semitones: f64,
    },
    /// All-sound-off (CC120): immediately clears all dynamic instrument state (`reset()`).
    AllSoundOff,
    /// All-notes-off (CC123): releases held notes on the event channel.
    AllNotesOff,
}

/// Time-stamped MIDI event in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MidiEvent {
    /// Event timestamp in seconds from start of score.
    pub seconds: f64,
    /// Zero-based MIDI channel `0..=15`.
    pub channel: u8,
    /// Decoded event payload.
    pub kind: MidiEventKind,
}

/// Converts a 12-TET MIDI note number to frequency in hertz (`A4 = 69 -> 440 Hz`).
#[inline]
pub fn midi_to_hz(note: u8) -> f64 {
    440.0 * 2.0_f64.powf((f64::from(note) - 69.0) / 12.0)
}

/// Loads a mono or multi-channel WAV file (16/24/32-bit int or 32-bit float) into [`AudioBuffer`].
pub fn load_wav(path: &Path) -> Result<AudioBuffer, String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| format!("failed to open WAV '{}': {e}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate == 0 || spec.channels == 0 {
        return Err(format!("invalid WAV header in '{}'", path.display()));
    }
    let raw: Vec<f64> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|r| r.map(f64::from))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("WAV float decode error: {e}"))?,
        (hound::SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = 1.0 / (1_u64 << (bits - 1)) as f64;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| f64::from(v) * scale))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("WAV int decode error: {e}"))?
        }
        _ => {
            return Err(format!(
                "unsupported WAV format ({:?}, {}-bit) in '{}'",
                spec.sample_format,
                spec.bits_per_sample,
                path.display()
            ));
        }
    };
    if raw.is_empty() {
        return Err(format!("empty WAV file '{}'", path.display()));
    }
    if !raw.iter().all(|v| v.is_finite()) {
        return Err(format!("non-finite PCM samples in '{}'", path.display()));
    }
    let ch = usize::from(spec.channels);
    let frames = raw.len() / ch;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    let mut mono = Vec::with_capacity(frames);
    for frame in raw.chunks_exact(ch) {
        let l = frame[0];
        let r = if ch >= 2 { frame[1] } else { frame[0] };
        let m = frame.iter().sum::<f64>() / ch as f64;
        left.push(l);
        right.push(r);
        mono.push(m);
    }
    Ok(AudioBuffer {
        left,
        right,
        mono,
        sample_rate_hz: spec.sample_rate,
        channels_original: spec.channels,
    })
}

/// Writes stereo `f32` slices as a 24-bit PCM WAV file.
pub fn write_wav_f32(
    path: &Path,
    left: &[f32],
    right: &[f32],
    sample_rate_hz: u32,
) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: sample_rate_hz,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| format!("failed to create WAV '{}': {e}", path.display()))?;
    for (&l, &r) in left.iter().zip(right) {
        for s in [l, r] {
            let quantized = (s.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
            writer
                .write_sample(quantized)
                .map_err(|e| format!("WAV write error: {e}"))?;
        }
    }
    writer
        .finalize()
        .map_err(|e| format!("WAV finalize error: {e}"))
}

/// Parses Format 0 or 1 SMF MIDI bytes into time-ordered [`MidiEvent`]s.
pub fn parse_midi_events_bytes(data: &[u8]) -> Result<Vec<MidiEvent>, String> {
    let smf = Smf::parse(data).map_err(|e| format!("MIDI parse error: {e}"))?;
    let Timing::Metrical(ppq) = smf.header.timing else {
        return Err("only metrical PPQ MIDI timing is supported".into());
    };
    if ppq.as_int() == 0 || smf.header.format == Format::Sequential {
        return Err("only Format 0 and 1 MIDI files with positive PPQ are supported".into());
    }
    let mut timed = Vec::new();
    for track in smf.tracks {
        let mut tick = 0_u64;
        for ev in track {
            tick += u64::from(ev.delta.as_int());
            if matches!(ev.kind, Meta(MetaMessage::Tempo(_)) | Midi { .. }) {
                timed.push((tick, ev.kind));
            }
        }
    }
    timed.sort_by_key(|(tick, _)| *tick);
    let mut prev_tick = 0_u64;
    let mut seconds = 0.0_f64;
    let mut tempo_us = 500_000_u32;
    let mut rpn_msb = [127_u8; 16];
    let mut rpn_lsb = [127_u8; 16];
    let mut bend_semi_msb = [2_u8; 16];
    let mut bend_semi_lsb = [0_u8; 16];
    let mut bend_range_semi = [2.0_f64; 16];
    let mut events = Vec::new();
    for (tick, kind) in timed {
        seconds +=
            (tick - prev_tick) as f64 * f64::from(tempo_us) / 1_000_000.0 / f64::from(ppq.as_int());
        prev_tick = tick;
        match kind {
            Meta(MetaMessage::Tempo(t)) if t.as_int() > 0 => tempo_us = t.as_int(),
            Midi { channel, message } => {
                let ch_u8 = channel.as_int();
                let ch = usize::from(ch_u8.min(15));
                if let MidiMessage::Controller { controller, value } = message {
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
                if let Some(ev_kind) = decode_midi_message(message, bend_range_semi[ch]) {
                    events.push(MidiEvent {
                        seconds,
                        channel: ch_u8,
                        kind: ev_kind,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(events)
}

fn decode_midi_message(msg: MidiMessage, bend_range_semi: f64) -> Option<MidiEventKind> {
    match msg {
        MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => Some(MidiEventKind::NoteOn {
            note: key.as_int(),
            velocity: vel.as_int(),
        }),
        MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
            Some(MidiEventKind::NoteOff { note: key.as_int() })
        }
        MidiMessage::Controller { controller, value } => match controller.as_int() {
            64 => Some(MidiEventKind::Pedal {
                value: f64::from(value.as_int()) / 127.0,
            }),
            66 => Some(MidiEventKind::SostenutoPedal {
                value: f64::from(value.as_int()) / 127.0,
            }),
            67 => Some(MidiEventKind::UnaCordaPedal {
                value: f64::from(value.as_int()) / 127.0,
            }),
            2 | 11 => Some(MidiEventKind::Expression {
                value: f64::from(value.as_int()) / 127.0,
            }),
            120 => Some(MidiEventKind::AllSoundOff),
            123 => Some(MidiEventKind::AllNotesOff),
            _ => None,
        },
        MidiMessage::PitchBend { bend } => Some(MidiEventKind::PitchBend {
            semitones: bend.as_f64() * bend_range_semi,
        }),
        _ => None,
    }
}

/// Parses a `.mid` file on disk into time-ordered [`MidiEvent`]s.
pub fn parse_midi_events(path: &Path) -> Result<Vec<MidiEvent>, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read MIDI '{}': {e}", path.display()))?;
    parse_midi_events_bytes(&bytes)
}

/// Resolves note lifetimes from [`MidiEvent`]s, honoring CC64 sustain, CC66 sostenuto, and CC120/123.
pub fn extract_score_notes(events: &[MidiEvent], duration_s: f64) -> Vec<ScoreNote> {
    let mut notes: Vec<ScoreNote> = Vec::new();
    let mut held: Vec<bool> = Vec::new();
    let mut sostenuto_captured: Vec<bool> = Vec::new();
    let mut pedal = [false; 16];
    let mut sostenuto = [false; 16];

    for ev in events {
        let ch = usize::from(ev.channel.min(15));
        match ev.kind {
            MidiEventKind::NoteOn { note, velocity } => {
                for prev in &mut notes {
                    if prev.channel == ev.channel && prev.note == note && prev.end_s.is_infinite() {
                        prev.end_s = ev.seconds;
                    }
                }
                notes.push(ScoreNote {
                    start_s: ev.seconds,
                    end_s: f64::INFINITY,
                    note,
                    velocity,
                    channel: ev.channel,
                });
                held.push(true);
                sostenuto_captured.push(false);
            }
            MidiEventKind::NoteOff { note } => {
                for (idx, prev) in notes.iter_mut().enumerate() {
                    if prev.channel == ev.channel && prev.note == note && prev.end_s.is_infinite() {
                        held[idx] = false;
                        if !pedal[ch] && !sostenuto_captured[idx] {
                            prev.end_s = ev.seconds;
                        }
                    }
                }
            }
            MidiEventKind::Pedal { value } => {
                pedal[ch] = value >= 0.5;
                if !pedal[ch] {
                    for (idx, prev) in notes.iter_mut().enumerate() {
                        if prev.channel == ev.channel
                            && !held[idx]
                            && !sostenuto_captured[idx]
                            && prev.end_s.is_infinite()
                        {
                            prev.end_s = ev.seconds;
                        }
                    }
                }
            }
            MidiEventKind::SostenutoPedal { value } => {
                let next = value >= 0.5;
                if !sostenuto[ch] && next {
                    for (idx, prev) in notes.iter().enumerate() {
                        if prev.channel == ev.channel && held[idx] && prev.end_s.is_infinite() {
                            sostenuto_captured[idx] = true;
                        }
                    }
                } else if sostenuto[ch] && !next {
                    for (idx, prev) in notes.iter_mut().enumerate() {
                        if prev.channel == ev.channel {
                            sostenuto_captured[idx] = false;
                            if !held[idx] && !pedal[ch] && prev.end_s.is_infinite() {
                                prev.end_s = ev.seconds;
                            }
                        }
                    }
                }
                sostenuto[ch] = next;
            }
            MidiEventKind::AllSoundOff => {
                pedal[ch] = false;
                sostenuto[ch] = false;
                for (idx, prev) in notes.iter_mut().enumerate() {
                    if prev.channel == ev.channel && prev.end_s.is_infinite() {
                        prev.end_s = ev.seconds;
                        held[idx] = false;
                        sostenuto_captured[idx] = false;
                    }
                }
            }
            MidiEventKind::AllNotesOff => {
                for (idx, prev) in notes.iter_mut().enumerate() {
                    if prev.channel == ev.channel && prev.end_s.is_infinite() {
                        prev.end_s = ev.seconds;
                        held[idx] = false;
                        sostenuto_captured[idx] = false;
                    }
                }
            }
            MidiEventKind::UnaCordaPedal { .. }
            | MidiEventKind::Expression { .. }
            | MidiEventKind::PitchBend { .. } => {}
        }
    }
    for n in &mut notes {
        n.end_s = n.end_s.min(duration_s);
    }
    notes
}

/// Parses a `.mid` file directly into resolved [`ScoreNote`] lifetimes.
pub fn parse_midi_notes(path: &Path, duration_s: f64) -> Result<Vec<ScoreNote>, String> {
    let events = parse_midi_events(path)?;
    Ok(extract_score_notes(&events, duration_s))
}

/// Renders `events` through any [`Instrument`] with sample-accurate event splitting.
pub fn render_instrument_events(
    inst: &mut dyn Instrument,
    events: &[MidiEvent],
    sample_rate_hz: u32,
    total_frames: usize,
    block_size: usize,
) -> Result<AudioBuffer, String> {
    let blk = block_size.max(1);
    inst.prepare(f64::from(sample_rate_hz), blk)
        .map_err(str::to_string)?;
    inst.reset();

    let mut left = vec![0.0_f64; total_frames];
    let mut right = vec![0.0_f64; total_frames];
    let mut tmp_l = vec![0.0_f32; blk];
    let mut tmp_r = vec![0.0_f32; blk];
    let mut ev_idx = 0_usize;
    let mut offset = 0_usize;
    let sr_f = f64::from(sample_rate_hz);

    while offset < total_frames {
        while ev_idx < events.len() && ((events[ev_idx].seconds * sr_f).round() as usize) <= offset
        {
            dispatch_midi_event(inst, events[ev_idx]);
            ev_idx += 1;
        }
        let next_ev = events
            .get(ev_idx)
            .map_or(total_frames, |e| (e.seconds * sr_f).round() as usize);
        let end = (offset + blk)
            .min(total_frames)
            .min(next_ev.max(offset + 1));
        let n = end - offset;
        tmp_l[..n].fill(0.0);
        tmp_r[..n].fill(0.0);
        inst.process_block(&mut tmp_l[..n], &mut tmp_r[..n]);
        for i in 0..n {
            left[offset + i] = f64::from(tmp_l[i]);
            right[offset + i] = f64::from(tmp_r[i]);
        }
        offset = end;
    }

    Ok(AudioBuffer::from_stereo(left, right, sample_rate_hz))
}

/// Dispatches a single [`MidiEvent`] to an [`Instrument`], preserving per-channel MPE routing
/// and distinguishing CC120 (`AllSoundOff -> reset()`) from CC123 (`AllNotesOff`).
pub fn dispatch_midi_event(inst: &mut dyn Instrument, ev: MidiEvent) {
    match ev.kind {
        MidiEventKind::NoteOn { note, velocity } => {
            inst.note_on_channel(ev.channel, note, f64::from(velocity) / 127.0);
        }
        MidiEventKind::NoteOff { note } => inst.note_off_channel(ev.channel, note),
        MidiEventKind::Pedal { value } => inst.set_pedal(value),
        MidiEventKind::SostenutoPedal { value } => inst.set_sostenuto(value),
        MidiEventKind::UnaCordaPedal { value } => inst.set_una_corda(value),
        MidiEventKind::Expression { value } => inst.set_expression(value),
        MidiEventKind::PitchBend { semitones } => {
            inst.set_channel_pitch_bend(ev.channel, semitones);
        }
        MidiEventKind::AllSoundOff => inst.reset(),
        MidiEventKind::AllNotesOff => {
            for note in 0..128_u8 {
                inst.note_off_channel(ev.channel, note);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_smf_format0(msgs: &[(u8, u8, u8)]) -> Vec<u8> {
        let mut trk = Vec::new();
        for &(status, d1, d2) in msgs {
            trk.push(0x00); // delta = 0
            trk.extend_from_slice(&[status, d1, d2]);
        }
        trk.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]); // End of track
        let mut out = Vec::with_capacity(22 + trk.len());
        out.extend_from_slice(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xE0");
        out.extend_from_slice(b"MTrk");
        out.extend_from_slice(&(trk.len() as u32).to_be_bytes());
        out.extend_from_slice(&trk);
        out
    }

    #[test]
    fn rpn_0_0_pitch_bend_sensitivity_and_real_guzheng_score() {
        let bytes = build_smf_format0(&[
            // Default ±2.0 on ch 0 before any RPN (full up = 0x7F,0x7F; full down = 0x00,0x00).
            (0xE0, 0x7F, 0x7F),
            (0xE0, 0x00, 0x00),
            // Set RPN 0,0 on ch 0 to 6 semitones (CC6=6, CC38=0), then test ch 0 & ch 1.
            (0xB0, 101, 0),
            (0xB0, 100, 0),
            (0xB0, 6, 6),
            (0xB0, 38, 0),
            (0xE0, 0x7F, 0x7F),
            (0xE0, 0x00, 0x00),
            (0xE1, 0x7F, 0x7F),
            // Add fractional cents on ch 0 (CC38=50 -> ±6.5 st).
            (0xB0, 38, 50),
            (0xE0, 0x7F, 0x7F),
            // Reset ch 0 RPN to null (127, 127); subsequent CC6 must be ignored.
            (0xB0, 101, 127),
            (0xB0, 100, 127),
            (0xB0, 6, 12),
            (0xE0, 0x7F, 0x7F),
        ]);
        let evs = parse_midi_events_bytes(&bytes).expect("parse synthetic RPN SMF");
        let bends: Vec<(u8, f64)> = evs
            .into_iter()
            .filter_map(|e| match e.kind {
                MidiEventKind::PitchBend { semitones } => Some((e.channel, semitones)),
                _ => None,
            })
            .collect();
        assert_eq!(bends.len(), 7);
        let full_pos = 8191.0 / 8192.0;
        assert!((bends[0].1 - 2.0 * full_pos).abs() < 1e-6);
        assert!((bends[1].1 + 2.0).abs() < 1e-6);
        assert!((bends[2].1 - 6.0 * full_pos).abs() < 1e-6 && bends[2].0 == 0);
        assert!((bends[3].1 + 6.0).abs() < 1e-6 && bends[3].0 == 0);
        assert!((bends[4].1 - 2.0 * full_pos).abs() < 1e-6 && bends[4].0 == 1);
        assert!((bends[5].1 - 6.5 * full_pos).abs() < 1e-6 && bends[5].0 == 0);
        assert!((bends[6].1 - 6.5 * full_pos).abs() < 1e-6 && bends[6].0 == 0);

        let score_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/chordophones/guzheng/pieces/02_shanglou_press_slide/score.mid");
        let score_evs = parse_midi_events(&score_path).expect("parse 02_shanglou_press_slide");
        let max_abs_bend = score_evs
            .into_iter()
            .filter_map(|e| match e.kind {
                MidiEventKind::PitchBend { semitones } => Some(semitones.abs()),
                _ => None,
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_abs_bend > 2.5 && max_abs_bend <= 6.01,
            "expected ±6st RPN-scaled bends in 02_shanglou_press_slide, got max |bend|={max_abs_bend:.4} st"
        );
    }

    #[test]
    fn cc_parity_and_per_channel_mpe_dispatch() {
        use amphion_core::MacroParams;
        use amphion_core::instruments::BodyGpuSpec;
        use amphion_core::phs::{EnergyLedger, PrimitiveUsageCounters};

        #[derive(Default)]
        struct RecordingInstrument {
            log: Vec<String>,
        }
        impl Instrument for RecordingInstrument {
            fn prepare(&mut self, _: f64, _: usize) -> Result<(), &'static str> {
                Ok(())
            }
            fn reset(&mut self) {
                self.log.push("reset".into());
            }
            fn note_on(&mut self, note: u8, velocity: f64) {
                self.log.push(format!("on:{note}:{velocity:.2}"));
            }
            fn note_on_channel(&mut self, ch: u8, note: u8, velocity: f64) {
                self.log.push(format!("on_ch{ch}:{note}:{velocity:.2}"));
            }
            fn note_off(&mut self, note: u8) {
                self.log.push(format!("off:{note}"));
            }
            fn note_off_channel(&mut self, ch: u8, note: u8) {
                self.log.push(format!("off_ch{ch}:{note}"));
            }
            fn set_pedal(&mut self, pedal: f64) {
                self.log.push(format!("cc64:{pedal:.2}"));
            }
            fn set_sostenuto(&mut self, value: f64) {
                self.log.push(format!("cc66:{value:.2}"));
            }
            fn set_una_corda(&mut self, value: f64) {
                self.log.push(format!("cc67:{value:.2}"));
            }
            fn set_pitch_bend(&mut self, semitones: f64) {
                self.log.push(format!("pb:{semitones:.2}"));
            }
            fn set_channel_pitch_bend(&mut self, ch: u8, semitones: f64) {
                self.log.push(format!("pb_ch{ch}:{semitones:.2}"));
            }
            fn set_expression(&mut self, value: f64) {
                self.log.push(format!("expr:{value:.2}"));
            }
            fn set_macros(&mut self, _: &MacroParams) {}
            fn process_block(&mut self, _: &mut [f32], _: &mut [f32]) {}
            fn set_lossless_audit(&mut self, _: bool) {}
            fn energy_ledger(&self) -> EnergyLedger {
                EnergyLedger::default()
            }
            fn primitive_usage(&self) -> PrimitiveUsageCounters {
                PrimitiveUsageCounters::default()
            }
            fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
                None
            }
        }

        let bytes = build_smf_format0(&[
            (0x92, 60, 127),
            (0xE2, 0x7F, 0x7F),
            (0xB3, 2, 64),
            (0xB3, 11, 127),
            (0xB0, 64, 127),
            (0xB0, 66, 127),
            (0xB0, 67, 64),
            (0xB4, 120, 0),
            (0xB5, 123, 0),
            (0x82, 60, 0),
        ]);
        let evs = parse_midi_events_bytes(&bytes).expect("parse CC/MPE SMF");
        assert_eq!(evs.len(), 10);
        let mut rec = RecordingInstrument::default();
        for ev in &evs {
            dispatch_midi_event(&mut rec, *ev);
        }
        assert_eq!(rec.log[0], "on_ch2:60:1.00");
        assert!(rec.log[1].starts_with("pb_ch2:2.00"));
        assert_eq!(rec.log[2], "expr:0.50");
        assert_eq!(rec.log[3], "expr:1.00");
        assert_eq!(rec.log[4], "cc64:1.00");
        assert_eq!(rec.log[5], "cc66:1.00");
        assert_eq!(rec.log[6], "cc67:0.50");
        assert_eq!(rec.log[7], "reset");
        assert_eq!(rec.log[8], "off_ch5:0");
        assert_eq!(rec.log[8 + 127], "off_ch5:127");
        assert_eq!(rec.log[8 + 128], "off_ch2:60");
        assert_eq!(rec.log.len(), 8 + 128 + 1);

        // Verify CC66 sostenuto holds only notes that were down when pressed, and CC120 ends open notes.
        let life_evs = vec![
            MidiEvent {
                seconds: 0.0,
                channel: 1,
                kind: MidiEventKind::NoteOn {
                    note: 60,
                    velocity: 100,
                },
            },
            MidiEvent {
                seconds: 0.1,
                channel: 1,
                kind: MidiEventKind::SostenutoPedal { value: 1.0 },
            },
            MidiEvent {
                seconds: 0.2,
                channel: 1,
                kind: MidiEventKind::NoteOn {
                    note: 64,
                    velocity: 100,
                },
            },
            MidiEvent {
                seconds: 0.3,
                channel: 1,
                kind: MidiEventKind::NoteOff { note: 60 },
            },
            MidiEvent {
                seconds: 0.3,
                channel: 1,
                kind: MidiEventKind::NoteOff { note: 64 },
            },
            MidiEvent {
                seconds: 0.8,
                channel: 1,
                kind: MidiEventKind::SostenutoPedal { value: 0.0 },
            },
            MidiEvent {
                seconds: 1.0,
                channel: 1,
                kind: MidiEventKind::NoteOn {
                    note: 67,
                    velocity: 100,
                },
            },
            MidiEvent {
                seconds: 1.2,
                channel: 1,
                kind: MidiEventKind::AllSoundOff,
            },
        ];
        let notes = extract_score_notes(&life_evs, 2.0);
        assert_eq!(notes.len(), 3);
        assert!((notes[0].end_s - 0.8).abs() < 1e-9);
        assert!((notes[1].end_s - 0.3).abs() < 1e-9);
        assert!((notes[2].end_s - 1.2).abs() < 1e-9);
    }
}
