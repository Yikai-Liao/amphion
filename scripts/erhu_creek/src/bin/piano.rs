//! Optional Creek accompaniment. Build against the recorded ConcertPiano revision.
//! Events are [sample_index, kind, key_or_controller, value] on MIDI channel 2.
#![forbid(unsafe_code)]
use amphion_core::{
    MacroParams,
    instruments::{Instrument, keyboard::ConcertPiano},
};
use std::{env, error::Error, fs};

const SR: usize = 48000;
const BLOCK: usize = 128;
const STYLE: f64 = 0.78;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let src = args.next().ok_or("expected events.json")?;
    let dst = args.next().ok_or("expected output.wav")?;
    let events: Vec<(usize, u8, u8, u8)> = serde_json::from_slice(&fs::read(src)?)?;
    let last = events.last().ok_or("empty piano score")?.0;
    if last > SR * 600 || events.windows(2).any(|e| e[1].0 < e[0].0) {
        return Err("invalid piano timeline".into());
    }
    let (touch, pressure) = (0.43, 0.43);
    let mut piano = ConcertPiano::new(SR as f64)?;
    piano.set_macros(&MacroParams {
        exciter_hardness: 0.50 - 0.094 * STYLE + 0.39 * (touch - 0.50),
        exciter_friction: 0.5 + 0.036 * STYLE,
        resonator_decay_time: 0.5 + 0.041 * STYLE,
        body_coupling: 0.5 + 0.084 * STYLE + 0.28 * (pressure - 0.5),
        ..MacroParams::default()
    });
    let frames = last + 2 * SR;
    let mut track = Vec::with_capacity(frames * 2);
    let (mut l, mut r) = ([0_f32; BLOCK], [0_f32; BLOCK]);
    let mut pos = 0;
    let mut peak = 0_f32;
    let mut notes = 0;
    for &(at, kind, key, value) in events.iter().chain(std::iter::once(&(frames, 3, 0, 0))) {
        while pos < at {
            let n = (at - pos).min(BLOCK);
            piano.process_block(&mut l[..n], &mut r[..n]);
            for i in 0..n {
                if !l[i].is_finite() || !r[i].is_finite() {
                    return Err("non-finite piano output".into());
                }
                peak = peak.max(l[i].abs()).max(r[i].abs());
                track.extend_from_slice(&[l[i], r[i]]);
            }
            pos += n;
        }
        if key > 127 || value > 127 {
            return Err("invalid MIDI value".into());
        }
        let x = f64::from(value) / 127.0;
        match (kind, key) {
            (0, k) => piano.note_off(k),
            (1, k) => {
                let played = x + 0.96 * STYLE * x * (1. - x) * (x - 0.613);
                piano.note_on(k, played);
                notes += 1;
            }
            (2, 64) => piano.set_pedal(x),
            (3, _) if at == frames => (),
            _ => return Err("unexpected piano event".into()),
        }
    }
    if peak < 1e-9 {
        return Err("silent piano".into());
    }
    let gain = 0.83 / peak;
    let mut file = hound::WavWriter::create(
        dst,
        hound::WavSpec {
            channels: 2,
            sample_rate: SR as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for x in track {
        file.write_sample(x * gain)?;
    }
    file.finalize()?;
    println!(
        "{}",
        serde_json::json!({"frames":frames, "notes":notes, "pre_gain_peak":peak,"constant_gain":gain})
    );
    Ok(())
}
