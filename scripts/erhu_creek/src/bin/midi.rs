//! Control take through the native MIDI interface at the pre-motion revision.
#![forbid(unsafe_code)]
use amphion_core::instruments::{
    Instrument,
    chordophones::{Erhu, ErhuPhysicalSpec},
};
use std::{env, error::Error, fs};
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("expected events.txt output.wav preset.json".into());
    }
    let events = fs::read_to_string(&args[0])?;
    let spec = ErhuPhysicalSpec::from_preset_json(&fs::read_to_string(&args[2])?)?;
    let mut sim = Erhu::from_spec(spec, 48000.)?;
    let mut file = hound::WavWriter::create(
        &args[1],
        hound::WavSpec {
            channels: 2,
            sample_rate: 48000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    let mut pos = 0;
    let (mut l, mut r) = ([0.0_f32; 128], [0.0_f32; 128]);
    for line in events.lines() {
        let mut it = line.split_whitespace();
        let end = it.next().ok_or("missing frame")?.parse::<usize>()?;
        let ty = it.next().ok_or("missing type")?.parse::<usize>()?;
        let key = it.next().ok_or("missing key")?.parse::<u8>()?;
        let val = it.next().ok_or("missing value")?.parse::<f64>()?;
        if end < pos || end > 48000 * 600 || key > 127 || !val.is_finite() {
            return Err("invalid MIDI event".into());
        }
        while pos < end {
            let n = (end - pos).min(128);
            sim.process_block(&mut l[..n], &mut r[..n]);
            for k in 0..n {
                if !l[k].is_finite() || !r[k].is_finite() {
                    return Err("non-finite sample".into());
                }
                file.write_sample(l[k])?;
                file.write_sample(r[k])?;
            }
            pos += n;
        }
        match ty {
            0 => sim.note_on(key, val),
            1 => sim.note_off(key),
            2 => sim.set_pitch_bend(val),
            3 => sim.set_expression(val),
            4 => break,
            _ => return Err("unknown MIDI control".into()),
        }
    }
    file.finalize()?;
    println!("{}", serde_json::json!({"frames":pos}));
    Ok(())
}
