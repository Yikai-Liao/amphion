//! 1 kHz physical control trace to native 48 kHz floating-point WAV. No audio processing.
#![forbid(unsafe_code)]
use amphion_core::{
    MacroParams,
    instruments::{
        Instrument,
        chordophones::{Erhu, ErhuPhysicalSpec, erhu::ErhuMotion},
    },
};
use std::{
    env,
    error::Error,
    fs,
    io::{BufWriter, Write},
    time::Instant,
};
type Row = [f64; 8];

fn decode(p: &[u8]) -> Row {
    core::array::from_fn(|i| f64::from_le_bytes(p[i * 8..i * 8 + 8].try_into().unwrap()))
}

fn between(a: &Row, b: &Row, t: f64) -> ErhuMotion {
    let at = |i: usize| a[i] + (b[i] - a[i]) * t;
    // Retain discrete finger changes. Interpolate continuous rolls/slides and the bow.
    let string = |i: usize| {
        if (a[i] / b[i] - 1.0).abs() > 0.013 {
            a[i]
        } else {
            at(i)
        }
    };
    ErhuMotion {
        velocity_m_s: at(0),
        load_n: at(1),
        contact_m: at(2),
        speaking_m: [string(3), string(4)],
        tension_n: [at(5), at(6)],
        damp: a[7] > 0.5 && b[7] > 0.5,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 4 {
        return Err(
            "motion.f64 output.wav preset.json|default [room=0] [duration=all] [start=0]".into(),
        );
    }
    let bytes = fs::read(&args[1])?;
    if bytes.len() < 128 || bytes.len() % 64 != 0 {
        return Err("invalid trace length".into());
    }
    let mut spec = if args[3] == "default" {
        ErhuPhysicalSpec::default()
    } else {
        ErhuPhysicalSpec::from_preset_json(&fs::read_to_string(&args[3])?)?
    };
    if let Ok(value) = env::var("ERHU_WALL") {
        spec.panel_thickness_m = value.parse()?;
    }
    if let Ok(value) = env::var("ERHU_FOOT") {
        let v: Vec<f64> = value
            .split(',')
            .map(|a| a.parse::<f64>())
            .collect::<Result<_, _>>()?;
        spec.bridge_dimensions_m = Some(v.try_into().map_err(|_| "expected radius,height,base")?);
    }
    if let Ok(value) = env::var("ERHU_FELT") {
        let v: Vec<f64> = value
            .split(',')
            .map(|a| a.parse::<f64>())
            .collect::<Result<_, _>>()?;
        spec.felt_layout = Some(
            v.try_into()
                .map_err(|_| "expected width,length,gap,density,modulus")?,
        );
    }
    if let Ok(value) = env::var("ERHU_STOP") {
        let v: Vec<f64> = value
            .split(',')
            .map(|x| x.parse::<f64>())
            .collect::<Result<_, _>>()?;
        spec.stop_contact = Some(
            v.try_into()
                .map_err(|_| "expected mass,resistance,stiffness")?,
        );
    }
    let mut sim = Erhu::from_spec(spec, 48000.)?;
    let room: f64 = args.get(4).map_or(Ok(0.0), |x| x.parse())?;
    let total = bytes.len() / 64 - 1;
    let len = args
        .get(5)
        .map_or(Ok(total as f64 / 1000.0), |x| x.parse::<f64>())?;
    let start = args.get(6).map_or(Ok(0.0), |x| x.parse::<f64>())?;
    if !(0.0..=1.0).contains(&room)
        || !start.is_finite()
        || !len.is_finite()
        || start < 0.
        || len <= 0.
        || start >= total as f64 / 1000.
    {
        return Err("out of bounds".into());
    }
    let i0 = (1000.0 * start).round() as usize;
    let end = i0
        .saturating_add((len * 1000.0).round() as usize)
        .min(total);
    if end <= i0 {
        return Err("empty time range".into());
    }
    sim.set_macros(&MacroParams {
        room_mix: room,
        ..Default::default()
    });
    let mut file = hound::WavWriter::create(
        &args[2],
        hound::WavSpec {
            channels: 2,
            sample_rate: 48000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    if let Ok(opt) = env::var("ERHU_FROG") {
        let mut position = opt.parse::<f64>()?;
        // Preserve the written bow position even for a test starting mid-phrase.
        for i in 0..i0 {
            position += 0.001 * f64::from_le_bytes(bytes[i * 64..i * 64 + 8].try_into()?);
        }
        sim.set_bow_start(Some(position))?;
    }
    if let Ok(opt) = env::var("ERHU_ANGLE") {
        let range = env::var("ERHU_RANGE").unwrap_or_else(|_| "0.45".into());
        let height = env::var("ERHU_HEIGHT").unwrap_or_else(|_| "0.075".into());
        sim.set_receiver_position(opt.parse()?, range.parse()?, height.parse()?)?;
    }
    if let Ok(opt) = env::var("ERHU_SHEAR") {
        sim.set_axial_transfer(opt.parse()?)?;
    }
    if let Ok(opt) = env::var("ERHU_HAIR") {
        let (n, depth) = opt
            .split_once(',')
            .ok_or("expected hair count and rosin depth")?;
        sim.set_hair(n.parse()?, depth.parse()?)?;
    }
    if let Some(filename) = env::var_os("ERHU_RAD") {
        let p = serde_json::from_str(&fs::read_to_string(filename)?)?;
        sim.apply_radiation_preset(&p)?;
    }
    let mut probe = if let Some(prefix) = env::var_os("ERHU_CAPTURE") {
        let pref = std::path::Path::new(&prefix);
        let ob = sim.observation();
        let desc = serde_json::json!({"frequencies":ob.frequencies_hz, "front":ob.front_taps,
            "delay":ob.rear_delay, "rear":ob.rear_coeff, "fs":ob.rate_hz, "gain":ob.pascal_gain});
        fs::write(pref.with_extension("json"), serde_json::to_vec(&desc)?)?;
        Some(BufWriter::new(fs::File::create(
            pref.with_extension("f64"),
        )?))
    } else {
        None
    };
    let mut a = decode(&bytes[64 * i0..]);
    let (mut l, mut r) = ([0_f32; 48], [0_f32; 48]);
    let clock = Instant::now();
    let (mut peak, mut max_balance, mut work, mut diss) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    if let Ok(value) = env::var("ERHU_PLUCK") {
        let mut items = value.split(',');
        let side: usize = items.next().ok_or("string")?.parse()?;
        let x: f64 = items.next().ok_or("fraction")?.parse()?;
        let e: f64 = items.next().ok_or("energy")?.parse()?;
        if items.next().is_some() {
            return Err("too many pluck arguments".into());
        }
        sim.start_pluck(between(&a, &a, 0.), side, x, e)?;
    }
    let mut energy = sim.energy_ledger().total_j();
    for t in i0..end {
        let b = decode(&bytes[(t + 1) * 64..]);
        let block: [ErhuMotion; 48] = core::array::from_fn(|k| between(&a, &b, k as f64 / 48.));
        // Capture mode intentionally uses 48 single-sample API calls. The
        // ledger describes one call only. Sum all their work and heat.
        let (mut block_work, mut block_heat) = (0.0, 0.0);
        if let Some(log) = &mut probe {
            for k in 0..48 {
                sim.process_motion(&block[k..k + 1], &mut l[k..k + 1], &mut r[k..k + 1])?;
                let single = sim.energy_ledger();
                block_work += single.external_work_j;
                block_heat += single.dissipated_j;
                let obs = sim.observation();
                for v in obs.velocities.iter().chain(std::iter::once(&obs.rear_flow)) {
                    log.write_all(&v.to_le_bytes())?;
                }
            }
        } else if let Err(msg) = sim.process_motion(&block, &mut l, &mut r) {
            return Err(format!("{msg} at ms {t} {a:?}").into());
        }
        let ledger = sim.energy_ledger();
        if probe.is_none() {
            block_work = ledger.external_work_j;
            block_heat = ledger.dissipated_j;
        }
        let next = ledger.total_j();
        let balance = next - energy + block_heat - block_work;
        if !balance.is_finite() || block_heat < -1e-15 || balance.abs() > 1.0e-10 {
            return Err(format!("invalid ledger {t}").into());
        }
        max_balance = max_balance.max(balance.abs());
        work += block_work;
        diss += block_heat;
        energy = next;
        for k in 0..48 {
            if !l[k].is_finite() || !r[k].is_finite() {
                return Err(format!("nonfinite sample {t}").into());
            }
            file.write_sample(l[k])?;
            file.write_sample(r[k])?;
            peak = peak.max(l[k].abs().max(r[k].abs()) as f64);
        }
        a = b;
    }
    if let Some(log) = &mut probe {
        log.flush()?;
    }
    file.finalize()?;
    println!(
        "{}",
        serde_json::json!({"frames":(end-i0)*48,"elapsed_s":clock.elapsed().as_secs_f64(),
        "rtf":clock.elapsed().as_secs_f64()*1000./(end-i0) as f64,"peak":peak,
        "max_balance_error_j":max_balance, "energy_j":energy,"dissipation_j":diss,"bow_work_j":work,"fdn_steps":sim.primitive_usage().fdn_steps})
    );
    Ok(())
}
