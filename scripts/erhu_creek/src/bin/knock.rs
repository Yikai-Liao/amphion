//! Offline diagnostic for a bare soundbox, inspired by Chen, Cai & Zheng (1991).
//! Stripped of strings, bridge, felt and bow. Small-signal limit of the skin, panels,
//! 12 mm front cell and remaining 120 mm bore. No receiver or note-specific fit.
#![forbid(unsafe_code)]
use amphion_core::{
    instruments::chordophones::{Erhu, ErhuPhysicalSpec, erhu::geometry::*},
    phs::{LossyBore1D, PassiveSubsystem},
};
use serde_json::json;
use std::{
    error::Error,
    f64::consts::PI,
    fs,
    io::{BufWriter, Write},
    path::Path,
};
const SR: f64 = 96_000.;
const STEP: f64 = 1. / SR;
const H: f64 = 0.5 * STEP;
const IMPULSE: f64 = 1e-6;

fn knock(
    spec: &ErhuPhysicalSpec,
    folder: &Path,
    label: &str,
    straight: bool,
    force: f64,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let mut body = build_python_skin(spec, SR)?;
    // Keep the linear tangent at rest. No nonlinear stretch at infinitesimal amplitude.
    body.bank.nonlinear = None;
    let mut air = build_helmholtz_cavity(spec);
    let mut tube = build_cavity_tube(spec, SR)?;
    if straight {
        let r = (spec.cavity_volume_m3 / (PI * SOUNDBOX_LENGTH_M)).sqrt();
        tube = LossyBore1D::new(
            tube.dx * tube.n_cells as f64,
            &vec![r; tube.n_cells + 1],
            vec![],
            SR,
        )?;
    }
    let skin = &mut body.bank;
    let area = &body.area_access;
    let tap = &body.plunge_access;
    let mut out = BufWriter::new(fs::File::create(folder.join(format!("{label}.f64")))?);
    let observer = Erhu::from_spec(spec.clone(), SR * 0.5)?;
    let obs = observer.observation();
    // Duration 0.40 s. 48-kHz traces: contact velocity, volume flow through the
    // radiating skin and walls, air pressure, exit flow, front and rear mic pressure.
    let count = 19200usize;
    let mut flow = vec![0f64; count + 128];
    let mut rear = flow.clone();
    let yy = skin.port_mobility(area, area);
    let m = air.mass_h + H * air.r_h;
    let denom = 1. + H * air.k_air * (H / m + H * yy);
    let mut peak_energy = 0f64;
    let mut max_growth = 0f64;
    let mut balance = 0f64;
    let mut last = 0f64;
    let mut peak_pressure = 0f64;
    let mut last_front = 0f64;
    let mut last_rear = 0f64;
    for n in 0..(count * 2) {
        let f = if n == 0 { force / STEP } else { 0. };
        let p0 = air.k_air * (air.q_h - skin.current_port_displacement(area));
        skin.predict_midpoint_simd(STEP);
        skin.scatter_midpoint_simd(tap, f, STEP);
        let predicted = skin.gather_port_velocity(area);
        let p = (p0 + H * air.k_air * (air.p_h / m - predicted)) / denom;
        let u = (air.p_h - H * p) / m;
        skin.scatter_midpoint_simd(area, p, STEP);
        let v = skin.gather_port_velocity(tap);
        let q = skin.gather_port_velocity(area);
        let before = last + STEP * (f * v - air.r_h * u * u) - skin.midpoint_dissipation_j(STEP);
        skin.reflect_state_simd();
        air.p_h = 2. * air.mass_h * u - air.p_h;
        air.q_h += STEP * u;
        let membrane_energy = skin.hamiltonian_energy_j()
            + air.coupled_potential_energy_j(skin.current_port_displacement(area));
        balance = balance.max(
            (before - membrane_energy - air.kinetic_energy_j() - tube.hamiltonian_energy_j()).abs(),
        );
        let (a0, p_free) = tube.entrance_implicit_params(0., STEP);
        let um = (air.p_h / air.mass_h - (H / air.mass_h) * 0.5 * (tube.p[0] + p_free))
            / (1. + STEP / (4. * air.mass_h * a0));
        air.p_h = 2. * air.mass_h * um - air.p_h;
        let (_, pout) = tube.step_port(um, STEP);
        let e = membrane_energy + air.kinetic_energy_j() + tube.hamiltonian_energy_j();
        if n > 0 {
            max_growth = max_growth.max(e - last);
        }
        peak_energy = peak_energy.max(e);
        last = e;
        assert!(e.is_finite() && p.is_finite() && e >= -1e-24);
        if n % 2 == 0 {
            continue;
        }
        let j = n / 2;
        let port = &tube.rad_end;
        let back = 0.5 * (port.v_state + port.v_prev) + pout / port.r_rad;
        for (i, weights) in obs.front_taps.chunks_exact(skin.padded_len).enumerate() {
            flow[j + i] += weights
                .iter()
                .zip(skin.p.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
        }
        for (i, c) in obs.rear_coeff.iter().enumerate() {
            rear[j + obs.rear_delay + i] += c * back;
        }
        let pf = (flow[j] - last_front) * 48000.;
        let pr = (rear[j] - last_rear) * 48000.;
        last_front = flow[j];
        last_rear = rear[j];
        peak_pressure = peak_pressure.max((pf + pr).abs());
        for x in [v, q, p, back, pf, pr] {
            out.write_all(&x.to_le_bytes())?
        }
    }
    out.flush()?;
    let g = max_growth / peak_energy;
    let err = balance / peak_energy;
    assert!(err < 1e-10, "{label} contact solve residual {err}");
    assert!(g < 1e-7, "{label} growth {g}");
    Ok(
        json!({"label":label,"fraction":if straight{1.0}else{spec.window_open_frac},
       "tap_ns":force,"wall_m":spec.panel_thickness_m,"fitted_radiation":false,
        "bare_skin_modes_hz":&skin.freq_hz[..12],
        "tension_n_m":spec.skin_tension_n_m,"peak_energy_j":peak_energy,"peak_pa":peak_pressure,
        "max_relative_step_growth":g,"relative_skin_balance_error":err,"energy_remaining":last/peak_energy}),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if !(args.len() == 3 || (args.len() == 4 && args[3] == "one")) {
        return Err("knock trial.json new-output-directory [one]".into());
    }
    let out = Path::new(&args[2]);
    fs::create_dir(out)?;
    let mut base = ErhuPhysicalSpec::from_preset_json(&fs::read_to_string(&args[1])?)?;
    base.panel_thickness_m = 0.0052;
    base.bridge_dimensions_m = Some([0.007, 0.0085, 0.0015]);
    if args.len() == 4 {
        let trial = knock(&base, out, "main", false, IMPULSE)?;
        fs::write(out.join("rig.json"), serde_json::to_vec_pretty(&[trial])?)?;
        return Ok(());
    }
    let mut all = vec![];
    for (name, fraction) in [
        ("rear253", 0.253),
        ("rear276", 0.276),
        ("rear299", 0.299),
        ("rear322", 0.322),
        ("rear340", 0.34),
        ("main", base.window_open_frac),
        ("rear720", 0.72),
        ("open", 1.),
    ] {
        let mut s = base.clone();
        if fraction < 1. {
            s.window_open_frac = fraction
        }
        all.push(knock(&s, out, name, fraction == 1., IMPULSE)?);
    }
    all.push(knock(&base, out, "repeat", false, IMPULSE * 0.1)?);
    base.panel_thickness_m = 0.;
    all.push(knock(&base, out, "rigid", false, IMPULSE)?);
    fs::write(out.join("rig.json"), serde_json::to_vec_pretty(&all)?)?;
    Ok(())
}
