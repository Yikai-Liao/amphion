//! Additional motion and acoustic observer contracts for the experimental erhu.
#![forbid(unsafe_code)]
use amphion_core::MacroParams;
use amphion_core::instruments::{
    Instrument,
    chordophones::{Erhu, ErhuPhysicalSpec, erhu::ErhuMotion},
};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;
const SR: f64 = 48000.0;
fn controls(i: usize) -> ErhuMotion {
    let t = i as f64 / SR;
    let side = (i / 1177) % 2;
    let angle = 31. * t;
    let mut len = [0.42, 0.42];
    let damp = (4680..=5150).contains(&i) || i >= 6700;
    if (i / 639) % 3 != 0 {
        len[side] = 0.337 + 0.003 * angle.sin();
    }
    ErhuMotion {
        velocity_m_s: if damp { 0. } else { 0.234 * angle.cos() },
        load_n: if damp {
            0.
        } else if side == 1 {
            -0.235
        } else {
            0.299
        },
        contact_m: 0.044 + 0.00035 * angle.sin(),
        speaking_m: len,
        tension_n: [51.18 + 0.16 * angle.sin(), 51.61],
        damp,
    }
}
fn run(sim: &mut Erhu, n: usize, step: usize) -> Vec<[f32; 2]> {
    let mut answer = Vec::with_capacity(n);
    let mut l = [0f32; 256];
    let mut r = l;
    for start in (0..n).step_by(step) {
        let end = (start + step).min(n);
        let len = end - start;
        let data: [ErhuMotion; 256] = core::array::from_fn(|i| controls(i + start));
        let before = sim.energy_ledger().total_j();
        assert_no_alloc(|| sim.process_motion(&data[..len], &mut l[..len], &mut r[..len])).unwrap();
        let ledger = sim.energy_ledger();
        let residual = ledger.total_j() - before + ledger.dissipated_j - ledger.external_work_j;
        assert!(
            ledger.dissipated_j >= -1e-15 && residual.abs() < 1e-12,
            "{residual}"
        );
        for k in 0..len {
            assert!(l[k].is_finite() && r[k].is_finite());
            answer.push([l[k], r[k]]);
        }
    }
    assert!(answer.iter().any(|x| x[0].abs() > 1e-5));
    answer
}
fn make(room_mix: f64) -> Erhu {
    let mut sim = Erhu::new(SR).unwrap();
    sim.set_macros(&MacroParams {
        room_mix,
        ..Default::default()
    });
    sim.set_hair(220, 0.10).unwrap();
    sim.set_axial_transfer(0.035).unwrap();
    sim.set_receiver_position(27., 0.45, 0.075).unwrap();
    sim
}
#[test]
fn controls_are_checked_before_the_block_is_touched() {
    let mut sim = make(0.);
    let mut input = [controls(0); 48];
    let mut l = [9.; 48];
    let mut r = l;
    assert!(sim.process_motion(&input, &mut l, &mut r[..47]).is_err());
    let base = controls(1);
    for m in [
        ErhuMotion {
            load_n: f64::NAN,
            ..base
        },
        ErhuMotion {
            contact_m: 0.18,
            ..base
        },
        ErhuMotion {
            speaking_m: [0., 0.35],
            ..base
        },
        ErhuMotion { damp: true, ..base },
        ErhuMotion {
            tension_n: [51., f64::INFINITY],
            ..base
        },
        ErhuMotion {
            velocity_m_s: 9.,
            ..base
        },
    ] {
        input[47] = m;
        assert!(sim.process_motion(&input, &mut l, &mut r).is_err());
        assert_eq!(l, [9.; 48]);
        assert_eq!(r, l);
    }
    assert!(sim.set_receiver_position(74., 0.45, 0.075).is_err());
    assert!(sim.set_receiver_position(0., 0.12, 0.).is_err());
    assert!(sim.set_receiver_position(0., 0.45, f64::NAN).is_err());
    assert!(sim.set_hair(9, 0.05).is_err());
    assert!(sim.set_hair(200, f64::NAN).is_err());
    assert!(sim.set_axial_transfer(-0.8).is_err());
    assert_eq!(run(&mut sim, 487, 64), run(&mut make(0.), 487, 64));
    assert!(
        sim.set_receiver_position(0., 0.45, 0.075).is_err() && sim.set_hair(150, 0.12).is_err()
    );
}
#[test]
fn motion_chunking_and_damped_reset_are_repeatable() {
    for mix in [0., 0.58] {
        let mut sim = make(mix);
        let a = run(&mut sim, 7000, 128);
        let b = run(&mut make(mix), 7000, 43);
        assert!(a == b, "chunk-dependent render");
        sim.reset();
        let c = run(&mut sim, 7000, 241);
        let err = a
            .iter()
            .zip(&c)
            .map(|(x, y)| (x[0] - y[0]).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(err, 0., "reset changed output for room={mix}");
    }
}
#[test]
fn dry_disables_fdn_wet_is_stereo_restart_is_clean() {
    let mut sim = make(0.);
    let dry = run(&mut sim, 5600, 124);
    assert!(dry.iter().all(|x| x[0] == x[1]));
    assert_eq!(sim.primitive_usage().fdn_steps, 0);
    sim.set_macros(&MacroParams {
        room_mix: 0.6,
        ..Default::default()
    });
    let wet = run(&mut sim, 5600, 124);
    assert_eq!(sim.primitive_usage().fdn_steps, 5600);
    assert!(wet.iter().any(|x| x[0] != x[1]));
    sim.set_macros(&MacroParams {
        room_mix: 0.,
        ..Default::default()
    });
    let steps = sim.primitive_usage().fdn_steps;
    let after = run(&mut sim, 2300, 17);
    assert_eq!(steps, sim.primitive_usage().fdn_steps);
    assert!(after.iter().all(|x| x[0] == x[1]));
    sim.reset();
    assert!(dry == run(&mut sim, 5600, 124));
}
#[test]
fn observer_and_rigid_wall_are_independent() {
    let mut front = make(0.);
    let mut side = make(0.);
    let mut rigid = Erhu::from_spec(
        ErhuPhysicalSpec {
            panel_thickness_m: 0.,
            ..Default::default()
        },
        SR,
    )
    .unwrap();
    rigid.set_macros(&MacroParams {
        room_mix: 0.,
        ..Default::default()
    });
    rigid.set_hair(220, 0.10).unwrap();
    rigid.set_axial_transfer(0.035).unwrap();
    front.set_receiver_position(0., 0.45, 0.075).unwrap();
    let a = run(&mut front, 3800, 67);
    let b = run(&mut side, 3800, 67);
    let c = run(&mut rigid, 3800, 67);
    assert!(a != b && b != c);
    assert!(front.observation().velocities == side.observation().velocities);
    assert!(
        rigid
            .observation()
            .velocities
            .iter()
            .rev()
            .take(8)
            .all(|&x| x == 0.)
    );
    assert!(
        side.observation()
            .velocities
            .iter()
            .rev()
            .take(8)
            .any(|&x| x.abs() > 0.)
    );
    assert!(
        Erhu::from_spec(
            ErhuPhysicalSpec {
                panel_thickness_m: 0.015,
                ..Default::default()
            },
            SR
        )
        .is_err()
    );
}
#[test]
fn motion_at_four_sample_rates_has_no_audio_thread_allocations() {
    let mut sim = make(0.45);
    for sr in [44100., 47952., 48000., 96000.] {
        assert_no_alloc(|| {
            sim.reset();
            sim.prepare(sr, 256)
        })
        .unwrap();
        assert_eq!(sim.observation().rate_hz, sr);
        run(&mut sim, 2432, 128);
    }
    for sr in [0., -1., f64::NAN] {
        assert!(sim.prepare(sr, 128).is_err());
    }
}

#[test]
fn hair_travel_and_driver_work() {
    let mut sim = make(0.);
    assert!(sim.set_bow_start(Some(-0.07)).is_err());
    assert!(sim.set_bow_start(Some(f64::NAN)).is_err());
    sim.set_bow_start(Some(0.086)).unwrap();
    let tracked = run(&mut sim, 7042, 17);
    sim.reset();
    assert!(tracked == run(&mut sim, 7042, 200));
    let fixed = run(&mut make(0.), 7042, 17);
    assert!(tracked != fixed);
    sim.reset();
    sim.set_bow_start(Some(0.751)).unwrap();
    let frame = ErhuMotion {
        velocity_m_s: 1.5,
        ..controls(1)
    };
    let mut l = [1.0; 384];
    let mut r = l;
    assert!(sim.process_motion(&[frame; 384], &mut l, &mut r).is_err());
    assert_eq!(l, [1.; 384]);
    assert_eq!(l, r);
}
#[test]
fn physical_preset_validation_is_atomic() {
    for json in [
        r#"{"instrument":"flute","params":[]}"#,
        r#"{"instrument":"erhu","params":[["octave",1.0]]}"#,
        r#"{"instrument":"erhu","params":[["skin.sigma0_s_inv",135.0]]}"#,
        r#"{"instrument":"erhu","params":[["skin.sigma0_s_inv",35.0],["skin.sigma0_s_inv",30.0]]}"#,
    ] {
        assert!(ErhuPhysicalSpec::from_preset_json(json).is_err());
    }
    let mut inst = make(0.);
    let mut params = vec![0.; inst.physical_param_specs().len()];
    inst.get_physical_params(&mut params);
    let mut bad = params.clone();
    bad[0] += 0.5;
    *bad.last_mut().unwrap() = f64::NAN;
    assert!(inst.apply_physical_params(&bad).is_err());
    inst.get_physical_params(&mut bad);
    assert_eq!(params, bad);
}

#[test]
fn finite_bridge_is_passive_and_survives_reset() {
    let make = |dimension| {
        let spec = ErhuPhysicalSpec {
            bridge_dimensions_m: dimension,
            ..Default::default()
        };
        Erhu::from_spec(spec, SR)
    };
    let mut baseline = make(None).unwrap();
    let reference = run(&mut baseline, 6930, 48);
    for foot in [
        [0.0065, 0.009, 0.0023],
        [0.007, 0.0085, 0.0015],
        [0.0075, 0.008, 0.0012],
    ] {
        let mut erhu = make(Some(foot)).unwrap();
        let y = run(&mut erhu, 6930, 167);
        assert_ne!(y, reference);
        erhu.reset();
        assert_eq!(y, run(&mut erhu, 6930, 48));
    }
    for bad in [
        [f64::NAN, 0.009, 0.0012],
        [0.007, f64::INFINITY, 0.001],
        [0.007, 0.009, 0.],
        [0.004, 0.01, 0.002],
    ] {
        assert!(make(Some(bad)).is_err());
    }
}

#[test]
fn compressed_felt_is_passive_and_matches_uneven_blocks() {
    let init = |felt_layout| {
        Erhu::from_spec(
            ErhuPhysicalSpec {
                bridge_dimensions_m: Some([0.007, 0.0085, 0.0015]),
                felt_layout,
                ..Default::default()
            },
            SR,
        )
    };
    let reference = run(&mut init(None).unwrap(), 7420, 17);
    let mut last = reference.clone();
    for p in [
        [0.030, 0.025, 0.003, 0., 0.],
        [0.030, 0.025, 0.003, 180., 275_800.],
        [0.035, 0.030, 0.001, 140., 75_000.],
    ] {
        let mut e = init(Some(p)).unwrap();
        let y = run(&mut e, 7420, 61);
        assert_ne!(y, reference);
        assert_ne!(y, last);
        e.reset();
        assert_eq!(y, run(&mut e, 7420, 17));
        last = y;
    }
    for p in [
        [0.03, 0.025, f64::NAN, 0., 0.],
        [0.03, 0.025, 0.003, -1., 62000.],
        [0.03, 0.025, 0.003, 130., f64::INFINITY],
        [0.03, 0.025, 0.003, 130., 0.],
        [0.03, 0.025, 0.003, 0., 62000.],
        [0.05, 0.031, 0.003, 120., 85000.],
    ] {
        assert!(init(Some(p)).is_err());
    }
}

#[test]
fn stopped_endpoint_and_plucks_share_the_energy_balance() {
    let make = |stop_contact| {
        Erhu::from_spec(
            ErhuPhysicalSpec {
                bridge_dimensions_m: Some([0.007, 0.0085, 0.0015]),
                felt_layout: Some([0.035, 0.028, 0.0035, 180., 275800.]),
                stop_contact,
                ..Default::default()
            },
            SR,
        )
    };
    let a = run(&mut make(None).unwrap(), 7521, 35);
    for stop in [
        [0.00072, 3.8, 640.],
        [0.00025, 1.2, 2500.],
        [0.0025, 9., 5600.],
    ] {
        let mut e = make(Some(stop)).unwrap();
        let b = run(&mut e, 7521, 44);
        assert_ne!(a, b);
        e.reset();
        assert_eq!(run(&mut e, 7521, 121), b);
        let frame = ErhuMotion {
            load_n: 0.,
            velocity_m_s: 0.,
            speaking_m: [0.37; 2],
            ..controls(10)
        };
        assert!(e.start_pluck(frame, 0, 0.37, 0.0001).is_err());
        e.reset();
        let old = e.energy_ledger().total_j();
        assert!(e.start_pluck(frame, 0, f64::NAN, 0.0001).is_err());
        e.start_pluck(frame, 1, 0.37, 0.0001).unwrap();
        assert!((e.energy_ledger().total_j() - old - 0.0001).abs() < 1e-13);
        let mut dissipated = 0.;
        let mut l = [0.; 79];
        let mut r = l;
        for _ in 0..178 {
            assert_no_alloc(|| e.process_motion(&[frame; 79], &mut l, &mut r)).unwrap();
            dissipated += e.energy_ledger().dissipated_j;
            assert!((e.energy_ledger().total_j() + dissipated - old - 0.0001).abs() < 1e-11);
        }
        assert!(dissipated > 0.000075);
    }
    for p in [[-0.001, 1., 200.], [0.001, f64::NAN, 200.], [0.001, 1., 0.]] {
        assert!(make(Some(p)).is_err());
    }
}
