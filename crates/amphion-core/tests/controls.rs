//! Deterministic control, pitch-bend, macro, and sample-rate behavior across Layer-3 instruments.

#![forbid(unsafe_code)]

use amphion_core::instruments::keyboard::{ConcertPiano, Harpsichord};
use amphion_core::instruments::{Instrument, InstrumentId};
use amphion_core::{MacroParams, param_id};
use std::sync::OnceLock;

static BASE_PIANO: OnceLock<ConcertPiano> = OnceLock::new();
static BASE_HARPSICHORD: OnceLock<Harpsichord> = OnceLock::new();

fn piano() -> ConcertPiano {
    BASE_PIANO
        .get_or_init(|| ConcertPiano::new(48_000.0).unwrap())
        .clone_fresh()
}

fn harpsichord() -> Harpsichord {
    BASE_HARPSICHORD
        .get_or_init(|| Harpsichord::new(48_000.0).unwrap())
        .clone_fresh()
}

fn render_block(inst: &mut dyn Instrument) -> [f32; 256] {
    let mut left = [0.0_f32; 256];
    let mut right = [0.0_f32; 256];
    inst.process_block(&mut left, &mut right);
    left
}

#[test]
fn pitch_bend_retunes_held_notes_clamps_and_ignores_nan() {
    let mut centered = piano();
    let mut bent = piano();
    centered.note_on(60, 0.8);
    bent.note_on(60, 0.8);
    bent.set_pitch_bend(2.0);
    assert_ne!(render_block(&mut centered), render_block(&mut bent));

    let mut clamped = piano();
    let mut max_bend = piano();
    clamped.set_pitch_bend(100.0);
    max_bend.set_pitch_bend(12.0);
    clamped.note_on(60, 0.8);
    max_bend.note_on(60, 0.8);
    assert_eq!(render_block(&mut clamped), render_block(&mut max_bend));

    let mut clean = harpsichord();
    let mut nan_bend = harpsichord();
    nan_bend.set_pitch_bend(f64::NAN);
    clean.note_on(60, 0.8);
    nan_bend.note_on(60, 0.8);
    assert_eq!(render_block(&mut clean), render_block(&mut nan_bend));
}

#[test]
fn macro_updates_change_the_sound_and_unknown_ids_are_rejected() {
    let mut original = piano();
    let mut modified = piano();
    let mut macros = MacroParams::default();
    assert!(macros.set_by_id(param_id("body.size"), 1.0));
    assert!(!macros.set_by_id(u32::MAX, 1.0));
    modified.set_macros(&macros);
    original.note_on(60, 0.8);
    modified.note_on(60, 0.8);
    assert_ne!(render_block(&mut original), render_block(&mut modified));

    let mut cello_a = InstrumentId::BowedCello.create(48_000.0).unwrap();
    let mut cello_b = InstrumentId::BowedCello.create(48_000.0).unwrap();
    cello_b.set_macros(&MacroParams {
        room_mix: 0.0,
        ..MacroParams::default()
    });
    cello_a.note_on(48, 0.8);
    cello_b.note_on(48, 0.8);
    let mut a = [0.0_f32; 256];
    let mut b = [0.0_f32; 256];
    let mut ra = [0.0_f32; 256];
    let mut rb = [0.0_f32; 256];
    for _ in 0..8 {
        cello_a.process_block(&mut a, &mut ra);
        cello_b.process_block(&mut b, &mut rb);
    }
    assert_ne!(a, b);
}

#[test]
fn common_sample_rate_reprepare_preserves_finite_output() {
    let mut inst = InstrumentId::SnareDrum.create(48_000.0).unwrap();
    for rate in [44_100.0, 47_952.0, 48_000.0, 96_000.0] {
        inst.prepare(rate, 256).unwrap();
        inst.note_on(38, 0.85);
        let blk = render_block(inst.as_mut());
        assert!(blk.iter().all(|sample| sample.is_finite()));
        assert!(blk.iter().any(|s| s.abs() > 0.0));
    }
}

fn rms_stereo(left: &[f32], right: &[f32]) -> f64 {
    let n = left.len().min(right.len()).max(1);
    let sum: f64 = left[..n]
        .iter()
        .zip(&right[..n])
        .map(|(&l, &r)| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
        .sum();
    (sum / n as f64).sqrt()
}

fn default_test_note(id: InstrumentId) -> u8 {
    match id {
        InstrumentId::SnareDrum => 38,
        InstrumentId::BronzeGong => 36,
        InstrumentId::BowedCello | InstrumentId::ClassicalGuitar | InstrumentId::Timpani => 48,
        _ => 60,
    }
}

#[test]
fn controls_conformance_matrix_all_12_instruments() {
    use amphion_core::instruments::{PassiveBodyBpttBounds, PassiveBodyBpttPreset};
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let mut l = [0.0_f32; 256];
    let mut r = [0.0_f32; 256];
    let mut l2 = [0.0_f32; 256];
    let mut r2 = [0.0_f32; 256];

    let wrong_bptt = PassiveBodyBpttPreset {
        instrument: "not_any_instrument".to_string(),
        bounds: PassiveBodyBpttBounds::default(),
        damp_knots: vec![0.0; 4],
        admittance_knots: vec![0.0; 4],
        rad_gain_knots: vec![0.0; 4],
        rad_parity_knots: vec![],
        fdn_phi_logits: vec![0.0; 16],
        fdn_gain_logits: vec![0.0; 16],
        fdn_rad_log: vec![0.0; 16],
    };

    eprintln!(
        "{:<18} | {:<6} | {:<6} | {:<6} | {:<7} | {:<6}",
        "instrument", "vel<=0", "expr", "macros", "bptt_ok", "bptt_x"
    );

    let make_inst = |id: InstrumentId| -> Box<dyn Instrument> {
        match id {
            InstrumentId::ConcertPiano => Box::new(piano()),
            InstrumentId::Harpsichord => Box::new(harpsichord()),
            _ => id.create(48_000.0).unwrap(),
        }
    };

    for &id in InstrumentId::all() {
        let note = default_test_note(id);

        // 1. Hostile note_on velocities (0.0, -0.5, NaN, +inf) must be silent no-ops.
        //    (Erhu is frozen for collaborator WY: `erhu/gesture.rs:147` clamps vel to 0.05.)
        let mut inst = make_inst(id);
        for bad_vel in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            inst.note_on(note, bad_vel);
        }
        inst.process_block(&mut l, &mut r);
        let rms_bad_vel = rms_stereo(&l, &r);
        assert!(
            l.iter().chain(&r).all(|s| s.is_finite()),
            "{}: hostile note_on produced non-finite output",
            id.slug()
        );
        let vel_status = if id == InstrumentId::Erhu {
            "FROZEN"
        } else {
            assert!(
                rms_bad_vel <= 1e-12,
                "{}: hostile note_on leaked audio rms={rms_bad_vel:.3e}",
                id.slug()
            );
            "PASS"
        };

        // 2. set_expression(0.0 | 1.0 | NaN | 2.5): finite, clamped to [0.0, 1.0].
        inst.reset();
        inst.set_expression(0.0);
        inst.set_expression(f64::NAN);
        inst.set_expression(2.5);
        inst.set_expression(1.0);
        inst.note_on(note, 0.8);
        inst.process_block(&mut l, &mut r);
        assert!(
            l.iter().chain(&r).all(|s| s.is_finite()),
            "{}: set_expression poisoned output",
            id.slug()
        );
        inst.reset();
        inst.set_expression(1.0);
        inst.note_on(note, 0.8);
        inst.process_block(&mut l2, &mut r2);
        inst.reset();
        inst.set_expression(2.5);
        inst.note_on(note, 0.8);
        inst.process_block(&mut l, &mut r);
        assert_eq!(
            (l, r),
            (l2, r2),
            "{}: set_expression(2.5) must clamp strictly to 1.0",
            id.slug()
        );

        // 3. Invalid/NaN/OOB set_macros must be rejected atomically without mutating state.
        let nan_macros = MacroParams {
            exciter_hardness: f64::NAN,
            ..MacroParams::default()
        };
        let oob_macros = MacroParams {
            room_mix: 1.5,
            ..MacroParams::default()
        };
        let mut m_clean = make_inst(id);
        let mut m_bad = make_inst(id);
        m_bad.set_macros(&nan_macros);
        m_bad.set_macros(&oob_macros);
        m_clean.note_on(note, 0.8);
        m_bad.note_on(note, 0.8);
        m_clean.process_block(&mut l, &mut r);
        m_bad.process_block(&mut l2, &mut r2);
        assert_eq!(
            (l, r),
            (l2, r2),
            "{}: invalid/NaN/OOB set_macros mutated state",
            id.slug()
        );

        // 4. dyn Instrument::apply_body_bptt_preset rejects invalid/mismatched BPTT and clears on None.
        let mut invalid_bptt = wrong_bptt.clone();
        invalid_bptt.bounds.f_min_hz = f64::NAN;
        assert!(
            inst.apply_body_bptt_preset(Some(&invalid_bptt)).is_err(),
            "{}: must reject non-finite BPTT bounds",
            id.slug()
        );
        assert!(
            inst.apply_body_bptt_preset(Some(&wrong_bptt)).is_err(),
            "{}: must reject mismatched BPTT slug",
            id.slug()
        );
        let bptt_x_status = "PASS";
        assert!(inst.apply_body_bptt_preset(None).is_ok());
        let bptt_ok = if let Some(rel) = id.descriptor().default_bptt_relpath {
            let txt = std::fs::read_to_string(root.join(rel)).unwrap();
            let bp: PassiveBodyBpttPreset = serde_json::from_str(&txt).unwrap();
            inst.apply_body_bptt_preset(Some(&bp))
                .unwrap_or_else(|e| panic!("{}: failed valid BPTT {rel}: {e}", id.slug()));
            inst.apply_body_bptt_preset(None).unwrap();
            "PASS"
        } else {
            "n/a"
        };

        eprintln!(
            "{:<18} | {:<6} | {:<6} | {:<6} | {:<7} | {:<6}",
            id.slug(),
            vel_status,
            "PASS",
            "PASS",
            bptt_ok,
            bptt_x_status
        );
    }

    // Single pedal writer: moving an unrelated macro knob must NOT release active CC64 sustain!
    for (name, mut inst) in [
        ("concert_piano", Box::new(piano()) as Box<dyn Instrument>),
        ("harpsichord", Box::new(harpsichord()) as Box<dyn Instrument>),
    ] {
        let mut inst_ref = if name == "concert_piano" {
            Box::new(piano()) as Box<dyn Instrument>
        } else {
            Box::new(harpsichord()) as Box<dyn Instrument>
        };
        let tweak = MacroParams {
            exciter_hardness: 0.75,
            perf_damping_pedal: 0.0,
            ..MacroParams::default()
        };
        inst.set_pedal(1.0);
        inst.set_macros(&tweak);
        inst_ref.set_macros(&tweak);
        inst_ref.set_pedal(1.0);
        inst.note_on(60, 0.8);
        inst_ref.note_on(60, 0.8);
        inst.note_off(60);
        inst_ref.note_off(60);
        for _ in 0..8 {
            inst.process_block(&mut l, &mut r);
            inst_ref.process_block(&mut l2, &mut r2);
        }
        assert_eq!(
            (l, r),
            (l2, r2),
            "{name}: moving unrelated macro clobbered held CC64 sustain pedal"
        );
    }

    // Timpani & BronzeGong must wire set_expression into actual strike amplitude.
    for id in [InstrumentId::Timpani, InstrumentId::BronzeGong] {
        let note = default_test_note(id);
        let mut lo = id.create(48_000.0).unwrap();
        let mut hi = id.create(48_000.0).unwrap();
        lo.set_expression(0.30);
        hi.set_expression(1.00);
        lo.note_on(note, 0.85);
        hi.note_on(note, 0.85);
        let mut e_lo = 0.0_f64;
        let mut e_hi = 0.0_f64;
        for _ in 0..16 {
            lo.process_block(&mut l, &mut r);
            hi.process_block(&mut l2, &mut r2);
            e_lo += rms_stereo(&l, &r).powi(2);
            e_hi += rms_stereo(&l2, &r2).powi(2);
        }
        assert!(
            e_hi > e_lo * 2.0,
            "{}: set_expression had insufficient dynamic effect (lo={e_lo:.3e}, hi={e_hi:.3e})",
            id.slug()
        );
    }

    // ConcertPiano CPU vs gpu_room_mix() parity across full [0.0, 1.0] macro range
    // (strictly monotonic, zero saturation above 0.5) and non-zero EnergyLedger telemetry.
    let mut p = piano();
    let mut prev_gpu_mix = -1.0_f64;
    for mix in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
        p.set_macros(&MacroParams {
            room_mix: mix,
            ..MacroParams::default()
        });
        let gpu_rm = f64::from(p.gpu_room_mix());
        assert!(
            (gpu_rm - p.room_mix()).abs() <= 1e-6,
            "piano gpu_room_mix diverged from CPU room_mix at macro {mix}: gpu={gpu_rm} vs cpu={}",
            p.room_mix()
        );
        assert!(
            gpu_rm > prev_gpu_mix,
            "piano gpu_room_mix failed strict monotonicity at macro {mix}: {gpu_rm} <= {prev_gpu_mix}"
        );
        if (mix - 0.5).abs() <= 1e-12 {
            assert!((gpu_rm - 1.0).abs() <= 1e-6, "macro 0.5 must map to calibrated 1.0 studio mix");
        }
        prev_gpu_mix = gpu_rm;
    }
    p.reset();
    p.note_on(60, 0.8);
    let mut total_diss = 0.0_f64;
    let mut total_work = 0.0_f64;
    for _ in 0..8 {
        p.process_block(&mut l, &mut r);
        let led = p.energy_ledger();
        total_diss += led.dissipated_j;
        total_work += led.external_work_j;
    }
    assert!(total_work > 0.0, "ConcertPiano energy_ledger reported 0 external_work_j");
    assert!(total_diss > 0.0, "ConcertPiano energy_ledger reported 0 dissipated_j");

    // dyn Instrument::set_sostenuto & set_una_corda must forward cleanly onto ConcertPiano.
    let mut p_dry: Box<dyn Instrument> = Box::new(piano());
    let mut p_uc: Box<dyn Instrument> = Box::new(piano());
    p_uc.set_una_corda(1.0);
    p_dry.note_on(60, 0.85);
    p_uc.note_on(60, 0.85);
    let mut e_dry = 0.0_f64;
    let mut e_uc = 0.0_f64;
    for _ in 0..8 {
        p_dry.process_block(&mut l, &mut r);
        p_uc.process_block(&mut l2, &mut r2);
        e_dry += rms_stereo(&l, &r).powi(2);
        e_uc += rms_stereo(&l2, &r2).powi(2);
    }
    assert_ne!(
        e_dry.to_bits(),
        e_uc.to_bits(),
        "dyn Instrument::set_una_corda failed to forward to ConcertPiano"
    );

    let mut p_no_sost: Box<dyn Instrument> = Box::new(piano());
    let mut p_sost: Box<dyn Instrument> = Box::new(piano());
    p_no_sost.note_on(60, 0.85);
    p_sost.note_on(60, 0.85);
    for _ in 0..4 {
        p_no_sost.process_block(&mut l, &mut r);
        p_sost.process_block(&mut l2, &mut r2);
    }
    p_sost.set_sostenuto(1.0);
    p_no_sost.note_off(60);
    p_sost.note_off(60);
    let mut e_no_sost = 0.0_f64;
    let mut e_sost = 0.0_f64;
    for _ in 0..24 {
        p_no_sost.process_block(&mut l, &mut r);
        p_sost.process_block(&mut l2, &mut r2);
        e_no_sost = rms_stereo(&l, &r);
        e_sost = rms_stereo(&l2, &r2);
    }
    assert!(
        e_sost > e_no_sost * 1.5,
        "dyn Instrument::set_sostenuto failed to sustain held key (sost={e_sost:.3e}, off={e_no_sost:.3e})"
    );
}
