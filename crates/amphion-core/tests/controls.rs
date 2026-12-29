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
