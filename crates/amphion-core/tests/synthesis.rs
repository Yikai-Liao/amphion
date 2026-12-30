//! End-to-end synthesis behavioral coverage across all 10 registered [`InstrumentId`]s.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{ConcertPiano, Harpsichord};
use amphion_core::instruments::{Instrument, InstrumentId};
use std::sync::OnceLock;

static BASE_PIANO: OnceLock<ConcertPiano> = OnceLock::new();
static BASE_HARPSICHORD: OnceLock<Harpsichord> = OnceLock::new();

fn playable_notes(id: InstrumentId) -> [u8; 3] {
    match id {
        InstrumentId::ConcertPiano | InstrumentId::Harpsichord | InstrumentId::Marimba => {
            [48, 55, 60]
        }
        InstrumentId::ConcertViolin => [57, 64, 69],
        InstrumentId::BowedCello => [43, 48, 55],
        InstrumentId::Erhu => [62, 69, 74],
        InstrumentId::ClassicalGuitar => [45, 52, 60],
        InstrumentId::Guzheng => [50, 62, 74],
        InstrumentId::Pipa => [50, 57, 64],
        InstrumentId::SnareDrum => [38, 40, 38],
        InstrumentId::Timpani => [43, 48, 52],
        InstrumentId::BronzeGong => [43, 48, 52],
    }
}

fn create_fast(id: InstrumentId, sr: f64) -> Box<dyn Instrument> {
    match id {
        InstrumentId::ConcertPiano => {
            let mut p = BASE_PIANO
                .get_or_init(|| ConcertPiano::new(48_000.0).unwrap())
                .clone_fresh();
            if (sr - 48_000.0).abs() > 1e-6 {
                p.prepare(sr, 256).unwrap();
            }
            Box::new(p)
        }
        InstrumentId::Harpsichord => {
            let mut h = BASE_HARPSICHORD
                .get_or_init(|| Harpsichord::new(48_000.0).unwrap())
                .clone_fresh();
            if (sr - 48_000.0).abs() > 1e-6 {
                h.prepare(sr, 256).unwrap();
            }
            Box::new(h)
        }
        other => other.create(sr).unwrap(),
    }
}

#[test]
fn all_registered_instruments_render_finite_audible_stereo_at_common_rates() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for &id in InstrumentId::all() {
            let mut inst = create_fast(id, rate);
            let mut left = [0.0_f32; 256];
            let mut right = [0.0_f32; 256];
            inst.process_block(&mut left, &mut right);
            assert!(
                left.iter().chain(&right).all(|&x| x == 0.0),
                "{} emitted noise before note_on at {rate} Hz",
                id.slug()
            );

            for note in playable_notes(id) {
                inst.note_on(note, 0.8);
            }
            let mut peak = 0.0_f64;
            let mut stereo_diff = 0.0_f64;
            for _ in 0..24 {
                inst.process_block(&mut left, &mut right);
                for (&l, &r) in left.iter().zip(&right) {
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(f64::from(l.abs())).max(f64::from(r.abs()));
                    stereo_diff += f64::from((l - r).abs());
                }
            }
            assert!(
                peak > 1e-5,
                "{} at {rate} Hz produced silence (peak={peak})",
                id.slug()
            );
            assert!(
                stereo_diff > 1e-6,
                "{} at {rate} Hz produced collapsed mono",
                id.slug()
            );
            assert!(
                inst.primitive_usage().total_steps() > 0,
                "{} bypassed narrow-waist primitives",
                id.slug()
            );

            inst.reset();
            left.fill(f32::NAN);
            right.fill(f32::NAN);
            inst.process_block(&mut left, &mut right);
            assert!(
                left.iter().chain(&right).all(|&x| x == 0.0),
                "{} failed silent reset at {rate} Hz",
                id.slug()
            );
        }
    }
}

#[test]
fn pedal_sustains_released_piano_notes() {
    let released_energy = |pedal: f64| -> f64 {
        let mut p = create_fast(InstrumentId::ConcertPiano, 48_000.0);
        p.note_on(60, 0.9);
        p.set_pedal(pedal);
        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];
        p.process_block(&mut l, &mut r);
        p.note_off(60);
        for _ in 0..48 {
            p.process_block(&mut l, &mut r);
        }
        p.energy_ledger().total_j()
    };
    assert!(released_energy(1.0) > released_energy(0.0) * 2.0);
}

#[test]
fn invalid_rates_are_rejected_and_variable_blocks_partition_identically() {
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(InstrumentId::ConcertViolin.create(rate).is_err());
        assert!(InstrumentId::SnareDrum.create(rate).is_err());
    }

    for id in [
        InstrumentId::ConcertPiano,
        InstrumentId::Harpsichord,
        InstrumentId::BowedCello,
        InstrumentId::SnareDrum,
    ] {
        let mut whole = create_fast(id, 48_000.0);
        let mut split = create_fast(id, 48_000.0);
        let note = playable_notes(id)[0];
        whole.set_macros(&MacroParams::default());
        split.set_macros(&MacroParams::default());
        whole.note_on(note, 0.8);
        split.note_on(note, 0.8);

        let mut left = [0.0_f32; 256];
        let mut right = [0.0_f32; 256];
        whole.process_block(&mut left, &mut right);

        let mut split_left = [0.0_f32; 256];
        let mut split_right = [0.0_f32; 256];
        let mut cursor = 0usize;
        for size in [0, 1, 7, 17, 31, 64, 128, 8] {
            let end = cursor + size;
            split.process_block(
                &mut split_left[cursor..end],
                &mut split_right[cursor..end],
            );
            cursor = end;
        }
        assert_eq!(cursor, 256);
        assert_eq!(left, split_left, "{} left partition drift", id.slug());
        assert_eq!(right, split_right, "{} right partition drift", id.slug());
    }
}
