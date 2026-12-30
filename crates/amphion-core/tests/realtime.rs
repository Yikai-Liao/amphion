//! Real-time zero-heap-allocation (`assert_no_alloc`) verification across all 10 Layer-3 instruments.

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::InstrumentId;

#[global_allocator]
static ALLOCATOR: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

fn playable_note(id: InstrumentId) -> u8 {
    match id {
        InstrumentId::ConcertPiano | InstrumentId::Harpsichord | InstrumentId::Marimba => 60,
        InstrumentId::ConcertViolin | InstrumentId::Erhu => 64,
        InstrumentId::Guzheng => 62,
        InstrumentId::Pipa => 57,
        InstrumentId::BowedCello | InstrumentId::ClassicalGuitar | InstrumentId::Timpani => 48,
        InstrumentId::SnareDrum => 38,
        InstrumentId::BronzeGong => 45,
    }
}

#[test]
fn all_registered_instruments_never_allocate_on_audio_thread() {
    let default_macros = MacroParams::default();
    let dry_macros = MacroParams {
        room_mix: 0.0,
        exciter_hardness: 0.72,
        resonator_brightness: 0.68,
        ..default_macros
    };
    let mut left = [0.0_f32; 128];
    let mut right = [0.0_f32; 128];

    for &id in InstrumentId::all() {
        let mut inst = id
            .create(48_000.0)
            .unwrap_or_else(|e| panic!("failed creating {}: {e}", id.slug()));
        let note = playable_note(id);
        assert_no_alloc::assert_no_alloc(|| {
            inst.set_macros(&default_macros);
            inst.set_expression(0.9);
            inst.set_pedal(0.5);
            inst.set_pitch_bend(0.25);
            inst.note_on(note, 0.82);
            for _ in 0..8 {
                inst.process_block(&mut left, &mut right);
            }
            inst.set_macros(&dry_macros);
            inst.note_off(note);
            for _ in 0..4 {
                inst.process_block(&mut left, &mut right);
            }
            inst.set_macros(&default_macros);
            inst.reset();
            inst.process_block(&mut left, &mut right);
        });
        assert!(
            left.iter().chain(&right).all(|s| s.is_finite()),
            "{} produced non-finite samples under assert_no_alloc",
            id.slug()
        );
    }
}
