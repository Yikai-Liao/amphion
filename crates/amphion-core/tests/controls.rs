//! Deterministic control and configuration behavior through the synth facade.

use amphion_core::{AmphionSynth, Archetype, MacroParams, NullProbe, PatchState, param_id};

fn synth() -> AmphionSynth {
    AmphionSynth::new(
        48_000.0,
        256,
        PatchState {
            archetype: Archetype::ConcertPiano,
            params: MacroParams::default(),
        },
    )
    .unwrap()
}

fn block(synth: &mut AmphionSynth) -> [f32; 256] {
    let mut left = [0.0; 256];
    synth.process_block(&mut left, &mut [0.0; 256], &mut NullProbe);
    left
}

#[test]
fn pitch_bend_retunes_held_notes_clamps_and_reset_centers_it() {
    let mut centered = synth();
    let mut bent = synth();
    centered.note_on(60, 0.8);
    bent.note_on(60, 0.8);
    bent.set_pitch_bend(1.0);
    assert_ne!(block(&mut centered), block(&mut bent));

    let mut clamped = synth();
    let mut full = synth();
    clamped.set_pitch_bend(100.0);
    full.set_pitch_bend(1.0);
    clamped.note_on(60, 0.8);
    full.note_on(60, 0.8);
    assert_eq!(block(&mut clamped), block(&mut full));

    clamped.reset();
    full.reset();
    full.set_pitch_bend(f64::NAN);
    clamped.note_on(60, 0.8);
    full.note_on(60, 0.8);
    assert_eq!(block(&mut clamped), block(&mut full));
}

#[test]
fn macro_updates_change_the_sound_and_unsupported_messages_preserve_it() {
    let mut original = synth();
    let mut modified = synth();
    modified.set_macro_param(param_id("body.size"), 1.0);
    original.note_on(60, 0.8);
    modified.note_on(60, 0.8);
    assert_ne!(block(&mut original), block(&mut modified));

    let mut original = synth();
    let mut modified = synth();
    modified.control_change(42, 99);
    modified.note_off(128);
    assert!(!modified.set_macro_param(u32::MAX, 1.0));
    original.note_on(60, 0.8);
    modified.note_on(60, 0.8);
    assert_eq!(block(&mut original), block(&mut modified));
}

#[test]
fn extreme_positive_rates_do_not_corrupt_body_state() {
    let mut synth = synth();
    synth.note_on(60, 0.8);
    block(&mut synth);
    for rate in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0,
        f64::MAX,
        48_000.0,
    ] {
        synth.set_sample_rate(rate).unwrap();
        assert!(block(&mut synth).iter().all(|sample| sample.is_finite()));
    }
}
