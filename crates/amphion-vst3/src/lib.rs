//! Shared host parameter ABI for the Amphion VST3 integration.

pub use amphion_core::{ARCHETYPE_PARAM_ID, AmphionSynth, PARAM_METADATA, ParamMetadata, param_id};

#[cfg(test)]
mod tests {
    use super::*;
    use amphion_core::{Archetype, MacroParams, NullProbe, PatchState};

    #[test]
    fn host_ids_and_synth_are_available_from_the_shared_core() {
        assert_eq!(ARCHETYPE_PARAM_ID, param_id("instrument.archetype"));
        assert_eq!(PARAM_METADATA[0].param_id(), param_id("exciter.hardness"));
        let mut synth = AmphionSynth::new(
            48_000.0,
            64,
            PatchState {
                archetype: Archetype::ConcertPiano,
                params: MacroParams::default(),
            },
        )
        .unwrap();
        synth.note_on(60, 0.8);
        let stats = synth.process_block(&mut [0.0; 64], &mut [0.0; 64], &mut NullProbe);
        assert!(stats.peak_output > 0.0);
    }
}
