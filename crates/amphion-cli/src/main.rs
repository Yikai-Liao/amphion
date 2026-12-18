//! Command-line integration placeholder for the Amphion workspace.

fn main() {}

#[cfg(test)]
mod tests {
    use amphion_core::{
        ARCHETYPE_PARAM_ID, AmphionSynth, Archetype, MacroParams, NullProbe, PARAM_METADATA,
        PatchState, param_id,
    };

    #[test]
    fn offline_rendering_uses_the_shared_host_parameter_ids() {
        assert_eq!(ARCHETYPE_PARAM_ID, param_id("instrument.archetype"));
        let mut synth = AmphionSynth::new(
            48_000.0,
            64,
            PatchState {
                archetype: Archetype::ConcertPiano,
                params: MacroParams::default(),
            },
        )
        .unwrap();
        assert!(synth.set_macro_param(PARAM_METADATA[0].param_id(), 0.8));
        synth.note_on(60, 0.8);
        let stats = synth.process_block(&mut [0.0; 64], &mut [0.0; 64], &mut NullProbe);
        assert!(stats.peak_output > 0.0);
    }
}
