//! Declarative VST3 and CLAP integration for the Amphion physical instrument.
#![forbid(unsafe_code)]

use amphion_core::{
    AmphionSynth, Archetype, MAX_BLOCK_FRAMES, MacroParams, NullProbe, PARAM_METADATA, PatchState,
};
use amphion_gpu::GpuBodyCoProcessor;
use nih_plug::prelude::*;
use std::sync::Arc;

mod bundle;
pub use bundle::{BundlePlatform, package_bundle};

#[derive(Enum, PartialEq, Debug)]
enum Instrument {
    #[name = "Concert Piano"]
    Piano,
    #[name = "Bowed Cello"]
    Cello,
    #[name = "Bronze Gong"]
    Gong,
    #[name = "Snare Membrane"]
    Membrane,
}

macro_rules! parameters {
    ($($group:ident, $ty:ident, $label:tt { $($field:ident, $index:literal, $slug:literal),+ };)+) => {
        $(
            #[derive(Params)]
            struct $ty { $(#[id = $slug] $field: FloatParam,)+ }
            impl Default for $ty {
                fn default() -> Self {
                    Self { $($field: FloatParam::new(
                        PARAM_METADATA[$index].title,
                        PARAM_METADATA[$index].default_value as f32,
                        FloatRange::Linear { min: 0.0, max: 1.0 },
                    ).with_unit(" normalized"),)+ }
                }
            }
        )+
        #[derive(Params)]
        struct AmphionParams {
            $(#[nested(group = $label)] $group: $ty,)+
            #[id = "instrument.archetype"]
            archetype: EnumParam<Instrument>,
        }
        impl Default for AmphionParams {
            fn default() -> Self {
                Self {
                    $($group: $ty::default(),)+
                    archetype: EnumParam::new("Instrument Archetype", Instrument::Piano),
                }
            }
        }
        impl AmphionParams {
            fn patch(&self) -> PatchState {
                PatchState {
                    archetype: match self.archetype.value() {
                        Instrument::Piano => Archetype::ConcertPiano,
                        Instrument::Cello => Archetype::BowedCello,
                        Instrument::Gong => Archetype::BronzeGong,
                        Instrument::Membrane => Archetype::SnareMembrane,
                    },
                    params: MacroParams { $($($field: f64::from(self.$group.$field.value()),)+)+ },
                }
            }
        }
    };
}

parameters! {
    exciter, ExciterParams, "Exciter" {
        exciter_hardness, 0, "exciter.hardness",
        exciter_position, 1, "exciter.position",
        exciter_friction, 2, "exciter.friction"
    };
    resonator, ResonatorParams, "Resonator" {
        resonator_inharmonicity, 3, "resonator.inharmonicity",
        resonator_decay_time, 4, "resonator.decay_time",
        resonator_brightness, 5, "resonator.brightness",
        resonator_detune_stereo, 6, "resonator.detune_stereo"
    };
    body, BodyParams, "Body" {
        body_coupling, 7, "body.coupling",
        body_size, 8, "body.size",
        body_nonlinearity, 9, "body.nonlinearity",
        body_mic_distance, 10, "body.mic_distance"
    };
    performance, PerformanceParams, "Performance" {
        perf_damping_pedal, 11, "perf.damping_pedal"
    };
}

/// Owns synthesis state and snapshots host parameters at each automation boundary.
/// Initialization must succeed before rendering. Events use block-relative sample offsets.
pub struct AmphionPlugin {
    params: Arc<AmphionParams>,
    synth: Option<AmphionSynth>,
    host_patch: Option<PatchState>,
    gpu_enabled: bool,
    gpu_blocks_used: u64,
    cpu_blocks_used: u64,
}

impl Default for AmphionPlugin {
    fn default() -> Self {
        Self {
            params: Arc::new(AmphionParams::default()),
            synth: None,
            host_patch: None,
            gpu_enabled: true,
            gpu_blocks_used: 0,
            cpu_blocks_used: 0,
        }
    }
}

impl AmphionPlugin {
    /// Enables or bypasses GPU body coprocessor installation on the next initialize().
    pub fn set_gpu_enabled(&mut self, enabled: bool) {
        self.gpu_enabled = enabled;
    }

    /// Returns the number of audio sub-blocks rendered by the GPU body coprocessor.
    pub fn gpu_blocks_used(&self) -> u64 {
        self.gpu_blocks_used
    }

    /// Returns the number of audio sub-blocks rendered by the SIMD CPU fallback.
    pub fn cpu_blocks_used(&self) -> u64 {
        self.cpu_blocks_used
    }

    /// Renders stereo slices using the same event path as the plugin wrapper.
    /// Lengths must match. Events must be ordered and lie within this block.
    pub fn render(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        mut next_event: impl FnMut() -> Option<NoteEvent<()>>,
    ) -> ProcessStatus {
        assert_eq!(left.len(), right.len());
        let Some(synth) = self.synth.as_mut() else {
            left.fill(0.0);
            right.fill(0.0);
            return ProcessStatus::Error("Amphion has not been initialized");
        };
        let patch = self.params.patch();
        if self.host_patch.as_ref() != Some(&patch) {
            synth.set_patch(patch.clone());
            self.host_patch = Some(patch);
        }
        let mut cursor = 0;
        let mut event = next_event();
        while cursor < left.len() {
            while event
                .as_ref()
                .is_some_and(|e| e.timing() as usize <= cursor)
            {
                match event.take().expect("pending event") {
                    NoteEvent::NoteOn { note, velocity, .. } => {
                        synth.note_on(note, f64::from(velocity))
                    }
                    NoteEvent::NoteOff { note, .. } | NoteEvent::Choke { note, .. } => {
                        synth.note_off(note)
                    }
                    NoteEvent::PolyPressure { note, pressure, .. } => {
                        synth.set_note_pressure(note, f64::from(pressure));
                    }
                    NoteEvent::MidiCC { cc, value, .. } => {
                        synth.control_change(cc, (value.clamp(0.0, 1.0) * 127.0).round() as u8)
                    }
                    NoteEvent::MidiPitchBend { value, .. } => {
                        synth.set_pitch_bend(f64::from(value) * 2.0 - 1.0)
                    }
                    _ => {}
                }
                event = next_event();
            }
            let end = event
                .as_ref()
                .map_or(left.len(), |e| e.timing() as usize)
                .min(left.len())
                .min(cursor + MAX_BLOCK_FRAMES);
            let telemetry = synth.process_block(
                &mut left[cursor..end],
                &mut right[cursor..end],
                &mut NullProbe,
            );
            if end > cursor {
                if telemetry.used_gpu {
                    self.gpu_blocks_used = self.gpu_blocks_used.saturating_add(1);
                } else {
                    self.cpu_blocks_used = self.cpu_blocks_used.saturating_add(1);
                }
            }
            cursor = end;
        }
        ProcessStatus::KeepAlive
    }
}

impl Plugin for AmphionPlugin {
    const NAME: &'static str = "Amphion";
    const VENDOR: &'static str = "Amphion";
    const URL: &'static str = "https://github.com/Yikai-Liao/amphion";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];
    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        _: &AudioIOLayout,
        config: &BufferConfig,
        _: &mut impl InitContext<Self>,
    ) -> bool {
        let patch = self.params.patch();
        let existing_coproc = self
            .synth
            .as_mut()
            .and_then(|prev| prev.set_body_coprocessor(None));
        let Ok(mut synth) = AmphionSynth::new(
            f64::from(config.sample_rate),
            MAX_BLOCK_FRAMES,
            patch.clone(),
        ) else {
            if let Some(prev) = self.synth.as_mut() {
                prev.set_body_coprocessor(existing_coproc);
            }
            return false;
        };
        if self.gpu_enabled {
            let coproc = existing_coproc.unwrap_or_else(|| Box::new(GpuBodyCoProcessor::new()));
            synth.set_body_coprocessor(Some(coproc));
        }
        self.synth = Some(synth);
        self.host_patch = Some(patch);
        self.gpu_blocks_used = 0;
        self.cpu_blocks_used = 0;
        true
    }

    fn reset(&mut self) {
        if let Some(synth) = self.synth.as_mut() {
            synth.reset();
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let (left, right) = buffer.as_slice().split_at_mut(1);
        self.render(left[0], right[0], || context.next_event())
    }
}

impl Vst3Plugin for AmphionPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"AMPHIONVST3\0\0\0\0\x01";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Instrument, Vst3SubCategory::Synth];
}

impl ClapPlugin for AmphionPlugin {
    const CLAP_ID: &'static str = "org.amphion.instrument";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Physical modeling instrument");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Instrument,
        ClapFeature::Synthesizer,
        ClapFeature::Stereo,
    ];
}

#[allow(semicolon_in_expressions_from_non_local_macros)]
mod plugin_exports {
    use super::*;
    nih_export_vst3!(AmphionPlugin);
    nih_export_clap!(AmphionPlugin);
}
pub use plugin_exports::*;
