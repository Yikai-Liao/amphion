//! Headless standard VST3 and CLAP integration for all registered Amphion physical instruments.
//!
//! # Design & Invariants
//! - **Zero Custom GUI**: Exposes a clean 12-macro + 1-instrument-selector generic host UI
//!   (`exciter.*`, `resonator.*`, `body.*` including `"body.room_mix"`, `perf.damping_pedal`,
//!   and `"instrument.id"` covering all 12 [`InstrumentId`]s).
//! - **Constant DAW Latency (`#50 F6`)**: Declares constant `128`-sample latency once in
//!   [`Plugin::initialize`] when GPU is enabled and available (`0` when disabled/unavailable),
//!   applying a zero-alloc 128-sample delay ring on `CpuSimdNative` tracks so switching
//!   instruments NEVER triggers `RestartFlags::kLatencyChanged` DAW dropouts and all symphony
//!   tracks remain sample-phase-aligned.
//! - **Strict Audio-Thread RT Safety (`#50 F1, F6, F7`)**: Fixed-128f ring-framer handles
//!   arbitrary variable DAW block sizes (`1..N`, mid-block MIDI splits, sample-accurate
//!   automation, loop wraps) plus `channels < 2` / `len == 0` guards; instrument switching
//!   and old-engine/GPU-slot disposal execute strictly off the audio thread.

#![forbid(unsafe_code)]

use amphion_core::instruments::{InstrumentId, PresetError, parse_and_apply_preset};
use amphion_core::{MacroParams, PARAM_METADATA};
use nih_plug::prelude::*;
use std::sync::Arc;

mod bundle;
mod engine;

pub use bundle::{BundlePlatform, package_bundle};
pub use engine::GPU_BLOCK_FRAMES;

use engine::{ActiveEngine, SwitchClient, build_engine, probe_gpu_scheduler_available};

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
enum PluginInstrument {
    #[id = "concert_piano"]
    #[name = "Concert Piano"]
    ConcertPiano,
    #[id = "harpsichord"]
    #[name = "Harpsichord"]
    Harpsichord,
    #[id = "concert_violin"]
    #[name = "Concert Violin"]
    ConcertViolin,
    #[id = "bowed_cello"]
    #[name = "Bowed Cello"]
    BowedCello,
    #[id = "erhu"]
    #[name = "Erhu"]
    Erhu,
    #[id = "classical_guitar"]
    #[name = "Classical Guitar"]
    ClassicalGuitar,
    #[id = "guzheng"]
    #[name = "Guzheng"]
    Guzheng,
    #[id = "pipa"]
    #[name = "Pipa"]
    Pipa,
    #[id = "snare_drum"]
    #[name = "Snare Drum"]
    SnareDrum,
    #[id = "timpani"]
    #[name = "Timpani"]
    Timpani,
    #[id = "marimba"]
    #[name = "Marimba"]
    Marimba,
    #[id = "bronze_gong"]
    #[name = "Bronze Gong"]
    BronzeGong,
}

impl PluginInstrument {
    #[inline]
    const fn from_instrument_id(id: InstrumentId) -> Self {
        match id {
            InstrumentId::ConcertPiano => Self::ConcertPiano,
            InstrumentId::Harpsichord => Self::Harpsichord,
            InstrumentId::ConcertViolin => Self::ConcertViolin,
            InstrumentId::BowedCello => Self::BowedCello,
            InstrumentId::Erhu => Self::Erhu,
            InstrumentId::ClassicalGuitar => Self::ClassicalGuitar,
            InstrumentId::Guzheng => Self::Guzheng,
            InstrumentId::Pipa => Self::Pipa,
            InstrumentId::SnareDrum => Self::SnareDrum,
            InstrumentId::Timpani => Self::Timpani,
            InstrumentId::Marimba => Self::Marimba,
            InstrumentId::BronzeGong => Self::BronzeGong,
        }
    }

    #[inline]
    const fn to_instrument_id(self) -> InstrumentId {
        match self {
            Self::ConcertPiano => InstrumentId::ConcertPiano,
            Self::Harpsichord => InstrumentId::Harpsichord,
            Self::ConcertViolin => InstrumentId::ConcertViolin,
            Self::BowedCello => InstrumentId::BowedCello,
            Self::Erhu => InstrumentId::Erhu,
            Self::ClassicalGuitar => InstrumentId::ClassicalGuitar,
            Self::Guzheng => InstrumentId::Guzheng,
            Self::Pipa => InstrumentId::Pipa,
            Self::SnareDrum => InstrumentId::SnareDrum,
            Self::Timpani => InstrumentId::Timpani,
            Self::Marimba => InstrumentId::Marimba,
            Self::BronzeGong => InstrumentId::BronzeGong,
        }
    }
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
            #[id = "instrument.id"]
            instrument: EnumParam<PluginInstrument>,
        }
        impl Default for AmphionParams {
            fn default() -> Self {
                Self {
                    $($group: $ty::default(),)+
                    instrument: EnumParam::new("Instrument", PluginInstrument::ConcertPiano),
                }
            }
        }
        impl AmphionParams {
            fn with_instrument(id: InstrumentId) -> Self {
                Self {
                    $($group: $ty::default(),)+
                    instrument: EnumParam::new(
                        "Instrument",
                        PluginInstrument::from_instrument_id(id),
                    ),
                }
            }

            #[inline]
            fn macros(&self) -> MacroParams {
                MacroParams { $($($field: f64::from(self.$group.$field.value()),)+)+ }
            }

            #[inline]
            fn instrument_id(&self) -> InstrumentId {
                self.instrument.value().to_instrument_id()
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
        room_mix, 10, "body.room_mix"
    };
    performance, PerformanceParams, "Performance" {
        perf_damping_pedal, 11, "perf.damping_pedal"
    };
}

/// Headless VST3/CLAP plugin hosting all 12 registered Amphion physical instruments over
/// [`amphion_gpu::SharedGpuScheduler`] (`ConcertPiano`) and CPU `fearless_simd` (`CpuSimdNative`).
pub struct AmphionPlugin {
    params: Arc<AmphionParams>,
    engine: Option<ActiveEngine>,
    switch_client: Option<SwitchClient>,
    target_instrument: InstrumentId,
    midi_state: MidiChannelState,
    last_macros: Option<MacroParams>,
    last_switch_error: Option<&'static str>,
    prev_host_instrument: InstrumentId,
    prev_host_macros: MacroParams,
    override_instrument: Option<InstrumentId>,
    override_macros: Option<MacroParams>,
    gpu_enabled: bool,
    latency_samples: u32,
    gpu_blocks_used: u64,
    cpu_blocks_used: u64,
    deadline_misses: u64,
}

#[derive(Clone, Copy, Debug)]
struct MidiChannelState {
    rpn_msb: [u8; 16],
    rpn_lsb: [u8; 16],
    bend_semi_msb: [u8; 16],
    bend_semi_lsb: [u8; 16],
    bend_range_semi: [f64; 16],
}

impl Default for MidiChannelState {
    fn default() -> Self {
        Self {
            rpn_msb: [127; 16],
            rpn_lsb: [127; 16],
            bend_semi_msb: [2; 16],
            bend_semi_lsb: [0; 16],
            bend_range_semi: [2.0; 16],
        }
    }
}

impl MidiChannelState {
    #[inline]
    fn update_bend_range(&mut self, ch: usize) {
        self.bend_range_semi[ch] =
            (f64::from(self.bend_semi_msb[ch]) + f64::from(self.bend_semi_lsb[ch]) / 100.0)
                .clamp(0.5, 24.0);
    }
}

impl Default for AmphionPlugin {
    fn default() -> Self {
        Self::with_instrument(InstrumentId::ConcertPiano)
    }
}

impl AmphionPlugin {
    /// Constructs an uninitialized plugin pre-selected to `instrument`.
    pub fn with_instrument(instrument: InstrumentId) -> Self {
        let params = Arc::new(AmphionParams::with_instrument(instrument));
        let initial_macros = params.macros();
        Self {
            params,
            engine: None,
            switch_client: None,
            target_instrument: instrument,
            midi_state: MidiChannelState::default(),
            last_macros: None,
            last_switch_error: None,
            prev_host_instrument: instrument,
            prev_host_macros: initial_macros,
            override_instrument: None,
            override_macros: None,
            gpu_enabled: true,
            latency_samples: 0,
            gpu_blocks_used: 0,
            cpu_blocks_used: 0,
            deadline_misses: 0,
        }
    }

    /// Enables or bypasses GPU acceleration on the next [`Plugin::initialize`] call.
    pub fn set_gpu_enabled(&mut self, enabled: bool) {
        self.gpu_enabled = enabled;
    }

    /// Programmatically selects a registered [`InstrumentId`] (zero-alloc; safe to call before
    /// `initialize()` or live during `render()`, automatically yielding to host automation).
    pub fn set_instrument(&mut self, instrument: InstrumentId) {
        self.override_instrument = Some(instrument);
    }

    /// Programmatically updates `"body.room_mix"` in `[0.0, 1.0]` (zero-alloc; automatically
    /// yields whenever host automation moves parameters).
    pub fn set_room_mix(&mut self, room_mix: f64) {
        let clamped = if room_mix.is_finite() {
            room_mix.clamp(0.0, 1.0)
        } else {
            amphion_core::DEFAULT_ROOM_MIX
        };
        let mut next = self.override_macros.unwrap_or_else(|| self.params.macros());
        next.room_mix = clamped;
        self.override_macros = Some(next);
    }

    /// Programmatically updates all 12 normalized macro parameters (zero-alloc).
    pub fn set_macros(&mut self, macros: MacroParams) {
        self.override_macros = Some(macros.sanitized());
    }

    #[inline]
    fn resolved_instrument(&mut self) -> InstrumentId {
        let host_id = self.params.instrument_id();
        if host_id != self.prev_host_instrument {
            self.prev_host_instrument = host_id;
            self.override_instrument = None;
        }
        self.override_instrument.unwrap_or(host_id)
    }

    #[inline]
    fn resolved_macros(&mut self) -> MacroParams {
        let host_macros = self.params.macros();
        if host_macros != self.prev_host_macros {
            self.prev_host_macros = host_macros;
            self.override_macros = None;
        }
        self.override_macros.unwrap_or(host_macros)
    }

    /// Cold-path application of a strictly validated UTF-8 JSON [`amphion_core::instruments::PhysicalCalibrationPreset`]
    /// onto the currently active instrument engine.
    pub fn apply_preset_json(&mut self, json: &str) -> Result<(), PresetError> {
        let Some(engine) = self.engine.as_mut() else {
            return Err(PresetError::ApplyFailed("plugin has not been initialized"));
        };
        let id = engine.instrument_id();
        parse_and_apply_preset(id, engine.as_instrument_mut(), json)
    }

    /// Returns the currently selected [`InstrumentId`] parameter value.
    #[inline]
    pub fn selected_instrument(&self) -> InstrumentId {
        self.override_instrument
            .unwrap_or_else(|| self.params.instrument_id())
    }

    /// Returns the currently executing [`InstrumentId`] on the audio thread (may briefly lag
    /// [`Self::selected_instrument`] while an off-audio-thread switch completes).
    #[inline]
    pub fn active_instrument(&self) -> Option<InstrumentId> {
        self.engine.as_ref().map(ActiveEngine::instrument_id)
    }

    /// Returns true while an off-audio-thread instrument switch is in flight.
    #[inline]
    pub fn is_switch_pending(&self) -> bool {
        self.switch_client
            .as_ref()
            .is_some_and(SwitchClient::is_switch_pending)
    }

    /// Returns the most recent off-audio-thread instrument switch or live macro error.
    #[inline]
    pub fn last_switch_error(&self) -> Option<&'static str> {
        self.last_switch_error
    }

    /// Returns the constant latency (in samples) declared to the DAW host in [`Plugin::initialize`].
    #[inline]
    pub fn latency_samples(&self) -> u32 {
        self.latency_samples
    }

    /// Returns the number of fixed 128-frame blocks rendered by [`amphion_gpu::SharedGpuScheduler`].
    #[inline]
    pub fn gpu_blocks_used(&self) -> u64 {
        self.gpu_blocks_used
    }

    /// Returns the number of audio blocks rendered by CPU SIMD (or GPU miss fallback).
    #[inline]
    pub fn cpu_blocks_used(&self) -> u64 {
        self.cpu_blocks_used
    }

    /// Returns cumulative GPU deadline misses observed on the audio thread.
    #[inline]
    pub fn deadline_misses(&self) -> u64 {
        self.deadline_misses
    }

    /// Renders arbitrary-length stereo slices (`0..N` frames) through the exact same wait-free,
    /// allocation-free, panic-free path as [`Plugin::process`].
    pub fn render(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        mut next_event: impl FnMut() -> Option<NoteEvent<()>>,
    ) -> ProcessStatus {
        let total_frames = left.len().min(right.len());
        if total_frames == 0 {
            return ProcessStatus::KeepAlive;
        }
        if self.engine.is_none() {
            left[..total_frames].fill(0.0);
            right[..total_frames].fill(0.0);
            return ProcessStatus::Error("Amphion has not been initialized");
        }

        let macros = self.resolved_macros();

        // 1. Poll wait-free off-audio-thread instrument switch completion (retiring old engine
        //    to the background reaper thread so audio thread NEVER drops engines/GPU slots).
        let mut pending_error: Option<&'static str> = None;
        if let Some(client) = self.switch_client.as_mut() {
            match client.poll_swap(&mut self.engine, &macros) {
                Ok(true) => {
                    self.last_macros = Some(macros);
                    self.last_switch_error = None;
                }
                Ok(false) => {}
                Err(err) => {
                    self.last_switch_error = Some(err);
                    pending_error = Some(err);
                }
            }
            if let Some(err) = client.take_switch_error() {
                self.last_switch_error = Some(err);
                pending_error = Some(err);
            }
        }

        // 2. Detect host instrument selector changes and request an off-audio-thread rebuild.
        let requested_id = self.resolved_instrument();
        if requested_id != self.target_instrument {
            self.target_instrument = requested_id;
            self.last_switch_error = None;
            if let Some(client) = self.switch_client.as_ref() {
                client.request_switch(requested_id);
            }
        }

        let Some(engine) = self.engine.as_mut() else {
            left[..total_frames].fill(0.0);
            right[..total_frames].fill(0.0);
            return ProcessStatus::Error("Amphion has not been initialized");
        };

        // 3. Apply sanitized 12-param macros (including live smooth GPU `body.room_mix`).
        if self.last_macros.as_ref() != Some(&macros) {
            if let Err(err) = engine.set_macros(&macros) {
                self.last_switch_error = Some(err);
                left[..total_frames].fill(0.0);
                right[..total_frames].fill(0.0);
                return ProcessStatus::Error(err);
            }
            self.last_macros = Some(macros);
        }

        // 4. Sample-accurate MIDI event dispatch over arbitrary sub-block lengths (`1..N`).
        let mut cursor = 0usize;
        let mut event = next_event();
        while cursor < total_frames {
            while event
                .as_ref()
                .is_some_and(|e| e.timing() as usize <= cursor)
            {
                if let Some(ev) = event.take() {
                    dispatch_midi_event(engine, &mut self.midi_state, ev);
                }
                event = next_event();
            }
            let end = event
                .as_ref()
                .map_or(total_frames, |e| e.timing() as usize)
                .clamp(cursor, total_frames);
            if end > cursor {
                let c = engine.process_slice(&mut left[cursor..end], &mut right[cursor..end]);
                self.gpu_blocks_used = self.gpu_blocks_used.saturating_add(c.gpu_blocks);
                self.cpu_blocks_used = self.cpu_blocks_used.saturating_add(c.cpu_blocks);
                self.deadline_misses = self.deadline_misses.saturating_add(c.deadline_misses);
            }
            cursor = end;
        }
        // Drain any trailing events stamped at `timing >= total_frames` only if at boundary.
        while event
            .as_ref()
            .is_some_and(|e| e.timing() as usize <= total_frames)
        {
            if let Some(ev) = event.take() {
                dispatch_midi_event(engine, &mut self.midi_state, ev);
            }
            event = next_event();
        }
        if let Some(err) = pending_error {
            ProcessStatus::Error(err)
        } else {
            ProcessStatus::KeepAlive
        }
    }
}

#[inline]
fn dispatch_midi_event(
    engine: &mut ActiveEngine,
    midi: &mut MidiChannelState,
    event: NoteEvent<()>,
) {
    match event {
        NoteEvent::NoteOn {
            channel,
            note,
            velocity,
            ..
        } => {
            if !velocity.is_finite() || velocity <= 0.0 {
                engine.note_off_channel(channel, note);
            } else {
                engine.note_on_channel(channel, note, f64::from(velocity));
            }
        }
        NoteEvent::NoteOff { channel, note, .. } | NoteEvent::Choke { channel, note, .. } => {
            engine.note_off_channel(channel, note);
        }
        NoteEvent::PolyPressure { pressure, .. } => {
            engine.set_expression(f64::from(pressure));
        }
        NoteEvent::MidiCC {
            channel, cc, value, ..
        } => {
            let ch = usize::from(channel.min(15));
            let clamped = value.clamp(0.0, 1.0);
            let v = f64::from(clamped);
            let byte = (clamped * 127.0).round() as u8;
            match cc {
                101 => midi.rpn_msb[ch] = byte,
                100 => midi.rpn_lsb[ch] = byte,
                6 if midi.rpn_msb[ch] == 0 && midi.rpn_lsb[ch] == 0 => {
                    midi.bend_semi_msb[ch] = byte;
                    midi.update_bend_range(ch);
                }
                38 if midi.rpn_msb[ch] == 0 && midi.rpn_lsb[ch] == 0 => {
                    midi.bend_semi_lsb[ch] = byte;
                    midi.update_bend_range(ch);
                }
                2 | 11 => engine.set_expression(v),
                64 => engine.set_pedal(v),
                66 => engine.set_sostenuto(v),
                67 => engine.set_una_corda(v),
                120 => engine.reset(),
                123 => {
                    for n in 0..=127_u8 {
                        engine.note_off_channel(channel, n);
                    }
                }
                _ => {}
            }
        }
        NoteEvent::MidiPitchBend { channel, value, .. } => {
            let ch = usize::from(channel.min(15));
            let norm = f64::from(value.clamp(0.0, 1.0)) * 2.0 - 1.0;
            engine.set_channel_pitch_bend(channel, norm * midi.bend_range_semi[ch]);
        }
        _ => {}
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
        context: &mut impl InitContext<Self>,
    ) -> bool {
        let sample_rate_hz = f64::from(config.sample_rate);
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return false;
        }
        let id = self.resolved_instrument();
        let macros = self.resolved_macros();
        let use_gpu = self.gpu_enabled && probe_gpu_scheduler_available();
        let constant_latency = use_gpu;

        let Ok(engine) = build_engine(id, sample_rate_hz, use_gpu, constant_latency, &macros)
        else {
            return false;
        };
        let Ok(switch_client) =
            SwitchClient::new(id, sample_rate_hz, use_gpu, constant_latency)
        else {
            return false;
        };

        let latency = if constant_latency {
            GPU_BLOCK_FRAMES as u32
        } else {
            0
        };
        context.set_latency_samples(latency);

        self.engine = Some(engine);
        self.switch_client = Some(switch_client);
        self.target_instrument = id;
        self.midi_state = MidiChannelState::default();
        self.last_macros = Some(macros);
        self.last_switch_error = None;
        self.latency_samples = latency;
        self.gpu_blocks_used = 0;
        self.cpu_blocks_used = 0;
        self.deadline_misses = 0;
        true
    }

    fn reset(&mut self) {
        if let Some(engine) = self.engine.as_mut() {
            engine.reset();
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let frames = buffer.samples();
        if frames == 0 {
            return ProcessStatus::KeepAlive;
        }
        let slices = buffer.as_slice();
        if slices.len() < 2 {
            for ch in slices.iter_mut() {
                ch.fill(0.0);
            }
            return ProcessStatus::KeepAlive;
        }
        let (left, right) = slices.split_at_mut(1);
        self.render(&mut left[0][..frames], &mut right[0][..frames], || {
            context.next_event()
        })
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
