//! Steinberg VST3 integration for the Amphion physical instrument.

#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case)]
#![allow(unsafe_op_in_unsafe_fn)]

use amphion_core::{
    AmphionSynth, Archetype, BodyCoProcessor, MacroParams, NullProbe, PARAM_METADATA, PatchState,
};
use std::ffi::{c_char, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use vst3::{Class, ComRef, ComWrapper, Steinberg::Vst::*, Steinberg::*, uid};

const PLUGIN_NAME: &str = "Amphion";
/// Stable class identifier for the audio component.
pub const COMPONENT_CLASS_ID: TUID = uid(0x414d_5048, 0x494f_4e56, 0x5354_3300, 0x0000_0001);
/// Stable class identifier for the edit controller.
pub const CONTROLLER_CLASS_ID: TUID = uid(0x414d_5048, 0x494f_4e56, 0x5354_3300, 0x0000_0002);

type BodyFactory = fn() -> Box<dyn BodyCoProcessor>;
static BODY_FACTORY: OnceLock<Mutex<Option<BodyFactory>>> = OnceLock::new();

/// Installs or clears the process-wide body processor factory used on activation.
///
/// The factory runs on the host lifecycle thread when a component becomes
/// active. It should prepare expensive resources in its constructor. Existing
/// active components are unaffected until their next activation.
pub fn set_body_coprocessor_factory(factory: Option<fn() -> Box<dyn BodyCoProcessor>>) {
    let slot = BODY_FACTORY.get_or_init(|| Mutex::new(None));
    if let Ok(mut current) = slot.lock() {
        *current = factory;
    }
}

/// Platform used to select the official VST3 bundle directory layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundlePlatform {
    /// Linux ELF module bundle.
    LinuxX86_64,
    /// macOS universal or architecture-specific module bundle.
    MacOS,
    /// Windows x64 module bundle.
    WindowsX86_64,
}

/// Copies a compiled module into a standard Steinberg VST3 bundle.
///
/// The source library must already exist. This function creates the platform
/// directory layout and writes the macOS bundle metadata where applicable.
pub fn package_bundle(
    library: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    platform: BundlePlatform,
) -> std::io::Result<PathBuf> {
    let bundle = destination.as_ref().join("Amphion.vst3");
    let (relative, filename) = match platform {
        BundlePlatform::LinuxX86_64 => ("Contents/x86_64-linux", "Amphion.so"),
        BundlePlatform::MacOS => ("Contents/MacOS", "Amphion"),
        BundlePlatform::WindowsX86_64 => ("Contents/x86_64-win", "Amphion.vst3"),
    };
    let module = bundle.join(relative).join(filename);
    fs::create_dir_all(module.parent().expect("module has a parent"))?;
    fs::copy(library, &module)?;
    if platform == BundlePlatform::MacOS {
        let contents = bundle.join("Contents");
        fs::write(contents.join("PkgInfo"), b"BNDL????")?;
        fs::write(
            contents.join("Info.plist"),
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\"><dict><key>CFBundleExecutable</key><string>Amphion</string><key>CFBundleIdentifier</key><string>org.amphion.vst3</string><key>CFBundleName</key><string>Amphion</string><key>CFBundlePackageType</key><string>BNDL</string></dict></plist>\n",
        )?;
    }
    Ok(bundle)
}

/// Converts a normalized parameter into readable host text.
pub fn format_parameter(id: u32, value: f64) -> Option<String> {
    let bounded = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if id == amphion_core::ARCHETYPE_PARAM_ID {
        let index = (bounded * 3.0).round() as usize;
        return Some(
            [
                "Concert Piano",
                "Bowed Cello",
                "Bronze Gong",
                "Snare Membrane",
            ][index]
                .to_owned(),
        );
    }
    PARAM_METADATA
        .iter()
        .find(|metadata| metadata.param_id() == id)
        .map(|_| format!("{:.0}%", bounded * 100.0))
}

/// Parses host text into a normalized parameter value.
pub fn parse_parameter(id: u32, text: &str) -> Option<f64> {
    if id == amphion_core::ARCHETYPE_PARAM_ID {
        return [
            "Concert Piano",
            "Bowed Cello",
            "Bronze Gong",
            "Snare Membrane",
        ]
        .iter()
        .position(|name| name.eq_ignore_ascii_case(text.trim()))
        .map(|index| index as f64 / 3.0);
    }
    if PARAM_METADATA
        .iter()
        .any(|metadata| metadata.param_id() == id)
    {
        let number = text
            .trim()
            .strip_suffix('%')
            .unwrap_or(text.trim())
            .trim()
            .parse::<f64>()
            .ok()?;
        let normalized = if text.trim().ends_with('%') {
            number / 100.0
        } else {
            number
        };
        return (normalized.is_finite() && (0.0..=1.0).contains(&normalized)).then_some(normalized);
    }
    None
}

fn copy_wide(source: &str, target: &mut [TChar]) {
    target.fill(0);
    for (slot, value) in target.iter_mut().zip(source.encode_utf16()) {
        *slot = value as TChar;
    }
}

fn copy_c(source: &str, target: &mut [c_char]) {
    target.fill(0);
    for (slot, value) in target.iter_mut().zip(source.bytes()) {
        *slot = value as c_char;
    }
}

unsafe fn read_patch_state(stream_pointer: *mut IBStream) -> Result<PatchState, tresult> {
    if stream_pointer.is_null() {
        return Err(kInvalidArgument);
    }
    let Some(stream) = ComRef::from_raw(stream_pointer) else {
        return Err(kInvalidArgument);
    };
    let mut bytes = Vec::with_capacity(4096);
    let mut chunk = [0u8; 1024];
    loop {
        let mut read = 0;
        let status = stream.read(chunk.as_mut_ptr().cast(), chunk.len() as i32, &mut read);
        if read < 0 || bytes.len().saturating_add(read as usize) > 65_536 {
            return Err(kInvalidArgument);
        }
        bytes.extend_from_slice(&chunk[..read as usize]);
        if status != kResultOk || read == 0 {
            break;
        }
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| kInvalidArgument)?;
    let patch = serde_json::from_str::<PatchState>(text).map_err(|_| kInvalidArgument)?;
    if !patch.params.is_valid()
        || amphion_core::canonical_patch_json(&patch).ok().as_deref() != Some(text)
    {
        return Err(kInvalidArgument);
    }
    Ok(patch)
}

unsafe fn write_patch_state(stream_pointer: *mut IBStream, patch: &PatchState) -> tresult {
    if stream_pointer.is_null() {
        return kInvalidArgument;
    }
    let Some(stream) = ComRef::from_raw(stream_pointer) else {
        return kInvalidArgument;
    };
    let Ok(bytes) = amphion_core::canonical_patch_json(patch) else {
        return kInternalError;
    };
    let mut written = 0;
    let result = stream.write(
        bytes.as_ptr().cast_mut().cast(),
        bytes.len() as i32,
        &mut written,
    );
    if result == kResultOk && written as usize == bytes.len() {
        kResultOk
    } else {
        kInternalError
    }
}

fn initial_patch() -> PatchState {
    PatchState {
        archetype: Archetype::ConcertPiano,
        params: MacroParams::default(),
    }
}

#[derive(Clone, Copy)]
struct TimedCommand {
    frame: usize,
    kind: u8,
    id: u32,
    value: f64,
    number: u8,
    auxiliary: u8,
}

impl TimedCommand {
    const EMPTY: Self = Self {
        frame: 0,
        kind: 0,
        id: 0,
        value: 0.0,
        number: 0,
        auxiliary: 0,
    };
}

const MAX_HOST_EVENTS_PER_BLOCK: usize = 512;

fn queue_command(
    commands: &mut [TimedCommand; MAX_HOST_EVENTS_PER_BLOCK],
    count: &mut usize,
    command: TimedCommand,
) {
    if *count < commands.len() {
        commands[*count] = command;
        *count += 1;
    }
}

fn sort_commands(commands: &mut [TimedCommand; MAX_HOST_EVENTS_PER_BLOCK], count: usize) {
    for index in 1..count {
        let item = commands[index];
        let mut destination = index;
        while destination > 0 && commands[destination - 1].frame > item.frame {
            commands[destination] = commands[destination - 1];
            destination -= 1;
        }
        commands[destination] = item;
    }
}

fn apply_command(synth: &mut AmphionSynth, command: TimedCommand) {
    match command.kind {
        1 => synth.note_on(command.number, command.value),
        2 => synth.note_off(command.number),
        3 => synth.control_change(command.number, command.auxiliary),
        4 => synth.set_pitch_bend(command.value),
        5 if command.id == amphion_core::ARCHETYPE_PARAM_ID => {
            let archetype = match (command.value.clamp(0.0, 1.0) * 3.0).round() as u32 {
                0 => Archetype::ConcertPiano,
                1 => Archetype::BowedCello,
                2 => Archetype::BronzeGong,
                _ => Archetype::SnareMembrane,
            };
            let mut patch = synth.patch().clone();
            patch.archetype = archetype;
            synth.set_patch(patch);
        }
        5 => {
            synth.set_macro_param(command.id, command.value);
        }
        _ => {}
    }
}

fn render_segment(
    synth: &mut AmphionSynth,
    left: &mut [f32],
    right: &mut [f32],
    probe: &mut NullProbe,
) {
    if !left.is_empty() {
        synth.process_block(left, right, probe);
    }
}

struct Processor {
    synth: std::cell::UnsafeCell<AmphionSynth>,
    sample_rate: AtomicU64,
    max_frames: AtomicU64,
}

// The VST3 host serializes lifecycle calls against process. The audio callback
// owns mutable synthesis access through UnsafeCell while process is running.
unsafe impl Sync for Processor {}

impl Processor {
    fn new() -> Option<Self> {
        Some(Self {
            synth: std::cell::UnsafeCell::new(
                AmphionSynth::new(48_000.0, amphion_core::MAX_BLOCK_FRAMES, initial_patch())
                    .ok()?,
            ),
            sample_rate: AtomicU64::new(48_000.0f64.to_bits()),
            max_frames: AtomicU64::new(amphion_core::MAX_BLOCK_FRAMES as u64),
        })
    }
}

impl Class for Processor {
    type Interfaces = (IComponent, IAudioProcessor);
}

impl IPluginBaseTrait for Processor {
    unsafe fn initialize(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }
    unsafe fn terminate(&self) -> tresult {
        kResultOk
    }
}

impl IComponentTrait for Processor {
    unsafe fn getControllerClassId(&self, id: *mut TUID) -> tresult {
        if id.is_null() {
            return kInvalidArgument;
        }
        *id = CONTROLLER_CLASS_ID;
        kResultOk
    }
    unsafe fn setIoMode(&self, _mode: IoMode) -> tresult {
        kResultOk
    }
    unsafe fn getBusCount(&self, media: MediaType, direction: BusDirection) -> i32 {
        match (media as MediaTypes, direction as BusDirections) {
            (MediaTypes_::kAudio, BusDirections_::kOutput) => 1,
            (MediaTypes_::kEvent, BusDirections_::kInput) => 1,
            _ => 0,
        }
    }
    unsafe fn getBusInfo(
        &self,
        media: MediaType,
        direction: BusDirection,
        index: i32,
        bus: *mut BusInfo,
    ) -> tresult {
        if bus.is_null() || index != 0 {
            return kInvalidArgument;
        }
        let bus = &mut *bus;
        bus.mediaType = media;
        bus.direction = direction;
        bus.busType = BusTypes_::kMain as BusType;
        bus.flags = BusInfo_::BusFlags_::kDefaultActive;
        match (media as MediaTypes, direction as BusDirections) {
            (MediaTypes_::kAudio, BusDirections_::kOutput) => {
                bus.channelCount = 2;
                copy_wide("Stereo Output", &mut bus.name);
            }
            (MediaTypes_::kEvent, BusDirections_::kInput) => {
                bus.channelCount = 16;
                copy_wide("MIDI Input", &mut bus.name);
            }
            _ => return kInvalidArgument,
        }
        kResultOk
    }
    unsafe fn getRoutingInfo(
        &self,
        _input: *mut RoutingInfo,
        _output: *mut RoutingInfo,
    ) -> tresult {
        kNotImplemented
    }
    unsafe fn activateBus(
        &self,
        _media: MediaType,
        _direction: BusDirection,
        _index: i32,
        _state: TBool,
    ) -> tresult {
        kResultOk
    }
    unsafe fn setActive(&self, state: TBool) -> tresult {
        if state != 0 {
            let factory = BODY_FACTORY
                .get()
                .and_then(|slot| slot.lock().ok().and_then(|value| *value));
            if let Some(factory) = factory {
                (&mut *self.synth.get()).set_body_coprocessor(Some(factory()));
            }
        }
        kResultOk
    }
    unsafe fn setState(&self, state: *mut IBStream) -> tresult {
        match read_patch_state(state) {
            Ok(patch) => {
                (&mut *self.synth.get()).set_patch(patch);
                kResultOk
            }
            Err(error) => error,
        }
    }
    unsafe fn getState(&self, state: *mut IBStream) -> tresult {
        write_patch_state(state, (&*self.synth.get()).patch())
    }
}

impl IAudioProcessorTrait for Processor {
    unsafe fn setBusArrangements(
        &self,
        _inputs: *mut SpeakerArrangement,
        input_count: i32,
        outputs: *mut SpeakerArrangement,
        output_count: i32,
    ) -> tresult {
        if input_count == 0
            && output_count == 1
            && !outputs.is_null()
            && *outputs == SpeakerArr::kStereo
        {
            kResultOk
        } else {
            kResultFalse
        }
    }
    unsafe fn getBusArrangement(
        &self,
        direction: BusDirection,
        index: i32,
        arrangement: *mut SpeakerArrangement,
    ) -> tresult {
        if index != 0
            || direction as BusDirections != BusDirections_::kOutput
            || arrangement.is_null()
        {
            return kInvalidArgument;
        }
        *arrangement = SpeakerArr::kStereo;
        kResultOk
    }
    unsafe fn canProcessSampleSize(&self, size: i32) -> tresult {
        if size == SymbolicSampleSizes_::kSample32 as i32
            || size == SymbolicSampleSizes_::kSample64 as i32
        {
            kResultOk
        } else {
            kInvalidArgument
        }
    }
    unsafe fn getLatencySamples(&self) -> u32 {
        0
    }
    unsafe fn setupProcessing(&self, setup: *mut ProcessSetup) -> tresult {
        if setup.is_null() {
            return kInvalidArgument;
        }
        let setup = &*setup;
        if !setup.sampleRate.is_finite()
            || setup.sampleRate <= 0.0
            || setup.maxSamplesPerBlock <= 0
            || setup.maxSamplesPerBlock as u64 > amphion_core::MAX_BLOCK_FRAMES as u64
        {
            return kInvalidArgument;
        }
        if (&mut *self.synth.get())
            .set_sample_rate(setup.sampleRate)
            .is_err()
        {
            return kInvalidArgument;
        }
        self.sample_rate
            .store(setup.sampleRate.to_bits(), Ordering::Relaxed);
        self.max_frames
            .store(setup.maxSamplesPerBlock as u64, Ordering::Relaxed);
        kResultOk
    }
    unsafe fn setProcessing(&self, _state: TBool) -> tresult {
        kResultOk
    }
    unsafe fn process(&self, data: *mut ProcessData) -> tresult {
        if data.is_null() {
            return kInvalidArgument;
        }
        let data = &mut *data;
        if data.numOutputs < 1
            || data.outputs.is_null()
            || data.numSamples < 0
            || data.numSamples as u64 > self.max_frames.load(Ordering::Relaxed)
        {
            return kInvalidArgument;
        }
        let outputs = slice::from_raw_parts_mut(data.outputs, data.numOutputs as usize);
        let bus = &mut outputs[0];
        if bus.numChannels != 2 {
            return kInvalidArgument;
        }
        let samples = data.numSamples as usize;
        let synth = &mut *self.synth.get();
        let mut commands = [TimedCommand::EMPTY; MAX_HOST_EVENTS_PER_BLOCK];
        let mut command_count = 0;
        if !data.inputEvents.is_null() {
            if let Some(events) = ComRef::from_raw(data.inputEvents) {
                for event_index in 0..events.getEventCount().max(0) {
                    let mut event = std::mem::MaybeUninit::<Event>::zeroed();
                    if events.getEvent(event_index, event.as_mut_ptr()) != kResultOk {
                        continue;
                    }
                    let event = event.assume_init();
                    let frame = (event.sampleOffset.max(0) as usize).min(samples);
                    let command = match event.r#type as Event_::EventTypes {
                        Event_::EventTypes_::kNoteOnEvent => {
                            let note = event.__field0.noteOn;
                            TimedCommand {
                                frame,
                                kind: 1,
                                number: note.pitch.clamp(0, 127) as u8,
                                value: f64::from(note.velocity),
                                ..TimedCommand::EMPTY
                            }
                        }
                        Event_::EventTypes_::kNoteOffEvent => {
                            let note = event.__field0.noteOff;
                            TimedCommand {
                                frame,
                                kind: 2,
                                number: note.pitch.clamp(0, 127) as u8,
                                ..TimedCommand::EMPTY
                            }
                        }
                        Event_::EventTypes_::kDataEvent => {
                            let midi = event.__field0.data;
                            if midi.size < 3 || midi.bytes.is_null() {
                                continue;
                            }
                            let message = slice::from_raw_parts(midi.bytes, 3);
                            match message[0] & 0xf0 {
                                0x80 => TimedCommand {
                                    frame,
                                    kind: 2,
                                    number: message[1].min(127),
                                    ..TimedCommand::EMPTY
                                },
                                0x90 if message[2] == 0 => TimedCommand {
                                    frame,
                                    kind: 2,
                                    number: message[1].min(127),
                                    ..TimedCommand::EMPTY
                                },
                                0x90 => TimedCommand {
                                    frame,
                                    kind: 1,
                                    number: message[1].min(127),
                                    value: f64::from(message[2].min(127)) / 127.0,
                                    ..TimedCommand::EMPTY
                                },
                                0xb0 => TimedCommand {
                                    frame,
                                    kind: 3,
                                    number: message[1],
                                    auxiliary: message[2],
                                    ..TimedCommand::EMPTY
                                },
                                0xe0 => {
                                    let value =
                                        u16::from(message[1]) | (u16::from(message[2]) << 7);
                                    TimedCommand {
                                        frame,
                                        kind: 4,
                                        value: (f64::from(value) - 8192.0) / 8192.0,
                                        ..TimedCommand::EMPTY
                                    }
                                }
                                _ => continue,
                            }
                        }
                        _ => continue,
                    };
                    queue_command(&mut commands, &mut command_count, command);
                }
            }
        }
        if !data.inputParameterChanges.is_null() {
            if let Some(changes) = ComRef::from_raw(data.inputParameterChanges) {
                for queue_index in 0..changes.getParameterCount().max(0) {
                    if let Some(queue) = ComRef::from_raw(changes.getParameterData(queue_index)) {
                        let id = queue.getParameterId();
                        for point_index in 0..queue.getPointCount().max(0) {
                            let mut sample = 0;
                            let mut value = 0.0;
                            if queue.getPoint(point_index, &mut sample, &mut value) == kResultOk {
                                queue_command(
                                    &mut commands,
                                    &mut command_count,
                                    TimedCommand {
                                        frame: (sample.max(0) as usize).min(samples),
                                        kind: 5,
                                        id,
                                        value,
                                        ..TimedCommand::EMPTY
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
        sort_commands(&mut commands, command_count);
        let mut probe = NullProbe;
        match data.symbolicSampleSize {
            x if x == SymbolicSampleSizes_::kSample32 as i32 => {
                let channels = slice::from_raw_parts_mut(bus.__field0.channelBuffers32, 2);
                let left = slice::from_raw_parts_mut(channels[0], samples);
                let right = slice::from_raw_parts_mut(channels[1], samples);
                let mut cursor = 0;
                for command in &commands[..command_count] {
                    let frame = command.frame.max(cursor);
                    render_segment(
                        synth,
                        &mut left[cursor..frame],
                        &mut right[cursor..frame],
                        &mut probe,
                    );
                    apply_command(synth, *command);
                    cursor = frame;
                }
                render_segment(synth, &mut left[cursor..], &mut right[cursor..], &mut probe);
            }
            x if x == SymbolicSampleSizes_::kSample64 as i32 => {
                let channels = slice::from_raw_parts_mut(bus.__field0.channelBuffers64, 2);
                let left = slice::from_raw_parts_mut(channels[0], samples);
                let right = slice::from_raw_parts_mut(channels[1], samples);
                // Render through fixed stack arrays to preserve the core f32 API.
                let mut l = [0.0f32; amphion_core::MAX_BLOCK_FRAMES];
                let mut r = [0.0f32; amphion_core::MAX_BLOCK_FRAMES];
                let mut cursor = 0;
                for command in &commands[..command_count] {
                    let frame = command.frame.max(cursor);
                    render_segment(
                        synth,
                        &mut l[cursor..frame],
                        &mut r[cursor..frame],
                        &mut probe,
                    );
                    apply_command(synth, *command);
                    cursor = frame;
                }
                render_segment(
                    synth,
                    &mut l[cursor..samples],
                    &mut r[cursor..samples],
                    &mut probe,
                );
                for index in 0..samples {
                    left[index] = f64::from(l[index]);
                    right[index] = f64::from(r[index]);
                }
            }
            _ => return kInvalidArgument,
        }
        kResultOk
    }
    unsafe fn getTailSamples(&self) -> u32 {
        u32::MAX
    }
}

struct Controller {
    values: [AtomicU64; 13],
}
impl Controller {
    fn new() -> Self {
        Self {
            values: std::array::from_fn(|index| {
                let value = PARAM_METADATA
                    .get(index)
                    .map_or(0.0, |item| item.default_value);
                AtomicU64::new(value.to_bits())
            }),
        }
    }
}
impl Class for Controller {
    type Interfaces = (IEditController, IUnitInfo);
}
impl IPluginBaseTrait for Controller {
    unsafe fn initialize(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }
    unsafe fn terminate(&self) -> tresult {
        kResultOk
    }
}
impl IEditControllerTrait for Controller {
    unsafe fn setComponentState(&self, state: *mut IBStream) -> tresult {
        self.setState(state)
    }
    unsafe fn setState(&self, state: *mut IBStream) -> tresult {
        let patch = match read_patch_state(state) {
            Ok(patch) => patch,
            Err(error) => return error,
        };
        for (slot, value) in self.values.iter().zip(patch.params.as_array()) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        let archetype: f64 = match patch.archetype {
            Archetype::ConcertPiano => 0.0,
            Archetype::BowedCello => 1.0 / 3.0,
            Archetype::BronzeGong => 2.0 / 3.0,
            Archetype::SnareMembrane => 1.0,
        };
        self.values[12].store(archetype.to_bits(), Ordering::Relaxed);
        kResultOk
    }
    unsafe fn getState(&self, state: *mut IBStream) -> tresult {
        let values = std::array::from_fn::<_, 12, _>(|index| {
            f64::from_bits(self.values[index].load(Ordering::Relaxed))
        });
        let params = MacroParams {
            exciter_hardness: values[0],
            exciter_position: values[1],
            exciter_friction: values[2],
            resonator_inharmonicity: values[3],
            resonator_decay_time: values[4],
            resonator_brightness: values[5],
            resonator_detune_stereo: values[6],
            body_coupling: values[7],
            body_size: values[8],
            body_nonlinearity: values[9],
            body_mic_distance: values[10],
            perf_damping_pedal: values[11],
        };
        let archetype =
            match (f64::from_bits(self.values[12].load(Ordering::Relaxed)) * 3.0).round() as u32 {
                0 => Archetype::ConcertPiano,
                1 => Archetype::BowedCello,
                2 => Archetype::BronzeGong,
                _ => Archetype::SnareMembrane,
            };
        write_patch_state(state, &PatchState { archetype, params })
    }
    unsafe fn getParameterCount(&self) -> i32 {
        13
    }
    unsafe fn getParameterInfo(&self, index: i32, info: *mut ParameterInfo) -> tresult {
        if info.is_null() || !(0..13).contains(&index) {
            return kInvalidArgument;
        }
        let item = &mut *info;
        if index < 12 {
            let metadata = PARAM_METADATA[index as usize];
            item.id = metadata.param_id();
            copy_wide(metadata.title, &mut item.title);
            copy_wide(metadata.title, &mut item.shortTitle);
            copy_wide(metadata.unit, &mut item.units);
            item.defaultNormalizedValue = metadata.default_value;
            item.stepCount = 0;
            item.unitId = match metadata.group {
                "Exciter" => 1,
                "Resonator" => 2,
                "Body" => 3,
                _ => 4,
            };
        } else {
            item.id = amphion_core::ARCHETYPE_PARAM_ID;
            copy_wide("Archetype", &mut item.title);
            copy_wide("Archetype", &mut item.shortTitle);
            copy_wide("", &mut item.units);
            item.defaultNormalizedValue = 0.0;
            item.stepCount = 3;
            item.unitId = 0;
        }
        item.flags = ParameterInfo_::ParameterFlags_::kCanAutomate;
        kResultOk
    }
    unsafe fn getParamStringByValue(
        &self,
        id: ParamID,
        value: ParamValue,
        string: *mut String128,
    ) -> tresult {
        if string.is_null() {
            return kInvalidArgument;
        }
        let Some(text) = format_parameter(id, value) else {
            return kInvalidArgument;
        };
        copy_wide(&text, &mut *string);
        kResultOk
    }
    unsafe fn getParamValueByString(
        &self,
        id: ParamID,
        string: *mut TChar,
        value: *mut ParamValue,
    ) -> tresult {
        if string.is_null() || value.is_null() {
            return kInvalidArgument;
        }
        let input = slice::from_raw_parts(string as *const u16, 128);
        let end = input.iter().position(|unit| *unit == 0).unwrap_or(128);
        let Ok(text) = String::from_utf16(&input[..end]) else {
            return kInvalidArgument;
        };
        let Some(parsed) = parse_parameter(id, &text) else {
            return kInvalidArgument;
        };
        *value = parsed;
        kResultOk
    }
    unsafe fn normalizedParamToPlain(&self, _id: u32, value: f64) -> f64 {
        value.clamp(0.0, 1.0)
    }
    unsafe fn plainParamToNormalized(&self, _id: u32, value: f64) -> f64 {
        value.clamp(0.0, 1.0)
    }
    unsafe fn getParamNormalized(&self, id: u32) -> f64 {
        let index = if id == amphion_core::ARCHETYPE_PARAM_ID {
            12
        } else {
            PARAM_METADATA
                .iter()
                .position(|item| item.param_id() == id)
                .unwrap_or(13)
        };
        self.values
            .get(index)
            .map(|value| f64::from_bits(value.load(Ordering::Relaxed)))
            .unwrap_or(0.0)
    }
    unsafe fn setParamNormalized(&self, id: u32, value: f64) -> tresult {
        let index = if id == amphion_core::ARCHETYPE_PARAM_ID {
            12
        } else {
            PARAM_METADATA
                .iter()
                .position(|item| item.param_id() == id)
                .unwrap_or(13)
        };
        if let Some(slot) = self.values.get(index) {
            let value = if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.0
            };
            slot.store(value.to_bits(), Ordering::Relaxed);
            kResultOk
        } else {
            kInvalidArgument
        }
    }
    unsafe fn setComponentHandler(&self, _handler: *mut IComponentHandler) -> tresult {
        kResultOk
    }
    unsafe fn createView(&self, _name: FIDString) -> *mut IPlugView {
        std::ptr::null_mut()
    }
}

impl IUnitInfoTrait for Controller {
    unsafe fn getUnitCount(&self) -> i32 {
        5
    }
    unsafe fn getUnitInfo(&self, index: i32, info: *mut UnitInfo) -> tresult {
        if info.is_null() || !(0..5).contains(&index) {
            return kInvalidArgument;
        }
        let unit = &mut *info;
        unit.id = index;
        unit.parentUnitId = kRootUnitId;
        unit.programListId = -1;
        let name = match index {
            0 => "Amphion",
            1 => "Excitation",
            2 => "Resonator",
            3 => "Body",
            _ => "Performance",
        };
        copy_wide(name, &mut unit.name);
        kResultOk
    }
    unsafe fn getProgramListCount(&self) -> i32 {
        0
    }
    unsafe fn getProgramListInfo(&self, _index: i32, _info: *mut ProgramListInfo) -> tresult {
        kInvalidArgument
    }
    unsafe fn getProgramName(
        &self,
        _list: ProgramListID,
        _index: i32,
        _name: *mut String128,
    ) -> tresult {
        kInvalidArgument
    }
    unsafe fn getProgramInfo(
        &self,
        _list: ProgramListID,
        _index: i32,
        _attribute: *const c_char,
        _value: *mut String128,
    ) -> tresult {
        kNotImplemented
    }
    unsafe fn hasProgramPitchNames(&self, _list: ProgramListID, _index: i32) -> tresult {
        kResultFalse
    }
    unsafe fn getProgramPitchName(
        &self,
        _list: ProgramListID,
        _index: i32,
        _pitch: i16,
        _name: *mut String128,
    ) -> tresult {
        kInvalidArgument
    }
    unsafe fn getSelectedUnit(&self) -> UnitID {
        kRootUnitId
    }
    unsafe fn selectUnit(&self, unit: UnitID) -> tresult {
        if (0..5).contains(&unit) {
            kResultOk
        } else {
            kInvalidArgument
        }
    }
    unsafe fn getUnitByBus(
        &self,
        _media: MediaType,
        _direction: BusDirection,
        _bus: i32,
        _channel: i32,
        unit: *mut UnitID,
    ) -> tresult {
        if unit.is_null() {
            return kInvalidArgument;
        }
        *unit = kRootUnitId;
        kResultOk
    }
    unsafe fn setUnitProgramData(&self, _id: i32, _index: i32, _data: *mut IBStream) -> tresult {
        kNotImplemented
    }
}

struct Factory;
impl Class for Factory {
    type Interfaces = (IPluginFactory, IPluginFactory2);
}
impl IPluginFactoryTrait for Factory {
    unsafe fn getFactoryInfo(&self, info: *mut PFactoryInfo) -> tresult {
        if info.is_null() {
            return kInvalidArgument;
        }
        let info = &mut *info;
        copy_c("Amphion", &mut info.vendor);
        copy_c("https://amphion.audio", &mut info.url);
        copy_c("", &mut info.email);
        info.flags = PFactoryInfo_::FactoryFlags_::kUnicode as i32;
        kResultOk
    }
    unsafe fn countClasses(&self) -> i32 {
        2
    }
    unsafe fn getClassInfo(&self, index: i32, info: *mut PClassInfo) -> tresult {
        if info.is_null() {
            return kInvalidArgument;
        }
        let info = &mut *info;
        info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as i32;
        match index {
            0 => {
                info.cid = COMPONENT_CLASS_ID;
                copy_c("Audio Module Class", &mut info.category);
                copy_c(PLUGIN_NAME, &mut info.name);
            }
            1 => {
                info.cid = CONTROLLER_CLASS_ID;
                copy_c("Component Controller Class", &mut info.category);
                copy_c("Amphion Controller", &mut info.name);
            }
            _ => return kInvalidArgument,
        }
        kResultOk
    }
    unsafe fn createInstance(
        &self,
        cid: FIDString,
        iid: FIDString,
        obj: *mut *mut c_void,
    ) -> tresult {
        if cid.is_null() || iid.is_null() || obj.is_null() {
            return kInvalidArgument;
        }
        let class_id = *(cid as *const TUID);
        let instance = if class_id == COMPONENT_CLASS_ID {
            Processor::new()
                .and_then(|processor| ComWrapper::new(processor).to_com_ptr::<FUnknown>())
        } else if class_id == CONTROLLER_CLASS_ID {
            ComWrapper::new(Controller::new()).to_com_ptr::<FUnknown>()
        } else {
            None
        };
        match instance {
            Some(instance) => {
                let pointer = instance.as_ptr();
                ((*(*pointer).vtbl).queryInterface)(pointer, iid as *const TUID, obj)
            }
            None => kInvalidArgument,
        }
    }
}

impl IPluginFactory2Trait for Factory {
    unsafe fn getClassInfo2(&self, index: i32, info: *mut PClassInfo2) -> tresult {
        if info.is_null() {
            return kInvalidArgument;
        }
        let class_info = &mut *info;
        class_info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as i32;
        class_info.classFlags = 0;
        copy_c("Amphion", &mut class_info.vendor);
        copy_c("1.0.0", &mut class_info.version);
        copy_c("VST 3.7", &mut class_info.sdkVersion);
        match index {
            0 => {
                class_info.cid = COMPONENT_CLASS_ID;
                copy_c("Audio Module Class", &mut class_info.category);
                copy_c(PLUGIN_NAME, &mut class_info.name);
                copy_c("Instrument|Synth", &mut class_info.subCategories);
            }
            1 => {
                class_info.cid = CONTROLLER_CLASS_ID;
                copy_c("Component Controller Class", &mut class_info.category);
                copy_c("Amphion Controller", &mut class_info.name);
                copy_c("", &mut class_info.subCategories);
            }
            _ => return kInvalidArgument,
        }
        kResultOk
    }
}

/// Returns a new reference to the VST3 plugin factory.
#[unsafe(no_mangle)]
pub extern "system" fn GetPluginFactory() -> *mut IPluginFactory {
    ComWrapper::new(Factory)
        .to_com_ptr::<IPluginFactory>()
        .map_or(std::ptr::null_mut(), |factory| factory.into_raw())
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub extern "system" fn ModuleEntry(_module: *mut c_void) -> bool {
    true
}
#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub extern "system" fn ModuleExit() -> bool {
    true
}
#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
pub extern "system" fn bundleEntry(_bundle: *mut c_void) -> bool {
    true
}
#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
pub extern "system" fn bundleExit() -> bool {
    true
}
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub extern "system" fn InitDll() -> bool {
    true
}
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub extern "system" fn ExitDll() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_and_physical_text_round_trip() {
        assert_eq!(PARAM_METADATA.len(), 12);
        for metadata in PARAM_METADATA {
            let text = format_parameter(metadata.param_id(), 0.5).unwrap();
            assert_eq!(parse_parameter(metadata.param_id(), &text), Some(0.5));
        }
    }

    #[test]
    fn package_builder_creates_linux_bundle() {
        let base = std::env::temp_dir().join(format!("amphion-bundle-{}", std::process::id()));
        let input = base.join("module.so");
        fs::create_dir_all(&base).unwrap();
        fs::write(&input, b"module").unwrap();
        let bundle = package_bundle(&input, &base, BundlePlatform::LinuxX86_64).unwrap();
        assert_eq!(
            fs::read(bundle.join("Contents/x86_64-linux/Amphion.so")).unwrap(),
            b"module"
        );
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn processor_process_is_allocation_free_and_renders_audio() {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;
        use std::sync::atomic::AtomicUsize;

        struct CountingAllocator;
        thread_local! { static IN_PROCESS: Cell<bool> = const { Cell::new(false) }; }
        static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
        unsafe impl GlobalAlloc for CountingAllocator {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                if IN_PROCESS.try_with(Cell::get).unwrap_or(false) {
                    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
                }
                System.alloc(layout)
            }
            unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
                System.dealloc(pointer, layout);
            }
        }
        #[global_allocator]
        static ALLOCATOR: CountingAllocator = CountingAllocator;

        let wrapper = ComWrapper::new(Processor::new().unwrap());
        let events = ComWrapper::new(make_test_events());
        let event_list = events.as_com_ref::<IEventList>().unwrap();
        let processor = wrapper.as_com_ref::<IAudioProcessor>().unwrap();
        let mut setup = ProcessSetup {
            processMode: 0,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as i32,
            maxSamplesPerBlock: 128,
            sampleRate: 48_000.0,
        };
        assert_eq!(unsafe { processor.setupProcessing(&mut setup) }, kResultOk);
        let mut left = [0.0f32; 128];
        let mut right = [0.0f32; 128];
        let mut channels = [left.as_mut_ptr(), right.as_mut_ptr()];
        let mut bus = AudioBusBuffers {
            numChannels: 2,
            silenceFlags: 0,
            __field0: AudioBusBuffers__type0 {
                channelBuffers32: channels.as_mut_ptr(),
            },
        };
        let mut data = ProcessData {
            processMode: 0,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as i32,
            numSamples: 128,
            numInputs: 0,
            numOutputs: 1,
            inputs: std::ptr::null_mut(),
            outputs: &mut bus,
            inputParameterChanges: std::ptr::null_mut(),
            outputParameterChanges: std::ptr::null_mut(),
            inputEvents: event_list.as_ptr(),
            outputEvents: std::ptr::null_mut(),
            processContext: std::ptr::null_mut(),
        };
        IN_PROCESS.with(|active| active.set(false));
        ALLOCATIONS.store(0, Ordering::Relaxed);
        IN_PROCESS.with(|active| active.set(true));
        let result = unsafe { processor.process(&mut data) };
        IN_PROCESS.with(|active| active.set(false));
        assert_eq!(result, kResultOk);
        assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
        assert!(
            left.iter()
                .chain(right.iter())
                .any(|sample| sample.abs() > 0.0)
        );

        let mut left64 = [0.0f64; 128];
        let mut right64 = [0.0f64; 128];
        let mut channels64 = [left64.as_mut_ptr(), right64.as_mut_ptr()];
        bus.__field0 = AudioBusBuffers__type0 {
            channelBuffers64: channels64.as_mut_ptr(),
        };
        let _ = unsafe { bus.__field0.channelBuffers64 };
        data.symbolicSampleSize = SymbolicSampleSizes_::kSample64 as i32;
        assert_eq!(unsafe { processor.process(&mut data) }, kResultOk);
        assert!(
            left64
                .iter()
                .chain(right64.iter())
                .any(|sample| sample.abs() > 0.0)
        );
    }

    struct TestEvents {
        events: [Event; 3],
    }
    impl Class for TestEvents {
        type Interfaces = (IEventList,);
    }
    impl IEventListTrait for TestEvents {
        unsafe fn getEventCount(&self) -> i32 {
            self.events.len() as i32
        }
        unsafe fn getEvent(&self, index: i32, event: *mut Event) -> tresult {
            if event.is_null() || !(0..self.events.len() as i32).contains(&index) {
                return kInvalidArgument;
            }
            *event = self.events[index as usize];
            kResultOk
        }
        unsafe fn addEvent(&self, _event: *mut Event) -> tresult {
            kNotImplemented
        }
    }

    fn make_test_events() -> TestEvents {
        static CC64: [u8; 3] = [0xb0, 64, 127];
        let mut note_on: Event = unsafe { std::mem::zeroed() };
        note_on.r#type = Event_::EventTypes_::kNoteOnEvent as u16;
        note_on.__field0.noteOn = NoteOnEvent {
            channel: 0,
            pitch: 60,
            tuning: 0.0,
            velocity: 0.85,
            length: 0,
            noteId: -1,
        };
        let mut pedal: Event = unsafe { std::mem::zeroed() };
        pedal.r#type = Event_::EventTypes_::kDataEvent as u16;
        pedal.__field0.data = DataEvent {
            size: 3,
            r#type: DataEvent_::DataTypes_::kMidiSysEx,
            bytes: CC64.as_ptr(),
        };
        let mut note_off: Event = unsafe { std::mem::zeroed() };
        note_off.sampleOffset = 64;
        note_off.r#type = Event_::EventTypes_::kNoteOffEvent as u16;
        note_off.__field0.noteOff = NoteOffEvent {
            channel: 0,
            pitch: 60,
            velocity: 0.0,
            noteId: -1,
            tuning: 0.0,
        };
        TestEvents {
            events: [note_on, pedal, note_off],
        }
    }

    struct TestStream {
        bytes: std::cell::RefCell<Vec<u8>>,
        position: std::cell::Cell<usize>,
    }

    impl Class for TestStream {
        type Interfaces = (IBStream,);
    }
    impl IBStreamTrait for TestStream {
        unsafe fn read(&self, buffer: *mut c_void, count: i32, read: *mut i32) -> tresult {
            if buffer.is_null() || read.is_null() || count < 0 {
                return kInvalidArgument;
            }
            let bytes = self.bytes.borrow();
            let start = self.position.get().min(bytes.len());
            let size = (count as usize).min(bytes.len() - start);
            std::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), buffer.cast(), size);
            self.position.set(start + size);
            *read = size as i32;
            kResultOk
        }
        unsafe fn write(&self, buffer: *mut c_void, count: i32, written: *mut i32) -> tresult {
            if buffer.is_null() || written.is_null() || count < 0 {
                return kInvalidArgument;
            }
            let bytes = std::slice::from_raw_parts(buffer.cast::<u8>(), count as usize);
            self.bytes.borrow_mut().extend_from_slice(bytes);
            *written = count;
            kResultOk
        }
        unsafe fn seek(&self, _position: i64, _mode: i32, _result: *mut i64) -> tresult {
            kNotImplemented
        }
        unsafe fn tell(&self, _position: *mut i64) -> tresult {
            kNotImplemented
        }
    }

    #[test]
    fn component_state_round_trips_canonical_utf8_json() {
        let component = ComWrapper::new(Processor::new().unwrap());
        let interface = component.as_com_ref::<IComponent>().unwrap();
        let output = ComWrapper::new(TestStream {
            bytes: std::cell::RefCell::new(Vec::new()),
            position: std::cell::Cell::new(0),
        });
        let output_stream = output.as_com_ref::<IBStream>().unwrap();
        assert_eq!(
            unsafe { interface.getState(output_stream.as_ptr()) },
            kResultOk
        );
        let encoded = output.bytes.borrow().clone();
        assert!(
            std::str::from_utf8(&encoded)
                .unwrap()
                .starts_with("{\"archetype\":\"ConcertPiano\"")
        );
        let input = ComWrapper::new(TestStream {
            bytes: std::cell::RefCell::new(encoded),
            position: std::cell::Cell::new(0),
        });
        let input_stream = input.as_com_ref::<IBStream>().unwrap();
        assert_eq!(
            unsafe { interface.setState(input_stream.as_ptr()) },
            kResultOk
        );
    }

    #[test]
    fn serialized_patch_is_valid_utf8_json() {
        assert!(
            amphion_core::canonical_patch_json(&initial_patch())
                .unwrap()
                .as_bytes()
                .is_ascii()
        );
        assert_eq!(
            amphion_core::param_id("exciter.hardness"),
            PARAM_METADATA[0].param_id()
        );
    }
}
