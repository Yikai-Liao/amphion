#![forbid(unsafe_code)]

use amphion_core::instruments::InstrumentId;
use amphion_core::{DEFAULT_ROOM_MIX, PARAM_METADATA};
use amphion_vst3::{AmphionPlugin, BundlePlatform, GPU_BLOCK_FRAMES, package_bundle};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use nih_plug::prelude::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

/// Serializes live GPU hardware tests inside this binary so concurrent test threads never
/// contend on Vulkan shader JIT compilation during RT deadline verification.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

struct RecordingHost {
    latency: AtomicU32,
    latency_calls: AtomicUsize,
}

impl RecordingHost {
    fn new() -> Self {
        Self {
            latency: AtomicU32::new(0),
            latency_calls: AtomicUsize::new(0),
        }
    }
}

impl InitContext<AmphionPlugin> for RecordingHost {
    fn plugin_api(&self) -> PluginApi {
        PluginApi::Vst3
    }
    fn execute(&self, _: ()) {}
    fn set_latency_samples(&self, samples: u32) {
        self.latency.store(samples, Ordering::SeqCst);
        self.latency_calls.fetch_add(1, Ordering::SeqCst);
    }
    fn set_current_voice_capacity(&self, _: u32) {}
}

struct EmptyProcessContext;
impl ProcessContext<AmphionPlugin> for EmptyProcessContext {
    fn plugin_api(&self) -> PluginApi {
        PluginApi::Vst3
    }
    fn execute_background(&self, _: ()) {}
    fn execute_gui(&self, _: ()) {}
    fn transport(&self) -> &Transport {
        unreachable!("transport is unused in empty-buffer guard test")
    }
    fn next_event(&mut self) -> Option<PluginNoteEvent<AmphionPlugin>> {
        None
    }
    fn send_event(&mut self, _: PluginNoteEvent<AmphionPlugin>) {}
    fn set_latency_samples(&self, _: u32) {}
    fn set_current_voice_capacity(&self, _: u32) {}
}

fn initialize(plugin: &mut AmphionPlugin, sample_rate_hz: f64) -> (bool, RecordingHost) {
    let mut host = RecordingHost::new();
    let ok = plugin.initialize(
        &AmphionPlugin::AUDIO_IO_LAYOUTS[0],
        &BufferConfig {
            sample_rate: sample_rate_hz as f32,
            min_buffer_size: None,
            max_buffer_size: 128,
            process_mode: ProcessMode::Realtime,
        },
        &mut host,
    );
    (ok, host)
}

#[test]
fn parameter_count_and_metadata_match_core() {
    let mut plugin = AmphionPlugin::default();
    let params = plugin.params();
    let map = params.param_map();
    assert_eq!(map.len(), PARAM_METADATA.len() + 1);
    for ((id, _, group), metadata) in map.iter().zip(PARAM_METADATA) {
        assert_eq!(id, metadata.slug);
        assert_eq!(group, metadata.group);
    }
    assert_eq!(map[10].0, "body.room_mix");
    assert_eq!(map[PARAM_METADATA.len()].0, "instrument.id");
    assert_eq!(AmphionPlugin::NAME, "Amphion");
    assert_eq!(AmphionPlugin::MIDI_INPUT, MidiConfig::MidiCCs);
    const { assert!(AmphionPlugin::SAMPLE_ACCURATE_AUTOMATION) };
    assert_eq!(AmphionPlugin::AUDIO_IO_LAYOUTS[0].main_input_channels, None);
    assert_eq!(
        AmphionPlugin::AUDIO_IO_LAYOUTS[0]
            .main_output_channels
            .unwrap()
            .get(),
        2
    );
    assert!(!AmphionPlugin::CLAP_ID.is_empty());
    assert_eq!(AmphionPlugin::VST3_CLASS_ID.len(), 16);

    // Every registered InstrumentId is selectable via the host EnumParam without allocating.
    assert_no_alloc(|| {
        for &id in InstrumentId::all() {
            plugin.set_instrument(id);
            assert_eq!(plugin.selected_instrument(), id);
        }
        plugin.set_room_mix(0.0);
        plugin.set_room_mix(DEFAULT_ROOM_MIX);
    });
}

#[test]
fn arbitrary_sample_rates_render_timed_notes_without_allocating() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_gpu = amphion_gpu::SharedGpuScheduler::global().is_ok();
    for gpu_enabled in [false, true] {
        let mut plugin = AmphionPlugin::default();
        plugin.set_gpu_enabled(gpu_enabled);
        for rate in [48_000.0, 47_952.0, 96_000.0] {
            let (ok, host) = initialize(&mut plugin, rate);
            assert!(ok, "initialize failed at {rate} Hz (gpu={gpu_enabled})");
            let expected_latency = if gpu_enabled && has_gpu {
                GPU_BLOCK_FRAMES as u32
            } else {
                0
            };
            assert_eq!(host.latency.load(Ordering::SeqCst), expected_latency);
            assert_eq!(plugin.latency_samples(), expected_latency);
            assert_eq!(host.latency_calls.load(Ordering::SeqCst), 1);

            assert_no_alloc(|| plugin.reset());
            let mut left = [f32::NAN; 128];
            let mut right = [f32::NAN; 128];
            let mut events = [
                NoteEvent::NoteOn {
                    timing: 16,
                    voice_id: None,
                    channel: 0,
                    note: 60,
                    velocity: 0.85,
                },
                NoteEvent::PolyPressure {
                    timing: 48,
                    voice_id: None,
                    channel: 0,
                    note: 60,
                    pressure: 0.8,
                },
                NoteEvent::MidiCC {
                    timing: 64,
                    channel: 0,
                    cc: 64,
                    value: 1.0,
                },
                NoteEvent::MidiPitchBend {
                    timing: 80,
                    channel: 0,
                    value: 0.6,
                },
                NoteEvent::NoteOff {
                    timing: 96,
                    voice_id: None,
                    channel: 0,
                    note: 60,
                    velocity: 0.0,
                },
            ]
            .into_iter();
            let status = assert_no_alloc(|| plugin.render(&mut left, &mut right, || events.next()));
            assert_eq!(status, ProcessStatus::KeepAlive);
            assert!(left.iter().chain(&right).all(|x| x.is_finite()));

            if expected_latency == 0 {
                assert!(left[..16].iter().chain(&right[..16]).all(|&x| x == 0.0));
                assert!(left.iter().chain(&right).any(|&x| x.abs() > 0.0));
            } else {
                // Constant 128-sample declared latency: block 0 is exact silence lead-in,
                // block 1 starts with exact 16 zeros before the NoteOn at timing=16!
                assert!(left.iter().chain(&right).all(|&x| x == 0.0));
                thread::sleep(Duration::from_millis(8));
                let status2 = assert_no_alloc(|| plugin.render(&mut left, &mut right, || None));
                assert_eq!(status2, ProcessStatus::KeepAlive);
                assert!(
                    left[..16].iter().chain(&right[..16]).all(|&x| x == 0.0),
                    "rate={rate}: expected 16 leading zeros before timing=16 NoteOn"
                );
                assert!(
                    left[16..].iter().chain(&right[16..]).any(|&x| x.abs() > 0.0),
                    "rate={rate}: block 1 silent (gpu_blocks={}, cpu_blocks={}, misses={})",
                    plugin.gpu_blocks_used(),
                    plugin.cpu_blocks_used(),
                    plugin.deadline_misses()
                );
            }

            for _ in 0..6 {
                if expected_latency > 0 {
                    thread::sleep(Duration::from_micros(2_600));
                }
                assert_no_alloc(|| plugin.render(&mut left, &mut right, || None));
                assert!(left.iter().chain(&right).all(|x| x.is_finite()));
            }
        }
    }
}

#[test]
fn invalid_rates_are_rejected_and_variable_and_empty_buffers_never_panic() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut plugin = AmphionPlugin::default();
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (ok, _) = initialize(&mut plugin, rate);
        assert!(!ok);
    }
    let (ok, _) = initialize(&mut plugin, 48_000.0);
    assert!(ok);

    // Empty nih-plug Buffer (0 channels / 0 samples) must never panic in Plugin::process().
    let mut empty_buf = Buffer::default();
    let mut aux = AuxiliaryBuffers {
        inputs: &mut [],
        outputs: &mut [],
    };
    let mut ctx = EmptyProcessContext;
    let st = assert_no_alloc(|| plugin.process(&mut empty_buf, &mut aux, &mut ctx));
    assert_eq!(st, ProcessStatus::KeepAlive);

    // Variable sub-block lengths (including 0, 1, 7, 31, 64, 128, 256, 273) never panic or alloc.
    let mut sent_note = false;
    let mut any_audible = false;
    for len in [0usize, 1, 7, 31, 64, 128, 256, 273, 128, 128] {
        let mut left = vec![f32::NAN; len];
        let mut right = vec![f32::NAN; len];
        let mut ev = if !sent_note && len > 0 {
            sent_note = true;
            Some(NoteEvent::NoteOn {
                timing: 0,
                voice_id: None,
                channel: 0,
                note: 60,
                velocity: 0.85,
            })
        } else {
            None
        };
        assert_no_alloc(|| plugin.render(&mut left, &mut right, || ev.take()));
        assert!(left.iter().chain(&right).all(|x| x.is_finite()));
        if left.iter().chain(&right).any(|&x| x.abs() > 1e-5) {
            any_audible = true;
        }
        thread::sleep(Duration::from_micros(2_600));
    }
    assert!(any_audible, "variable-block render produced silence");
}

#[test]
fn bundle_packager_writes_platform_layouts() {
    let root = std::env::temp_dir().join(format!("amphion-host-test-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let library = root.join("Amphion.so");
    std::fs::write(&library, b"module bytes").unwrap();
    for (platform, directory, module) in [
        (
            BundlePlatform::LinuxX86_64,
            "linux",
            "Contents/x86_64-linux/Amphion.so",
        ),
        (
            BundlePlatform::WindowsX86_64,
            "windows",
            "Contents/x86_64-win/Amphion.vst3",
        ),
        (BundlePlatform::MacOS, "mac", "Contents/MacOS/Amphion"),
    ] {
        let bundle = package_bundle(&library, root.join(directory), platform).unwrap();
        assert_eq!(std::fs::read(bundle.join(module)).unwrap(), b"module bytes");
        if platform == BundlePlatform::MacOS {
            assert_eq!(
                std::fs::read(bundle.join("Contents/PkgInfo")).unwrap(),
                b"BNDL????"
            );
            assert!(
                std::fs::read_to_string(bundle.join("Contents/Info.plist"))
                    .unwrap()
                    .contains("<string>BNDL</string>")
            );
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn vst3_plugin_executes_shared_gpu_scheduler_with_zero_alloc_and_cpu_disable_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_gpu = amphion_gpu::SharedGpuScheduler::global().is_ok();

    let mut gpu_plugin = AmphionPlugin::default();
    let mut cpu_plugin = AmphionPlugin::default();
    cpu_plugin.set_gpu_enabled(false);

    let (ok_g, _) = initialize(&mut gpu_plugin, 48_000.0);
    let (ok_c, _) = initialize(&mut cpu_plugin, 48_000.0);
    assert!(ok_g && ok_c);

    let n_blocks = 28usize;
    let mut gpu_all_l = Vec::with_capacity(n_blocks * GPU_BLOCK_FRAMES);
    let mut gpu_all_r = Vec::with_capacity(n_blocks * GPU_BLOCK_FRAMES);
    let mut cpu_all_l = Vec::with_capacity(n_blocks * GPU_BLOCK_FRAMES);
    let mut cpu_all_r = Vec::with_capacity(n_blocks * GPU_BLOCK_FRAMES);

    for block in 0..n_blocks {
        let mut gl = [0.0_f32; GPU_BLOCK_FRAMES];
        let mut gr = [0.0_f32; GPU_BLOCK_FRAMES];
        let mut cl = [0.0_f32; GPU_BLOCK_FRAMES];
        let mut cr = [0.0_f32; GPU_BLOCK_FRAMES];
        let mut g_ev = (block == 0).then_some(NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 60,
            velocity: 0.85,
        });
        let mut c_ev = (block == 0).then_some(NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 60,
            velocity: 0.85,
        });
        assert_no_alloc(|| gpu_plugin.render(&mut gl, &mut gr, || g_ev.take()));
        assert_no_alloc(|| cpu_plugin.render(&mut cl, &mut cr, || c_ev.take()));
        gpu_all_l.extend_from_slice(&gl);
        gpu_all_r.extend_from_slice(&gr);
        cpu_all_l.extend_from_slice(&cl);
        cpu_all_r.extend_from_slice(&cr);
        if has_gpu {
            thread::sleep(Duration::from_micros(2_600));
        }
    }

    let lat = gpu_plugin.latency_samples() as usize;
    let cmp_len = cpu_all_l.len().saturating_sub(lat);
    let parity_rms = (gpu_all_l[lat..lat + cmp_len]
        .iter()
        .zip(&cpu_all_l[..cmp_len])
        .chain(gpu_all_r[lat..lat + cmp_len].iter().zip(&cpu_all_r[..cmp_len]))
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>()
        / (2 * cmp_len) as f64)
        .sqrt();

    println!(
        "VST3 SharedGpuScheduler: latency={lat}, gpu_blocks={}, cpu_blocks={}, misses={}, disabled_gpu={}, parity_rms={parity_rms:.6e}",
        gpu_plugin.gpu_blocks_used(),
        gpu_plugin.cpu_blocks_used(),
        gpu_plugin.deadline_misses(),
        cpu_plugin.gpu_blocks_used()
    );
    assert_eq!(cpu_plugin.gpu_blocks_used(), 0);
    assert_eq!(cpu_plugin.latency_samples(), 0);
    assert!(
        parity_rms < 1e-4,
        "VST3 GPU vs CPU latency-aligned parity drift {parity_rms}"
    );
    if has_gpu {
        assert_eq!(lat, GPU_BLOCK_FRAMES);
        assert!(
            gpu_plugin.gpu_blocks_used() >= (n_blocks - 3) as u64,
            "VST3 expected >= {} GPU blocks, got {}",
            n_blocks - 3,
            gpu_plugin.gpu_blocks_used()
        );
    }
}

#[test]
fn off_audio_thread_instrument_switch_keeps_constant_latency_and_zero_alloc() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut plugin = AmphionPlugin::with_instrument(InstrumentId::ConcertPiano);
    let (ok, host) = initialize(&mut plugin, 48_000.0);
    assert!(ok);
    let initial_latency = plugin.latency_samples();
    assert_eq!(host.latency.load(Ordering::SeqCst), initial_latency);
    assert_eq!(host.latency_calls.load(Ordering::SeqCst), 1);

    let sequence = [
        (InstrumentId::ConcertViolin, 64u8),
        (InstrumentId::Harpsichord, 60u8),
        (InstrumentId::SnareDrum, 38u8),
        (InstrumentId::ConcertPiano, 60u8),
    ];

    let mut left = [0.0_f32; GPU_BLOCK_FRAMES];
    let mut right = [0.0_f32; GPU_BLOCK_FRAMES];

    for (target_id, note) in sequence {
        assert_no_alloc(|| plugin.set_instrument(target_id));

        // Audio thread keeps rendering strictly under assert_no_alloc while background worker
        // builds the new instrument and reaps the old engine/GPU slot off the audio thread!
        let mut switched = false;
        for _ in 0..200 {
            assert_no_alloc(|| plugin.render(&mut left, &mut right, || None));
            assert!(left.iter().chain(&right).all(|x| x.is_finite()));
            if plugin.active_instrument() == Some(target_id) {
                switched = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            switched,
            "off-audio-thread switch to {} did not complete in time",
            target_id.slug()
        );
        assert_eq!(
            plugin.latency_samples(),
            initial_latency,
            "latency must stay constant across instrument switch to {}",
            target_id.slug()
        );

        // Verify the newly swapped instrument produces finite audible stereo under assert_no_alloc.
        let mut note_ev = Some(NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note,
            velocity: 0.85,
        });
        let mut peak = 0.0_f32;
        for _ in 0..8 {
            assert_no_alloc(|| plugin.render(&mut left, &mut right, || note_ev.take()));
            for &s in left.iter().chain(&right) {
                assert!(s.is_finite());
                peak = peak.max(s.abs());
            }
            thread::sleep(Duration::from_micros(2_600));
        }
        assert!(
            peak > 1e-4,
            "switched instrument {} produced silence (peak={peak})",
            target_id.slug()
        );
    }

    // Host latency callback was called ONCE at initialize() — never during switches.
    assert_eq!(host.latency_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn midi_velocity_zero_rpn_pitch_bend_cc2_and_cpu_piano_pedals_work() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Velocity-zero NoteOn behaves strictly as NoteOff (silent instrument stays silent).
    let mut plugin = AmphionPlugin::with_instrument(InstrumentId::ConcertPiano);
    plugin.set_gpu_enabled(false);
    let (ok, _) = initialize(&mut plugin, 48_000.0);
    assert!(ok);
    let mut left = [0.0_f32; 256];
    let mut right = [0.0_f32; 256];
    let mut vel0 = Some(NoteEvent::NoteOn {
        timing: 0,
        voice_id: None,
        channel: 0,
        note: 60,
        velocity: 0.0,
    });
    assert_no_alloc(|| plugin.render(&mut left, &mut right, || vel0.take()));
    assert!(
        left.iter().chain(&right).all(|&s| s == 0.0),
        "NoteOn velocity=0.0 must map strictly to note_off"
    );

    // 2. CC 2 (breath/expression) == 0 mutes output identically to CC 11 == 0.
    let mut expr_events = [
        NoteEvent::MidiCC {
            timing: 0,
            channel: 0,
            cc: 2,
            value: 0.0,
        },
        NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 60,
            velocity: 0.9,
        },
    ]
    .into_iter();
    assert_no_alloc(|| plugin.render(&mut left, &mut right, || expr_events.next()));
    assert!(
        left.iter().chain(&right).all(|&s| s.abs() < 1e-6),
        "CC 2 = 0 must silence expression identically to CC 11"
    );

    // 3. Per-channel RPN (0, 0) sets ±12 st pitch-bend sensitivity (distinct from ±2 st default).
    let measure_bend_f0 = |rpn_msb_semi: Option<u8>| -> Vec<f32> {
        let mut p = AmphionPlugin::with_instrument(InstrumentId::ConcertPiano);
        p.set_gpu_enabled(false);
        let (ok, _) = initialize(&mut p, 48_000.0);
        assert!(ok);
        let mut evs = Vec::new();
        if let Some(semi) = rpn_msb_semi {
            evs.push(NoteEvent::MidiCC {
                timing: 0,
                channel: 0,
                cc: 101,
                value: 0.0,
            });
            evs.push(NoteEvent::MidiCC {
                timing: 0,
                channel: 0,
                cc: 100,
                value: 0.0,
            });
            evs.push(NoteEvent::MidiCC {
                timing: 0,
                channel: 0,
                cc: 6,
                value: f32::from(semi) / 127.0,
            });
            evs.push(NoteEvent::MidiCC {
                timing: 0,
                channel: 0,
                cc: 38,
                value: 0.0,
            });
        }
        evs.push(NoteEvent::MidiPitchBend {
            timing: 0,
            channel: 0,
            value: 1.0,
        });
        evs.push(NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 60,
            velocity: 0.85,
        });
        let mut it = evs.into_iter();
        let mut out_l = vec![0.0_f32; 4_096];
        let mut out_r = vec![0.0_f32; 4_096];
        p.render(&mut out_l, &mut out_r, || it.next());
        out_l
    };
    let bend_default = measure_bend_f0(None);
    let bend_12st = measure_bend_f0(Some(12));
    let diff: f64 = bend_default
        .iter()
        .zip(&bend_12st)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        diff > 1e-2,
        "RPN (0, 0) pitch-bend sensitivity must affect rendered pitch (diff={diff})"
    );

    // 4. Headless CPU ConcertPiano honors CC66 sostenuto identically to GPU mode.
    let tail_energy = |hold_sostenuto: bool| -> f64 {
        let mut p = AmphionPlugin::with_instrument(InstrumentId::ConcertPiano);
        p.set_gpu_enabled(false);
        let (ok, _) = initialize(&mut p, 48_000.0);
        assert!(ok);
        let mut l = vec![0.0_f32; 256];
        let mut r = vec![0.0_f32; 256];
        let mut evs = vec![NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 48,
            velocity: 0.9,
        }];
        if hold_sostenuto {
            evs.push(NoteEvent::MidiCC {
                timing: 32,
                channel: 0,
                cc: 66,
                value: 1.0,
            });
        }
        let mut it = evs.into_iter();
        p.render(&mut l, &mut r, || it.next());
        for _ in 0..8 {
            p.render(&mut l, &mut r, || None);
        }
        let mut off = Some(NoteEvent::NoteOff {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 48,
            velocity: 0.0,
        });
        p.render(&mut l, &mut r, || off.take());
        for _ in 0..80 {
            p.render(&mut l, &mut r, || None);
        }
        l.iter()
            .chain(&r)
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
    };
    let e_dry = tail_energy(false);
    let e_sost = tail_energy(true);
    assert!(
        e_sost > e_dry * 4.0,
        "CPU ConcertPiano must honor CC66 sostenuto (e_sost={e_sost:.3e}, e_dry={e_dry:.3e})"
    );
}

#[test]
fn erhu_initializes_skipping_frozen_preset() {
    let mut plugin = AmphionPlugin::with_instrument(InstrumentId::Erhu);
    plugin.set_gpu_enabled(false);
    let (ok, _) = initialize(&mut plugin, 48_000.0);
    assert!(ok, "Erhu must initialize cleanly while erhu_calibrated.json is frozen");
    let mut l = [0.0_f32; 128];
    let mut r = [0.0_f32; 128];
    let mut ev = Some(NoteEvent::NoteOn {
        timing: 0,
        voice_id: None,
        channel: 0,
        note: 62,
        velocity: 0.8,
    });
    assert_no_alloc(|| plugin.render(&mut l, &mut r, || ev.take()));
    assert!(l.iter().chain(&r).all(|s| s.is_finite()));
}

#[test]
fn cc120_resets_immediately_while_cc123_respects_sustain_pedal() {
    let run_cc = |cc: u8| -> f64 {
        let mut plugin = AmphionPlugin::with_instrument(InstrumentId::ConcertPiano);
        plugin.set_gpu_enabled(false);
        let (ok, _) = initialize(&mut plugin, 48_000.0);
        assert!(ok);
        let mut l = vec![0.0_f32; 256];
        let mut r = vec![0.0_f32; 256];
        let mut start_evs = [
            NoteEvent::MidiCC {
                timing: 0,
                channel: 0,
                cc: 64,
                value: 1.0,
            },
            NoteEvent::NoteOn {
                timing: 0,
                voice_id: None,
                channel: 0,
                note: 60,
                velocity: 0.9,
            },
        ]
        .into_iter();
        plugin.render(&mut l, &mut r, || start_evs.next());
        for _ in 0..8 {
            plugin.render(&mut l, &mut r, || None);
        }
        let mut stop_ev = Some(NoteEvent::MidiCC {
            timing: 0,
            channel: 0,
            cc,
            value: 0.0,
        });
        assert_no_alloc(|| plugin.render(&mut l, &mut r, || stop_ev.take()));
        l.iter()
            .chain(&r)
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
    };
    let e_cc120 = run_cc(120);
    let e_cc123 = run_cc(123);
    assert!(e_cc120 < 1e-12, "CC120 must reset engine silently, got e={e_cc120:.3e}");
    assert!(
        e_cc123 > 1e-4,
        "CC123 must release keys while keeping sustained tail alive, got e={e_cc123:.3e}"
    );
}

#[test]
fn midi_pitch_bend_on_mpe_channel_affects_guzheng_audio() {
    let render_with_bend = |bend_val: f32| -> Vec<f32> {
        let mut plugin = AmphionPlugin::with_instrument(InstrumentId::Guzheng);
        plugin.set_gpu_enabled(false);
        let (ok, _) = initialize(&mut plugin, 48_000.0);
        assert!(ok);
        let mut l = vec![0.0_f32; 2_048];
        let mut r = vec![0.0_f32; 2_048];
        let mut evs = [
            NoteEvent::NoteOn {
                timing: 0,
                voice_id: None,
                channel: 4,
                note: 62,
                velocity: 0.85,
            },
            NoteEvent::MidiPitchBend {
                timing: 64,
                channel: 4,
                value: bend_val,
            },
        ]
        .into_iter();
        assert_no_alloc(|| plugin.render(&mut l, &mut r, || evs.next()));
        l
    };
    let neutral = render_with_bend(0.5);
    let bent = render_with_bend(1.0);
    let diff = neutral
        .iter()
        .zip(&bent)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(diff > 1e-3, "per-channel MPE pitch bend must alter Guzheng output (diff={diff})");
}
