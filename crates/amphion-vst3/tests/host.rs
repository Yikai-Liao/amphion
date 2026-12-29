#![forbid(unsafe_code)]

use amphion_core::{MAX_BLOCK_FRAMES, PARAM_METADATA};
use amphion_vst3::{AmphionPlugin, BundlePlatform, package_bundle};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use nih_plug::prelude::*;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

struct Host;
impl InitContext<AmphionPlugin> for Host {
    fn plugin_api(&self) -> PluginApi {
        PluginApi::Clap
    }
    fn execute(&self, _: ()) {}
    fn set_latency_samples(&self, _: u32) {}
    fn set_current_voice_capacity(&self, _: u32) {}
}

fn initialize(plugin: &mut AmphionPlugin, sample_rate_hz: f64) -> bool {
    plugin.initialize(
        &AmphionPlugin::AUDIO_IO_LAYOUTS[0],
        &BufferConfig {
            sample_rate: sample_rate_hz as f32,
            min_buffer_size: None,
            max_buffer_size: 128,
            process_mode: ProcessMode::Realtime,
        },
        &mut Host,
    )
}

#[test]
fn parameter_count_and_metadata_match_core() {
    let plugin = AmphionPlugin::default();
    let params = plugin.params();
    let map = params.param_map();
    assert_eq!(map.len(), 13);
    for ((id, _, group), metadata) in map.iter().zip(PARAM_METADATA) {
        assert_eq!(id, metadata.slug);
        assert_eq!(group, metadata.group);
    }
    assert_eq!(map[10].0, "body.room_mix");
    assert_eq!(map[12].0, "instrument.archetype");
    assert_eq!(AmphionPlugin::NAME, "Amphion");
    assert_eq!(AmphionPlugin::MIDI_INPUT, MidiConfig::MidiCCs);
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
}

#[test]
fn arbitrary_sample_rates_render_timed_notes_without_allocating() {
    let mut plugin = AmphionPlugin::default();
    for rate in [48_000.0, 47_952.0] {
        assert!(initialize(&mut plugin, rate));
        assert_no_alloc(|| plugin.reset());
        let mut left = [f32::NAN; 128];
        let mut right = [f32::NAN; 128];
        let mut events = [
            NoteEvent::NoteOn {
                timing: 16,
                voice_id: None,
                channel: 0,
                note: 60,
                velocity: 0.8,
            },
            NoteEvent::PolyPressure {
                timing: 48,
                voice_id: None,
                channel: 0,
                note: 60,
                pressure: 0.7,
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
        assert!(left[..16].iter().chain(&right[..16]).all(|&x| x == 0.0));
        assert!(left.iter().chain(&right).all(|x| x.is_finite()));
        assert!(left.iter().chain(&right).any(|&x| x.abs() > 0.0));
        for _ in 0..8 {
            assert_no_alloc(|| plugin.render(&mut left, &mut right, || None));
            assert!(left.iter().chain(&right).all(|x| x.is_finite()));
        }
    }
}

#[test]
fn invalid_rates_are_rejected_and_large_buffers_are_chunked() {
    let mut plugin = AmphionPlugin::default();
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!initialize(&mut plugin, rate));
    }
    assert!(initialize(&mut plugin, 47_952.0));
    let mut left = vec![f32::NAN; MAX_BLOCK_FRAMES + 17];
    let mut right = left.clone();
    let mut events = Some(NoteEvent::NoteOn {
        timing: 0,
        voice_id: None,
        channel: 0,
        note: 60,
        velocity: 0.8,
    });
    assert_no_alloc(|| plugin.render(&mut left, &mut right, || events.take()));
    assert!(left.iter().chain(&right).all(|x| x.is_finite()));
    assert!(left.iter().chain(&right).any(|&x| x != 0.0));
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
fn vst3_plugin_executes_gpu_coprocessor_with_zero_alloc_and_controlled_disable_parity() {
    let has_gpu = amphion_gpu::GpuDirectBodySolver::new().is_ok();

    let mut gpu_plugin = AmphionPlugin::default();
    let mut cpu_plugin = AmphionPlugin::default();
    cpu_plugin.set_gpu_enabled(false);

    assert!(initialize(&mut gpu_plugin, 48_000.0));
    assert!(initialize(&mut cpu_plugin, 48_000.0));

    let mut max_rms = 0.0f64;
    for block in 0..24 {
        let mut gl = [0.0f32; 256];
        let mut gr = [0.0f32; 256];
        let mut cl = [0.0f32; 256];
        let mut cr = [0.0f32; 256];
        let mut g_ev = (block == 0).then_some(NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 60,
            velocity: 0.8,
        });
        let mut c_ev = (block == 0).then_some(NoteEvent::NoteOn {
            timing: 0,
            voice_id: None,
            channel: 0,
            note: 60,
            velocity: 0.8,
        });
        assert_no_alloc(|| gpu_plugin.render(&mut gl, &mut gr, || g_ev.take()));
        assert_no_alloc(|| cpu_plugin.render(&mut cl, &mut cr, || c_ev.take()));
        let rms = (gl
            .iter()
            .zip(&cl)
            .chain(gr.iter().zip(&cr))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / 512.0)
            .sqrt();
        max_rms = max_rms.max(rms);
    }
    println!(
        "VST3 GPU blocks={} CPU blocks={} disabled_gpu={} parity_rms={max_rms:.6e}",
        gpu_plugin.gpu_blocks_used(),
        gpu_plugin.cpu_blocks_used(),
        cpu_plugin.gpu_blocks_used()
    );
    assert_eq!(cpu_plugin.gpu_blocks_used(), 0);
    assert!(max_rms < 1e-4, "VST3 GPU vs CPU parity drift {max_rms}");
    if has_gpu {
        assert!(
            gpu_plugin.gpu_blocks_used() >= 20,
            "VST3 expected >= 20/24 GPU blocks, got {}",
            gpu_plugin.gpu_blocks_used()
        );
    }
}
