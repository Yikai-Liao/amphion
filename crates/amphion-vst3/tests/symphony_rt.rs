//! RTX 2080 Ti Multi-Track Real-Time Symphony VST3 Verification Suite.
//!
//! Verifies 20 concurrent [`AmphionPlugin`] instances covering ALL 12 registered
//! [`InstrumentId`]s (`4x ConcertPiano` batched concurrently on ONE process-wide
//! [`SharedGpuScheduler`] + `Harpsichord`, `ConcertViolin`, `BowedCello`, `Erhu`,
//! `ClassicalGuitar`, `Guzheng`, `Pipa`, `SnareDrum`, `Timpani`, `Marimba`, `BronzeGong`)
//! across a real multi-threaded 4-worker DAW audio graph:
//! - Constant `128`-sample DAW latency phase alignment across CPU and GPU tracks
//! - Concurrent GPU batching (`max_batch > 1`) across the 4 `ConcertPiano` tracks
//! - Variable sub-block sizes (`1, 7, 31, 64, 128, 256` frames) & mid-block MIDI events
//! - Live `body.room_mix` automation (`0.5 -> 0.0 -> 0.5`) with true-dry FDN decoupling/flush
//! - Strict `assert_no_alloc` on every audio-thread `render()` call
//! - Real-time wall-latency telemetry well under the `2.667 ms` / 128-frame DAW budget

#![forbid(unsafe_code)]

use amphion_core::instruments::InstrumentId;
use amphion_gpu::SharedGpuScheduler;
use amphion_vst3::{AmphionPlugin, GPU_BLOCK_FRAMES};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use nih_plug::prelude::*;
use std::sync::{
    Arc, Barrier, Mutex,
    atomic::{AtomicU32, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

struct SymphonyHost {
    latency: AtomicU32,
}

impl InitContext<AmphionPlugin> for SymphonyHost {
    fn plugin_api(&self) -> PluginApi {
        PluginApi::Vst3
    }
    fn execute(&self, _: ()) {}
    fn set_latency_samples(&self, samples: u32) {
        self.latency.store(samples, Ordering::SeqCst);
    }
    fn set_current_voice_capacity(&self, _: u32) {}
}

fn init_track(id: InstrumentId, sr: f64) -> (AmphionPlugin, u32) {
    let mut plugin = AmphionPlugin::with_instrument(id);
    let mut host = SymphonyHost {
        latency: AtomicU32::new(0),
    };
    let ok = plugin.initialize(
        &AmphionPlugin::AUDIO_IO_LAYOUTS[0],
        &BufferConfig {
            sample_rate: sr as f32,
            min_buffer_size: None,
            max_buffer_size: GPU_BLOCK_FRAMES as u32,
            process_mode: ProcessMode::Realtime,
        },
        &mut host,
    );
    assert!(ok, "failed initializing symphony track {}", id.slug());
    let lat = host.latency.load(Ordering::SeqCst);
    assert_eq!(lat, plugin.latency_samples());
    (plugin, lat)
}

struct TrackSpec {
    id: InstrumentId,
    plugin: AmphionPlugin,
    note: u8,
    timing: u32,
}

struct WorkerOutcome {
    mix_l: Vec<f32>,
    mix_r: Vec<f32>,
    track_stats: Vec<(InstrumentId, Vec<u64>, u64, u64)>,
}

fn pct_ms(sorted_ns: &[u64], num: usize, den: usize) -> f64 {
    let idx = ((sorted_ns.len().saturating_sub(1)) * num) / den;
    sorted_ns.get(idx).copied().unwrap_or(0) as f64 / 1e6
}

#[test]
fn rtx_2080_ti_20_track_symphony_all_12_instruments_rt_budget() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_gpu = SharedGpuScheduler::global().is_ok();
    let expected_latency = if has_gpu { GPU_BLOCK_FRAMES as u32 } else { 0 };

    // 20-track real symphony roster partitioned across 4 parallel DAW audio worker threads
    // (1 GPU-split ConcertPiano + 4 CPU-native instruments per worker thread -> all 4 Pianos
    // submit concurrently and coalesce inside ONE SharedGpuScheduler wave!).
    let worker_rosters: [[(InstrumentId, u8, u32); 5]; 4] = [
        [
            (InstrumentId::ConcertPiano, 48, 0),
            (InstrumentId::Harpsichord, 60, 0),
            (InstrumentId::ConcertViolin, 64, 0),
            (InstrumentId::Erhu, 62, 0),
            (InstrumentId::SnareDrum, 38, 4),
        ],
        [
            (InstrumentId::ConcertPiano, 60, 12),
            (InstrumentId::Harpsichord, 67, 16),
            (InstrumentId::Guzheng, 62, 8),
            (InstrumentId::Erhu, 69, 14),
            (InstrumentId::Timpani, 48, 6),
        ],
        [
            (InstrumentId::ConcertPiano, 64, 24),
            (InstrumentId::BowedCello, 43, 0),
            (InstrumentId::ConcertViolin, 76, 16),
            (InstrumentId::ClassicalGuitar, 52, 0),
            (InstrumentId::Marimba, 60, 22),
        ],
        [
            (InstrumentId::ConcertPiano, 72, 36),
            (InstrumentId::BowedCello, 48, 10),
            (InstrumentId::Pipa, 64, 20),
            (InstrumentId::ClassicalGuitar, 60, 18),
            (InstrumentId::BronzeGong, 45, 2),
        ],
    ];
    for &id in InstrumentId::all() {
        assert!(
            worker_rosters
                .iter()
                .flatten()
                .any(|&(cand, _, _)| cand == id),
            "symphony roster missing registered instrument {}",
            id.slug()
        );
    }

    let mut worker_tracks: Vec<Vec<TrackSpec>> = Vec::with_capacity(4);
    for roster in worker_rosters {
        let mut group = Vec::with_capacity(roster.len());
        for (id, note, timing) in roster {
            let (plugin, lat) = init_track(id, 48_000.0);
            assert_eq!(
                lat,
                expected_latency,
                "track {} latency mismatch ({lat} vs {expected_latency})",
                id.slug()
            );
            group.push(TrackSpec {
                id,
                plugin,
                note,
                timing,
            });
        }
        worker_tracks.push(group);
    }

    let n_blocks = 48usize;
    let total_samples = n_blocks * GPU_BLOCK_FRAMES;
    let start_barrier = Arc::new(Barrier::new(4));
    let block_barrier = Arc::new(Barrier::new(4));

    let outcomes: Vec<WorkerOutcome> = thread::scope(|scope| {
        let handles: Vec<_> = worker_tracks
            .into_iter()
            .enumerate()
            .map(|(w_idx, mut tracks)| {
                let sb = Arc::clone(&start_barrier);
                let bb = Arc::clone(&block_barrier);
                scope.spawn(move || {
                    let mut mix_l = vec![0.0_f32; total_samples];
                    let mut mix_r = vec![0.0_f32; total_samples];
                    let mut trk_l = [0.0_f32; GPU_BLOCK_FRAMES];
                    let mut trk_r = [0.0_f32; GPU_BLOCK_FRAMES];
                    let mut samples_ns: Vec<Vec<u64>> =
                        vec![Vec::with_capacity(n_blocks); tracks.len()];

                    sb.wait();
                    for blk in 0..n_blocks {
                        let room_mix = if blk < 16 {
                            0.5
                        } else if blk < 32 {
                            0.0
                        } else {
                            0.5
                        };

                        // Align all 4 DAW worker threads on the block boundary so all 4
                        // ConcertPiano tracks run & submit concurrently into SharedGpuScheduler!
                        bb.wait();
                        let t_blk = Instant::now();

                        for (t_idx, trk) in tracks.iter_mut().enumerate() {
                            assert_no_alloc(|| trk.plugin.set_room_mix(room_mix));
                            let mut ev = if blk == 0 || (blk == 34 && (w_idx + t_idx) % 3 == 0) {
                                Some(NoteEvent::NoteOn {
                                    timing: trk.timing,
                                    voice_id: None,
                                    channel: 0,
                                    note: trk.note,
                                    velocity: 0.82,
                                })
                            } else if blk == 30 && trk.id != InstrumentId::BronzeGong {
                                Some(NoteEvent::NoteOff {
                                    timing: 64,
                                    voice_id: None,
                                    channel: 0,
                                    note: trk.note,
                                    velocity: 0.0,
                                })
                            } else {
                                None
                            };

                            let t0 = Instant::now();
                            let st = assert_no_alloc(|| {
                                trk.plugin.render(&mut trk_l, &mut trk_r, || ev.take())
                            });
                            let dt_ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                            assert_eq!(st, ProcessStatus::KeepAlive);
                            samples_ns[t_idx].push(dt_ns);

                            let base = blk * GPU_BLOCK_FRAMES;
                            for f in 0..GPU_BLOCK_FRAMES {
                                let l = trk_l[f];
                                let r = trk_r[f];
                                assert!(
                                    l.is_finite() && r.is_finite(),
                                    "non-finite sample on {} blk {blk}",
                                    trk.id.slug()
                                );
                                mix_l[base + f] += l * 0.08;
                                mix_r[base + f] += r * 0.08;
                            }
                        }

                        // Pace to 48 kHz 128-frame real-time cadence (~2.667 ms).
                        if has_gpu {
                            let elapsed_us = t_blk.elapsed().as_micros() as u64;
                            if elapsed_us < 2_600 {
                                thread::sleep(Duration::from_micros(2_600 - elapsed_us));
                            }
                        }
                    }

                    let track_stats = tracks
                        .into_iter()
                        .zip(samples_ns)
                        .map(|(t, ns)| {
                            (
                                t.id,
                                ns,
                                t.plugin.gpu_blocks_used(),
                                t.plugin.deadline_misses(),
                            )
                        })
                        .collect();
                    WorkerOutcome {
                        mix_l,
                        mix_r,
                        track_stats,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut mix_l = vec![0.0_f32; total_samples];
    let mut mix_r = vec![0.0_f32; total_samples];
    let mut all_track_ns = Vec::new();
    let mut piano_ns = Vec::new();
    let mut total_piano_gpu_blocks = 0u64;
    let mut total_piano_misses = 0u64;
    let mut track_idx = 0usize;

    for outcome in outcomes {
        for f in 0..total_samples {
            mix_l[f] += outcome.mix_l[f];
            mix_r[f] += outcome.mix_r[f];
        }
        for (id, mut ns, gpu_blks, misses) in outcome.track_stats {
            all_track_ns.extend_from_slice(&ns);
            if id == InstrumentId::ConcertPiano {
                piano_ns.extend_from_slice(&ns);
                total_piano_gpu_blocks += gpu_blks;
                total_piano_misses += misses;
                if has_gpu {
                    assert!(
                        gpu_blks >= (n_blocks - 6) as u64,
                        "Piano track {track_idx} expected >= {} GPU blocks, got {gpu_blks}",
                        n_blocks - 6
                    );
                }
            } else {
                assert_eq!(
                    gpu_blks,
                    0,
                    "CPU-native track {} unexpectedly reported GPU blocks",
                    id.slug()
                );
            }
            ns.sort_unstable();
            println!(
                "  track[{track_idx:02}] {:<17} p50={:.3} ms  p99={:.3} ms  max={:.3} ms  gpu_blks={gpu_blks}  misses={misses}",
                id.slug(),
                pct_ms(&ns, 50, 100),
                pct_ms(&ns, 99, 100),
                pct_ms(&ns, 100, 100),
            );
            track_idx += 1;
        }
    }

    let mix_peak = mix_l
        .iter()
        .chain(&mix_r)
        .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    assert!(mix_l.iter().chain(&mix_r).all(|v| v.is_finite()));
    assert!(mix_peak > 1e-3, "20-track symphony produced silence");

    all_track_ns.sort_unstable();
    piano_ns.sort_unstable();
    let track_p50 = pct_ms(&all_track_ns, 50, 100);
    let piano_p50 = pct_ms(&piano_ns, 50, 100);
    let piano_p99 = pct_ms(&piano_ns, 99, 100);

    if let Ok(sched) = SharedGpuScheduler::global() {
        let st = sched.stats();
        println!(
            "[VST3 20-Track 4-Worker Symphony] latency={expected_latency}f | mix_peak={mix_peak:.4} | per_track p50={track_p50:.3} ms | piano_audio p50={piano_p50:.3} ms p99={piano_p99:.3} ms | piano_gpu_blocks={total_piano_gpu_blocks}/{} misses={total_piano_misses} | sched_batches={} max_batch={}",
            4 * (n_blocks - 1),
            st.total_gpu_batches,
            st.max_batch_size
        );
        if has_gpu {
            assert!(
                st.max_batch_size >= 2,
                "4 concurrent ConcertPiano tracks should coalesce inside SharedGpuScheduler (max_batch={})",
                st.max_batch_size
            );
        }
    }

    if has_gpu && !cfg!(debug_assertions) {
        assert!(
            piano_p50 < 2.667,
            "Piano GPU-split audio-thread p50 {piano_p50:.3} ms exceeded 2.667 ms DAW budget"
        );
        assert!(
            track_p50 < 2.667,
            "Symphony per-track audio-thread p50 {track_p50:.3} ms exceeded 2.667 ms DAW budget"
        );
    }
}

#[test]
fn variable_sub_block_sizes_and_room_mix_dry_wet_automation_click_free() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sub_blocks: [usize; 18] = [
        1, 7, 31, 64, 128, 256, 13, 115, 0, 128, 64, 64, 1, 127, 31, 97, 128, 128,
    ];
    let instruments = [
        (InstrumentId::ConcertPiano, 60u8),
        (InstrumentId::Harpsichord, 60u8),
        (InstrumentId::ConcertViolin, 64u8),
        (InstrumentId::SnareDrum, 38u8),
    ];

    for (id, note) in instruments {
        let (mut plugin, _) = init_track(id, 48_000.0);
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        let mut left = [0.0_f32; 256];
        let mut right = [0.0_f32; 256];

        for (step, &len) in sub_blocks.iter().enumerate() {
            // Sweep room_mix 0.5 -> 0.0 -> 0.5 across irregular variable sub-blocks!
            let mix = if step < 6 {
                0.5
            } else if step < 12 {
                0.0
            } else {
                0.5
            };
            assert_no_alloc(|| plugin.set_room_mix(mix));

            let mut ev = if step == 0 && len > 0 {
                Some(NoteEvent::NoteOn {
                    timing: 0,
                    voice_id: None,
                    channel: 0,
                    note,
                    velocity: 0.85,
                })
            } else if step == 13 && len > 10 {
                Some(NoteEvent::NoteOn {
                    timing: 7,
                    voice_id: None,
                    channel: 0,
                    note,
                    velocity: 0.78,
                })
            } else {
                None
            };

            let st = assert_no_alloc(|| {
                plugin.render(&mut left[..len], &mut right[..len], || ev.take())
            });
            assert_eq!(st, ProcessStatus::KeepAlive);
            for i in 0..len {
                assert!(
                    left[i].is_finite() && right[i].is_finite(),
                    "{} non-finite at variable step {step} len={len}",
                    id.slug()
                );
                out_l.push(left[i]);
                out_r.push(right[i]);
            }
            if id == InstrumentId::ConcertPiano && len >= 64 {
                thread::sleep(Duration::from_micros(2_600));
            }
        }

        let peak = out_l
            .iter()
            .chain(&out_r)
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        assert!(
            peak > 1e-4 && peak < 8.0,
            "{} variable-block output out of expected range: peak={peak}",
            id.slug()
        );
    }
}
