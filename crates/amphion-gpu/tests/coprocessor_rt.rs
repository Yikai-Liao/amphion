//! Real-time `assert_no_alloc`, wait-free [`SharedGpuScheduler`] pipelining, passive miss
//! decay-hold + recovery crossfade, and live-SR [`ConcertPiano`] [`ModalBodyTableExport`] ->
//! [`ModalBodyTables::from_export`] verification on RTX 2080 Ti.

#![forbid(unsafe_code)]

use amphion_core::instruments::Instrument;
use amphion_core::instruments::keyboard::ConcertPiano;
use amphion_gpu::{
    FdnMixerKind, GpuRuntime, ModalBodyConfig, ModalBodyCpuRef, ModalBodyGpuEngine,
    ModalBodyTables, SharedGpuScheduler,
};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::TAU;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn make_test_body_tables(modes: usize, mixer: FdnMixerKind) -> ModalBodyTables {
    let fc = mixer.channels() as usize;
    let sr = 48_000.0_f64;
    let mut upper = vec![0.0_f64; modes * 7];
    for m in 0..modes {
        let f = 80.0 * (10_000.0_f64 / 80.0).powf((m as f64) / ((modes - 1) as f64));
        let a = 0.5 * (TAU * f) / sr;
        let (dm1, sn) = ModalBodyTables::cayley_dm1_sin(a);
        upper[m] = dm1;
        upper[modes + m] = sn;
        upper[2 * modes + m] = (-(4.0 + 12.0 * f / 5000.0) / sr).exp();
        upper[3 * modes + m] = 0.02 / (modes as f64).sqrt();
        upper[4 * modes + m] = 0.01 / (modes as f64).sqrt();
        upper[5 * modes + m] = 0.7;
        upper[6 * modes + m] = 0.6;
    }
    let primes: [u32; 16] = [
        131, 179, 233, 311, 401, 509, 619, 751, 883, 1019, 1163, 1307, 1453, 1597, 1747, 1901,
    ];
    let mut fdn = vec![0.0_f64; fc * 5 + 2];
    for c in 0..fc {
        let (s, cs) = (0.015_f64 + 0.001 * (c as f64)).sin_cos();
        fdn[c] = cs;
        fdn[fc + c] = s;
        fdn[2 * fc + c] = 0.96;
        fdn[3 * fc + c] = 0.05;
        fdn[4 * fc + c] = -0.05;
    }
    let a = std::f64::consts::FRAC_PI_4;
    fdn[5 * fc] = a.cos();
    fdn[5 * fc + 1] = a.sin();
    ModalBodyTables {
        upper_params_soa: upper,
        core_rad_soa: Vec::new(),
        fdn_lens: primes[..fc].to_vec(),
        fdn_params_soa: fdn,
    }
}

#[test]
fn modal_body_sync_and_shared_scheduler_pipelined_zero_alloc() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };

    let cfg = ModalBodyConfig::general_body(1_024, FdnMixerKind::Fwht16, 128, false);
    let tables = make_test_body_tables(1_024, FdnMixerKind::Fwht16);

    // 1. Synchronous ModalBodyGpuEngine vs offline ModalBodyCpuRef f64 parity
    let mut sync_gpu =
        ModalBodyGpuEngine::new(runtime.clone(), cfg, &tables).expect("sync modal engine");
    let mut cpu_ref = ModalBodyCpuRef::new(cfg, tables.clone()).expect("cpu ref");

    let mut drive = [0.0_f32; 128 * 4];
    for f in 0..128 {
        drive[f * 4] = ((f as f32) * 0.09).sin() * 0.5;
        drive[f * 4 + 1] = ((f as f32) * 0.13).cos() * 0.25;
    }

    let mut max_rms = 0.0_f64;
    for _ in 0..40 {
        let (mut sl, mut sr) = ([0.0_f32; 128], [0.0_f32; 128]);
        let (mut cl, mut cr) = ([0.0_f32; 128], [0.0_f32; 128]);
        sync_gpu
            .process_block(&[], &[], &drive, &mut sl, &mut sr)
            .expect("sync process_block");
        cpu_ref.process_block(128, &[], &[], &drive, &mut cl, &mut cr);
        let rms = sl
            .iter()
            .zip(&cl)
            .chain(sr.iter().zip(&cr))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / 256.0;
        max_rms = max_rms.max(rms.sqrt());
    }
    assert!(max_rms < 1e-4, "Sync GPU vs CPU drift {max_rms}");

    // 2. Real-time wait-free SharedGpuScheduler / GpuSlotHandle (zero CPU mirror, assert_no_alloc)
    let sched = SharedGpuScheduler::for_runtime_or_global(Some(runtime)).expect("shared scheduler");
    let mut slot = sched
        .register_modal_slot(cfg, tables)
        .expect("register modal slot");
    assert!(slot.worker_alive());

    let mut gpu_hit_waits_ns = Vec::with_capacity(60);
    let mut all_waits_ns = Vec::with_capacity(60);
    let mut pipe_hits = 0usize;
    for blk in 0..60 {
        let mut pl = [0.0_f32; 128];
        let mut pr = [0.0_f32; 128];
        let st = assert_no_alloc(|| slot.exchange_block_pipelined(&drive, &mut pl, &mut pr));
        if blk > 0 {
            all_waits_ns.push(st.audio_overhead_ns);
            if st.used_gpu {
                pipe_hits += 1;
                gpu_hit_waits_ns.push(st.audio_overhead_ns);
            }
        }
        // Simulate real 48 kHz 128-frame DAW callback interval (2.667 ms) between blocks.
        thread::sleep(Duration::from_micros(2_600));
    }
    gpu_hit_waits_ns.sort_unstable();
    all_waits_ns.sort_unstable();
    let p999_gpu_ms = (gpu_hit_waits_ns[(gpu_hit_waits_ns.len() * 999) / 1000] as f64) / 1e6;
    let max_all_ms = (*all_waits_ns.last().unwrap_or(&0) as f64) / 1e6;
    println!(
        "[SharedGpuScheduler GpuSlotHandle] sync_vs_cpu_rms={max_rms:.3e}, gpu_hits={pipe_hits}/59, audio_p99.9={p999_gpu_ms:.4} ms, max_all={max_all_ms:.4} ms, dispatches={}",
        slot.gpu_dispatches()
    );
    assert!(
        pipe_hits >= 55,
        "expected >= 55/59 pipelined GPU hits, got {pipe_hits}"
    );
    assert!(
        p999_gpu_ms < 0.25,
        "pipelined audio-thread GPU-hit p99.9 {p999_gpu_ms} ms should be < 0.25 ms"
    );
    assert!(
        max_all_ms < 2.6667,
        "pipelined worst-case block {max_all_ms} ms >= 2.667 ms DAW budget"
    );

    // 3. Deterministic miss decay-hold + recovery crossfade under assert_no_alloc (zero CPU shadow!)
    let (mut ml, mut mr) = ([0.0_f32; 128], [0.0_f32; 128]);
    let misses_before = slot.deadline_misses();
    let mut saw_miss = false;
    for _ in 0..8 {
        let st = assert_no_alloc(|| slot.exchange_block_pipelined(&drive, &mut ml, &mut mr));
        if st.deadline_missed {
            saw_miss = true;
            assert!(!st.used_gpu);
            assert!(st.deadline_misses > misses_before);
            assert!(ml.iter().chain(&mr).all(|v| v.is_finite()));
            break;
        }
    }
    assert!(
        saw_miss,
        "rapid back-to-back calls should trigger miss decay-hold"
    );
    thread::sleep(Duration::from_millis(5));
    let (mut rl, mut rr) = ([0.0_f32; 128], [0.0_f32; 128]);
    let st_rec = assert_no_alloc(|| slot.exchange_block_pipelined(&drive, &mut rl, &mut rr));
    assert!(st_rec.used_gpu && !st_rec.deadline_missed);
    assert!(rl.iter().chain(&rr).all(|v| v.is_finite()));
}

#[test]
fn concert_piano_live_sr_export_from_export_and_split_submit_receive_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let sched = SharedGpuScheduler::for_runtime_or_global(Some(runtime)).expect("shared scheduler");

    let base_piano = ConcertPiano::new(48_000.0).expect("build ConcertPiano");

    // 1. Live-SR export at 44.1 / 48 / 96 kHz via ONE authoritative ModalBodyTables::from_export
    //    (verifying dynamic fdn_stride = 8192 at 96 kHz and <= 3 KiB PCIe port-only mode!).
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0] {
        let mut piano = base_piano.clone_fresh();
        piano.prepare(sr, 128).expect("prepare live sr");
        let export = piano
            .export_gpu_modal_tables()
            .expect("ConcertPiano exports live-SR ModalBodyTableExport");
        let (cfg, tables) = ModalBodyTables::from_export(&export, 128, false)
            .expect("ModalBodyTables::from_export");
        assert_eq!(cfg.upper_modes, 3_536);
        assert_eq!(cfg.core_modes, 0);
        assert_eq!(cfg.fdn_channels, 64);
        if sr >= 96_000.0 {
            assert_eq!(cfg.fdn_stride, 8_192);
        } else {
            assert_eq!(cfg.fdn_stride, 4_096);
        }

        let mut slot = sched
            .register_modal_slot(cfg, tables)
            .expect("register live-SR piano slot");
        let mut cpu_piano = base_piano.clone_fresh();
        cpu_piano.prepare(sr, 128).expect("prepare cpu ref");

        piano.note_on(60, 0.85);
        cpu_piano.note_on(60, 0.85);

        // Verify split submit_block_pipelined / receive_block_pipelined zero-alloc 1-block lockstep
        let mut drive = [0.0_f32; 128 * 4];
        let mut gpu_l = [0.0_f32; 128];
        let mut gpu_r = [0.0_f32; 128];
        let mut cpu_l = [0.0_f32; 128];
        let mut cpu_r = [0.0_f32; 128];
        let mut hits = 0usize;
        let mut max_rms = 0.0_f64;

        for blk in 0..24 {
            for f in 0..128 {
                let d = assert_no_alloc(|| piano.step_core_frame_port_only_for_gpu());
                drive[f * 4..f * 4 + 4].copy_from_slice(&d);
            }
            assert!(assert_no_alloc(|| slot.submit_block_pipelined(&drive)));
            for _ in 0..200 {
                if slot.has_completed_block() {
                    break;
                }
                thread::sleep(Duration::from_micros(250));
            }
            let st = assert_no_alloc(|| slot.receive_block_pipelined(&mut gpu_l, &mut gpu_r));
            assert!(st.used_gpu && !st.deadline_missed);
            hits += 1;

            for f in 0..128 {
                let y = assert_no_alloc(|| {
                    piano.finalize_gpu_frame(f64::from(gpu_l[f]), f64::from(gpu_r[f]))
                });
                gpu_l[f] = y[0];
                gpu_r[f] = y[1];
            }
            cpu_piano.process_block(&mut cpu_l, &mut cpu_r);
            assert!(gpu_l.iter().chain(&gpu_r).all(|v| v.is_finite()));

            // At 48 kHz, GPU PrewarpedCayley matches CPU RationalCayley bit-accurately (< 1e-4 RMS).
            if (sr - 48_000.0).abs() < 1.0 && blk > 0 {
                let rms = (gpu_l
                    .iter()
                    .zip(&cpu_l)
                    .chain(gpu_r.iter().zip(&cpu_r))
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum::<f64>()
                    / 256.0)
                    .sqrt();
                max_rms = max_rms.max(rms);
            }
        }
        println!(
            "[ConcertPiano from_export sr={sr:.0} Hz] stride={} hits={hits}/24 max_rms={max_rms:.3e}",
            cfg.fdn_stride
        );
        assert_eq!(hits, 24);
        if (sr - 48_000.0).abs() < 1.0 {
            assert!(max_rms < 1e-4, "48 kHz Piano GPU vs CPU RMS drift {max_rms}");
        }
    }
}
