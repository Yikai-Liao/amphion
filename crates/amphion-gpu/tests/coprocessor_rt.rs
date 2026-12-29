//! Real-time `assert_no_alloc`, wait-free [`SharedGpuScheduler`] pipelining, passive miss
//! decay-hold + recovery crossfade, and backward-compatible `legacy_bridge` verification on
//! RTX 2080 Ti.

#![forbid(unsafe_code)]

use amphion_core::{
    AmphionSynth, Archetype, BodyCoProcessor, NullProbe, PatchState, SimdBodySolver,
};
use amphion_gpu::{
    FdnMixerKind, GpuBodyCoProcessor, GpuDirectBodySolver, GpuRuntime, ModalBodyConfig,
    ModalBodyCpuRef, ModalBodyGpuEngine, ModalBodyTables, SharedGpuScheduler,
};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::TAU;
use std::thread;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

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
    assert!(saw_miss, "rapid back-to-back calls should trigger miss decay-hold");
    thread::sleep(Duration::from_millis(5));
    let (mut rl, mut rr) = ([0.0_f32; 128], [0.0_f32; 128]);
    let st_rec = assert_no_alloc(|| slot.exchange_block_pipelined(&drive, &mut rl, &mut rr));
    assert!(st_rec.used_gpu && !st_rec.deadline_missed);
    assert!(rl.iter().chain(&rr).all(|v| v.is_finite()));
}

#[test]
fn backward_compat_bridge_cubecl_parity_and_zero_alloc_lazy_shadow() {
    let mut gpu = match GpuDirectBodySolver::new() {
        Ok(g) => g,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    println!(
        "[Bridge CubeCL] Adapter: {} ({})",
        gpu.adapter_info().name,
        gpu.adapter_info().backend
    );

    for archetype in [
        Archetype::ConcertPiano,
        Archetype::BowedCello,
        Archetype::BronzeGong,
        Archetype::SnareMembrane,
    ] {
        for rate in [44_100.0, 47_952.0, 96_000.0] {
            let patch = PatchState {
                archetype,
                params: Default::default(),
            };
            let mut simd = SimdBodySolver::default();
            simd.prepare(rate, 256, &patch).unwrap();
            gpu.prepare(rate, 256, &patch).unwrap();
            gpu.reset();

            let mut impulse = [0.0_f32; 256];
            impulse[0] = 1.0;
            impulse[1] = -0.45;
            for blk in 0..6 {
                let drive = if blk == 0 { &impulse } else { &[0.0_f32; 256] };
                let (mut cl, mut cr, mut gl, mut gr) = (
                    [0.0_f32; 256],
                    [0.0_f32; 256],
                    [0.0_f32; 256],
                    [0.0_f32; 256],
                );
                let _ = simd.process_block(drive, &mut cl, &mut cr);
                let st = gpu.process_block(drive, &mut gl, &mut gr);
                assert!(st.used_gpu && !st.deadline_missed && st.shader_duration_ns > 0);
                let rms = (cl
                    .iter()
                    .zip(&gl)
                    .chain(cr.iter().zip(&gr))
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum::<f64>()
                    / 512.0)
                    .sqrt();
                assert!(rms < 1e-4, "{archetype:?} {rate} Hz blk {blk} rms={rms}");
            }
        }
    }

    // Verify async bridge under AmphionSynth + assert_no_alloc + lazy shadow skip
    let patch = PatchState {
        archetype: Archetype::BowedCello,
        params: Default::default(),
    };
    let mut cpu_synth = AmphionSynth::new(48_000.0, 256, patch.clone()).unwrap();
    let mut gpu_synth = AmphionSynth::new(48_000.0, 256, patch).unwrap();
    let coproc = GpuBodyCoProcessor::new();
    assert!(coproc.worker_alive());
    gpu_synth.set_body_coprocessor(Some(Box::new(coproc)));
    cpu_synth.note_on(48, 0.85);
    gpu_synth.note_on(48, 0.85);

    let mut hits = 0usize;
    let mut max_rms = 0.0_f64;
    for _ in 0..40 {
        let (mut cl, mut cr, mut gl, mut gr) = (
            [0.0_f32; 256],
            [0.0_f32; 256],
            [0.0_f32; 256],
            [0.0_f32; 256],
        );
        cpu_synth.process_block(&mut cl, &mut cr, &mut NullProbe);
        let frame = assert_no_alloc(|| gpu_synth.process_block(&mut gl, &mut gr, &mut NullProbe));
        if frame.used_gpu {
            hits += 1;
        }
        let rms = (cl
            .iter()
            .zip(&gl)
            .chain(cr.iter().zip(&gr))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / 512.0)
            .sqrt();
        max_rms = max_rms.max(rms);
    }
    println!("[Bridge GpuBodyCoProcessor] gpu_hits={hits}/40, max_rms={max_rms:.3e}");
    assert!(max_rms < 1e-4, "async bridge parity drift {max_rms}");
    assert!(hits >= 35, "expected >= 35/40 GPU hits, got {hits}");
}
