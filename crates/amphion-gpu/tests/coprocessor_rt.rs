//! Real-time `assert_no_alloc`, lazy CPU shadow fallback, double-buffered pipelining,
//! and backward-compatible `BodyCoProcessor` bridge verification on RTX 2080 Ti.

#![forbid(unsafe_code)]

use amphion_core::{
    AmphionSynth, Archetype, BodyCoProcessor, NullProbe, PatchState, SimdBodySolver,
};
use amphion_gpu::{
    CoProcessorMode, CubeClBodyCoProcessor, FdnMixerKind, GpuBodyCoProcessor, GpuDirectBodySolver,
    GpuRuntime, ModalBodyConfig, ModalBodyCpuRef, ModalBodyTables,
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
fn cubecl_coprocessor_sync_async_pipelined_and_lazy_shadow_zero_alloc() {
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

    // 1. SyncOffline vs CPU f64 parity
    let mut sync_cp = CubeClBodyCoProcessor::new(
        Some(runtime.clone()),
        cfg,
        tables.clone(),
        CoProcessorMode::SyncOffline,
    )
    .expect("sync coproc");
    let mut cpu_ref = ModalBodyCpuRef::new(cfg, tables.clone()).expect("cpu ref");

    // 2. AsyncRealtime (bounded wait) with zero audio-thread allocations & zero redundant CPU runs
    let mut async_cp = CubeClBodyCoProcessor::new(
        Some(runtime.clone()),
        cfg,
        tables.clone(),
        CoProcessorMode::AsyncRealtime {
            deadline_ns: 2_200_000,
        },
    )
    .expect("async coproc");
    assert!(async_cp.gpu_available());

    let mut drive = [0.0_f32; 128 * 4];
    for f in 0..128 {
        drive[f * 4] = ((f as f32) * 0.09).sin() * 0.5;
        drive[f * 4 + 1] = ((f as f32) * 0.13).cos() * 0.25;
    }

    // Warmup first dispatch outside strict timing (first-time shader JIT compilation)
    let (mut warm_l, mut warm_r) = ([0.0_f32; 128], [0.0_f32; 128]);
    let _ = async_cp.process_block(&[], &[], &drive, &mut warm_l, &mut warm_r);
    thread::sleep(Duration::from_millis(20));
    async_cp.reset();
    let shadow_before_loop = async_cp.cpu_shadow_runs();

    let mut gpu_hits = 0usize;
    let mut max_rms = 0.0_f64;
    for blk in 0..40 {
        let mut sl = [0.0_f32; 128];
        let mut sr = [0.0_f32; 128];
        let mut al = [0.0_f32; 128];
        let mut ar = [0.0_f32; 128];
        let mut cl = [0.0_f32; 128];
        let mut cr = [0.0_f32; 128];

        let st_sync = sync_cp.process_block(&[], &[], &drive, &mut sl, &mut sr);
        assert!(st_sync.used_gpu);
        assert_eq!(st_sync.total_cpu_shadow_runs, 0);
        cpu_ref.process_block(128, &[], &[], &drive, &mut cl, &mut cr);

        let st_async =
            assert_no_alloc(|| async_cp.process_block(&[], &[], &drive, &mut al, &mut ar));
        if st_async.used_gpu {
            gpu_hits += 1;
        }
        let rms = sl
            .iter()
            .zip(&cl)
            .chain(sr.iter().zip(&cr))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / 256.0;
        max_rms = max_rms.max(rms.sqrt());
        if blk == 0 {
            assert!(al.iter().chain(&ar).all(|v| v.is_finite()));
        }
    }
    let shadow_during_loop = async_cp.cpu_shadow_runs() - shadow_before_loop;
    println!(
        "[CubeClBodyCoProcessor AsyncRealtime] gpu_hits={gpu_hits}/40, cpu_shadow_runs_during_loop={shadow_during_loop}, sync_vs_cpu_rms={max_rms:.3e}, gpu_dispatches={}",
        async_cp.gpu_dispatches()
    );
    assert!(max_rms < 1e-4, "Sync GPU vs CPU drift {max_rms}");
    assert!(gpu_hits >= 36, "expected >= 36/40 GPU hits, got {gpu_hits}");
    assert_eq!(
        shadow_during_loop as usize,
        40 - gpu_hits,
        "lazy CPU shadow should run ONLY on missed deadlines"
    );

    // 3. PipelinedAsync (1-block double-buffered non-blocking pop -> sub-0.1ms audio-thread p99.9!)
    let mut pipe_cp = CubeClBodyCoProcessor::new(
        Some(runtime.clone()),
        cfg,
        tables.clone(),
        CoProcessorMode::PipelinedAsync,
    )
    .expect("pipelined coproc");
    // Prime worker JIT pipeline before timing steady-state callbacks
    for _ in 0..2 {
        let (mut wl, mut wr) = ([0.0_f32; 128], [0.0_f32; 128]);
        let _ = pipe_cp.process_block(&[], &[], &drive, &mut wl, &mut wr);
        thread::sleep(Duration::from_millis(5));
    }
    pipe_cp.reset();
    let pipe_shadow_before = pipe_cp.cpu_shadow_runs();

    let mut gpu_hit_waits_ns = Vec::with_capacity(60);
    let mut all_waits_ns = Vec::with_capacity(60);
    let mut pipe_hits = 0usize;
    for blk in 0..60 {
        let mut pl = [0.0_f32; 128];
        let mut pr = [0.0_f32; 128];
        let st = assert_no_alloc(|| pipe_cp.process_block(&[], &[], &drive, &mut pl, &mut pr));
        if blk > 0 {
            all_waits_ns.push(st.audio_wait_ns);
            if st.used_gpu {
                pipe_hits += 1;
                gpu_hit_waits_ns.push(st.audio_wait_ns);
            }
        }
        // Simulate real 48 kHz 128-frame DAW callback interval (2.667 ms) between blocks!
        thread::sleep(Duration::from_micros(2_600));
    }
    gpu_hit_waits_ns.sort_unstable();
    all_waits_ns.sort_unstable();
    let p999_gpu_ms = (gpu_hit_waits_ns[(gpu_hit_waits_ns.len() * 999) / 1000] as f64) / 1e6;
    let max_all_ms = (*all_waits_ns.last().unwrap_or(&0) as f64) / 1e6;
    let pipe_shadow_runs = pipe_cp.cpu_shadow_runs() - pipe_shadow_before;
    println!(
        "[CubeClBodyCoProcessor PipelinedAsync] gpu_hits={pipe_hits}/59, gpu_hit_p99.9={p999_gpu_ms:.4} ms, max_all={max_all_ms:.4} ms, shadow_runs={pipe_shadow_runs}"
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
        "pipelined worst-case block (incl. lazy shadow) {max_all_ms} ms >= 2.667 ms DAW budget"
    );

    // 4. Forced deadline miss (deadline_ns = 0) invokes lazy CPU shadow without heap allocation!
    let mut miss_cp = CubeClBodyCoProcessor::new(
        Some(runtime),
        cfg,
        tables,
        CoProcessorMode::AsyncRealtime { deadline_ns: 0 },
    )
    .expect("forced miss coproc");
    let (mut ml, mut mr) = ([0.0_f32; 128], [0.0_f32; 128]);
    let st_miss = assert_no_alloc(|| miss_cp.process_block(&[], &[], &drive, &mut ml, &mut mr));
    assert!(!st_miss.used_gpu);
    assert!(st_miss.deadline_missed);
    assert_eq!(st_miss.total_cpu_shadow_runs, 1);
    assert!(ml.iter().chain(&mr).all(|v| v.is_finite()));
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
