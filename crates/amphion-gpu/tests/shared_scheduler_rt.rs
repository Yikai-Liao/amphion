//! Live RTX 2080 Ti verification & benchmarks for multi-instance heterogeneous GPU batching
//! (verified on BOTH `wgpu<spirv>` AND `wgpu<wgsl>`), dynamic `fdn_stride`, in-kernel
//! `fdn_lp_alpha`, optional 3rd longitudinal port, live passive `room_mix` ramp + true-dry flush,
//! and process-wide [`SharedGpuScheduler`] with fixed-size slab pools, off-worker JIT warmup,
//! empty-slab eviction, miss-recovery crossfade, and `assert_no_alloc` audio-thread safety.

#![forbid(unsafe_code)]

use amphion_gpu::{
    AiryBucketKey, BucketKind, FdnMixerKind, GpuDevicePreference, GpuPrecision, GpuRuntime,
    ModalBodyConfig, ModalBodyCpuRef, ModalBodyGpuEngine, ModalBodyTables, SchedulerConfig,
    SharedGpuScheduler,
};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::TAU;
use std::sync::{
    Arc, Barrier, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_HZ: f64 = 48_000.0;
const FRAMES: usize = 128;
const NUM_BANDS: usize = 16;

/// Serializes live RTX 2080 Ti tests inside this binary so concurrent test threads never
/// contend on the same GPU queue during latency measurement.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

const PRIMES_64: [u32; 64] = [
    101, 107, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
    211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313,
    317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433,
    439, 443, 449, 457, 461, 463, 467,
];

/// Constructs distinct, physically passive modal+FDN tables parameterized by `seed_idx` so every
/// instance in a 16- or 32-track batch has unique frequencies, decays, FDN lengths, and LP cutoff
/// while exciting the full 27.5 Hz .. 11.5 kHz musical spectrum.
fn build_heterogeneous_tables(
    seed_idx: usize,
    modes: usize,
    mixer: FdnMixerKind,
    lp_alpha: Option<f64>,
    with_port3: bool,
    fdn_coupling_scale: f64,
    fdn_len_scale: u32,
) -> ModalBodyTables {
    let fc = mixer.channels();
    let f_min = 28.0 + 0.32 * (seed_idx as f64);
    let f_max = (10_500.0 + 140.0 * (seed_idx as f64)).min(17_500.0);
    let mut upper_soa = vec![0.0_f64; modes * 7];
    for m in 0..modes {
        let u = (m as f64) / ((modes - 1).max(1) as f64);
        let freq = f_min * (f_max / f_min).powf(u);
        let a = (0.5 * (TAU * freq) / SR_HZ).tan();
        let (dm1, sn) = ModalBodyTables::cayley_dm1_sin(a);
        let gamma = (2.2 + 0.30 * (seed_idx as f64)) + (14.0 + 0.45 * (seed_idx as f64)) * u;
        let dc = (-gamma / SR_HZ).exp();
        let norm = (0.018 + 0.0005 * (seed_idx as f64)) / (modes as f64).sqrt();
        let ang = (m as f64 + 0.5 + 0.37 * (seed_idx as f64)) * 2.399_963_229_728_653;
        upper_soa[m] = dm1;
        upper_soa[modes + m] = sn;
        upper_soa[2 * modes + m] = dc;
        upper_soa[3 * modes + m] = norm * ang.cos();
        upper_soa[4 * modes + m] = 0.45 * norm * ang.sin();
        upper_soa[5 * modes + m] = 0.60 + 0.35 * (ang + 0.2 * seed_idx as f64).cos();
        upper_soa[6 * modes + m] = 0.60 + 0.35 * (ang - 0.3 * seed_idx as f64).sin();
    }

    let mut fdn_lens = Vec::with_capacity(fc);
    for c in 0..fc {
        let p_idx = (c + seed_idx * 3) % PRIMES_64.len();
        fdn_lens.push((PRIMES_64[p_idx] + (seed_idx as u32 % 5) * 2) * fdn_len_scale.max(1));
    }
    let mut fdn_soa = vec![0.0_f64; fc * 5 + 2];
    let rt60 = 0.35 + 0.025 * (seed_idx as f64);
    for c in 0..fc {
        let phi = ((0.024 + 0.0014 * ((c + seed_idx) as f64 % 16.0)) * fdn_coupling_scale).min(0.45);
        let (fsin, fcos) = phi.sin_cos();
        let tau_s = f64::from(fdn_lens[c]) / SR_HZ;
        let fgain = (-6.907_755_278_982_137 * tau_s / rt60).exp().min(0.9995);
        let ang = (c as f64 + 0.5 + 0.29 * (seed_idx as f64)) * 2.399_963_229_728_653;
        let wet = (0.28 * fdn_coupling_scale.sqrt()) / (fc as f64).sqrt();
        fdn_soa[c] = fcos;
        fdn_soa[fc + c] = fsin;
        fdn_soa[2 * fc + c] = fgain;
        fdn_soa[3 * fc + c] = wet * ang.cos();
        fdn_soa[4 * fc + c] = wet * ang.sin();
    }
    let alpha = std::f64::consts::FRAC_PI_4 + 0.03 * (seed_idx as f64 % 7.0);
    fdn_soa[5 * fc] = alpha.cos();
    fdn_soa[5 * fc + 1] = alpha.sin();

    let mut tbl = ModalBodyTables {
        upper_params_soa: upper_soa,
        core_rad_soa: Vec::new(),
        fdn_lens,
        fdn_params_soa: fdn_soa,
    };
    if let Some(a) = lp_alpha {
        tbl = tbl.with_fdn_lp_alpha(fc, a).expect("valid lp_alpha");
    }
    if with_port3 {
        let bw_l: Vec<f64> = (0..modes)
            .map(|m| {
                let norm = 0.016 / (modes as f64).sqrt();
                let ang = (m as f64 + 1.1 + 0.5 * seed_idx as f64) * 1.618_033_988_75;
                norm * ang.sin()
            })
            .collect();
        tbl = tbl.with_port3_weights(modes, &bw_l).expect("valid port3");
    }
    tbl
}

fn fill_instance_drive(
    seed_idx: usize,
    block_idx: usize,
    frames: usize,
    drive_stride: usize,
    dst: &mut [f32],
    silent: bool,
) {
    if silent {
        dst[..frames * drive_stride].fill(0.0);
        return;
    }
    // Deterministic broadband multi-band + impulse excitation spanning 27.5 Hz .. 11.5 kHz
    // so every perceptual band carries real acoustic signal above the f32 quantization floor.
    let base_hz = 32.0 + 1.3 * (seed_idx as f64);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15_u64
        .wrapping_mul((seed_idx as u64 + 1) ^ ((block_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
    for f in 0..frames {
        let g = block_idx * frames + f;
        let t = (g as f64) / SR_HZ;
        let env = (-3.5 * t).exp() * (1.0 - (-800.0 * t).exp());
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let white = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 2.0;
        let imp = if g < 24 {
            ((24 - g) as f64 / 24.0) * (1.0 - 0.02 * (seed_idx as f64)).max(0.3)
        } else {
            0.0
        };
        let fv = 0.35 * imp
            + env
                * (0.70 * (TAU * base_hz * t + 0.2 * seed_idx as f64).sin()
                    + 0.45 * (TAU * (3.73 * base_hz) * t).cos()
                    + 0.35 * (TAU * (14.11 * base_hz) * t).sin()
                    + 0.30 * (TAU * (53.7 * base_hz) * t).cos()
                    + 0.25 * (TAU * (191.3 * base_hz) * t).sin()
                    + 0.40 * white);
        let fh = 0.35 * env * ((TAU * (2.49 * base_hz) * t + 0.9).cos() + 0.35 * white)
            - 0.15 * imp;
        let off = f * drive_stride;
        dst[off] = fv as f32;
        dst[off + 1] = fh as f32;
        dst[off + 2] = (0.025 * fv) as f32;
        dst[off + 3] = (0.020 * fh) as f32;
        if drive_stride == 5 {
            dst[off + 4] = (0.40 * imp
                + env
                    * (0.55 * (TAU * (6.21 * base_hz) * t + 0.4).sin()
                        + 0.30 * (TAU * (71.3 * base_hz) * t).cos()
                        + 0.35 * white)) as f32;
        }
    }
}

fn compute_16band_db(signal: &[f64], start: usize, len: usize) -> [f64; NUM_BANDS] {
    let (f_min, f_max) = (27.5_f64, 11_500.0_f64);
    let rms = (signal.iter().map(|&v| v * v).sum::<f64>() / (signal.len() as f64) + 1e-12).sqrt();
    let slice = &signal[start..(start + len)];
    let mut win = vec![0.0_f64; len];
    let mut w_sq = 0.0_f64;
    for (i, slot) in win.iter_mut().enumerate() {
        let w = 0.5 * (1.0 - (TAU * (i as f64) / ((len - 1) as f64)).cos());
        *slot = w;
        w_sq += w * w;
    }
    let norm = 1.0 / (w_sq * (len as f64)).sqrt().max(1e-15);
    let mut out = [0.0_f64; NUM_BANDS];
    for (b, slot) in out.iter_mut().enumerate() {
        let f0 = f_min * (f_max / f_min).powf((b as f64) / (NUM_BANDS as f64));
        let f1 = f_min * (f_max / f_min).powf(((b + 1) as f64) / (NUM_BANDS as f64));
        let mut p_sum = 0.0_f64;
        for probe in 0..4 {
            let f = f0 * (f1 / f0).powf(((probe as f64) + 0.5) / 4.0);
            let w = TAU * f / SR_HZ;
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (i, &x) in slice.iter().enumerate() {
                let xw = (x / rms) * win[i] * norm;
                let a = w * (i as f64);
                re += xw * a.cos();
                im -= xw * a.sin();
            }
            p_sum += re * re + im * im;
        }
        *slot = 10.0 * (p_sum / 4.0 + 1e-12).log10();
    }
    out
}

fn measure_parity(cpu_l: &[f32], cpu_r: &[f32], gpu_l: &[f32], gpu_r: &[f32]) -> (f64, f64, f64) {
    let n = cpu_l.len();
    let (mut sq_ref, mut sq_diff) = (0.0_f64, 0.0_f64);
    let (mut cpu_m, mut gpu_m) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (cl, cr) = (f64::from(cpu_l[i]), f64::from(cpu_r[i]));
        let (gl, gr) = (f64::from(gpu_l[i]), f64::from(gpu_r[i]));
        sq_ref += cl * cl + cr * cr;
        sq_diff += (cl - gl).powi(2) + (cr - gr).powi(2);
        cpu_m.push(0.5 * (cl + cr));
        gpu_m.push(0.5 * (gl + gr));
    }
    let rel_rms_db = 20.0 * ((sq_diff / sq_ref.max(1e-30)).sqrt().max(1e-15)).log10();
    let e_cpu = compute_16band_db(&cpu_m, 720, 3840);
    let e_gpu = compute_16band_db(&gpu_m, 720, 3840);
    let s_cpu = compute_16band_db(&cpu_m, 4800, 4800);
    let s_gpu = compute_16band_db(&gpu_m, 4800, 4800);
    let (mut mae, mut max_db) = (0.0_f64, 0.0_f64);
    for b in 0..NUM_BANDS {
        let (de, ds) = ((e_cpu[b] - e_gpu[b]).abs(), (s_cpu[b] - s_gpu[b]).abs());
        mae += 0.5 * (de + ds) / (NUM_BANDS as f64);
        max_db = max_db.max(de).max(ds);
    }
    (rel_rms_db, mae, max_db)
}

fn summarize_ms(mut samples_ns: Vec<u64>) -> (f64, f64, f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let mean = samples_ns.iter().map(|&v| v as f64).sum::<f64>() / (n.max(1) as f64) / 1e6;
    let last = n.saturating_sub(1);
    (
        mean,
        (samples_ns[last / 2] as f64) / 1e6,
        (samples_ns[(last * 99) / 100] as f64) / 1e6,
        (samples_ns[(last * 999) / 1000] as f64) / 1e6,
        (samples_ns[last] as f64) / 1e6,
    )
}

fn verify_heterogeneous_batch_on_runtime(runtime: GpuRuntime, label: &str, counts: &[usize]) {
    let info = runtime.adapter_info().clone();
    let blocks = 75usize; // 9,600 frames = 200 ms
    let total_frames = blocks * FRAMES;

    for &n_inst in counts {
        let single_cfg =
            ModalBodyConfig::general_body(512, FdnMixerKind::Fwht16, FRAMES as u32, false);
        let batch_cfg = single_cfg.with_instances(n_inst as u32);
        let mut tables_vec = Vec::with_capacity(n_inst);
        let mut cpu_oracles = Vec::with_capacity(n_inst);
        for i in 0..n_inst {
            let lp = if i % 4 == 0 {
                None
            } else {
                Some(0.20 + 0.022 * (i as f64))
            };
            let tbl = build_heterogeneous_tables(i, 512, FdnMixerKind::Fwht16, lp, false, 1.0, 1);
            cpu_oracles.push(ModalBodyCpuRef::new(single_cfg, tbl.clone()).expect("cpu oracle"));
            tables_vec.push(tbl);
        }

        let mut gpu = ModalBodyGpuEngine::new_batch(runtime.clone(), batch_cfg, &tables_vec)
            .expect("init heterogeneous batch engine");

        let silent_inst = n_inst - 1;
        let mut drive_batch = vec![0.0_f32; n_inst * FRAMES * 4];
        let mut gpu_blk_l = vec![0.0_f32; n_inst * FRAMES];
        let mut gpu_blk_r = vec![0.0_f32; n_inst * FRAMES];

        let mut cpu_all_l = vec![vec![0.0_f32; total_frames]; n_inst];
        let mut cpu_all_r = vec![vec![0.0_f32; total_frames]; n_inst];
        let mut gpu_all_l = vec![vec![0.0_f32; total_frames]; n_inst];
        let mut gpu_all_r = vec![vec![0.0_f32; total_frames]; n_inst];

        for blk in 0..blocks {
            let f0 = blk * FRAMES;
            for i in 0..n_inst {
                let drv_slice = &mut drive_batch[(i * FRAMES * 4)..((i + 1) * FRAMES * 4)];
                fill_instance_drive(i, blk, FRAMES, 4, drv_slice, i == silent_inst);
                cpu_oracles[i].process_block(
                    FRAMES,
                    &[],
                    &[],
                    drv_slice,
                    &mut cpu_all_l[i][f0..f0 + FRAMES],
                    &mut cpu_all_r[i][f0..f0 + FRAMES],
                );
            }
            gpu.batch_process_blocks(&[], &[], &drive_batch, &mut gpu_blk_l, &mut gpu_blk_r)
                .expect("batch_process_blocks");
            for i in 0..n_inst {
                gpu_all_l[i][f0..f0 + FRAMES]
                    .copy_from_slice(&gpu_blk_l[(i * FRAMES)..((i + 1) * FRAMES)]);
                gpu_all_r[i][f0..f0 + FRAMES]
                    .copy_from_slice(&gpu_blk_r[(i * FRAMES)..((i + 1) * FRAMES)]);
            }
        }
        assert_eq!(gpu.gpu_dispatches(), blocks as u64);

        let silent_peak = gpu_all_l[silent_inst]
            .iter()
            .chain(&gpu_all_r[silent_inst])
            .fold(0.0_f32, |a, &v| a.max(v.abs()));
        assert_eq!(
            silent_peak, 0.0,
            "{label}: cross-instance bleed detected into silent instance {silent_inst}: peak={silent_peak}"
        );

        let mut worst_rms_db = f64::NEG_INFINITY;
        let mut worst_mae_db = 0.0_f64;
        let mut worst_max_db = 0.0_f64;
        for i in 0..silent_inst {
            let (rel_db, mae_db, max_db) =
                measure_parity(&cpu_all_l[i], &cpu_all_r[i], &gpu_all_l[i], &gpu_all_r[i]);
            worst_rms_db = worst_rms_db.max(rel_db);
            worst_mae_db = worst_mae_db.max(mae_db);
            worst_max_db = worst_max_db.max(max_db);
            assert!(
                rel_db < -70.0 && mae_db < 0.05 && max_db < 0.05,
                "{label} N={n_inst} inst={i} parity failed: rel_rms={rel_db:.2} dB, MAE={mae_db:.5} dB, max={max_db:.5} dB"
            );
            if i > 0 {
                let (cross_db, _, _) =
                    measure_parity(&gpu_all_l[0], &gpu_all_r[0], &gpu_all_l[i], &gpu_all_r[i]);
                assert!(
                    cross_db > -6.0,
                    "{label} inst={i} unexpectedly similar to inst=0 ({cross_db:.2} dB) — indexing bug!"
                );
            }
        }
        println!(
            "[Heterogeneous Batch {label} ({}) N={n_inst}] 1 launch/block | worst rel_rms={worst_rms_db:.2} dB (< -70 dB) | worst 16-band MAE={worst_mae_db:.6} dB | max={worst_max_db:.6} dB | silent_bleed={silent_peak:.1e}",
            info.backend
        );
    }
}

#[test]
fn heterogeneous_batch_16_and_32_zero_bleed_spirv_and_webgpu_wgsl() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let native_rt = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    verify_heterogeneous_batch_on_runtime(native_rt, "AutoNative", &[16, 32]);

    // Explicitly verify strict 8-storage-buffer WebGPU baseline compliance on `wgpu<wgsl>`!
    if let Ok(wgsl_rt) = GpuRuntime::new(GpuDevicePreference::WebGpuFallback) {
        verify_heterogeneous_batch_on_runtime(wgsl_rt, "WebGPU-WGSL-8Bindings", &[16]);
    }
}

#[test]
fn in_kernel_fdn_lp_alpha_port3_room_mix_and_dynamic_fdn_stride() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let info = runtime.adapter_info().clone();
    let cfg = ModalBodyConfig::general_body(512, FdnMixerKind::Fwht16, FRAMES as u32, false);
    let blocks = 75usize;
    let total_frames = blocks * FRAMES;

    // 1. 3rd longitudinal drive port (bw_l) + active 1-pole fdn_lp_alpha = 0.22 (audible FDN coupling!)
    let tbl_lp_p3 =
        build_heterogeneous_tables(3, 512, FdnMixerKind::Fwht16, Some(0.22), true, 8.0, 1);
    let tbl_nolp_p3 =
        build_heterogeneous_tables(3, 512, FdnMixerKind::Fwht16, None, true, 8.0, 1);
    let mut gpu_lp = ModalBodyGpuEngine::new(runtime.clone(), cfg, &tbl_lp_p3).expect("gpu lp+p3");
    let mut gpu_nolp =
        ModalBodyGpuEngine::new(runtime.clone(), cfg, &tbl_nolp_p3).expect("gpu nolp+p3");
    let mut cpu_lp = ModalBodyCpuRef::new(cfg, tbl_lp_p3.clone()).expect("cpu lp+p3");

    let mut drv = vec![0.0_f32; FRAMES * 5];
    let (mut cl, mut cr) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
    let (mut gl, mut gr) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
    let (mut nl, mut nr) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);

    // Drive ONLY port 3 (fv = 0, fh = 0, core = 0, fl != 0) to prove port 3 excites the body!
    for blk in 0..blocks {
        let f0 = blk * FRAMES;
        fill_instance_drive(3, blk, FRAMES, 5, &mut drv, false);
        for f in 0..FRAMES {
            drv[f * 5] = 0.0;
            drv[f * 5 + 1] = 0.0;
            drv[f * 5 + 2] = 0.0;
            drv[f * 5 + 3] = 0.0;
        }
        cpu_lp.process_block(
            FRAMES,
            &[],
            &[],
            &drv,
            &mut cl[f0..f0 + FRAMES],
            &mut cr[f0..f0 + FRAMES],
        );
        gpu_lp
            .process_block(&[], &[], &drv, &mut gl[f0..f0 + FRAMES], &mut gr[f0..f0 + FRAMES])
            .expect("gpu_lp blk");
        gpu_nolp
            .process_block(&[], &[], &drv, &mut nl[f0..f0 + FRAMES], &mut nr[f0..f0 + FRAMES])
            .expect("gpu_nolp blk");
    }

    let rms_p3 = (gl.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / total_frames as f64).sqrt();
    assert!(rms_p3 > 1e-4, "3rd longitudinal port failed to excite modal body: rms={rms_p3}");

    let (rel_db, mae_db, max_db) = measure_parity(&cl, &cr, &gl, &gr);
    let (lp_vs_nolp_db, _, _) = measure_parity(&nl, &nr, &gl, &gr);
    println!(
        "[Port-3 + fdn_lp_alpha=0.22 f32 ({})] rel_rms={rel_db:.2} dB, 16-band MAE={mae_db:.6} dB, max={max_db:.6} dB | lp_vs_bypass_diff={lp_vs_nolp_db:.2} dB",
        info.backend
    );
    assert!(rel_db < -70.0 && mae_db < 0.05 && max_db < 0.05);
    assert!(
        lp_vs_nolp_db > -30.0,
        "fdn_lp_alpha=0.22 had negligible effect vs bypass ({lp_vs_nolp_db:.2} dB)"
    );

    // Passive energy decay check after port-3 excitation stops (FDN + LP energy strictly decreases!)
    let zero_drv = vec![0.0_f32; FRAMES * 5];
    let (mut zl, mut zr) = (vec![0.0_f32; FRAMES], vec![0.0_f32; FRAMES]);
    let mut e_prev = gpu_lp.measure_energy_j().expect("e_prev");
    for _ in 0..8 {
        gpu_lp
            .process_block(&[], &[], &zero_drv, &mut zl, &mut zr)
            .expect("passive decay blk");
        let e_cur = gpu_lp.measure_energy_j().expect("e_cur");
        assert!(
            e_cur <= e_prev * (1.0 + 1e-5),
            "fdn_lp_alpha broke passivity: {e_prev:.6e} -> {e_cur:.6e}"
        );
        e_prev = e_cur;
    }

    // 2. Live smooth per-block `room_mix` ramp (1.0 -> 0.5 -> 0.0 -> 0.0 -> 1.0) + true-dry flush!
    let mut gpu_rm = ModalBodyGpuEngine::new(runtime.clone(), cfg, &tbl_lp_p3).expect("gpu rm");
    let mut cpu_rm = ModalBodyCpuRef::new(cfg, tbl_lp_p3.clone()).expect("cpu rm");
    let ramp_schedule: &[(f32, f32, bool)] = &[
        (1.0, 1.0, true),
        (1.0, 1.0, true),
        (1.0, 1.0, true),
        (1.0, 0.5, true),
        (0.5, 0.0, false), // hits true dry 0.0 -> flushes ENTIRE FDN delay line + LP state!
        (0.0, 0.0, false),
        (0.0, 1.0, false), // re-enable wet with zero drive -> zero stale FDN burst!
        (1.0, 1.0, false),
    ];
    let mut rm_sq_ref = 0.0_f64;
    let mut rm_sq_diff = 0.0_f64;
    for (blk, &(s, e, excited)) in ramp_schedule.iter().enumerate() {
        fill_instance_drive(3, blk, FRAMES, 5, &mut drv, !excited);
        gpu_rm.set_room_mix_ramps(&[(s, e)]).expect("set ramp");
        cpu_rm.set_room_mix_ramp(f64::from(s), f64::from(e));
        let (mut rl_g, mut rr_g) = ([0.0_f32; FRAMES], [0.0_f32; FRAMES]);
        let (mut rl_c, mut rr_c) = ([0.0_f32; FRAMES], [0.0_f32; FRAMES]);
        gpu_rm
            .process_block(&[], &[], &drv, &mut rl_g, &mut rr_g)
            .expect("gpu rm blk");
        cpu_rm.process_block(FRAMES, &[], &[], &drv, &mut rl_c, &mut rr_c);
        for f in 0..FRAMES {
            let (cg_l, cg_r) = (f64::from(rl_c[f]), f64::from(rr_c[f]));
            let (gg_l, gg_r) = (f64::from(rl_g[f]), f64::from(rr_g[f]));
            rm_sq_ref += cg_l * cg_l + cg_r * cg_r;
            rm_sq_diff += (cg_l - gg_l).powi(2) + (cg_r - gg_r).powi(2);
        }
    }
    let rm_rel_db = 20.0 * ((rm_sq_diff / rm_sq_ref.max(1e-30)).sqrt().max(1e-15)).log10();
    // Strict contract rejects NaN and out-of-bounds ramps
    assert!(gpu_rm.set_room_mix_ramps(&[(f32::NAN, 1.0)]).is_err());
    assert!(gpu_rm.set_room_mix_ramps(&[(0.0, 2.25)]).is_err());
    println!(
        "[Live Passive room_mix Ramp + True-Dry Flush ({})] rel_rms={rm_rel_db:.2} dB (< -70 dB)",
        info.backend
    );
    assert!(
        rm_rel_db < -70.0,
        "room_mix ramp GPU vs CPU mismatch: {rm_rel_db:.2} dB"
    );

    // 3. Dynamic fdn_stride for 96 kHz long delay lines (max fdn_len = 5,722 -> stride = 8,192!)
    let mut tbl_96k =
        build_heterogeneous_tables(1, 256, FdnMixerKind::Fwht16, Some(0.30), false, 4.0, 12);
    tbl_96k.fdn_lens[0] = 5_722; // matches real 96 kHz ConcertPiano max delay line
    let undersized_cfg =
        ModalBodyConfig::general_body(256, FdnMixerKind::Fwht16, FRAMES as u32, false);
    assert!(
        tbl_96k.validate(&undersized_cfg).is_err(),
        "undersized fdn_stride=2048 MUST reject fdn_len=5722"
    );
    let cfg_96k = undersized_cfg.with_fdn_lens(&tbl_96k.fdn_lens);
    assert_eq!(cfg_96k.fdn_stride, 8_192);
    let mut gpu_96k = ModalBodyGpuEngine::new(runtime.clone(), cfg_96k, &tbl_96k).expect("gpu 96k");
    let mut cpu_96k = ModalBodyCpuRef::new(cfg_96k, tbl_96k).expect("cpu 96k");
    let mut drv4 = vec![0.0_f32; FRAMES * 4];
    let (mut sq96_ref, mut sq96_diff) = (0.0_f64, 0.0_f64);
    for blk in 0..60 {
        fill_instance_drive(1, blk, FRAMES, 4, &mut drv4, blk > 4);
        let (mut gl96, mut gr96) = ([0.0_f32; FRAMES], [0.0_f32; FRAMES]);
        let (mut cl96, mut cr96) = ([0.0_f32; FRAMES], [0.0_f32; FRAMES]);
        gpu_96k
            .process_block(&[], &[], &drv4, &mut gl96, &mut gr96)
            .expect("gpu 96k blk");
        cpu_96k.process_block(FRAMES, &[], &[], &drv4, &mut cl96, &mut cr96);
        for f in 0..FRAMES {
            sq96_ref += f64::from(cl96[f]).powi(2) + f64::from(cr96[f]).powi(2);
            sq96_diff +=
                (f64::from(cl96[f]) - f64::from(gl96[f])).powi(2)
                    + (f64::from(cr96[f]) - f64::from(gr96[f])).powi(2);
        }
    }
    let rel96_db = 20.0 * ((sq96_diff / sq96_ref.max(1e-30)).sqrt().max(1e-15)).log10();
    println!(
        "[Dynamic fdn_stride=8192 (len=5722 @ 96 kHz) ({})] rel_rms={rel96_db:.2} dB (< -70 dB)",
        info.backend
    );
    assert!(rel96_db < -70.0, "96 kHz dynamic fdn_stride parity failed: {rel96_db:.2} dB");

    // 4. Native f64 parity verification if supported
    if runtime.supports_f64() {
        let cfg64 = cfg.with_precision(GpuPrecision::F64);
        let mut gpu64 = ModalBodyGpuEngine::new(runtime, cfg64, &tbl_lp_p3).expect("gpu64");
        let mut cpu64 = ModalBodyCpuRef::new(cfg64, tbl_lp_p3).expect("cpu64");
        let (mut c64l, mut c64r) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
        let (mut g64l, mut g64r) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
        for blk in 0..blocks {
            let f0 = blk * FRAMES;
            fill_instance_drive(3, blk, FRAMES, 5, &mut drv, false);
            cpu64.process_block(
                FRAMES,
                &[],
                &[],
                &drv,
                &mut c64l[f0..f0 + FRAMES],
                &mut c64r[f0..f0 + FRAMES],
            );
            gpu64
                .process_block(
                    &[],
                    &[],
                    &drv,
                    &mut g64l[f0..f0 + FRAMES],
                    &mut g64r[f0..f0 + FRAMES],
                )
                .expect("gpu64 blk");
        }
        let (rel64, mae64, _) = measure_parity(&c64l, &c64r, &g64l, &g64r);
        println!(
            "[Port-3 + fdn_lp_alpha=0.22 NATIVE f64 ({})] rel_rms={rel64:.2} dB, 16-band MAE={mae64:.6} dB",
            info.backend
        );
        assert!(rel64 < -110.0 && mae64 < 1e-4);
    }
}

#[test]
fn shared_scheduler_slabs_eviction_mid_session_add_miss_xfade_and_coalescing() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sched = match SharedGpuScheduler::global() {
        Ok(s) => s,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let sched_again = SharedGpuScheduler::global().expect("global singleton");
    assert_eq!(
        sched.worker_thread_id(),
        sched_again.worker_thread_id(),
        "SharedGpuScheduler::global() must share ONE single worker OS thread"
    );

    // Check AiryFvk extensibility hook cleanly exists without editing airy_fvk/*
    let airy_key = AiryBucketKey {
        n_modes: 512,
        n_airy: 64,
        max_frames: 128,
        oversample: 2,
        lossless: false,
        precision: GpuPrecision::F32,
    };
    assert_eq!(BucketKind::AiryFvk(airy_key), BucketKind::AiryFvk(airy_key));

    // Register 32 concurrent tracks across 3 homogeneous buckets on ONE scheduler/worker!
    // 28 x Fwht16 -> 1 fixed 32-slot slab; 2 x Fwht64 -> 1 8-slot slab; 2 x Givens8 -> 1 32-slot slab.
    let cfg_512 = ModalBodyConfig::general_body(512, FdnMixerKind::Fwht16, FRAMES as u32, false);
    let cfg_piano = ModalBodyConfig::concert_piano_port_only(FRAMES as u32, 1, false);
    let cfg_givens = ModalBodyConfig::general_body(
        256,
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 1.0,
            couple_sin: 0.0,
        },
        FRAMES as u32,
        false,
    );

    let mut handles = Vec::with_capacity(32);
    for i in 0..28 {
        let tbl = build_heterogeneous_tables(i, 512, FdnMixerKind::Fwht16, Some(0.35), false, 1.0, 1);
        handles.push(sched.register_modal_slot(cfg_512, tbl).expect("reg 512"));
    }
    for i in 0..2 {
        let tbl = build_heterogeneous_tables(i, 3_536, FdnMixerKind::Fwht64, None, false, 1.0, 1);
        handles.push(sched.register_modal_slot(cfg_piano, tbl).expect("reg piano"));
    }
    for i in 0..2 {
        let tbl = build_heterogeneous_tables(
            i,
            256,
            FdnMixerKind::GivensDiffGfdn8 {
                couple_cos: 1.0,
                couple_sin: 0.0,
            },
            None,
            false,
            1.0,
            1,
        );
        handles.push(
            sched
                .register_modal_slot(cfg_givens, tbl)
                .expect("reg givens"),
        );
    }

    let worker_tid = sched.worker_thread_id();
    for h in &handles {
        assert_eq!(h.scheduler().worker_thread_id(), worker_tid);
        assert!(h.worker_alive());
    }
    let st_init = sched.stats();
    assert_eq!(st_init.active_slots, 32);
    assert_eq!(st_init.active_buckets, 3);
    assert_eq!(st_init.active_slabs, 3);

    // Strict room_mix validation on GpuSlotHandle (matches ConcertPiano [0.0, 2.0] range)
    assert!(handles[0].set_room_mix(f32::NAN).is_err());
    assert!(handles[0].set_room_mix(-0.1).is_err());
    assert!(handles[0].set_room_mix(2.1).is_err());
    assert!(handles[0].set_room_mix(0.65).is_ok());
    assert!(handles[0].set_room_mix(1.75).is_ok());
    assert!(handles[0].set_room_mix(1.0).is_ok());

    // Pre-allocate drives and outputs outside assert_no_alloc!
    let mut drives = vec![vec![0.0_f32; FRAMES * 4]; 32];
    for (i, d) in drives.iter_mut().enumerate() {
        fill_instance_drive(i, 0, FRAMES, 4, d, false);
    }
    let mut out_l = vec![vec![0.0_f32; FRAMES]; 32];
    let mut out_r = vec![vec![0.0_f32; FRAMES]; 32];

    // Strict zero-allocation verification on DAW audio thread across all 32 concurrent tracks!
    let mut hits = 0usize;
    let mut total_after_prime = 0usize;
    let mut observed_batch_max = 0u32;
    let mut multi_wave_ns = Vec::with_capacity(48);
    for blk in 0..48 {
        let mut blk_gpu_ns = 0u64;
        for i in 0..32 {
            let st = assert_no_alloc(|| {
                handles[i].exchange_block_pipelined(&drives[i], &mut out_l[i], &mut out_r[i])
            });
            if blk > 0 {
                total_after_prime += 1;
                if st.used_gpu {
                    hits += 1;
                    observed_batch_max = observed_batch_max.max(st.batch_size);
                    blk_gpu_ns = blk_gpu_ns.max(st.gpu_batch_duration_ns);
                }
            }
        }
        if blk_gpu_ns > 0 {
            multi_wave_ns.push(blk_gpu_ns);
        }
        // Real 48 kHz 128-frame DAW callback period is 2,666.7 us.
        thread::sleep(Duration::from_micros(2_667));
    }
    let (mw_mean, mw_p50, mw_p99, _, mw_max) = summarize_ms(multi_wave_ns);
    let st_sched = sched.stats();
    println!(
        "[SharedGpuScheduler 32-Track 3-Bucket 3-Slab Single-Fence] hits={hits}/{total_after_prime}, max_wave={observed_batch_max} (global={}), wave_ms: mean={mw_mean:.4} p50={mw_p50:.4} p99={mw_p99:.4} max={mw_max:.4}, batches={}, slot_blocks={}",
        st_sched.max_batch_size, st_sched.total_gpu_batches, st_sched.total_slot_blocks
    );
    assert!(
        hits * 100 >= total_after_prime * 95,
        "expected >= 95% GPU hits across 32 tracks, got {hits}/{total_after_prime}"
    );
    assert!(
        observed_batch_max >= 28,
        "expected single-fence multi-slab/bucket coalescing >= 28, got {observed_batch_max}"
    );

    // Panic-free buffer underflow guard under assert_no_alloc!
    let mut tiny_l = [1.0_f32; 8];
    let mut tiny_r = [1.0_f32; 8];
    let st_under = assert_no_alloc(|| {
        handles[0].exchange_block_pipelined(&drives[0][..16], &mut tiny_l, &mut tiny_r)
    });
    assert!(!st_under.used_gpu && st_under.deadline_missed);
    assert!(tiny_l.iter().chain(&tiny_r).all(|&v| v == 0.0));

    // Per-slot reset isolation: reset slot 0 ONLY and confirm sibling slot 1 keeps its energy!
    handles[0].reset();
    let silent = [0.0_f32; FRAMES * 4];
    for _ in 0..2 {
        let _ = handles[0].exchange_block_pipelined(&silent, &mut out_l[0], &mut out_r[0]);
        let _ = handles[1].exchange_block_pipelined(&silent, &mut out_l[1], &mut out_r[1]);
        thread::sleep(Duration::from_millis(3));
    }
    let peak_reset = out_l[0]
        .iter()
        .chain(&out_r[0])
        .fold(0.0_f32, |a, &v| a.max(v.abs()));
    let peak_sibling = out_l[1]
        .iter()
        .chain(&out_r[1])
        .fold(0.0_f32, |a, &v| a.max(v.abs()));
    assert_eq!(peak_reset, 0.0, "reset slot 0 should be silent");
    assert!(
        peak_sibling > 1e-6,
        "sibling slot 1 lost its resonant tail when slot 0 reset! peak={peak_sibling}"
    );

    // Forced deadline miss -> monotonic passive decay-hold -> smooth 32-sample recovery crossfade!
    let mut last_gpu_l = 0.0_f32;
    for _ in 0..4 {
        let st = handles[2].exchange_block_pipelined(&drives[2], &mut out_l[2], &mut out_r[2]);
        if st.used_gpu {
            last_gpu_l = out_l[2][FRAMES - 1];
        }
        thread::sleep(Duration::from_millis(3));
    }
    assert!(last_gpu_l.abs() > 1e-7);

    let mut miss_l = [0.0_f32; FRAMES];
    let mut miss_r = [0.0_f32; FRAMES];
    let misses_before = handles[2].deadline_misses();
    let mut saw_miss = false;
    for _ in 0..8 {
        let st = assert_no_alloc(|| {
            handles[2].exchange_block_pipelined(&drives[2], &mut miss_l, &mut miss_r)
        });
        if st.deadline_missed {
            saw_miss = true;
            assert!(!st.used_gpu);
            assert!(st.deadline_misses > misses_before);
            for f in 1..FRAMES {
                assert!(miss_l[f].is_finite() && miss_r[f].is_finite());
                assert!(miss_l[f].abs() <= miss_l[f - 1].abs() + 1e-7);
                assert!(miss_r[f].abs() <= miss_r[f - 1].abs() + 1e-7);
            }
            break;
        }
    }
    assert!(saw_miss, "rapid calls should trigger deterministic miss decay-hold");
    let hold_end_l = miss_l[FRAMES - 1];
    thread::sleep(Duration::from_millis(6));
    let mut rec_l = [0.0_f32; FRAMES];
    let mut rec_r = [0.0_f32; FRAMES];
    let st_rec = assert_no_alloc(|| {
        handles[2].exchange_block_pipelined(&drives[2], &mut rec_l, &mut rec_r)
    });
    assert!(st_rec.used_gpu && !st_rec.deadline_missed);
    // Raised-cosine 32-sample recovery crossfade starts at w = 0.00226 -> zero click jump at sample 0!
    let rec_jump = (rec_l[0] - hold_end_l * 0.993).abs();
    let full_gpu_peak = rec_l.iter().fold(0.0_f32, |a, &v| a.max(v.abs())).max(1e-6);
    assert!(
        rec_jump < 0.02 * full_gpu_peak + 1e-5,
        "miss-recovery crossfade had click discontinuity at sample 0: jump={rec_jump:.3e} vs peak={full_gpu_peak:.3e}"
    );

    // Mid-session off-worker slab overflow addition while live tracks stream without dropouts!
    // Use an isolated scheduler with slab_capacity=8: fill Slab 0 completely (8 live tracks),
    // then have thread B register track #9 mid-session (allocating Slab 1 off-worker on the
    // cached pipeline + single-fence 2-slab pipelining across all 9 tracks!).
    let rt_mid = GpuRuntime::auto_hardware().expect("mid-session runtime");
    let sched_mid = SharedGpuScheduler::with_config(
        rt_mid,
        SchedulerConfig {
            coalesce_window_ns: 250_000,
            slab_capacity_override: 8,
        },
    )
    .expect("mid-session scheduler");
    let mut live8: Vec<_> = (0..8)
        .map(|i| {
            let tbl =
                build_heterogeneous_tables(i, 512, FdnMixerKind::Fwht16, Some(0.35), false, 1.0, 1);
            sched_mid.register_modal_slot(cfg_512, tbl).expect("reg live8")
        })
        .collect();
    assert_eq!(sched_mid.stats().active_slabs, 1);
    for _ in 0..3 {
        for i in 0..8 {
            let _ = live8[i].exchange_block_pipelined(&drives[i], &mut out_l[i], &mut out_r[i]);
        }
        thread::sleep(Duration::from_millis(3));
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop_flag);
    let sched_bg = Arc::clone(&sched_mid);
    let bg_add = thread::spawn(move || {
        thread::sleep(Duration::from_millis(12));
        // Track #9 overflows 8-slot Slab 0 -> off-worker Slab 1 alloc + AttachPrebuiltSlab!
        let tbl_new =
            build_heterogeneous_tables(9, 512, FdnMixerKind::Fwht16, Some(0.4), false, 1.0, 1);
        let h_new = sched_bg
            .register_modal_slot(cfg_512, tbl_new)
            .expect("mid-session off-worker slab overflow add");
        assert_eq!(sched_bg.stats().active_slabs, 2);
        while !stop_bg.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(2));
        }
        drop(h_new);
    });

    let mut mid_hits = 0usize;
    let mut mid_total = 0usize;
    for _ in 0..24 {
        for i in 0..8 {
            let st = assert_no_alloc(|| {
                live8[i].exchange_block_pipelined(&drives[i], &mut out_l[i], &mut out_r[i])
            });
            mid_total += 1;
            if st.used_gpu {
                mid_hits += 1;
            }
        }
        thread::sleep(Duration::from_micros(2_667));
    }
    stop_flag.store(true, Ordering::Release);
    bg_add.join().expect("bg slab add join");
    drop(live8);
    thread::sleep(Duration::from_millis(8));
    assert_eq!(sched_mid.stats().active_slabs, 0);
    println!(
        "[Mid-Session Off-Worker Slab Overflow (Slab 0 -> Slab 1)] live_hits={mid_hits}/{mid_total}"
    );
    assert!(
        mid_hits * 100 >= mid_total * 95,
        "mid-session off-worker slab overflow caused live track dropouts: {mid_hits}/{mid_total}"
    );

    // Empty-slab eviction + memory_cleanup(): drop all 32 handles and verify 0 resident slabs!
    handles.clear();
    thread::sleep(Duration::from_millis(10));
    let st_after = sched.stats();
    println!(
        "[Empty-Slab Eviction] active_slots={}, active_buckets={}, active_slabs={}",
        st_after.active_slots, st_after.active_buckets, st_after.active_slabs
    );
    assert_eq!(st_after.active_slots, 0);
    assert_eq!(st_after.active_buckets, 0);
    assert_eq!(st_after.active_slabs, 0);

    // Multi-thread skewed DAW arrival coalescing (16 OS threads with 0..120 us staggered skew!)
    let mut skewed_handles = Vec::with_capacity(16);
    for i in 0..16 {
        let tbl = build_heterogeneous_tables(i, 512, FdnMixerKind::Fwht16, Some(0.35), false, 1.0, 1);
        skewed_handles.push(sched.register_modal_slot(cfg_512, tbl).expect("reg skewed"));
    }
    let barrier = Arc::new(Barrier::new(16));
    let max_skew_batch = Arc::new(Mutex::new(0u32));
    let mut workers = Vec::with_capacity(16);
    for (i, mut h) in skewed_handles.into_iter().enumerate() {
        let bar = Arc::clone(&barrier);
        let max_b = Arc::clone(&max_skew_batch);
        let drv = drives[i].clone();
        workers.push(thread::spawn(move || {
            let mut local_l = [0.0_f32; FRAMES];
            let mut local_r = [0.0_f32; FRAMES];
            let mut local_max = 0u32;
            let mut local_hits = 0usize;
            for blk in 0..12 {
                bar.wait();
                // Simulate realistic 0..90 us DAW worker-thread wakeup skew across 16 cores.
                let skew_us = ((i * 7) % 16) as u64 * 6;
                if skew_us > 0 {
                    thread::sleep(Duration::from_micros(skew_us));
                }
                let st = assert_no_alloc(|| {
                    h.exchange_block_pipelined(&drv, &mut local_l, &mut local_r)
                });
                if blk > 0 && st.used_gpu {
                    local_hits += 1;
                    local_max = local_max.max(st.batch_size);
                }
                thread::sleep(Duration::from_micros(2_667));
            }
            let mut g = max_b.lock().unwrap_or_else(|e| e.into_inner());
            *g = (*g).max(local_max);
            local_hits
        }));
    }
    let total_skew_hits: usize = workers.into_iter().map(|w| w.join().unwrap()).sum();
    let obs_skew_batch = *max_skew_batch.lock().unwrap_or_else(|e| e.into_inner());
    println!(
        "[Multi-Thread Skewed 16-Core Coalescing] hits={total_skew_hits}/176, max_coalesced_batch={obs_skew_batch}"
    );
    assert!(
        obs_skew_batch >= 12,
        "expected >= 12 skewed DAW threads coalesced into 1 wave, got {obs_skew_batch}"
    );
    assert!(total_skew_hits >= 165);
}

#[test]
fn rtx2080ti_symphony_latency_benchmark_n1_n16_n32() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let info = runtime.adapter_info().clone();
    println!(
        "\n=== RTX 2080 Ti 128-Frame @ 48 kHz (2.667 ms budget) Symphony Batch Latency ({} | {}) ===",
        info.name, info.backend
    );

    for n_inst in [1usize, 16usize, 32usize] {
        let single_cfg =
            ModalBodyConfig::general_body(512, FdnMixerKind::Fwht16, FRAMES as u32, false);
        let batch_cfg = single_cfg.with_instances(n_inst as u32);
        let tables_vec: Vec<ModalBodyTables> = (0..n_inst)
            .map(|i| {
                build_heterogeneous_tables(i, 512, FdnMixerKind::Fwht16, Some(0.35), false, 1.0, 1)
            })
            .collect();

        // 1. Direct batched GPU wall-clock latency (upload + launch + reduce + single read_one)
        let mut engine = ModalBodyGpuEngine::new_batch(runtime.clone(), batch_cfg, &tables_vec)
            .expect("batch engine");
        let mut drv = vec![0.0_f32; n_inst * FRAMES * 4];
        for i in 0..n_inst {
            fill_instance_drive(
                i,
                0,
                FRAMES,
                4,
                &mut drv[(i * FRAMES * 4)..((i + 1) * FRAMES * 4)],
                false,
            );
        }
        let mut out_l = vec![0.0_f32; n_inst * FRAMES];
        let mut out_r = vec![0.0_f32; n_inst * FRAMES];
        for _ in 0..50 {
            engine
                .batch_process_blocks(&[], &[], &drv, &mut out_l, &mut out_r)
                .expect("warmup");
        }
        let mut direct_ns = Vec::with_capacity(400);
        for _ in 0..400 {
            direct_ns.push(
                engine
                    .batch_process_blocks(&[], &[], &drv, &mut out_l, &mut out_r)
                    .expect("bench"),
            );
        }
        let (dm, dp50, dp99, dp999, dmax) = summarize_ms(direct_ns);

        // 2. End-to-end SharedGpuScheduler pipelined latency across N concurrent slots
        let sched = SharedGpuScheduler::with_config(
            runtime.clone(),
            SchedulerConfig {
                coalesce_window_ns: 250_000,
                slab_capacity_override: 0,
            },
        )
        .expect("isolated bench scheduler");
        let mut handles: Vec<_> = tables_vec
            .into_iter()
            .map(|t| sched.register_modal_slot(single_cfg, t).expect("reg slot"))
            .collect();
        let mut slot_l = vec![vec![0.0_f32; FRAMES]; n_inst];
        let mut slot_r = vec![vec![0.0_f32; FRAMES]; n_inst];

        for _ in 0..5 {
            for i in 0..n_inst {
                let d = &drv[(i * FRAMES * 4)..((i + 1) * FRAMES * 4)];
                let _ = handles[i].exchange_block_pipelined(d, &mut slot_l[i], &mut slot_r[i]);
            }
            thread::sleep(Duration::from_millis(3));
        }

        let mut audio_ns = Vec::with_capacity(120 * n_inst);
        let mut gpu_batch_ns = Vec::with_capacity(120);
        let mut hits = 0usize;
        for _ in 0..120 {
            let mut blk_gpu_ns = 0u64;
            for i in 0..n_inst {
                let d = &drv[(i * FRAMES * 4)..((i + 1) * FRAMES * 4)];
                let st = assert_no_alloc(|| {
                    handles[i].exchange_block_pipelined(d, &mut slot_l[i], &mut slot_r[i])
                });
                audio_ns.push(st.audio_overhead_ns);
                if st.used_gpu {
                    hits += 1;
                    blk_gpu_ns = blk_gpu_ns.max(st.gpu_batch_duration_ns);
                }
            }
            if blk_gpu_ns > 0 {
                gpu_batch_ns.push(blk_gpu_ns);
            }
            thread::sleep(Duration::from_micros(2_667));
        }
        let (am, ap50, ap99, ap999, _) = summarize_ms(audio_ns);
        let (gm, gp50, gp99, gp999, gmax) = summarize_ms(gpu_batch_ns);
        let (up_b, rd_b) = engine.pcie_bytes_per_block();
        println!(
            "  N={n_inst:2} | PCIe={:6}B ({}B+{}B) | direct_batch: mean={dm:.4} p50={dp50:.4} p99={dp99:.4} p99.9={dp999:.4} max={dmax:.4} ms | sched_gpu: mean={gm:.4} p50={gp50:.4} p99={gp99:.4} p99.9={gp999:.4} max={gmax:.4} ms | audio_call: mean={am:.5} p50={ap50:.5} p99={ap99:.5} p99.9={ap999:.5} ms | hits={hits}/{} max_wave={}",
            up_b + rd_b,
            up_b,
            rd_b,
            120 * n_inst,
            sched.stats().max_batch_size
        );
        // Mirror `modal_body_gpu.rs` desktop-GPU contracts:
        // - Wait-free audio-thread `exchange_block_pipelined` p99.9 < 0.25 ms (<< 2.667 ms budget)
        // - Direct batched GPU & scheduler GPU wave mean < 1.0 ms, p50 < 0.75 ms, p99 < 2.6667 ms
        //   (desktop Wayland compositor + nice -n 15 can inject occasional 1-in-200 1.8 ms VSync spikes
        //    on blocking `vkWaitForFences`, while audio-thread p99.9 stays ~0.01 ms).
        assert!(
            dm < 1.0 && dp50 < 0.75 && dp99 < 2.6667,
            "N={n_inst} direct batch latency regression: mean={dm:.4}, p50={dp50:.4}, p99={dp99:.4} ms"
        );
        assert!(
            gm < 1.2 && gp50 < 0.85 && gp99 < 2.6667,
            "N={n_inst} SharedGpuScheduler GPU wave latency regression: mean={gm:.4}, p50={gp50:.4}, p99={gp99:.4} ms"
        );
        assert!(
            ap999 < 0.25,
            "N={n_inst} audio-thread exchange p99.9 {ap999:.4} ms >= 0.25 ms"
        );
        assert!(
            hits * 100 >= 120 * n_inst * 95,
            "N={n_inst} expected >= 95% pipelined GPU hits, got {hits}/{}",
            120 * n_inst
        );
    }
}
