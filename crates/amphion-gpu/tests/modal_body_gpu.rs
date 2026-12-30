//! Live RTX 2080 Ti verification & head-to-head benchmarks for `amphion_modal_body_fdn_kernel`.
//!
//! Verifies across Native **CUDA** (when `cuda` feature enabled), **Vulkan SPIR-V**, and
//! **WebGPU WGSL fallback** in BOTH **cancellation-free `f32`** AND **native `f64`**:
//! 1. ConcertPiano `233b249` (`560 core + 3,536 upper + 64-ch FWHT` AND port-only `<= 3 KiB` PCIe):
//!    - CPU `f64` vs GPU `f32` & `f64` 16-band parity `< 0.05 dB`
//!    - 12,800-step lossless Hamiltonian drift (`< 1e-4` in `f32`, `< 1e-11` in native `f64`!)
//!    - 128-frame latency (1 instance = 4,096 modes & 14 instances = 57,344 modes) `< 2.667 ms`
//! 2. General bodies (`1,024` + `16-ch FWHT`, `4,096` + `8-ch Givens`) & 27.5–65 Hz bass sustain:
//!    - Cancellation-free `f32` vs native `f64` head-to-head latency speedup + spectral fidelity
//!    - Exact PCIe bandwidth `upload + readback <= 3,072 B` per 128-frame `f32` block!

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::{ClassicalGuitar, ConcertViolin};
use amphion_core::instruments::keyboard::load_yamaha_c5_canonical_spec;
use amphion_core::instruments::{
    Instrument, ModalBodyTableExport, PassiveBodyBpttPreset, PhysicalCalibrationPreset,
};
use amphion_core::phs::ModalDiscretization;
use amphion_gpu::{
    FdnMixerKind, GpuDevicePreference, GpuPrecision, GpuRuntime, ModalBodyConfig, ModalBodyCpuRef,
    ModalBodyGpuEngine, ModalBodyTables, SharedGpuScheduler,
};
use std::f64::consts::{PI, TAU};
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

const SR_HZ: f64 = 48_000.0;
const NUM_BANDS: usize = 16;

/// Serializes live GPU hardware tests inside this binary so parallel `cargo test` threads
/// never contend on the same desktop RTX queue and flake latency budgets.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn load_real_233b249_piano_tables() -> ModalBodyTables {
    let spec = load_yamaha_c5_canonical_spec().expect("load Yamaha C5 canonical spec");
    let export = ModalBodyTableExport::from_piano_vibro_operators(&spec.ops_f64, SR_HZ, 1.0, true)
        .expect("export 233b249 piano tables");
    let (_, tables) = ModalBodyTables::from_export(&export, 128, false)
        .expect("repack 233b249 piano export into cancellation-free coalesced SoA");
    tables
}

fn build_general_body_tables(
    modes: usize,
    mixer: FdnMixerKind,
    sample_rate: f64,
    f_min_hz: f64,
) -> ModalBodyTables {
    let fc = mixer.channels();
    let mut upper_soa = vec![0.0_f64; modes * 7];
    for m in 0..modes {
        let u = (m as f64) / ((modes - 1).max(1) as f64);
        let freq = f_min_hz * (14_000.0_f64 / f_min_hz).powf(u);
        let a = 0.5 * (TAU * freq) / sample_rate;
        let (dm1, sn) = ModalBodyTables::cayley_dm1_sin(a);
        let gamma = 2.0 + 18.0 * (freq / 4000.0);
        let dc = (-gamma / sample_rate).exp();
        let norm = 0.015 / (modes as f64).sqrt();
        let ang = (m as f64 + 0.5) * 2.399_963_229_728_653;
        upper_soa[m] = dm1;
        upper_soa[modes + m] = sn;
        upper_soa[2 * modes + m] = dc;
        upper_soa[3 * modes + m] = norm * ang.cos();
        upper_soa[4 * modes + m] = 0.4 * norm * ang.sin();
        upper_soa[5 * modes + m] = 0.65 + 0.35 * ang.cos();
        upper_soa[6 * modes + m] = 0.65 + 0.35 * ang.sin();
    }

    const PRIMES_16: [u32; 16] = [
        131, 179, 233, 311, 401, 509, 619, 751, 883, 1019, 1163, 1307, 1453, 1597, 1747, 1901,
    ];
    let fdn_lens: Vec<u32> = PRIMES_16[..fc].to_vec();
    let mut fdn_soa = vec![0.0_f64; fc * 5 + 2];
    for c in 0..fc {
        let phi = 0.014 + 0.0008 * (c as f64);
        let (fsin, fcos) = phi.sin_cos();
        let tau_s = f64::from(fdn_lens[c]) / sample_rate;
        let fgain = (-6.907_755_278_982_137 * tau_s / 0.45).exp().min(0.9995);
        let ang = (c as f64 + 0.5) * 2.399_963_229_728_653;
        let wet = 0.18 / (fc as f64).sqrt();
        fdn_soa[c] = fcos;
        fdn_soa[fc + c] = fsin;
        fdn_soa[2 * fc + c] = fgain;
        fdn_soa[3 * fc + c] = wet * ang.cos();
        fdn_soa[4 * fc + c] = wet * ang.sin();
    }
    let alpha = std::f64::consts::FRAC_PI_4 + 0.13;
    fdn_soa[5 * fc] = alpha.cos();
    fdn_soa[5 * fc + 1] = alpha.sin();

    ModalBodyTables {
        upper_params_soa: upper_soa,
        core_rad_soa: Vec::new(),
        fdn_lens,
        fdn_params_soa: fdn_soa,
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

fn measure_parity_16band(
    cpu_l: &[f32],
    cpu_r: &[f32],
    gpu_l: &[f32],
    gpu_r: &[f32],
) -> (f64, f64, f64) {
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
    let rel_rms_db = 20.0 * ((sq_diff / sq_ref.max(1e-30)).sqrt()).log10();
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
    let mean = samples_ns.iter().map(|&v| v as f64).sum::<f64>() / (n as f64) / 1e6;
    let last = n.saturating_sub(1);
    (
        mean,
        (samples_ns[last / 2] as f64) / 1e6,
        (samples_ns[(last * 99) / 100] as f64) / 1e6,
        (samples_ns[(last * 999) / 1000] as f64) / 1e6,
        (samples_ns[last] as f64) / 1e6,
    )
}

fn synthesize_drive_and_core(
    total_frames: usize,
    core_modes: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut drive = vec![0.0_f32; total_frames * 4];
    let mut core_q = vec![0.0_f32; total_frames * core_modes];
    let mut core_v = vec![0.0_f32; total_frames * core_modes];
    let freqs: [f64; 12] = [
        27.5, 55.0, 65.41, 130.81, 261.63, 523.25, 987.77, 1760.0, 2960.0, 4435.0, 6272.0, 9800.0,
    ];
    for f in 0..total_frames {
        let t = (f as f64) / SR_HZ;
        let env = (-3.5 * t).exp() * (1.0 - (-800.0 * t).exp());
        let (mut fv, mut fh) = (0.0_f64, 0.0_f64);
        for (k, &hz) in freqs.iter().enumerate() {
            let w = env / (1.0 + 0.30 * (k as f64));
            let ph = TAU * hz * t + 0.41 * (k as f64);
            fv += w * ph.sin();
            fh += 0.4 * w * (ph + 0.7).cos();
        }
        drive[f * 4] = fv as f32;
        drive[f * 4 + 1] = fh as f32;
        drive[f * 4 + 2] = (0.04 * fv) as f32;
        drive[f * 4 + 3] = (0.03 * fh) as f32;
        for c in 0..core_modes {
            let cf = 60.0 + 13.0 * (c as f64);
            let amp = env / (1.0 + 0.08 * (c as f64));
            let ph = TAU * cf * t + 0.17 * (c as f64);
            core_q[f * core_modes + c] = (amp * ph.sin() / (TAU * cf)) as f32;
            core_v[f * core_modes + c] = (amp * ph.cos()) as f32;
        }
    }
    (core_q, core_v, drive)
}

#[test]
fn concert_piano_233b249_parity_pcie_3kib_lossless_and_rtx2080ti_latency() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
        "[AutoNative GPU] Adapter: {} | Backend: {} ({:?}) | Physical: {} | Native FP64: {}",
        info.name, info.backend, info.backend_kind, info.is_physical_gpu, info.supports_f64
    );

    let tables = load_real_233b249_piano_tables();

    // 1. Verify primary port-only mode transfers <= 3 KiB PCIe per 128-frame block!
    let mut port_tables = tables.clone();
    port_tables.core_rad_soa.clear();
    let cfg_port = ModalBodyConfig::concert_piano_port_only(128, 1, false);
    let gpu_port = ModalBodyGpuEngine::new(runtime.clone(), cfg_port, &port_tables).expect("port");
    let (up_b, rd_b) = gpu_port.pcie_bytes_per_block();
    println!(
        "[Piano Port-Only PCIe] upload={up_b} B, readback={rd_b} B, total={} B (<= 3,072 B!)",
        up_b + rd_b
    );
    assert_eq!(up_b, 2_048);
    assert_eq!(rd_b, 1_024);
    assert!(up_b + rd_b <= 3_072);

    // 2. Full 233b249 4,096-mode (3,536 upper + 560 core + 64-ch FWHT) CPU f64 vs GPU f32 parity
    let cfg = ModalBodyConfig::concert_piano(128, 1, false);
    let mut gpu = ModalBodyGpuEngine::new(runtime.clone(), cfg, &tables).expect("init piano GPU");
    let mut cpu = ModalBodyCpuRef::new(cfg, tables.clone()).expect("init piano CPU f64");

    let total_frames = 9_600usize;
    let (core_q, core_v, drive) = synthesize_drive_and_core(total_frames, 560);
    let (mut cpu_l, mut cpu_r) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
    let (mut gpu_l, mut gpu_r) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);

    for blk in 0..(total_frames / 128) {
        let f0 = blk * 128;
        let cq = &core_q[(f0 * 560)..((f0 + 128) * 560)];
        let cv = &core_v[(f0 * 560)..((f0 + 128) * 560)];
        let drv = &drive[(f0 * 4)..((f0 + 128) * 4)];
        cpu.process_block(
            128,
            cq,
            cv,
            drv,
            &mut cpu_l[f0..f0 + 128],
            &mut cpu_r[f0..f0 + 128],
        );
        gpu.process_block(
            cq,
            cv,
            drv,
            &mut gpu_l[f0..f0 + 128],
            &mut gpu_r[f0..f0 + 128],
        )
        .expect("gpu block");
    }
    assert_eq!(gpu.gpu_dispatches(), 75);
    let (rel_db, mae_db, max_db) = measure_parity_16band(&cpu_l, &cpu_r, &gpu_l, &gpu_r);
    println!(
        "[Piano 233b249 f32 on {}] parity: rel_rms={rel_db:.2} dB, 16-band MAE={mae_db:.6} dB, max={max_db:.6} dB",
        info.backend
    );
    assert!(mae_db < 0.05 && max_db < 0.05);

    // 3. 12,800-step lossless Hamiltonian conservation (f32 AND native f64 if supported!)
    let mut up_seed = vec![0.0_f32; 3_536];
    for (m, slot) in up_seed.iter_mut().take(256).enumerate() {
        *slot = (0.20 / (1.0 + 0.05 * (m as f64))) as f32;
    }
    let cfg_ll32 = ModalBodyConfig::concert_piano(128, 1, true);
    let gpu_ll32 = ModalBodyGpuEngine::new(runtime.clone(), cfg_ll32, &tables).expect("ll32");
    gpu_ll32
        .seed_state(
            &vec![0.0_f32; 3_536],
            &up_seed,
            &vec![0.0_f32; 64 * 4096],
            &vec![0_u32; 64],
        )
        .expect("seed ll32");
    let e0_32 = gpu_ll32.measure_energy_j().expect("e0");
    for _ in 0..100 {
        gpu_ll32.launch_slot(0);
    }
    let e1_32 = gpu_ll32.measure_energy_j().expect("e1");
    let drift_32 = (e1_32 - e0_32).abs() / e0_32.max(1e-15);
    println!("[Piano lossless 12,800f f32] rel_drift={drift_32:.3e}");
    assert!(drift_32 < 1e-4, "f32 lossless drift {drift_32} >= 1e-4");

    if runtime.supports_f64() {
        let cfg_ll64 = cfg_ll32.with_precision(GpuPrecision::F64);
        let gpu_ll64 = ModalBodyGpuEngine::new(runtime.clone(), cfg_ll64, &tables).expect("ll64");
        gpu_ll64
            .seed_state(
                &vec![0.0_f32; 3_536],
                &up_seed,
                &vec![0.0_f32; 64 * 4096],
                &vec![0_u32; 64],
            )
            .expect("seed ll64");
        let e0_64 = gpu_ll64.measure_energy_j().expect("e0_64");
        for _ in 0..100 {
            gpu_ll64.launch_slot(0);
        }
        let e1_64 = gpu_ll64.measure_energy_j().expect("e1_64");
        let drift_64 = (e1_64 - e0_64).abs() / e0_64.max(1e-15);
        println!(
            "[Piano lossless 12,800f NATIVE f64 on {}] rel_drift={drift_64:.3e}",
            info.backend
        );
        assert!(
            drift_64 < 1e-11,
            "native f64 lossless drift {drift_64} >= 1e-11"
        );
    }

    // 4. Latency benchmarks: 1-inst (4,096m) & 14-inst (57,344m) in f32 + native f64 head-to-head
    for _ in 0..25 {
        gpu.benchmark_preloaded_step().expect("warmup 1p");
    }
    let mut lat_1p = Vec::with_capacity(200);
    for _ in 0..200 {
        lat_1p.push(gpu.benchmark_preloaded_step().expect("bench 1p"));
    }
    let (m1, p50_1, p99_1, p999_1, max_1) = summarize_ms(lat_1p);
    println!(
        "[Piano 1-inst 4,096m 128f f32 ({})] mean={m1:.4} ms, p50={p50_1:.4} ms, p99={p99_1:.4} ms, p99.9={p999_1:.4} ms, max={max_1:.4} ms",
        info.backend
    );
    assert!(p99_1 < 2.6667);

    let cfg_14 = ModalBodyConfig::concert_piano(128, 14, false);
    let mut gpu_14 = ModalBodyGpuEngine::new(runtime.clone(), cfg_14, &tables).expect("14-inst");
    for _ in 0..25 {
        gpu_14.benchmark_preloaded_step().expect("warmup 14p");
    }
    let mut lat_14 = Vec::with_capacity(200);
    for _ in 0..200 {
        lat_14.push(gpu_14.benchmark_preloaded_step().expect("bench 14p"));
    }
    let (m14, p50_14, p99_14, p999_14, max_14) = summarize_ms(lat_14);
    println!(
        "[Piano 14-inst 57,344m 128f f32 ({})] mean={m14:.4} ms, p50={p50_14:.4} ms, p99={p99_14:.4} ms, p99.9={p999_14:.4} ms, max={max_14:.4} ms",
        info.backend
    );
    assert!(p99_14 < 2.6667);

    if runtime.supports_f64() {
        let mut gpu_14_f64 =
            ModalBodyGpuEngine::new(runtime, cfg_14.with_precision(GpuPrecision::F64), &tables)
                .expect("14-inst f64");
        for _ in 0..10 {
            gpu_14_f64
                .benchmark_preloaded_step()
                .expect("warmup 14p f64");
        }
        let mut lat_14_64 = Vec::with_capacity(80);
        for _ in 0..80 {
            lat_14_64.push(
                gpu_14_f64
                    .benchmark_preloaded_step()
                    .expect("bench 14p f64"),
            );
        }
        let (m64, p50_64, p99_64, _, _) = summarize_ms(lat_14_64);
        println!(
            "[Piano 14-inst 57,344m 128f NATIVE f64 ({})] mean={m64:.4} ms, p50={p50_64:.4} ms, p99={p99_64:.4} ms | f32 speedup={:.2}x",
            info.backend,
            m64 / m14.max(1e-6)
        );
    }
}

#[test]
fn general_bodies_27hz_bass_sustain_f32_vs_f64_across_backends() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Test all available backends in native priority order + WebGPU WGSL fallback!
    let mut backends: Vec<(&str, GpuDevicePreference)> = vec![
        ("Vulkan-SPIRV", GpuDevicePreference::VulkanSpirv(0)),
        ("WebGPU-WGSL-Fallback", GpuDevicePreference::WebGpuFallback),
    ];
    if cfg!(feature = "cuda") {
        backends.insert(0, ("Native-CUDA", GpuDevicePreference::Cuda(0)));
    }

    let mut tested_any = false;
    for (b_name, pref) in backends {
        let Ok(runtime) = GpuRuntime::new(pref) else {
            println!("[{b_name}] unavailable on this build/host — skipping");
            continue;
        };
        tested_any = true;
        let info = runtime.adapter_info().clone();
        println!(
            "\n=== Backend [{b_name}]: {} | {} | FP64={} ===",
            info.name, info.backend, info.supports_f64
        );

        for (label, modes, mixer, f_min) in [
            (
                "1,024m + 16-ch FWHT (65 Hz)",
                1_024u32,
                FdnMixerKind::Fwht16,
                65.0,
            ),
            (
                "4,096m + 8-ch Givens (27.5 Hz A0 Bass!)",
                4_096u32,
                FdnMixerKind::GivensDiffGfdn8 {
                    couple_cos: 1.0,
                    couple_sin: 0.0,
                },
                27.5,
            ),
        ] {
            let tables = build_general_body_tables(modes as usize, mixer, SR_HZ, f_min);
            let cfg32 = ModalBodyConfig::general_body(modes, mixer, 128, false);
            let mut gpu32 =
                ModalBodyGpuEngine::new(runtime.clone(), cfg32, &tables).expect("gpu32");
            let (up_b, rd_b) = gpu32.pcie_bytes_per_block();
            assert!(up_b + rd_b <= 3_072, "PCIe traffic {up_b}+{rd_b} > 3,072 B");

            let mut cpu = ModalBodyCpuRef::new(cfg32, tables.clone()).expect("cpu");
            let total_frames = 9_600usize;
            let (_, _, drive) = synthesize_drive_and_core(total_frames, 0);
            let (mut cl, mut cr) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
            let (mut gl, mut gr) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
            for blk in 0..(total_frames / 128) {
                let f0 = blk * 128;
                let drv = &drive[(f0 * 4)..((f0 + 128) * 4)];
                cpu.process_block(
                    128,
                    &[],
                    &[],
                    drv,
                    &mut cl[f0..f0 + 128],
                    &mut cr[f0..f0 + 128],
                );
                gpu32
                    .process_block(&[], &[], drv, &mut gl[f0..f0 + 128], &mut gr[f0..f0 + 128])
                    .expect("gpu32 blk");
            }
            let (rel32, mae32, max32) = measure_parity_16band(&cl, &cr, &gl, &gr);
            assert!(mae32 < 0.05, "{b_name} {label} f32 MAE {mae32} >= 0.05 dB");

            // Cancellation-free f32 lossless 12,800-step drift (even down to 27.5 Hz A0!)
            let cfg_ll32 = ModalBodyConfig::general_body(modes, mixer, 128, true);
            let gpu_ll32 =
                ModalBodyGpuEngine::new(runtime.clone(), cfg_ll32, &tables).expect("ll32");
            let mut p_seed = vec![0.0_f32; modes as usize];
            for (i, slot) in p_seed.iter_mut().take(128).enumerate() {
                *slot = (0.18 * ((i as f64) * PI * 0.37).cos() / (1.0 + 0.04 * (i as f64))) as f32;
            }
            let (fc, fs) = (
                mixer.channels(),
                amphion_gpu::modal_body::spec::fdn_mixer_default_stride(mixer) as usize,
            );
            gpu_ll32
                .seed_state(
                    &vec![0.0_f32; modes as usize],
                    &p_seed,
                    &vec![0.0_f32; fc * fs],
                    &vec![0_u32; fc],
                )
                .expect("seed");
            let e0 = gpu_ll32.measure_energy_j().expect("e0");
            for _ in 0..100 {
                gpu_ll32.launch_slot(0);
            }
            let e1 = gpu_ll32.measure_energy_j().expect("e1");
            let drift32 = (e1 - e0).abs() / e0.max(1e-15);

            for _ in 0..20 {
                gpu32.benchmark_preloaded_step().expect("warm");
            }
            let mut lat32 = Vec::with_capacity(150);
            for _ in 0..150 {
                lat32.push(gpu32.benchmark_preloaded_step().expect("bench"));
            }
            let (mean32, p50_32, p99_32, _, _) = summarize_ms(lat32);
            println!(
                "  [{b_name} | {label} | f32] PCIe={}B | parity={rel32:.2} dB (MAE={mae32:.5} dB, max={max32:.5} dB) | lossless_12800f={drift32:.3e} | 128f mean={mean32:.4} ms (p50={p50_32:.4}, p99={p99_32:.4})",
                up_b + rd_b
            );
            assert!(
                drift32 < 1e-4,
                "{b_name} {label} f32 lossless drift {drift32} >= 1e-4"
            );
            assert!(
                mean32 < 1.0,
                "{b_name} {label} f32 mean {mean32} ms >= 1.0 ms"
            );

            // Native f64 head-to-head on CUDA & Vulkan SPIR-V!
            if runtime.supports_f64() {
                let cfg64 = cfg32.with_precision(GpuPrecision::F64);
                let mut gpu64 =
                    ModalBodyGpuEngine::new(runtime.clone(), cfg64, &tables).expect("gpu64");
                let (mut g64l, mut g64r) =
                    (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
                for blk in 0..(total_frames / 128) {
                    let f0 = blk * 128;
                    let drv = &drive[(f0 * 4)..((f0 + 128) * 4)];
                    gpu64
                        .process_block(
                            &[],
                            &[],
                            drv,
                            &mut g64l[f0..f0 + 128],
                            &mut g64r[f0..f0 + 128],
                        )
                        .expect("gpu64 blk");
                }
                let (rel64, mae64, _) = measure_parity_16band(&cl, &cr, &g64l, &g64r);

                let gpu_ll64 = ModalBodyGpuEngine::new(
                    runtime.clone(),
                    cfg_ll32.with_precision(GpuPrecision::F64),
                    &tables,
                )
                .expect("ll64");
                gpu_ll64
                    .seed_state(
                        &vec![0.0_f32; modes as usize],
                        &p_seed,
                        &vec![0.0_f32; fc * fs],
                        &vec![0_u32; fc],
                    )
                    .expect("seed64");
                let e0_64 = gpu_ll64.measure_energy_j().expect("e0_64");
                for _ in 0..100 {
                    gpu_ll64.launch_slot(0);
                }
                let e1_64 = gpu_ll64.measure_energy_j().expect("e1_64");
                let drift64 = (e1_64 - e0_64).abs() / e0_64.max(1e-15);

                for _ in 0..10 {
                    gpu64.benchmark_preloaded_step().expect("warm64");
                }
                let mut lat64 = Vec::with_capacity(80);
                for _ in 0..80 {
                    lat64.push(gpu64.benchmark_preloaded_step().expect("bench64"));
                }
                let (mean64, p50_64, p99_64, _, _) = summarize_ms(lat64);
                println!(
                    "  [{b_name} | {label} | NATIVE f64] parity={rel64:.2} dB (MAE={mae64:.6} dB) | lossless_12800f={drift64:.3e} | 128f mean={mean64:.4} ms (p50={p50_64:.4}, p99={p99_64:.4}) | f32_speedup={:.2}x",
                    mean64 / mean32.max(1e-6)
                );
                assert!(
                    drift64 < 1e-11,
                    "{b_name} {label} native f64 lossless drift {drift64} >= 1e-11"
                );

                // Controlled ablation (#47): naive f32 cs vs cancellation-free dm1 vs native f64 at 27.5 Hz!
                if f_min <= 30.0 {
                    let naive_drift =
                        measure_naive_cs_f32_drift(modes as usize, &tables, &p_seed, 12_800);
                    println!(
                        "  [Ablation 27.5 Hz A0 12,800f] naive_cs_f32={naive_drift:.3e} vs dm1_f32={drift32:.3e} ({:.1}x tighter) vs native_f64={drift64:.3e}",
                        naive_drift / drift32.max(1e-15)
                    );
                    assert!(
                        drift32 < naive_drift,
                        "cancellation-free dm1 should beat naive cs in f32"
                    );

                    if let Ok(dump_dir) = std::env::var("AMPHION_GPU_DUMP_AUDIO_DIR") {
                        dump_bass27hz_f32_vs_f64_wavs(&dump_dir, &runtime, &tables);
                    }
                }
            }
        }
    }
    assert!(tested_any, "expected at least one GPU backend on host");
}

fn measure_naive_cs_f32_drift(
    modes: usize,
    tables: &ModalBodyTables,
    p_seed: &[f32],
    steps: usize,
) -> f64 {
    let mut q = vec![0.0_f32; modes];
    let mut p = p_seed.to_vec();
    let e0: f64 = p.iter().map(|&v| 0.5 * f64::from(v) * f64::from(v)).sum();
    for m in 0..modes {
        let cs = (1.0 + tables.upper_params_soa[m]) as f32;
        let sn = tables.upper_params_soa[modes + m] as f32;
        let (mut qm, mut pm) = (q[m], p[m]);
        for _ in 0..steps {
            let nq = cs * qm + sn * pm;
            let np = cs * pm - sn * qm;
            qm = nq;
            pm = np;
        }
        q[m] = qm;
        p[m] = pm;
    }
    let e1: f64 = q
        .iter()
        .zip(&p)
        .map(|(&qv, &pv)| 0.5 * (f64::from(qv).powi(2) + f64::from(pv).powi(2)))
        .sum();
    (e1 - e0).abs() / e0.max(1e-15)
}

fn write_stereo_wav_f32(path: &std::path::Path, sr: u32, l: &[f32], r: &[f32]) {
    let n = l.len().min(r.len());
    let peak = l[..n]
        .iter()
        .chain(&r[..n])
        .fold(1e-9_f32, |a, &x| a.max(x.abs()));
    let gain = 0.7 / peak;
    let data_bytes = (n * 4) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 4).to_le_bytes());
    buf.extend_from_slice(&4_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..n {
        let sl = (l[i] * gain).clamp(-1.0, 1.0);
        let sr_v = (r[i] * gain).clamp(-1.0, 1.0);
        buf.extend_from_slice(&((sl * 32767.0) as i16).to_le_bytes());
        buf.extend_from_slice(&((sr_v * 32767.0) as i16).to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, buf).expect("write wav");
}

fn dump_bass27hz_f32_vs_f64_wavs(dir: &str, runtime: &GpuRuntime, tables: &ModalBodyTables) {
    let total = 128 * 750; // 2.0 s @ 48 kHz
    let mut drive = vec![0.0_f32; total * 4];
    for f in 0..total {
        let t = (f as f64) / SR_HZ;
        // Plucked 27.5 Hz A0 bass harmonic impulse decaying over 60 ms into 2s body sustain
        let env = (-t / 0.018).exp();
        let mut s = 0.0_f64;
        for h in 1..=16 {
            s += (TAU * 27.5 * (h as f64) * t).sin() / (h as f64).powf(1.1);
        }
        drive[f * 4] = (0.35 * env * s) as f32;
        drive[f * 4 + 1] = (0.12 * env * (TAU * 55.0 * t).cos()) as f32;
    }
    let cfg32 = ModalBodyConfig::general_body(
        4_096,
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 1.0,
            couple_sin: 0.0,
        },
        128,
        false,
    );
    let mut g32 = ModalBodyGpuEngine::new(runtime.clone(), cfg32, tables).expect("g32 wav");
    let mut g64 = ModalBodyGpuEngine::new(
        runtime.clone(),
        cfg32.with_precision(GpuPrecision::F64),
        tables,
    )
    .expect("g64 wav");
    let (mut l32, mut r32, mut l64, mut r64) = (
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
    );
    for blk in 0..(total / 128) {
        let f0 = blk * 128;
        let drv = &drive[(f0 * 4)..((f0 + 128) * 4)];
        g32.process_block(
            &[],
            &[],
            drv,
            &mut l32[f0..f0 + 128],
            &mut r32[f0..f0 + 128],
        )
        .expect("g32");
        g64.process_block(
            &[],
            &[],
            drv,
            &mut l64[f0..f0 + 128],
            &mut r64[f0..f0 + 128],
        )
        .expect("g64");
    }
    let (mut ref_sq, mut diff_sq) = (0.0_f64, 0.0_f64);
    for i in 0..total {
        ref_sq += f64::from(l64[i]).powi(2) + f64::from(r64[i]).powi(2);
        diff_sq += (f64::from(l64[i]) - f64::from(l32[i])).powi(2)
            + (f64::from(r64[i]) - f64::from(r32[i])).powi(2);
    }
    let diff_db = 20.0 * ((diff_sq / ref_sq.max(1e-30)).sqrt()).log10();
    let root = PathBuf::from(dir);
    write_stereo_wav_f32(&root.join("bass27hz_f32.wav"), 48_000, &l32, &r32);
    write_stereo_wav_f32(&root.join("bass27hz_f64.wav"), 48_000, &l64, &r64);
    println!("[Listening Dump 2.0s 27.5Hz Bass] f32 vs f64 rel_rms={diff_db:.2} dB -> {dir}");
}

#[test]
fn concert_violin_gate_g5_gpu_parity_pcie_and_lossless() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let primary_runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };

    let mut runtimes: Vec<(&str, GpuRuntime)> = vec![("AutoNative", primary_runtime)];
    if let Ok(wgsl_rt) = GpuRuntime::new(GpuDevicePreference::WebGpuFallback) {
        runtimes.push(("WebGPU-WGSL-Fallback", wgsl_rt));
    }

    let si_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_calibrated.json");
    let bptt_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/violin_bptt.json");
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(&si_path).expect("read violin_calibrated.json"),
    )
    .expect("parse violin_calibrated.json");
    let bptt_preset: PassiveBodyBpttPreset = serde_json::from_str(
        &std::fs::read_to_string(&bptt_path).expect("read violin_bptt.json"),
    )
    .expect("parse violin_bptt.json");

    let total_frames = 9_600_usize;
    let (_, _, drive) = synthesize_drive_and_core(total_frames, 0);

    for (rt_label, runtime) in runtimes {
        let info = runtime.adapter_info().clone();
        let cases: [(&str, ConcertViolin); 2] = [
            ("defaults", ConcertViolin::new(SR_HZ).expect("build ConcertViolin")),
            (
                "calibrated+bptt",
                ConcertViolin::from_presets(SR_HZ, &si_preset, Some(&bptt_preset))
                    .expect("build calibrated+bptt ConcertViolin"),
            ),
        ];

        for (label, mut violin) in cases {
            let chord_tbl = violin.gpu_body_tables();
            let export = ModalBodyTableExport::from_chordophone_tables(
                &chord_tbl,
                SR_HZ,
                ModalDiscretization::PrewarpedCayley,
            )
            .expect("adapt violin GPU tables into ModalBodyTableExport");
            let (cfg, tables) =
                ModalBodyTables::from_export(&export, 128, false).expect("violin GPU tables");

            let mut gpu =
                ModalBodyGpuEngine::new(runtime.clone(), cfg, &tables).expect("violin GPU");
            let (up_b, rd_b) = gpu.pcie_bytes_per_block();
            assert!(
                up_b + rd_b <= 3_072,
                "ConcertViolin ({rt_label}/{label}) PCIe traffic {up_b}+{rd_b} B exceeded 3 KiB"
            );

            let mut cpu = ModalBodyCpuRef::new(cfg, tables.clone()).expect("violin CPU ref");
            let (mut cpu_l, mut cpu_r) =
                (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
            let (mut gpu_l, mut gpu_r) =
                (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
            for blk in 0..(total_frames / 128) {
                let f0 = blk * 128;
                let drv = &drive[(f0 * 4)..((f0 + 128) * 4)];
                cpu.process_block(
                    128,
                    &[],
                    &[],
                    drv,
                    &mut cpu_l[f0..f0 + 128],
                    &mut cpu_r[f0..f0 + 128],
                );
                gpu.process_block(
                    &[],
                    &[],
                    drv,
                    &mut gpu_l[f0..f0 + 128],
                    &mut gpu_r[f0..f0 + 128],
                )
                .expect("violin GPU block");
            }
            let (rel_db, mae_db, max_db) =
                measure_parity_16band(&cpu_l, &cpu_r, &gpu_l, &gpu_r);
            assert!(
                mae_db < 0.05 && max_db < 0.05,
                "ConcertViolin ({rt_label}/{label}) GPU parity exceeded 0.05 dB: MAE={mae_db:.5}, max={max_db:.5}"
            );

            // 12,800-step lossless Hamiltonian conservation on live ConcertViolin GPU tables.
            let cfg_ll =
                ModalBodyConfig::from_export(&export, 128, true).expect("violin lossless");
            let gpu_ll =
                ModalBodyGpuEngine::new(runtime.clone(), cfg_ll, &tables).expect("violin ll");
            let mut p_seed = vec![0.0_f32; chord_tbl.upper_modes];
            for (m, slot) in p_seed.iter_mut().take(128).enumerate() {
                *slot = (0.15 / (1.0 + 0.04 * m as f64)) as f32;
            }
            let (fc, fs) = (cfg_ll.fdn_channels as usize, cfg_ll.fdn_stride as usize);
            gpu_ll
                .seed_state(
                    &vec![0.0_f32; chord_tbl.upper_modes],
                    &p_seed,
                    &vec![0.0_f32; fc * fs],
                    &vec![0_u32; fc],
                )
                .expect("seed violin ll");
            let e0 = gpu_ll.measure_energy_j().expect("e0");
            for _ in 0..100 {
                gpu_ll.launch_slot(0);
            }
            let e1 = gpu_ll.measure_energy_j().expect("e1");
            let drift = (e1 - e0).abs() / e0.max(1e-15);
            assert!(
                drift < 1e-4,
                "ConcertViolin ({rt_label}/{label}) f32 lossless drift {drift:.3e} >= 1e-4"
            );

            // 1. Synchronous blocking dispatch latency (`p99 < 2.6667 ms`, matching piano).
            for _ in 0..25 {
                gpu.benchmark_preloaded_step().expect("violin warmup");
            }
            let mut lat_sync = Vec::with_capacity(200);
            for _ in 0..200 {
                lat_sync.push(gpu.benchmark_preloaded_step().expect("violin bench"));
            }
            let (mean_ms, p50_ms, p99_ms, sync_p999_ms, max_ms) = summarize_ms(lat_sync);
            assert!(
                mean_ms < 1.0 && p99_ms < 2.6667,
                "ConcertViolin ({rt_label}/{label}) sync GPU latency exceeded budget: mean={mean_ms:.3} ms, p99={p99_ms:.3} ms"
            );

            // 2. Real-time DAW SharedGpuScheduler pipelined latency (`p99.9 < 2.6667 ms` on
            //    live ConcertViolin 512m+Fwht16 tables without desktop compositor sync fence flake).
            let sched = SharedGpuScheduler::for_runtime_or_global(Some(runtime.clone()))
                .expect("violin shared scheduler");
            let mut pipe_slot = sched
                .register_modal_slot(cfg, tables.clone())
                .expect("violin shared slot");
            let blk_drv = &drive[0..128 * 4];
            for _ in 0..3 {
                let (mut wl, mut wr) = ([0.0_f32; 128], [0.0_f32; 128]);
                let _ = pipe_slot.exchange_block_pipelined(blk_drv, &mut wl, &mut wr);
                thread::sleep(Duration::from_millis(4));
            }
            pipe_slot.reset();
            let mut rt_waits_ns = Vec::with_capacity(120);
            let mut rt_hits = 0_usize;
            for blk in 0..121 {
                let (mut pl, mut pr) = ([0.0_f32; 128], [0.0_f32; 128]);
                let st = pipe_slot.exchange_block_pipelined(blk_drv, &mut pl, &mut pr);
                if blk > 0 {
                    rt_waits_ns.push(st.audio_overhead_ns);
                    if st.used_gpu {
                        rt_hits += 1;
                    }
                }
                thread::sleep(Duration::from_micros(1_200));
            }
            let (rt_mean, rt_p50, rt_p99, rt_p999, rt_max) = summarize_ms(rt_waits_ns);
            println!(
                "[ConcertViolin Gate-G5 {rt_label}/{label} 512m+Fwht16 ({})] PCIe={}B | parity={rel_db:.2} dB (MAE={mae_db:.5}, max={max_db:.5} dB) | lossless={drift:.3e} | sync mean={mean_ms:.3} p50={p50_ms:.3} p99={p99_ms:.3} p999={sync_p999_ms:.3} max={max_ms:.3} ms | rt_pipe hits={rt_hits}/120 mean={rt_mean:.4} p50={rt_p50:.4} p99={rt_p99:.4} p999={rt_p999:.4} max={rt_max:.4} ms",
                info.backend,
                up_b + rd_b
            );
            assert!(
                rt_hits >= 100,
                "ConcertViolin ({rt_label}/{label}) pipelined GPU hits too low: {rt_hits}/120"
            );
            assert!(
                rt_p999 < 2.6667,
                "ConcertViolin ({rt_label}/{label}) real-time pipelined p999 latency {rt_p999:.4} ms >= 2.6667 ms"
            );

            // Verify dry macro (`room_mix = 0.0`) exports zero FDN coupling & wet rad to GPU.
            violin.set_macros(&MacroParams {
                room_mix: 0.0,
                ..MacroParams::default()
            });
            let dry_tbl = violin.gpu_body_tables();
            for ch in 0..dry_tbl.fdn_channels {
                let base = ch * 5;
                assert_eq!(dry_tbl.fdn_params_f32[base], 1.0);
                assert_eq!(dry_tbl.fdn_params_f32[base + 1], 0.0);
                assert_eq!(dry_tbl.fdn_params_f32[base + 3], 0.0);
                assert_eq!(dry_tbl.fdn_params_f32[base + 4], 0.0);
            }
        }
    }
}

#[test]
fn classical_guitar_gate_g5_gpu_parity_pcie_and_lossless() {
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let info = runtime.adapter_info().clone();

    let si_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/presets/guitar_calibrated.json");
    let bptt_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/presets/guitar_bptt.json");
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(&si_path).expect("read guitar_calibrated.json"),
    )
    .expect("parse guitar_calibrated.json");
    let bptt_preset: Option<PassiveBodyBpttPreset> = std::fs::read_to_string(&bptt_path)
        .ok()
        .map(|txt| serde_json::from_str(&txt).expect("parse guitar_bptt.json"));

    let cases: [(&str, ClassicalGuitar); 2] = [
        (
            "defaults",
            ClassicalGuitar::new(SR_HZ).expect("build ClassicalGuitar"),
        ),
        (
            if bptt_preset.is_some() {
                "calibrated+bptt"
            } else {
                "calibrated"
            },
            ClassicalGuitar::from_presets(SR_HZ, &si_preset, bptt_preset.as_ref())
                .expect("build calibrated ClassicalGuitar"),
        ),
    ];

    let total_frames = 9_600_usize;
    let (_, _, drive) = synthesize_drive_and_core(total_frames, 0);

    for (label, mut guitar) in cases {
        let chord_tbl = guitar.gpu_body_tables();
        let export = ModalBodyTableExport::from_chordophone_tables(
            &chord_tbl,
            SR_HZ,
            ModalDiscretization::PrewarpedCayley,
        )
        .expect("adapt guitar GPU tables into ModalBodyTableExport");
        let (cfg, tables) =
            ModalBodyTables::from_export(&export, 128, false).expect("guitar GPU tables");

        let mut gpu = ModalBodyGpuEngine::new(runtime.clone(), cfg, &tables).expect("guitar GPU");
        let (up_b, rd_b) = gpu.pcie_bytes_per_block();
        assert!(
            up_b + rd_b <= 3_072,
            "ClassicalGuitar ({label}) PCIe traffic {up_b}+{rd_b} B exceeded 3 KiB"
        );

        let mut cpu = ModalBodyCpuRef::new(cfg, tables.clone()).expect("guitar CPU ref");
        let (mut cpu_l, mut cpu_r) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
        let (mut gpu_l, mut gpu_r) = (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
        for blk in 0..(total_frames / 128) {
            let f0 = blk * 128;
            let drv = &drive[(f0 * 4)..((f0 + 128) * 4)];
            cpu.process_block(
                128,
                &[],
                &[],
                drv,
                &mut cpu_l[f0..f0 + 128],
                &mut cpu_r[f0..f0 + 128],
            );
            gpu.process_block(
                &[],
                &[],
                drv,
                &mut gpu_l[f0..f0 + 128],
                &mut gpu_r[f0..f0 + 128],
            )
            .expect("guitar GPU block");
        }
        let (rel_db, mae_db, max_db) = measure_parity_16band(&cpu_l, &cpu_r, &gpu_l, &gpu_r);
        assert!(
            rel_db < -70.0 && mae_db < 0.05 && max_db < 0.05,
            "ClassicalGuitar ({label}) GPU parity out of Gate-G5 bounds: rel_rms={rel_db:.2} dB, MAE={mae_db:.5} dB, max={max_db:.5} dB"
        );

        // 12,800-step lossless Hamiltonian conservation on live ClassicalGuitar GPU tables.
        let cfg_ll =
            ModalBodyConfig::from_export(&export, 128, true).expect("guitar lossless");
        let gpu_ll = ModalBodyGpuEngine::new(runtime.clone(), cfg_ll, &tables).expect("guitar ll");
        let mut p_seed = vec![0.0_f32; chord_tbl.upper_modes];
        for (m, slot) in p_seed.iter_mut().take(128).enumerate() {
            *slot = (0.15 / (1.0 + 0.04 * m as f64)) as f32;
        }
        let (fc, fs) = (cfg_ll.fdn_channels as usize, cfg_ll.fdn_stride as usize);
        gpu_ll
            .seed_state(
                &vec![0.0_f32; chord_tbl.upper_modes],
                &p_seed,
                &vec![0.0_f32; fc * fs],
                &vec![0_u32; fc],
            )
            .expect("seed guitar ll");
        let e0 = gpu_ll.measure_energy_j().expect("e0");
        for _ in 0..100 {
            gpu_ll.launch_slot(0);
        }
        let e1 = gpu_ll.measure_energy_j().expect("e1");
        let drift = (e1 - e0).abs() / e0.max(1e-15);
        assert!(
            drift < 1e-4,
            "ClassicalGuitar ({label}) f32 lossless drift {drift:.3e} >= 1e-4"
        );

        // 128-frame real-time dispatch latency (< 2.6667 ms p99 budget at 48 kHz, matching ConcertViolin/ConcertPiano).
        for _ in 0..25 {
            gpu.benchmark_preloaded_step().expect("guitar warmup");
        }
        let mut lat_ns = Vec::with_capacity(200);
        for _ in 0..200 {
            lat_ns.push(gpu.benchmark_preloaded_step().expect("guitar bench"));
        }
        let (mean_ms, p50_ms, p99_ms, p999_ms, max_ms) = summarize_ms(lat_ns);
        println!(
            "[ClassicalGuitar Gate-G5 {label} 512m+Fwht16 ({})] PCIe={}B | parity={rel_db:.2} dB (MAE={mae_db:.5}, max={max_db:.5} dB) | lossless={drift:.3e} | lat mean={mean_ms:.3} p50={p50_ms:.3} p99={p99_ms:.3} p999={p999_ms:.3} max={max_ms:.3} ms",
            info.backend,
            up_b + rd_b
        );
        assert!(
            p99_ms < 2.6667,
            "ClassicalGuitar ({label}) GPU p99 latency {p99_ms:.3} ms >= 2.6667 ms"
        );

        // Verify dry macro (`room_mix = 0.0`) exports zero FDN coupling & wet rad to GPU.
        guitar.set_macros(&MacroParams {
            room_mix: 0.0,
            ..MacroParams::default()
        });
        let dry_tbl = guitar.gpu_body_tables();
        for ch in 0..dry_tbl.fdn_channels {
            let base = ch * 5;
            assert_eq!(dry_tbl.fdn_params_f32[base], 1.0);
            assert_eq!(dry_tbl.fdn_params_f32[base + 1], 0.0);
            assert_eq!(dry_tbl.fdn_params_f32[base + 3], 0.0);
            assert_eq!(dry_tbl.fdn_params_f32[base + 4], 0.0);
        }
    }
}
