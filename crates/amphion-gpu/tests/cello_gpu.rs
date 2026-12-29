//! Live RTX 2080 Ti Gate-G5 GPU parity, PCIe bandwidth (`<= 3 KiB`), 12,800-step lossless
//! Hamiltonian conservation, real-time `PipelinedAsync` latency (`p99.9 < 2.667 ms`), and
//! true dry `room_mix == 0.0` FDN decoupling verification for [`BowedCello`].

#![forbid(unsafe_code)]

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::BowedCello;
use amphion_core::instruments::{
    Instrument, ModalBodyTableExport, PassiveBodyBpttPreset, PhysicalCalibrationPreset,
};
use amphion_core::phs::ModalDiscretization;
use amphion_gpu::{
    GpuDevicePreference, GpuRuntime, ModalBodyConfig, ModalBodyCpuRef, ModalBodyGpuEngine,
    ModalBodyTables, SharedGpuScheduler,
};
use std::f64::consts::TAU;
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

const SR_HZ: f64 = 48_000.0;
const NUM_BANDS: usize = 16;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn compute_16band_db(signal: &[f64], start: usize, len: usize) -> [f64; NUM_BANDS] {
    let (f_min, f_max) = (55.0_f64, 11_500.0_f64);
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

/// Captures genuine physical vertical/horizontal bridge impulses directly from [`BowedCello`]
/// across C2/G2/D3/A3 cello fundamentals and harmonic transients.
fn capture_cello_bridge_drive(total_frames: usize) -> Vec<f32> {
    let mut cello = BowedCello::new(SR_HZ).expect("build BowedCello for drive");
    cello.set_expression(0.88);
    let mut drive = vec![0.0_f32; total_frames * 4];
    for f in 0..total_frames {
        match f {
            0 => cello.note_on(36, 0.85),      // C2 (65.4 Hz)
            2_400 => cello.note_on(43, 0.82),  // G2 (98.0 Hz)
            4_800 => cello.note_on(50, 0.85),  // D3 (146.8 Hz)
            7_200 => cello.note_on(57, 0.88),  // A3 (220.0 Hz)
            _ => {}
        }
        let (_, (dv, dh)) = cello.step_frame_with_bridge_drive();
        drive[f * 4] = dv as f32;
        drive[f * 4 + 1] = dh as f32;
    }
    drive
}

#[test]
fn bowed_cello_gate_g5_gpu_parity_pcie_lossless_and_rt_latency() {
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

    let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/presets");
    let si_preset: PhysicalCalibrationPreset = serde_json::from_str(
        &std::fs::read_to_string(presets_dir.join("cello_calibrated.json"))
            .expect("read cello_calibrated.json"),
    )
    .expect("parse cello_calibrated.json");
    let bptt_path = presets_dir.join("cello_bptt.json");
    let bptt_preset: Option<PassiveBodyBpttPreset> = if bptt_path.exists() {
        Some(
            serde_json::from_str(
                &std::fs::read_to_string(&bptt_path).expect("read cello_bptt.json"),
            )
            .expect("parse cello_bptt.json"),
        )
    } else {
        None
    };

    let total_frames = 9_600_usize;
    let drive = capture_cello_bridge_drive(total_frames);

    for (rt_label, runtime) in runtimes {
        let info = runtime.adapter_info().clone();
        let cases: [(&str, BowedCello); 2] = [
            ("defaults", BowedCello::new(SR_HZ).expect("build BowedCello")),
            (
                if bptt_preset.is_some() {
                    "calibrated+bptt"
                } else {
                    "calibrated"
                },
                BowedCello::from_presets(SR_HZ, &si_preset, bptt_preset.as_ref())
                    .expect("build calibrated BowedCello"),
            ),
        ];

        for (label, mut cello) in cases {
            let chord_tbl = cello.gpu_body_tables();
            let export = ModalBodyTableExport::from_chordophone_tables(
                &chord_tbl,
                SR_HZ,
                ModalDiscretization::PrewarpedCayley,
            )
            .expect("export cello GPU tables");
            let (cfg, tables) =
                ModalBodyTables::from_export(&export, 128, false).expect("cello GPU tables");

            let mut gpu =
                ModalBodyGpuEngine::new(runtime.clone(), cfg, &tables).expect("cello GPU");
            let (up_b, rd_b) = gpu.pcie_bytes_per_block();
            assert!(
                up_b + rd_b <= 3_072,
                "BowedCello ({rt_label}/{label}) PCIe traffic {up_b}+{rd_b} B exceeded 3 KiB"
            );

            let mut cpu = ModalBodyCpuRef::new(cfg, tables.clone()).expect("cello CPU ref");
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
                .expect("cello GPU block");
            }
            let (rel_db, mae_db, max_db) =
                measure_parity_16band(&cpu_l, &cpu_r, &gpu_l, &gpu_r);
            assert!(
                rel_db < -70.0 && mae_db < 0.05 && max_db < 0.05,
                "BowedCello ({rt_label}/{label}) GPU parity failed: rel={rel_db:.2} dB, MAE={mae_db:.5}, max={max_db:.5}"
            );

            // 12,800-step lossless Hamiltonian conservation on live BowedCello GPU tables.
            let cfg_ll =
                ModalBodyConfig::from_export(&export, 128, true).expect("cello lossless");
            let gpu_ll =
                ModalBodyGpuEngine::new(runtime.clone(), cfg_ll, &tables).expect("cello ll");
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
                .expect("seed cello ll");
            let e0 = gpu_ll.measure_energy_j().expect("e0");
            for _ in 0..100 {
                gpu_ll.launch_slot(0);
            }
            let e1 = gpu_ll.measure_energy_j().expect("e1");
            let drift = (e1 - e0).abs() / e0.max(1e-15);
            assert!(
                drift < 1e-4,
                "BowedCello ({rt_label}/{label}) f32 lossless drift {drift:.3e} >= 1e-4"
            );

            // 1. Synchronous blocking dispatch latency (`p99 < 2.6667 ms`).
            for _ in 0..25 {
                gpu.benchmark_preloaded_step().expect("cello warmup");
            }
            let mut lat_sync = Vec::with_capacity(200);
            for _ in 0..200 {
                lat_sync.push(gpu.benchmark_preloaded_step().expect("cello bench"));
            }
            let (mean_ms, p50_ms, p99_ms, sync_p999_ms, max_ms) = summarize_ms(lat_sync);
            assert!(
                mean_ms < 1.0 && p99_ms < 2.6667,
                "BowedCello ({rt_label}/{label}) sync GPU latency exceeded budget: mean={mean_ms:.3} ms, p99={p99_ms:.3} ms"
            );

            // 2. Real-time DAW `SharedGpuScheduler` pipelined latency (`p99.9 < 2.6667 ms`).
            let sched = SharedGpuScheduler::for_runtime_or_global(Some(runtime.clone()))
                .expect("cello shared scheduler");
            let mut pipe_slot = sched
                .register_modal_slot(cfg, tables.clone())
                .expect("cello shared slot");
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
                "[BowedCello Gate-G5 {rt_label}/{label} 512m+Fwht16 ({})] PCIe={}B | parity={rel_db:.2} dB (MAE={mae_db:.5}, max={max_db:.5} dB) | lossless={drift:.3e} | sync mean={mean_ms:.3} p50={p50_ms:.3} p99={p99_ms:.3} p999={sync_p999_ms:.3} max={max_ms:.3} ms | rt_pipe hits={rt_hits}/120 mean={rt_mean:.4} p50={rt_p50:.4} p99={rt_p99:.4} p999={rt_p999:.4} max={rt_max:.4} ms",
                info.backend,
                up_b + rd_b
            );
            assert!(
                rt_hits >= 100,
                "BowedCello ({rt_label}/{label}) pipelined GPU hits too low: {rt_hits}/120"
            );
            assert!(
                rt_p999 < 2.6667,
                "BowedCello ({rt_label}/{label}) real-time pipelined p999 latency {rt_p999:.4} ms >= 2.6667 ms"
            );

            // Verify dry macro (`room_mix = 0.0`) exports zero FDN coupling & wet rad to GPU.
            cello.set_macros(&MacroParams {
                room_mix: 0.0,
                ..MacroParams::default()
            });
            let dry_tbl = cello.gpu_body_tables();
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
