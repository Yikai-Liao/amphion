//! Live RTX 2080 Ti verification & benchmarks for `amphion_airy_fvk_shell_kernel`.
//!
//! Verifies:
//! 1. Adjoint CSR gradient exactness vs central finite differences.
//! 2. Lossless Hamiltonian conservation (`< 1e-11` in `f64`, `< 1e-3` in GPU `f32`) across
//!    coupled Airy-FvK shallow-shell stretching + Hunt-Crossley mallet contact.
//! 3. Dissipative passivity: monotonic discrete energy decay after mallet liftoff with r-SAV.
//! 4. Genuine nonlinear spectral bloom: high-frequency modes (`phi_i == 0`, zero direct
//!    mallet excitation!) gain substantial energy strictly via cubic/quadratic Airy stress
//!    (`Gamma_{p,jk}`, `kappa_{p,k}`), compared against linear `Gamma = 0` control (`0.0`).
//! 5. CPU `f64` vs GPU `f32` parity and RTX 2080 Ti 128-frame @ 96 kHz (256-substep) latency `< 1.0 ms`.

#![forbid(unsafe_code)]

use amphion_gpu::{
    AiryFvkCpuRef, AiryFvkGpuEngine, AiryShellConfig, AiryShellTables, GpuDevicePreference,
    GpuPrecision, GpuRuntime,
};
use std::f64::consts::TAU;

const SR_48K: f64 = 48_000.0;

/// Constructs a realistic axisymmetric shallow circular bronze gong (`N_m = 256`, `N_phi = 64`)
/// obeying the angular-momentum selection rule `m_p = |m_j +/- m_k|` (~10 nonzeros per Airy mode).
/// Modes `i >= 64` (`f > ~1.8 kHz`) receive `phi_mallet[i] == 0.0` so any HF energy arises
/// exclusively from nonlinear Airy-stress mode-to-mode coupling!
fn build_axisymmetric_gong_tables(
    n_modes: usize,
    n_airy: usize,
    gamma_scale: f32,
    curv_scale: f32,
    dt_substep: f64,
) -> AiryShellTables {
    let mut omega = Vec::with_capacity(n_modes);
    let mut sigma = Vec::with_capacity(n_modes);
    let mut phi_mallet = Vec::with_capacity(n_modes);
    let mut rad_l = Vec::with_capacity(n_modes);
    let mut rad_r = Vec::with_capacity(n_modes);
    let mut m_azimuth = Vec::with_capacity(n_modes);

    for i in 0..n_modes {
        let u = (i as f64) / ((n_modes - 1).max(1) as f64);
        let freq_hz = 95.0 * (9_200.0_f64 / 95.0).powf(u);
        let w_cont = TAU * freq_hz;
        // Exact midpoint Cayley pre-warping: omega_tilde = (2/dt) * tan(w * dt / 2)
        let w_pre = (2.0 / dt_substep) * (0.5 * w_cont * dt_substep).tan();
        omega.push(w_pre as f32);
        // Realistic bronze gong T60: long low-mode sustain (~3.5 s), faster HF damping (~0.4 s)
        let t60 = 3.5 / (1.0 + (freq_hz / 1_400.0).powf(1.15));
        sigma.push((6.907_755_278_982_137 / (2.0 * t60)) as f32);

        // Broad felt beater excites ONLY low flexural modes (i < 64); HF modes strictly 0!
        let phi = if i < 64 {
            let decay = (-0.065 * (i as f64)).exp();
            let sign = if i % 3 == 1 { -1.0 } else { 1.0 };
            (1.6 * decay * sign) as f32
        } else {
            0.0_f32
        };
        phi_mallet.push(phi);

        let ang = (i as f64 + 0.5) * 2.399_963_229_728_653;
        let r_gain = 0.08 / (1.0 + 0.008 * (i as f64));
        rad_l.push((r_gain * (0.65 + 0.35 * ang.cos())) as f32);
        rad_r.push((r_gain * (0.65 + 0.35 * ang.sin())) as f32);
        m_azimuth.push(i % 12);
    }

    let mut mu_p = Vec::with_capacity(n_airy);
    let mut row_ptr = Vec::with_capacity(n_airy + 1);
    let mut col_j = Vec::new();
    let mut col_k = Vec::new();
    let mut gamma_val = Vec::new();
    let mut curv_ptr = Vec::with_capacity(n_airy + 1);
    let mut curv_mode = Vec::new();
    let mut curv_val = Vec::new();
    row_ptr.push(0u32);
    curv_ptr.push(0u32);

    for p in 0..n_airy {
        mu_p.push(1.0_f32 + 0.04 * (p as f32));
        let mp = p % 12;
        if gamma_scale > 0.0 {
            // ~10 sparse axisymmetric quadratic couplings obeying m_p = |m_j +/- m_k|,
            // linking low struck modes (< 64) with mid/high shimmer modes (64..n_modes).
            let mut count = 0usize;
            for step in 0..24 {
                if count >= 10 {
                    break;
                }
                let j = (p * 3 + step * 5) % 64;
                let k = if step % 2 == 0 {
                    (64 + ((p * 7 + step * 11) % (n_modes - 64))) % n_modes
                } else {
                    (p * 5 + step * 9) % n_modes
                };
                let mj = m_azimuth[j];
                let mk = m_azimuth[k];
                if mp == mj.abs_diff(mk) || mp == (mj + mk) % 12 {
                    let sign = if (p + step) % 2 == 0 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    let weight = gamma_scale * sign / (1.0 + 0.015 * ((j + k) as f32));
                    col_j.push(j as u32);
                    col_k.push(k as u32);
                    gamma_val.push(weight);
                    count += 1;
                }
            }
            // Guarantee direct low-to-high cascade links even for every Airy mode
            let j_lo = p % 32;
            let k_hi = 64 + ((p * 3) % (n_modes - 64));
            col_j.push(j_lo as u32);
            col_k.push(k_hi as u32);
            gamma_val.push(gamma_scale * 0.85);
            // Plus low-low quadratic self-stretching driving Airy amplitude eta_p from struck modes!
            let j_lo2 = (p * 2 + 1) % 32;
            col_j.push(j_lo as u32);
            col_k.push(j_lo2 as u32);
            gamma_val.push(gamma_scale * 1.15);
        }
        row_ptr.push(col_j.len() as u32);

        if curv_scale > 0.0 {
            // Shallow spherical shell linear curvature coupling (1:1:2 internal resonance)
            let k_curv = p % 48;
            curv_mode.push(k_curv as u32);
            curv_val.push(curv_scale * if p % 2 == 0 { 1.0 } else { -0.8 });
            let k_curv_hi = 64 + ((p * 3) % (n_modes - 64));
            curv_mode.push(k_curv_hi as u32);
            curv_val.push(curv_scale * 0.45);
        }
        curv_ptr.push(curv_mode.len() as u32);
    }

    AiryShellTables {
        omega,
        sigma,
        phi_mallet,
        rad_l,
        rad_r,
        mu_p,
        row_ptr,
        col_j,
        col_k,
        gamma_val,
        curv_ptr,
        curv_mode,
        curv_val,
    }
}

fn default_gong_config(n_modes: u32, lossless: bool) -> AiryShellConfig {
    let oversample = 2u32;
    let dt_substep = (1.0 / (SR_48K * f64::from(oversample))) as f32;
    AiryShellConfig {
        n_modes,
        n_airy: 64,
        frames: 128,
        oversample,
        dt_substep,
        c0_shell: 1.0e-3,
        c0_mallet: 1.0e-3,
        mallet_mass: 0.085,
        mallet_stiffness: 1.8e5,
        mallet_exponent: 2.3,
        mallet_damping_eta: 0.35,
        lossless,
        precision: GpuPrecision::F32,
    }
}

fn summarize_ms(mut samples_ns: Vec<u64>) -> (f64, f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let mean = samples_ns.iter().map(|&v| v as f64).sum::<f64>() / (n as f64) / 1e6;
    let p50 = (samples_ns[n / 2] as f64) / 1e6;
    let p99 = (samples_ns[(n * 99) / 100] as f64) / 1e6;
    let max = (samples_ns[n - 1] as f64) / 1e6;
    (mean, p50, p99, max)
}

#[test]
fn adjoint_csr_gradient_matches_central_finite_differences() {
    let cfg = default_gong_config(256, true);
    let tables = build_axisymmetric_gong_tables(256, 64, 4.5e5, 8.0e2, f64::from(cfg.dt_substep));
    let compiled = tables.compile(&cfg).expect("compile CSR");

    let mut q = vec![0.0_f64; 256];
    for (i, slot) in q.iter_mut().enumerate() {
        *slot = 1.2e-4 * ((i as f64 * 0.73).sin() + 0.4 * (i as f64 * 1.91).cos());
    }
    let eval_v = |qv: &[f64]| -> f64 {
        let mut vs = 0.0;
        for (p, &mu) in compiled.mu_p.iter().enumerate() {
            let mut eta = 0.0;
            for idx in (compiled.row_ptr[p] as usize)..(compiled.row_ptr[p + 1] as usize) {
                eta += f64::from(compiled.gamma_val[idx])
                    * qv[compiled.col_j[idx] as usize]
                    * qv[compiled.col_k[idx] as usize];
            }
            for idx in (compiled.curv_ptr[p] as usize)..(compiled.curv_ptr[p + 1] as usize) {
                eta += f64::from(compiled.curv_val[idx]) * qv[compiled.curv_mode[idx] as usize];
            }
            vs += 0.25 * f64::from(mu) * eta * eta;
        }
        vs
    };

    let mut mu_eta = vec![0.0_f64; 64];
    for (p, &mu) in compiled.mu_p.iter().enumerate() {
        let mut eta = 0.0;
        for idx in (compiled.row_ptr[p] as usize)..(compiled.row_ptr[p + 1] as usize) {
            eta += f64::from(compiled.gamma_val[idx])
                * q[compiled.col_j[idx] as usize]
                * q[compiled.col_k[idx] as usize];
        }
        for idx in (compiled.curv_ptr[p] as usize)..(compiled.curv_ptr[p + 1] as usize) {
            eta += f64::from(compiled.curv_val[idx]) * q[compiled.curv_mode[idx] as usize];
        }
        mu_eta[p] = f64::from(mu) * eta;
    }

    let eps = 1e-8_f64;
    let mut max_rel_err = 0.0_f64;
    for m in 0..256 {
        let mut g_adj = 0.0_f64;
        for idx in (compiled.adj_ptr[m] as usize)..(compiled.adj_ptr[m + 1] as usize) {
            g_adj += f64::from(compiled.adj_weight[idx])
                * mu_eta[compiled.adj_airy[idx] as usize]
                * q[compiled.adj_partner[idx] as usize];
        }
        for idx in (compiled.adj_curv_ptr[m] as usize)..(compiled.adj_curv_ptr[m + 1] as usize) {
            g_adj += f64::from(compiled.adj_curv_weight[idx])
                * mu_eta[compiled.adj_curv_airy[idx] as usize];
        }
        let mut qp = q.clone();
        let mut qm = q.clone();
        qp[m] += eps;
        qm[m] -= eps;
        let g_fd = (eval_v(&qp) - eval_v(&qm)) / (2.0 * eps);
        let rel = (g_adj - g_fd).abs() / g_fd.abs().max(1e-6);
        max_rel_err = max_rel_err.max(rel);
    }
    println!("[Airy-FvK CSR Adjoint FD Check] max_rel_err = {max_rel_err:.3e}");
    assert!(
        max_rel_err < 1e-5,
        "adjoint CSR gradient mismatch: {max_rel_err}"
    );
}

#[test]
fn airy_fvk_shell_lossless_passivity_bloom_parity_and_rtx2080ti_latency() {
    let runtime = match GpuRuntime::auto_hardware() {
        Ok(rt) => rt,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let info = runtime.adapter_info().clone();
    println!("[Airy-FvK GPU] Adapter: {} ({})", info.name, info.backend);

    // --- 1. Lossless conservation (f64 CPU < 1e-11 AND f32 GPU < 1e-3) ---
    let cfg_ll = default_gong_config(256, true);
    let tables_nl =
        build_axisymmetric_gong_tables(256, 64, 1.2e6, 1.4e3, f64::from(cfg_ll.dt_substep));
    let mut gpu_ll =
        AiryFvkGpuEngine::new(runtime.clone(), cfg_ll, &tables_nl).expect("init lossless gpu");
    let mut cpu_ll = AiryFvkCpuRef::new(cfg_ll, &tables_nl).expect("init lossless cpu");

    let q_zero = vec![0.0_f32; 256];
    let mut v_seed = vec![0.0_f32; 256];
    for (i, slot) in v_seed.iter_mut().take(24).enumerate() {
        *slot = (0.18 / (1.0 + 0.1 * (i as f64))) as f32;
    }
    // Start mallet right at surface moving into gong (active contact + free oscillation!)
    gpu_ll
        .seed_state(&q_zero, &v_seed, 0.0, 2.2)
        .expect("seed gpu ll");
    cpu_ll.seed_state(&q_zero, &v_seed, 0.0, 2.2);
    let e0_cpu = cpu_ll.diagnostics().energy_total_j;
    let (mut gl, mut gr, mut cl, mut cr) = (
        vec![0.0_f32; 128],
        vec![0.0_f32; 128],
        vec![0.0_f32; 128],
        vec![0.0_f32; 128],
    );
    let mut e_gpu_first = 0.0_f64;
    let mut e_gpu_last = 0.0_f64;
    for blk in 0..12 {
        let dg = gpu_ll
            .process_block(&mut gl, &mut gr)
            .expect("gpu ll block");
        let _dc = cpu_ll.process_block(&mut cl, &mut cr);
        if blk == 0 {
            e_gpu_first = dg.energy_total_j;
        }
        e_gpu_last = dg.energy_total_j;
    }
    let e1_cpu = cpu_ll.diagnostics().energy_total_j;
    let drift_cpu = (e1_cpu - e0_cpu).abs() / e0_cpu.max(1e-15);
    let drift_gpu = (e_gpu_last - e_gpu_first).abs() / e_gpu_first.max(1e-15);
    let drift_gpu_vs_e0 = (e_gpu_last - e0_cpu).abs() / e0_cpu.max(1e-15);
    println!(
        "[Airy-FvK Lossless 3,072 substeps] CPU f64 drift={drift_cpu:.3e} | GPU f32 drift={drift_gpu:.3e} (vs E0={drift_gpu_vs_e0:.3e})"
    );
    assert!(
        drift_cpu < 1e-11,
        "CPU f64 lossless drift {drift_cpu} >= 1e-11"
    );
    assert!(
        drift_gpu_vs_e0 < 1e-3,
        "GPU f32 lossless drift {drift_gpu_vs_e0} >= 1e-3"
    );

    // --- 2. Dissipative passivity, mallet contact+liftoff, CPU/GPU parity & GENUINE SPECTRAL BLOOM ---
    let cfg_diss = default_gong_config(256, false);
    let tables_bloom =
        build_axisymmetric_gong_tables(256, 64, 5.5e5, 3.2e2, f64::from(cfg_diss.dt_substep));
    let tables_lin =
        build_axisymmetric_gong_tables(256, 64, 0.0, 0.0, f64::from(cfg_diss.dt_substep));
    let mut gpu_nl =
        AiryFvkGpuEngine::new(runtime.clone(), cfg_diss, &tables_bloom).expect("init nl gpu");
    let mut gpu_lin =
        AiryFvkGpuEngine::new(runtime.clone(), cfg_diss, &tables_lin).expect("init lin gpu");
    let mut cpu_nl = AiryFvkCpuRef::new(cfg_diss, &tables_bloom).expect("init nl cpu");

    let zero_v = vec![0.0_f32; 256];
    // Pure felt-beater strike from rest: 2mm approach (~0.7ms) + ~4-6ms felt compression -> delayed bloom!
    gpu_nl
        .seed_state(&q_zero, &zero_v, -0.002, 3.2)
        .expect("seed nl");
    gpu_lin
        .seed_state(&q_zero, &zero_v, -0.002, 3.2)
        .expect("seed lin");
    cpu_nl.seed_state(&q_zero, &zero_v, -0.002, 3.2);

    let mut prev_energy = cpu_nl.diagnostics().energy_total_j;
    let mut gpu_all_l = Vec::new();
    let mut cpu_all_l = Vec::new();
    let mut hf_energy_early = 0.0_f64;
    let mut hf_energy_peak = 0.0_f64;
    let mut hf_peak_block = 0usize;
    let mut mallet_rebounded = false;
    let (mut q_buf, mut v_buf) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);

    for blk in 0..32 {
        let dg = gpu_nl
            .process_block(&mut gl, &mut gr)
            .expect("gpu nl block");
        let _dlin = gpu_lin
            .process_block(&mut vec![0.0; 128], &mut vec![0.0; 128])
            .expect("lin");
        let _dc = cpu_nl.process_block(&mut cl, &mut cr);
        gpu_all_l.extend_from_slice(&gl);
        cpu_all_l.extend_from_slice(&cl);

        assert!(
            dg.energy_total_j <= prev_energy * (1.0 + 2e-5),
            "non-passive energy rise at block {blk}: {prev_energy} -> {}",
            dg.energy_total_j
        );
        prev_energy = dg.energy_total_j;
        if dg.mallet_vel_mps < -0.05 {
            mallet_rebounded = true;
        }

        // Measure high-frequency modal energy (modes 64..256 where phi_mallet == 0.0!)
        gpu_nl
            .read_modal_state(&mut q_buf, &mut v_buf)
            .expect("read state");
        let mut e_hf = 0.0_f64;
        for m in 64..256 {
            let oq = f64::from(tables_bloom.omega[m]) * f64::from(q_buf[m]);
            e_hf += 0.5 * (oq * oq + f64::from(v_buf[m]).powi(2));
        }
        if blk == 0 {
            hf_energy_early = e_hf;
        }
        if e_hf > hf_energy_peak {
            hf_energy_peak = e_hf;
            hf_peak_block = blk;
        }
    }
    assert!(
        mallet_rebounded,
        "mallet failed to contact and rebound off the shell"
    );
    assert_eq!(gpu_nl.gpu_dispatches(), 32);

    // Control check: linear plate with phi[64..256] == 0 MUST have identically 0 HF energy!
    gpu_lin
        .read_modal_state(&mut q_buf, &mut v_buf)
        .expect("read lin state");
    let e_hf_linear: f64 = (64..256)
        .map(|m| {
            let oq = f64::from(tables_lin.omega[m]) * f64::from(q_buf[m]);
            0.5 * (oq * oq + f64::from(v_buf[m]).powi(2))
        })
        .sum();
    let bloom_ratio = hf_energy_peak / hf_energy_early.max(1e-18);
    println!(
        "[Airy-FvK Spectral Bloom] linear_HF={e_hf_linear:.3e} J | nonlinear_HF_blk0={hf_energy_early:.3e} J -> peak={hf_energy_peak:.3e} J @ blk {hf_peak_block} (bloom={bloom_ratio:.1}x)"
    );
    assert!(
        e_hf_linear < 1e-12,
        "linear control should have zero HF energy, got {e_hf_linear}"
    );
    assert!(
        hf_energy_peak > 5e-6,
        "nonlinear Airy-FvK failed to excite HF shimmer: {hf_energy_peak}"
    );
    assert!(
        hf_peak_block >= 1 && bloom_ratio > 10.0,
        "expected delayed spectral bloom growth"
    );

    // CPU f64 vs GPU f32 waveform parity over all 32 blocks (4,096 frames = 8,192 substeps!)
    let (mut sq_ref, mut sq_diff) = (0.0_f64, 0.0_f64);
    for (&c, &g) in cpu_all_l.iter().zip(&gpu_all_l) {
        sq_ref += f64::from(c).powi(2);
        sq_diff += (f64::from(c) - f64::from(g)).powi(2);
    }
    let rel_rms_db = 20.0 * ((sq_diff / sq_ref.max(1e-30)).sqrt()).log10();
    println!("[Airy-FvK CPU f64 vs GPU f32 parity] 8,192 substeps rel_rms={rel_rms_db:.2} dB");
    assert!(
        rel_rms_db < -35.0,
        "Airy-FvK CPU/GPU parity drift {rel_rms_db} dB"
    );

    let (up_b, rd_b) = gpu_nl.pcie_bytes_per_block();
    println!(
        "[Airy-FvK PCIe] upload={up_b} B, readback={rd_b} B (total={} B <= 3,072 B)",
        up_b + rd_b
    );
    assert_eq!(up_b, 0);
    assert!(rd_b <= 1_088);

    // --- 3. RTX 2080 Ti head-to-head f32 vs native f64 latency across backends ---
    for _ in 0..20 {
        gpu_nl.process_block(&mut gl, &mut gr).expect("warmup");
    }
    let mut lat_256 = Vec::with_capacity(120);
    for _ in 0..120 {
        lat_256.push(
            gpu_nl
                .process_block(&mut gl, &mut gr)
                .expect("bench")
                .gpu_duration_ns,
        );
    }
    let (mean_256, p50_256, p99_256, max_256) = summarize_ms(lat_256);
    println!(
        "[Airy-FvK N_m=256 N_phi=64 128f@96kHz f32 ({})] mean={mean_256:.4} ms, p50={p50_256:.4} ms, p99={p99_256:.4} ms, max={max_256:.4} ms",
        info.backend
    );
    assert!(
        p50_256 < 1.0,
        "Airy-FvK N_m=256 steady-state p50 latency {p50_256} ms >= 1.0 ms"
    );
    assert!(
        mean_256 < 2.6667,
        "Airy-FvK N_m=256 mean latency {mean_256} ms >= 2.667 ms DAW budget"
    );

    // Native f64 Airy-FvK conservation (< 1e-11!) + f32 speedup measurement on CUDA / Vulkan SPIR-V!
    if runtime.supports_f64() {
        let cfg_ll64 = cfg_ll.with_precision(GpuPrecision::F64);
        let mut gpu_ll64 =
            AiryFvkGpuEngine::new(runtime.clone(), cfg_ll64, &tables_nl).expect("ll64");
        gpu_ll64
            .seed_state(&q_zero, &v_seed, 0.0, 2.2)
            .expect("seed ll64");
        let mut e_last64 = 0.0;
        for _ in 0..12 {
            e_last64 = gpu_ll64
                .process_block(&mut gl, &mut gr)
                .expect("ll64 blk")
                .energy_total_j;
        }
        let drift_gpu64 = (e_last64 - e0_cpu).abs() / e0_cpu.max(1e-15);

        let mut gpu_nl64 = AiryFvkGpuEngine::new(
            runtime.clone(),
            cfg_diss.with_precision(GpuPrecision::F64),
            &tables_bloom,
        )
        .expect("nl64");
        gpu_nl64
            .seed_state(&q_zero, &zero_v, -0.002, 3.2)
            .expect("seed nl64");
        for _ in 0..10 {
            gpu_nl64.process_block(&mut gl, &mut gr).expect("warm64");
        }
        let mut lat64 = Vec::with_capacity(60);
        for _ in 0..60 {
            lat64.push(
                gpu_nl64
                    .process_block(&mut gl, &mut gr)
                    .expect("bench64")
                    .gpu_duration_ns,
            );
        }
        let (m64, p50_64, p99_64, max_64) = summarize_ms(lat64);
        println!(
            "[Airy-FvK N_m=256 NATIVE f64 ({})] lossless_drift={drift_gpu64:.3e} | mean={m64:.4} ms, p50={p50_64:.4} ms, p99={p99_64:.4} ms, max={max_64:.4} ms | f32_speedup={:.2}x",
            info.backend,
            m64 / mean_256.max(1e-6)
        );
        assert!(
            drift_gpu64 < 1e-11,
            "GPU native f64 lossless drift {drift_gpu64} >= 1e-11"
        );

        if let Ok(dump_dir) = std::env::var("AMPHION_GPU_DUMP_AUDIO_DIR") {
            dump_gong_f32_vs_f64_wavs(&dump_dir, &runtime, cfg_diss, &tables_bloom);
        }
    }

    // Also benchmark WebGPU WGSL fallback explicitly if we ran on native CUDA/Vulkan SPIR-V!
    if let Ok(wgsl_rt) = GpuRuntime::new(GpuDevicePreference::WebGpuFallback) {
        let mut gpu_wgsl =
            AiryFvkGpuEngine::new(wgsl_rt, cfg_diss, &tables_bloom).expect("init wgsl");
        gpu_wgsl
            .seed_state(&q_zero, &zero_v, -0.002, 3.2)
            .expect("seed wgsl");
        for _ in 0..10 {
            gpu_wgsl.process_block(&mut gl, &mut gr).expect("warm wgsl");
        }
        let mut lat_w = Vec::with_capacity(60);
        for _ in 0..60 {
            lat_w.push(
                gpu_wgsl
                    .process_block(&mut gl, &mut gr)
                    .expect("bench wgsl")
                    .gpu_duration_ns,
            );
        }
        let (mw, p50w, p99w, _) = summarize_ms(lat_w);
        println!(
            "[Airy-FvK N_m=256 WebGPU-WGSL-Fallback] mean={mw:.4} ms, p50={p50w:.4} ms, p99={p99w:.4} ms | native_speedup={:.2}x",
            mw / mean_256.max(1e-6)
        );
    }

    // Also verify N_m = 512 scalability (modes_per_thread = 2)
    let cfg_512 = default_gong_config(512, false);
    let tables_512 =
        build_axisymmetric_gong_tables(512, 64, 1.0e6, 1.2e3, f64::from(cfg_512.dt_substep));
    let mut gpu_512 = AiryFvkGpuEngine::new(runtime, cfg_512, &tables_512).expect("init 512");
    gpu_512
        .seed_state(&vec![0.0_f32; 512], &vec![0.0_f32; 512], -0.0002, 4.0)
        .expect("seed 512");
    for _ in 0..10 {
        gpu_512.process_block(&mut gl, &mut gr).expect("warmup 512");
    }
    let mut lat_512 = Vec::with_capacity(60);
    for _ in 0..60 {
        lat_512.push(
            gpu_512
                .process_block(&mut gl, &mut gr)
                .expect("bench 512")
                .gpu_duration_ns,
        );
    }
    let (mean_512, p50_512, p99_512, max_512) = summarize_ms(lat_512);
    println!(
        "[Airy-FvK N_m=512 N_phi=64 128f@96kHz] mean={mean_512:.4} ms, p50={p50_512:.4} ms, p99={p99_512:.4} ms, max={max_512:.4} ms"
    );
    assert!(
        mean_512 < 2.6667,
        "Airy-FvK N_m=512 mean latency {mean_512} ms >= 2.667 ms"
    );
}

fn dump_gong_f32_vs_f64_wavs(
    dir: &str,
    runtime: &GpuRuntime,
    cfg: AiryShellConfig,
    tables: &AiryShellTables,
) {
    let blocks = 750usize; // 2.0 s @ 48 kHz (192,000 substeps @ 96 kHz!)
    let total = blocks * 128;
    let (q0, v0) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    let mut g32 = AiryFvkGpuEngine::new(runtime.clone(), cfg, tables).expect("g32 wav");
    let mut g64 = AiryFvkGpuEngine::new(
        runtime.clone(),
        cfg.with_precision(GpuPrecision::F64),
        tables,
    )
    .expect("g64 wav");
    g32.seed_state(&q0, &v0, -0.002, 3.2).expect("seed32");
    g64.seed_state(&q0, &v0, -0.002, 3.2).expect("seed64");
    let (mut l32, mut r32, mut l64, mut r64) = (
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
    );
    for blk in 0..blocks {
        let f0 = blk * 128;
        g32.process_block(&mut l32[f0..f0 + 128], &mut r32[f0..f0 + 128])
            .expect("g32");
        g64.process_block(&mut l64[f0..f0 + 128], &mut r64[f0..f0 + 128])
            .expect("g64");
    }
    let (mut ref_sq, mut diff_sq) = (0.0_f64, 0.0_f64);
    for i in 0..total {
        ref_sq += f64::from(l64[i]).powi(2) + f64::from(r64[i]).powi(2);
        diff_sq += (f64::from(l64[i]) - f64::from(l32[i])).powi(2)
            + (f64::from(r64[i]) - f64::from(r32[i])).powi(2);
    }
    let diff_db = 20.0 * ((diff_sq / ref_sq.max(1e-30)).sqrt()).log10();
    let root = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&root);
    for (name, l, r) in [
        ("gong256_f32.wav", &l32, &r32),
        ("gong256_f64.wav", &l64, &r64),
    ] {
        let peak = l.iter().chain(r).fold(1e-9_f32, |a, &x| a.max(x.abs()));
        let gain = 0.7 / peak;
        let data_bytes = (total * 4) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16_u32.to_le_bytes());
        buf.extend_from_slice(&1_u16.to_le_bytes());
        buf.extend_from_slice(&2_u16.to_le_bytes());
        buf.extend_from_slice(&48_000_u32.to_le_bytes());
        buf.extend_from_slice(&(48_000_u32 * 4).to_le_bytes());
        buf.extend_from_slice(&4_u16.to_le_bytes());
        buf.extend_from_slice(&16_u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..total {
            buf.extend_from_slice(
                &(((l[i] * gain).clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes(),
            );
            buf.extend_from_slice(
                &(((r[i] * gain).clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes(),
            );
        }
        std::fs::write(root.join(name), buf).expect("write gong wav");
    }
    println!("[Listening Dump 2.0s Airy-FvK Gong] f32 vs f64 rel_rms={diff_db:.2} dB -> {dir}");
}
