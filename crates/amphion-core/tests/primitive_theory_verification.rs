//! Per-layer theoretical proofs, analytical physics benchmarks, and formal convergence
//! order verification (`dt -> dt/2 -> dt/4`, verifying log-log slope ~= 2.0) across
//! Layer 1 (`math/`) and Layer 2 (`phs/`).
//!
//! Each test maps 1-to-1 to a formal mathematical derivation in
//! `docs/architecture/primitive_proofs_and_error_bounds.md`.

use amphion_core::math::{eigen, geometry, pad_to_simd, simd};
use amphion_core::phs::cavity_fdn::apply_unitary_mixer;
use amphion_core::phs::waveguide::{C_AIR, GAMMA_AIR, NU_AIR, RHO_AIR, SQRT_PRANDTL};
use amphion_core::phs::{
    DiracJunction, ElastoPlasticBowRibbon, FdnMixerKind, HelmholtzCavityPort, LevineSchwingerPort,
    LossyBore1D, MalletContactSav, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization,
    ModalNonlinearity, NonlinearEulerHorn1D, PassiveSubsystem, PistonValveJunction,
    SchurPortWorkspace, UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

// ============================================================================
// LAYER 1 (`math/`): Linear Algebra, Bessel Roots, Adaptive SIMD, f32 Cayley
// ============================================================================

#[test]
fn l1_eigensolver_backward_residual_and_m_orthonormality_bound() {
    let n = 16;
    let mut k_mat = vec![0.0_f64; n * n];
    let mut m_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = (i as f64 - j as f64).abs();
            m_mat[i * n + j] = if i == j {
                3.0 + 0.1 * i as f64
            } else {
                0.12 / (1.0 + d)
            };
            k_mat[i * n + j] = if i == j {
                20.0 + 4.5 * (i * i) as f64
            } else {
                -0.35 / (1.0 + d * d)
            };
        }
    }
    let k_frob = k_mat.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (evals, xis) = eigen::solve_generalized_symmetric_eigen(n, &k_mat, &m_mat).unwrap();
    assert!(evals.windows(2).all(|w| w[1] >= w[0]));

    let mut max_backward = 0.0_f64;
    let mut max_ortho = 0.0_f64;
    for a in 0..n {
        let xa = &xis[a * n..(a + 1) * n];
        let xa_norm = xa.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut res_sq = 0.0;
        for row in 0..n {
            let mut kx = 0.0;
            let mut mx = 0.0;
            for col in 0..n {
                kx += k_mat[row * n + col] * xa[col];
                mx += m_mat[row * n + col] * xa[col];
            }
            res_sq += (kx - evals[a] * mx).powi(2);
        }
        max_backward = max_backward.max(res_sq.sqrt() / (k_frob * xa_norm));

        for b in 0..n {
            let xb = &xis[b * n..(b + 1) * n];
            let mut xmx = 0.0;
            for r in 0..n {
                for c in 0..n {
                    xmx += xa[r] * m_mat[r * n + c] * xb[c];
                }
            }
            let delta = if a == b { 1.0 } else { 0.0 };
            max_ortho = max_ortho.max((xmx - delta).abs());
        }
    }
    let bound = 50.0 * (n as f64) * f64::EPSILON;
    println!(
        "[L1 eigen] N={n}: max_backward={max_backward:.3e}, max_M_ortho={max_ortho:.3e} (bound {bound:.3e})"
    );
    assert!(max_backward < bound);
    assert!(max_ortho < bound);
}

#[test]
fn l1_bessel_j_roots_residual_below_1e_13() {
    let roots = geometry::bessel_j_roots(6, 6);
    assert_eq!(roots.len(), 42);
    let mut max_res = 0.0_f64;
    for r in &roots {
        let val = geometry::bessel_j(r.azimuthal_m, r.root).abs();
        max_res = max_res.max(val);
    }
    // Check classical Abramowitz & Stegun table zeros to 12+ digits.
    let z01 = roots
        .iter()
        .find(|r| r.azimuthal_m == 0 && r.radial_n == 1)
        .unwrap()
        .root;
    let z11 = roots
        .iter()
        .find(|r| r.azimuthal_m == 1 && r.radial_n == 1)
        .unwrap()
        .root;
    let z21 = roots
        .iter()
        .find(|r| r.azimuthal_m == 2 && r.radial_n == 1)
        .unwrap()
        .root;
    let z02 = roots
        .iter()
        .find(|r| r.azimuthal_m == 0 && r.radial_n == 2)
        .unwrap()
        .root;
    println!(
        "[L1 bessel] 42 roots max |J_m(z_mn)|={max_res:.3e}, z01={z01:.12}, z11={z11:.12}, z21={z21:.12}"
    );
    assert!(max_res < 1e-13, "Bessel residual {max_res:.3e}");
    assert!((z01 - 2.404_825_557_696).abs() < 1e-11);
    assert!((z11 - 3.831_705_970_208).abs() < 1e-11);
    assert!((z21 - 5.135_622_301_841).abs() < 1e-11);
    assert!((z02 - 5.520_078_110_286).abs() < 1e-11);
}

#[test]
fn l1_adaptive_simd_vs_scalar_ulp_parity() {
    let level = Level::new();
    for &n in &[1_usize, 7, 8, 13, 37, 64] {
        let a64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.23 + 0.1).sin()).collect();
        let b64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.41 + 0.2).cos()).collect();
        let c64: Vec<f64> = (0..n)
            .map(|i| 0.5 + 0.4 * (i as f64 * 0.11).sin())
            .collect();
        let ref_dot: f64 = a64.iter().zip(&b64).map(|(x, y)| x * y).sum();
        let ref_dot3: f64 = a64
            .iter()
            .zip(&b64)
            .zip(&c64)
            .map(|((x, y), z)| x * y * z)
            .sum();
        let ref_en: f64 = 0.5
            * a64
                .iter()
                .zip(&b64)
                .map(|(x, y)| x * x + y * y)
                .sum::<f64>();
        assert!(
            (simd::dot_f64(level, &a64, &b64) - ref_dot).abs() <= 16.0 * n as f64 * f64::EPSILON
        );
        assert!(
            (simd::dot3_f64(level, &a64, &b64, &c64) - ref_dot3).abs()
                <= 16.0 * n as f64 * f64::EPSILON
        );
        assert!(
            (simd::modal_energy_f64(level, &a64, &b64) - ref_en).abs()
                <= 16.0 * n as f64 * f64::EPSILON
        );

        let mut q32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
        let mut p32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
        let mut q32_ref = q32.clone();
        let mut p32_ref = p32.clone();
        let dm1: Vec<f32> = (0..n).map(|i| -1e-4 * (i as f32 + 1.0)).collect();
        let sn: Vec<f32> = (0..n).map(|i| 1.4e-2 * (i as f32 + 1.0).sqrt()).collect();
        simd::step_cayley_incremental_f32(level, &dm1, &sn, &mut q32, &mut p32);
        for i in 0..n {
            let (q0, p0) = (q32_ref[i], p32_ref[i]);
            q32_ref[i] = q0 + (dm1[i] * q0 + sn[i] * p0);
            p32_ref[i] = p0 + (dm1[i] * p0 - sn[i] * q0);
            assert_eq!(q32[i].to_bits(), q32_ref[i].to_bits());
            assert_eq!(p32[i].to_bits(), p32_ref[i].to_bits());
        }
    }
}

#[test]
fn l1_cancellation_free_f32_cayley_beats_naive_at_27_5hz_96khz() {
    let sr = 96_000.0_f64;
    let dt = 1.0 / sr;
    let f0 = 27.5_f64; // A0 piano bass: w*dt = 1.80e-3, a^2 = 8.10e-7 (~7*eps_f32!)
    let steps = 96_000_usize; // 1.0 s = 27.5 full cycles
    let level = Level::new();

    // 1. Exact f64 PrewarpedCayley reference
    let mut bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![f0],
            sigma_s_inv: vec![0.0],
            inv_mass: vec![1.0],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    bank.set_lossless_audit(true);
    bank.q[0] = 1.0;

    // 2. Naive f32 Cayley coefficients computed directly in f32: cs = (1 - a^2)/(1 + a^2)
    let a32 = (0.5 * TAU * f0 * dt).tan() as f32;
    let cs_naive = (1.0_f32 - a32 * a32) / (1.0_f32 + a32 * a32);
    let sn_naive = (2.0_f32 * a32) / (1.0_f32 + a32 * a32);
    let naive_norm_defect = (f64::from(cs_naive).powi(2) + f64::from(sn_naive).powi(2) - 1.0).abs();

    // 3. Cancellation-free incremental f32 Cayley exported from ModalBank: dm1 = -2a^2/(1+a^2)
    let mut dm1 = [0.0_f32; 8];
    let mut sn_inc = [0.0_f32; 8];
    bank.export_cayley_incremental_f32(dt, &mut dm1, &mut sn_inc);
    let inc_norm_defect =
        (2.0 * f64::from(dm1[0]) + f64::from(dm1[0]).powi(2) + f64::from(sn_inc[0]).powi(2)).abs();

    let a_qq = [cs_naive; 8];
    let a_qp = [sn_naive; 8];
    let a_pq = [-sn_naive; 8];
    let a_pp = [cs_naive; 8];
    let mut q_naive = [1.0_f32; 8];
    let mut p_naive = [0.0_f32; 8];
    let mut q_inc = [1.0_f32; 8];
    let mut p_inc = [0.0_f32; 8];

    for _ in 0..steps {
        bank.step_exact_simd(None);
        simd::step_matrix2x2_f32(
            level,
            &a_qq,
            &a_qp,
            &a_pq,
            &a_pp,
            &mut q_naive,
            &mut p_naive,
        );
        simd::step_cayley_incremental_f32(level, &dm1, &sn_inc, &mut q_inc, &mut p_inc);
    }

    let r_ref = bank.q[0].hypot(bank.p[0]);
    let phi_ref = bank.p[0].atan2(bank.q[0]);
    let amp_err_naive = (f64::from(q_naive[0]).hypot(f64::from(p_naive[0])) - r_ref).abs();
    let amp_err_inc = (f64::from(q_inc[0]).hypot(f64::from(p_inc[0])) - r_ref).abs();
    let phase_diff = |a: f64, b: f64| {
        let mut d = (a - b) % TAU;
        if d > PI {
            d -= TAU;
        }
        if d < -PI {
            d += TAU;
        }
        d.abs()
    };
    let ph_err_naive = phase_diff(f64::from(p_naive[0]).atan2(f64::from(q_naive[0])), phi_ref);
    let ph_err_inc = phase_diff(f64::from(p_inc[0]).atan2(f64::from(q_inc[0])), phi_ref);

    println!(
        "[L1 f32 Cayley @ 27.5Hz/96kHz 1s] norm_defect: naive={naive_norm_defect:.3e} vs inc={inc_norm_defect:.3e}; amp_err: naive={amp_err_naive:.3e} vs inc={amp_err_inc:.3e}; phase_err: naive={ph_err_naive:.3e} vs inc={ph_err_inc:.3e} rad"
    );
    // Theoretical norm defect ratio ~ 1 / (w*dt)^2 > 1e4!
    assert!(inc_norm_defect < naive_norm_defect * 1e-4);
    assert!(amp_err_inc < amp_err_naive * 0.05);
    assert!(amp_err_inc < 5e-4);
    assert!(ph_err_inc < 5e-4);
}

// ============================================================================
// LAYER 2 (`phs/`): Dispersion, Convergence Order O(dt^2), Analytical Physics
// ============================================================================

#[test]
fn l2_modal_bank_prewarped_zero_cent_vs_rational_exact_warping() {
    let sr = 48_000.0;
    let dt = 1.0 / sr;
    let freqs = [100.0, 1_000.0, 5_000.0, 12_000.0, 18_000.0, 21_000.0];
    let mut pre = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs.to_vec(),
            sigma_s_inv: vec![0.0; freqs.len()],
            inv_mass: vec![1.0; freqs.len()],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let mut rat = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs.to_vec(),
            sigma_s_inv: vec![0.0; freqs.len()],
            inv_mass: vec![1.0; freqs.len()],
            discretization: ModalDiscretization::RationalCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    pre.set_lossless_audit(true);
    rat.set_lossless_audit(true);
    for k in 0..freqs.len() {
        pre.q[k] = 1.0;
        rat.q[k] = 1.0;
    }
    pre.step_exact_simd(None);
    rat.step_exact_simd(None);

    let mut max_pre_cents = 0.0_f64;
    for (k, &f) in freqs.iter().enumerate() {
        let w = TAU * f;
        // Measured discrete phase advance theta = atan2(-p_next, q_next) for (q0=1, p0=0).
        let w_pre = (-pre.p[k]).atan2(pre.q[k]) / dt;
        let cents_pre = 1200.0 * (w_pre / w).log2().abs();
        max_pre_cents = max_pre_cents.max(cents_pre);

        let w_rat = (-rat.p[k]).atan2(rat.q[k]) / dt;
        let exact_rat = (2.0 / dt) * (0.5 * w * dt).atan();
        assert!((w_rat - exact_rat).abs() / w < 1e-13);
        if f <= 1_000.0 {
            // Check exact asymptotic leading dispersion term -(w*dt)^2 / 12.
            let num_rel = (w_rat - w) / w;
            let asymp_rel = -(w * dt).powi(2) / 12.0;
            let rel_match = (num_rel - asymp_rel).abs() / asymp_rel.abs();
            assert!(
                rel_match < 0.01,
                "f={f}: leading -1/12*(w*dt)^2 mismatch {rel_match}"
            );
        }
    }
    println!(
        "[L2 ModalBank dispersion] PrewarpedCayley max error up to 21 kHz: {max_pre_cents:.3e} cents"
    );
    assert!(max_pre_cents < 1e-9);
}

#[test]
fn l2_quartic_stretching_sav_second_order_convergence_and_drift_regulator() {
    let t_end = 0.04;
    let run = |steps: usize, drift_lambda: f64| -> (Vec<f64>, f64) {
        let sr = steps as f64 / t_end;
        let dt = 1.0 / sr;
        let n = 4;
        let padded = pad_to_simd(n);
        let nl = ModalNonlinearity::QuarticStretching {
            alpha: 4.0e8,
            shift_c0: 1e-5,
            drift_lambda,
            gamma: vec![1.0, 4.0, 9.0, 16.0, 0.0, 0.0, 0.0, 0.0].into_boxed_slice(),
            g_scratch: vec![0.0; padded].into_boxed_slice(),
            r_sav: 0.0,
        };
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![130.0, 261.0, 393.0, 527.0],
                sigma_s_inv: vec![0.0; n],
                inv_mass: vec![1.0; n],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: Some(nl),
            },
            sr,
        )
        .unwrap();
        bank.set_lossless_audit(true);
        bank.q[0] = 0.45;
        bank.q[1] = 0.20;
        bank.p[2] = 0.15;
        bank.sync_sav_from_state();
        let mut max_aux_drift = 0.0_f64;
        for _ in 0..steps {
            bank.step_nonlinear_sav_simd(dt);
            if let Some(ModalNonlinearity::QuarticStretching {
                alpha,
                shift_c0,
                gamma,
                r_sav,
                ..
            }) = &bank.nonlinear
            {
                let s: f64 = (0..n)
                    .map(|k| gamma[k] * (bank.q[k] / bank.omega_prewarped[k]).powi(2))
                    .sum();
                let r_exact = (2.0 * (0.25 * alpha * s * s + shift_c0)).sqrt();
                max_aux_drift = max_aux_drift.max((r_sav - r_exact).abs());
            }
        }
        let mut state = Vec::with_capacity(2 * n);
        state.extend_from_slice(&bank.q[..n]);
        state.extend_from_slice(&bank.p[..n]);
        (state, max_aux_drift)
    };

    let (ref_state, _) = run(16_384, 0.0);
    let (s0, d0) = run(1_024, 0.0);
    let (s1, d1) = run(2_048, 0.0);
    let (s2, d2) = run(4_096, 0.0);
    let l2_err = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let e0 = l2_err(&s0, &ref_state);
    let e1 = l2_err(&s1, &ref_state);
    let e2 = l2_err(&s2, &ref_state);
    let slope_traj_1 = (e0 / e1).log2();
    let slope_traj_2 = (e1 / e2).log2();
    let slope_drift_1 = (d0 / d1).log2();
    let slope_drift_2 = (d1 / d2).log2();

    // DAFx25 drift regulator: verify (a) natural O(dt^2) drift shrinks and (b) an injected
    // manifold perturbation eps_0 = 1e-4 contracts exponentially (~exp(-lambda*T)) with Delta H < 1e-11!
    let (_, d0_reg) = run(1_024, 800.0);
    let run_perturbed = |drift_lambda: f64| -> (f64, f64) {
        let n = 4_usize;
        let steps = 1_024_usize;
        let sr = steps as f64 / t_end;
        let dt = 1.0 / sr;
        let padded = pad_to_simd(n);
        let nl = ModalNonlinearity::QuarticStretching {
            alpha: 4.0e8,
            shift_c0: 1e-5,
            drift_lambda,
            gamma: vec![1.0, 4.0, 9.0, 16.0, 0.0, 0.0, 0.0, 0.0].into_boxed_slice(),
            g_scratch: vec![0.0; padded].into_boxed_slice(),
            r_sav: 0.0,
        };
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![130.0, 261.0, 393.0, 527.0],
                sigma_s_inv: vec![0.0; n],
                inv_mass: vec![1.0; n],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: Some(nl),
            },
            sr,
        )
        .unwrap();
        bank.set_lossless_audit(true);
        bank.q[0] = 0.45;
        bank.q[1] = 0.20;
        bank.p[2] = 0.15;
        bank.sync_sav_from_state();
        if let Some(ModalNonlinearity::QuarticStretching { r_sav, .. }) = &mut bank.nonlinear {
            *r_sav += 1.0e-4;
        }
        let h0 = bank.hamiltonian_energy_j();
        for _ in 0..steps {
            bank.step_nonlinear_sav_simd(dt);
        }
        let h_err = (bank.hamiltonian_energy_j() - h0).abs() / h0;
        let end_drift = match &bank.nonlinear {
            Some(ModalNonlinearity::QuarticStretching {
                alpha,
                shift_c0,
                gamma,
                r_sav,
                ..
            }) => {
                let s: f64 = (0..n)
                    .map(|k| gamma[k] * (bank.q[k] / bank.omega_prewarped[k]).powi(2))
                    .sum();
                (r_sav - (2.0 * (0.25 * alpha * s * s + shift_c0)).sqrt()).abs()
            }
            _ => 0.0,
        };
        (end_drift, h_err)
    };
    let (pert_unreg, _) = run_perturbed(0.0);
    let (pert_reg, pert_h_err) = run_perturbed(200.0);
    println!(
        "[L2 QuarticStretching SAV] traj slopes=({slope_traj_1:.3}, {slope_traj_2:.3}), aux_drift slopes=({slope_drift_1:.3}, {slope_drift_2:.3}), peak drift unreg={d0:.3e} -> reg={d0_reg:.3e}; perturbed eps0=1e-4 -> unreg={pert_unreg:.3e} vs reg={pert_reg:.3e} (Delta H/H={pert_h_err:.2e})"
    );
    assert!(slope_traj_1 > 1.90 && slope_traj_2 > 1.90);
    assert!(slope_drift_1 > 1.90 && slope_drift_2 > 1.90);
    assert!(d0_reg < d0 * 0.75);
    assert!(pert_reg < pert_unreg * 0.01 && pert_h_err < 1e-11);
}

#[test]
fn l2_factored_airy_shell_convergence_and_1_1_2_internal_resonance() {
    let make_shell = |f1_eff: f64, sr: f64| {
        let padded = pad_to_simd(2);
        // Mode 0 at f0 = 150 Hz, Mode 1 at effective linear frequency f1_eff.
        // Airy mode 0: eta_0 = Gamma * x_0^2 + kappa * x_1 => V = 0.25 * mu * eta_0^2.
        // Linear curvature contributes Delta(w_1^2) = 0.5 * mu * kappa^2; subtract from bare f1 so
        // the physical linear eigenfrequency is exact f1_eff, and choose C_0 ~ O(V_max) for C^infinity SAV.
        let mu = 1.0_f64;
        let gamma_val = 2.0e5_f64;
        let kappa = 200.0_f64;
        let w1_bare = ((TAU * f1_eff).powi(2) - 0.5 * mu * kappa * kappa)
            .max(1.0)
            .sqrt();
        let nl = ModalNonlinearity::FactoredAiryShell {
            n_airy: 1,
            shift_c0: 0.05,
            drift_lambda: 0.0,
            mu_p: vec![mu].into_boxed_slice(),
            row_ptr: vec![0, 1].into_boxed_slice(),
            col_j: vec![0].into_boxed_slice(),
            col_k: vec![0].into_boxed_slice(),
            gamma_val: vec![gamma_val].into_boxed_slice(),
            curv_ptr: vec![0, 1].into_boxed_slice(),
            curv_mode: vec![1].into_boxed_slice(),
            curv_val: vec![kappa].into_boxed_slice(),
            eta_scratch: vec![0.0; 1].into_boxed_slice(),
            g_scratch: vec![0.0; padded].into_boxed_slice(),
            r_sav: 0.0,
        };
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![150.0, w1_bare / TAU],
                sigma_s_inv: vec![0.0, 0.0],
                inv_mass: vec![1.0, 1.0],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: Some(nl),
            },
            sr,
        )
        .unwrap();
        bank.set_lossless_audit(true);
        bank.q[0] = 0.4;
        bank.sync_sav_from_state();
        bank
    };

    // 1. O(dt^2) convergence order check
    let t_end = 0.03;
    let sim = |steps: usize| -> [f64; 4] {
        let sr = steps as f64 / t_end;
        let dt = 1.0 / sr;
        let mut b = make_shell(300.0, sr);
        for _ in 0..steps {
            b.step_nonlinear_sav_simd(dt);
        }
        [b.q[0], b.p[0], b.q[1], b.p[1]]
    };
    let s_ref = sim(16_384);
    let err = |s: [f64; 4]| {
        s.iter()
            .zip(&s_ref)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (e0, e1, e2) = (err(sim(1_024)), err(sim(2_048)), err(sim(4_096)));
    let (sl1, sl2) = ((e0 / e1).log2(), (e1 / e2).log2());

    // 2. Analytical 1:1:2 internal resonance peak (f1_eff = 2*f0_actual ~= 300.9 Hz vs off-resonant 415 Hz)
    let measure_transfer = |f1: f64| -> f64 {
        let sr = 48_000.0;
        let dt = 1.0 / sr;
        let mut b = make_shell(f1, sr);
        let mut max_e1 = 0.0_f64;
        for _ in 0..24_000 {
            b.step_nonlinear_sav_simd(dt);
            max_e1 = max_e1.max(0.5 * (b.q[1] * b.q[1] + b.p[1] * b.p[1]));
        }
        max_e1
    };
    let e_res = measure_transfer(300.9);
    let e_off = measure_transfer(415.0);
    println!(
        "[L2 FactoredAiryShell] O(dt^2) slopes=({sl1:.3}, {sl2:.3}); 1:1:2 resonance transfer={e_res:.4e} vs off-res={e_off:.4e} ({:.1}x)",
        e_res / e_off.max(1e-30)
    );
    assert!(sl1 > 1.90 && sl2 > 1.90);
    assert!(e_res > e_off * 10.0);
}

#[test]
fn l2_dirac_schur_ports_exact_coupled_2dof_normal_modes_and_convergence() {
    // Two 1-mode banks (w1, w2) coupled skew-symmetrically by alpha:
    // w^4 - (w1^2 + w2^2 + alpha^2) w^2 + w1^2 * w2^2 = 0
    let (f1, f2, alpha) = (220.0_f64, 330.0_f64, 480.0_f64);
    let (w1, w2) = (TAU * f1, TAU * f2);
    let b_sum = w1 * w1 + w2 * w2 + alpha * alpha;
    let disc = (b_sum * b_sum - 4.0 * w1 * w1 * w2 * w2).sqrt();
    let w_minus = (0.5 * (b_sum - disc)).sqrt();
    let w_plus = (0.5 * (b_sum + disc)).sqrt();

    let run = |steps: usize, t_end: f64| -> (Vec<f64>, [f64; 4]) {
        let sr = steps as f64 / t_end;
        let dt = 1.0 / sr;
        let mut ba = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![f1],
                sigma_s_inv: vec![0.0],
                inv_mass: vec![1.0],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let mut bb = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![f2],
                sigma_s_inv: vec![0.0],
                inv_mass: vec![1.0],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        ba.set_lossless_audit(true);
        bb.set_lossless_audit(true);
        ba.q[0] = 1.0;
        let acc_a = ModalAccess::from_shapes(&[1.0], &ba);
        let acc_b = ModalAccess::from_shapes(&[1.0], &bb);
        let mut ws = SchurPortWorkspace::new(2);
        let mut trace = Vec::with_capacity(steps);
        for _ in 0..steps {
            ba.predict_midpoint_simd(dt);
            bb.predict_midpoint_simd(dt);
            ws.clear(2);
            ws.w0[0] = ba.gather_port_velocity(&acc_a);
            ws.w0[1] = bb.gather_port_velocity(&acc_b);
            ws.y_port[0][0] = ba.port_mobility(&acc_a, &acc_a);
            ws.y_port[1][1] = bb.port_mobility(&acc_b, &acc_b);
            ws.add_skew_coupling(0, 1, alpha);
            DiracJunction::solve_schur_ports(&mut ws, dt);
            ba.scatter_and_reflect_simd(&acc_a, ws.lambda[0], dt);
            bb.scatter_and_reflect_simd(&acc_b, ws.lambda[1], dt);
            trace.push(ba.q[0]);
        }
        (trace, [ba.q[0], ba.p[0], bb.q[0], bb.p[0]])
    };

    // 1. O(dt^2) trajectory convergence
    let t_end = 0.04;
    let (_, s_ref) = run(16_384, t_end);
    let err = |s: [f64; 4]| {
        s.iter()
            .zip(&s_ref)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (e0, e1, e2) = (
        err(run(1_024, t_end).1),
        err(run(2_048, t_end).1),
        err(run(4_096, t_end).1),
    );
    let (sl1, sl2) = ((e0 / e1).log2(), (e1 / e2).log2());

    // 2. Exact normal-mode spectral peaks at f_minus and f_plus
    let (trace, _) = run(24_000, 0.5);
    let f_minus = w_minus / TAU;
    let f_plus = w_plus / TAU;
    let pk_minus = refine_spectral_peak(&trace, 48_000.0, f_minus - 8.0, f_minus + 8.0);
    let pk_plus = refine_spectral_peak(&trace, 48_000.0, f_plus - 8.0, f_plus + 8.0);
    let err_m_cents = 1200.0 * (pk_minus / f_minus).log2().abs();
    let err_p_cents = 1200.0 * (pk_plus / f_plus).log2().abs();
    println!(
        "[L2 Dirac Schur 2-DOF] O(dt^2) slopes=({sl1:.3}, {sl2:.3}); f-={f_minus:.2}Hz (err {err_m_cents:.3}c), f+={f_plus:.2}Hz (err {err_p_cents:.3}c)"
    );
    assert!(sl1 > 1.95 && sl2 > 1.95);
    assert!(err_m_cents < 0.25 && err_p_cents < 0.25);
}

#[test]
fn l2_helmholtz_pneumatic_cavity_exact_a0_and_coupled_plate_split() {
    // Classical guitar-like top plate (f_p = 180 Hz, A_p = 0.025 m^2) + Helmholtz cavity (f_H ~ 115 Hz)
    let mut cavity = HelmholtzCavityPort::from_geometry(0.014, 0.0065, 0.055, 0.0);
    cavity.set_lossless_audit(true);
    let w_h = (cavity.k_air / cavity.mass_h).sqrt();
    let f_a0_uncoupled = w_h / TAU;

    let f_p = 180.0_f64;
    let w_p = TAU * f_p;
    let a_p = 0.025_f64;
    // Exact coupled 2-DOF secular equation: (w^2 - w_p^2 - K_air*A_p^2)*(w^2 - w_H^2) - K_air^2*A_p^2/M_H = 0
    let a_term = w_p * w_p + cavity.k_air * a_p * a_p;
    let b_term = w_h * w_h;
    let c_term = cavity.k_air * cavity.k_air * a_p * a_p / cavity.mass_h;
    let sum = a_term + b_term;
    let disc = ((a_term - b_term).powi(2) + 4.0 * c_term).sqrt();
    let f_minus = (0.5 * (sum - disc)).sqrt() / TAU;
    let f_plus = (0.5 * (sum + disc)).sqrt() / TAU;
    assert!(f_minus < f_a0_uncoupled && f_plus > f_p);

    let sr = 48_000.0;
    let dt = 1.0 / sr;
    let mut top = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![f_p],
            sigma_s_inv: vec![0.0],
            inv_mass: vec![1.0],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    top.set_lossless_audit(true);
    top.q[0] = 0.5;
    let acc = ModalAccess::from_shapes(&[a_p], &top);
    let mut trace = Vec::with_capacity(24_000);
    for _ in 0..24_000 {
        let p_cav =
            DiracJunction::step_pneumatic_cavity_port(&mut cavity, &mut top, &acc, None, dt);
        trace.push(p_cav);
    }
    let pk_m = refine_spectral_peak(&trace, sr, f_minus - 6.0, f_minus + 6.0);
    let pk_p = refine_spectral_peak(&trace, sr, f_plus - 6.0, f_plus + 6.0);
    let err_m = 1200.0 * (pk_m / f_minus).log2().abs();
    let err_p = 1200.0 * (pk_p / f_plus).log2().abs();
    println!(
        "[L2 Helmholtz A0-T1 split] uncoupled A0={f_a0_uncoupled:.2}Hz, T1={f_p:.2}Hz -> split ({f_minus:.2}, {f_plus:.2})Hz; errs=({err_m:.3}c, {err_p:.3}c)"
    );
    assert!(err_m < 0.3 && err_p < 0.3);
}

#[test]
fn l2_lossy_bore_zwikker_kosten_dispersion_and_levine_schwinger_radiation() {
    // 1. Verify Kd=5 diffusive operator vs exact analytical Zwikker-Kosten across 50 Hz .. 10 kHz.
    let r = 0.00745_f64; // Bb clarinet bore radius
    let area = PI * r * r;
    let kv = (2.0 * RHO_AIR / (r * area)) * NU_AIR.sqrt();
    let kt = (2.0 * area / (r * RHO_AIR * C_AIR * C_AIR))
        * ((GAMMA_AIR - 1.0) / SQRT_PRANDTL)
        * NU_AIR.sqrt();

    let mut max_cents = 0.0_f64;
    let mut max_alpha_rel = 0.0_f64;
    for i in 0..200 {
        let f = 50.0 * (200.0_f64).powf(i as f64 / 199.0); // 50 Hz .. 10 kHz log grid
        let w = TAU * f;
        let sq_re = (0.5 * w).sqrt();
        let sq_im = sq_re;
        let (d_re, d_im) = LossyBore1D::diffusive_sqrt_jw(w);

        let gamma_exact = complex_sqrt(complex_mul(
            (kv * sq_re, w * (RHO_AIR / area) + kv * sq_im),
            (
                kt * sq_re,
                w * (area / (RHO_AIR * C_AIR * C_AIR)) + kt * sq_im,
            ),
        ));
        let gamma_diff = complex_sqrt(complex_mul(
            (kv * d_re, w * (RHO_AIR / area) + kv * d_im),
            (
                kt * d_re,
                w * (area / (RHO_AIR * C_AIR * C_AIR)) + kt * d_im,
            ),
        ));
        let c_exact = w / gamma_exact.1;
        let c_diff = w / gamma_diff.1;
        max_cents = max_cents.max(1200.0 * (c_diff / c_exact).log2().abs());
        max_alpha_rel = max_alpha_rel.max((gamma_diff.0 - gamma_exact.0).abs() / gamma_exact.0);
    }

    // 2. Levine-Schwinger open-pipe end correction Delta L = 0.6133 * a & (ka)^2 radiation resistance.
    let rad_a = 0.022_f64; // wider pipe so 0.6133*a = 13.5 mm end correction is cleanly resolved!
    let rad = LevineSchwingerPort::unflanged(rad_a);
    let z_re = |f: f64| {
        let wl = TAU * f * rad.l_rad;
        (rad.r_rad * wl * wl) / (rad.r_rad * rad.r_rad + wl * wl)
    };
    let ka_slope = (z_re(400.0) / z_re(200.0)).log2(); // low ka: Re(Z_R) ~ (ka)^2 => slope ~ 2.0!

    // Time-domain closed-open quarter-wave pipe resonance with Levine-Schwinger end correction:
    // f_1 = c_0 / (4 * (L + 0.6133 * a))
    let sr = 96_000.0;
    let dt = 1.0 / sr;
    let length_m = 0.50;
    let radii = vec![rad_a; 101]; // dx = 5.0 mm >= 1.08 * c * dt (3.86 mm) -> exact geometry preserved!
    let mut bore = LossyBore1D::new(length_m, &radii, vec![], sr).unwrap();
    bore.set_lossless_audit(true);
    let f1_analytic = C_AIR / (4.0 * (length_m + 0.6133 * rad_a));
    let f1_no_corr = C_AIR / (4.0 * length_m);
    let mut trace = Vec::with_capacity(32_000);
    for n in 0..32_000 {
        let u_in = if n < 4 { 1e-4 } else { 0.0 };
        let (p0, _) = bore.step_port(u_in, dt);
        trace.push(p0);
    }
    let pk = refine_spectral_peak(&trace, sr, f1_analytic - 15.0, f1_no_corr + 10.0);
    let end_corr_cents = 1200.0 * (pk / f1_analytic).log2().abs();
    println!(
        "[L2 LossyBore1D] Zwikker-Kosten [50Hz..10kHz]: max_disp={max_cents:.4}c (<0.5c), max_alpha_err={:.2}%; Levine-Schwinger (ka)^2 slope={ka_slope:.3}, pipe f1={pk:.2}Hz vs analytic={f1_analytic:.2}Hz (no-corr={f1_no_corr:.2}Hz, err={end_corr_cents:.2}c)",
        max_alpha_rel * 100.0
    );
    assert!(max_cents < 0.5);
    assert!(max_alpha_rel < 0.03);
    assert!((ka_slope - 2.0).abs() < 0.05);
    assert!(end_corr_cents < 12.0 && (pk - f1_analytic).abs() < (pk - f1_no_corr).abs());
}

#[test]
fn l2_nonlinear_euler_horn_fubini_bessel_second_harmonic_steepening() {
    // Pre-shock inviscid Fubini-Bessel weak-shock law in a uniform tube:
    // p_2(x) / p_1(x) ~= beta * omega * p_1 * x / (2 * rho_0 * c_0^3), beta = (gamma + 1) / 2 = 1.2.
    let sr = 96_000.0;
    let dt = 1.0 / sr;
    let f0 = 350.0;
    let omega = TAU * f0;
    let period = 1.0 / f0;
    let r = 0.007;
    let area = PI * r * r;
    let n_cells = 360;
    let length_m = 2.70; // dx = 7.5 mm > 1.5*c*dt (5.36 mm) -> exact dx preserved; bell return > 13 ms
    let make_valves = || {
        [
            PistonValveJunction::new(40, 8, area),
            PistonValveJunction::new(60, 8, area),
            PistonValveJunction::new(80, 8, area),
        ]
    };

    let measure_ratio = |p0_pa: f64, lossless: bool| -> (f64, f64, f64) {
        let mut horn =
            NonlinearEulerHorn1D::new(length_m, &vec![r; n_cells], make_valves(), sr).unwrap();
        horn.set_lossless_audit(lossless);
        let probe_cell = 96; // x = 0.72 m; arrival ~2.1 ms, bell echo ~13.6 ms
        let x_m = probe_cell as f64 * horn.dx;
        let u_amp = p0_pa * area / (RHO_AIR * C_AIR);
        let mut probe_p = Vec::with_capacity(1_400);
        for n in 0..1_400 {
            let t = n as f64 * dt;
            // Smooth 1-period raised-cosine ramp eliminates start-up wavefront DFT leakage.
            let env = if t < period {
                0.5 * (1.0 - (PI * t / period).cos())
            } else {
                1.0
            };
            let u_in = env * u_amp * (omega * t).sin();
            horn.step_horn(u_in, dt);
            probe_p.push(NonlinearEulerHorn1D::isentropic_pressure(
                horn.rho[probe_cell],
            ));
        }
        // Sample clean steady traveling wave after ramp passes probe (~5.5 ms) and well before bell echo (~13.6 ms).
        let start = ((x_m / C_AIR + 1.5 * period) * sr) as usize;
        let win_len = (period * sr).round() as usize;
        let slice = &probe_p[start..start + win_len];
        let harm = |h: usize| -> f64 {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &s) in slice.iter().enumerate() {
                let ph = TAU * (h as f64) * i as f64 / win_len as f64;
                re += s * ph.cos();
                im -= s * ph.sin();
            }
            (2.0 / win_len as f64) * re.hypot(im)
        };
        let p1 = harm(1);
        let p2 = harm(2);
        let beta = 0.5 * (GAMMA_AIR + 1.0);
        let fubini = (beta * omega * p1 * x_m) / (2.0 * RHO_AIR * C_AIR.powi(3));
        (p2 / p1.max(1e-12), fubini, p1)
    };

    let (r_lo, fub_lo, _) = measure_ratio(600.0, true);
    let (r_hi, fub_hi, p1_inv) = measure_ratio(1_200.0, true);
    let (r_visc, _, p1_visc) = measure_ratio(1_200.0, false);
    let amp_scaling = r_hi / r_lo.max(1e-12);
    println!(
        "[L2 Fubini-Bessel] inviscid p0=600Pa: num={r_lo:.5} vs Fubini={fub_lo:.5}; p0=1200Pa: num={r_hi:.5} vs Fubini={fub_hi:.5}; 2x scaling={amp_scaling:.3}; viscothermal p1={p1_visc:.1}Pa < inviscid {p1_inv:.1}Pa (r2={r_visc:.5})"
    );
    // Exact linear proportionality p2/p1 ~ p0 (2x amplitude -> ~2x ratio) & agreement with Fubini-Bessel!
    assert!((amp_scaling - 2.0).abs() < 0.15);
    assert!(r_hi > fub_hi * 0.70 && r_hi < fub_hi * 1.35);
    assert!(p1_visc < p1_inv && r_visc > 0.0);
}

#[test]
fn l2_mallet_hertz_contact_duration_scaling_and_hunt_crossley_restitution() {
    // Landau-Lifshitz exact Hertz contact duration for m * d'' = -K * d^p:
    // T_c(v_0) ~ v_0^(-(p - 1)/(p + 1)); for p=1.5 => exponent = -0.20, for p=2.5 => exponent = -3/7 = -0.4286.
    let sr = 192_000.0;
    let dt = 1.0 / sr;
    let measure_contact = |p_exp: f64, v0: f64, eta: f64| -> (f64, f64) {
        // Effectively rigid target (huge modal mass 1e6 kg).
        let mut wall = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![100.0],
                sigma_s_inv: vec![0.0],
                inv_mass: vec![1e-6],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        wall.set_lossless_audit(true);
        let acc = ModalAccess::from_shapes(&[1.0], &wall);
        let mut mallet = MalletContactSav::new(0.025, 2.0e7, p_exp, eta);
        if eta == 0.0 {
            mallet.lossless_audit = true;
        }
        mallet.strike(0.0, v0);
        let mut contact_steps = 0_usize;
        let mut seen_contact = false;
        for _ in 0..8_000 {
            let f = mallet.step_contact_modal(&mut wall, &acc, dt);
            if f > 1e-6 {
                seen_contact = true;
                contact_steps += 1;
            } else if seen_contact {
                break;
            }
        }
        let tc = contact_steps as f64 * dt;
        let restitution = (-mallet.vel_m_s) / v0;
        (tc, restitution)
    };

    let (tc_15_a, e0) = measure_contact(1.5, 0.5, 0.0);
    let (tc_15_b, _) = measure_contact(1.5, 4.0, 0.0);
    let slope_15 = (tc_15_b / tc_15_a).ln() / (4.0_f64 / 0.5).ln();

    let (tc_25_a, _) = measure_contact(2.5, 0.5, 0.0);
    let (tc_25_b, _) = measure_contact(2.5, 4.0, 0.0);
    let slope_25 = (tc_25_b / tc_25_a).ln() / (4.0_f64 / 0.5).ln();

    // Hunt-Crossley restitution monotonicity: e(eta=0) > e(0.15) > e(0.4) > e(0.9)
    let (_, e1) = measure_contact(2.0, 2.0, 0.15);
    let (_, e2) = measure_contact(2.0, 2.0, 0.40);
    let (_, e3) = measure_contact(2.0, 2.0, 0.90);
    println!(
        "[L2 Mallet Hertz/HC] p=1.5 slope={slope_15:.4} (exact -0.2000), p=2.5 slope={slope_25:.4} (exact -0.4286); restitution e=[{e0:.4}, {e1:.4}, {e2:.4}, {e3:.4}]"
    );
    assert!((slope_15 - (-0.20)).abs() < 0.02);
    assert!((slope_25 - (-3.0 / 7.0)).abs() < 0.03);
    assert!((e0 - 1.0).abs() < 0.01);
    assert!(e0 > e1 && e1 > e2 && e2 > e3 && e3 > 0.0);
}

#[test]
fn l2_elasto_plastic_bow_helmholtz_period_and_schelleng_window() {
    let sr = 96_000.0;
    let dt = 1.0 / sr;
    let f0 = 130.812_78_f64; // C3 cello string, T = 2L/c = 1/f0
    let beta = 1.0 / 9.0; // classic cello bow-bridge ratio

    let sim_bow = |bow_force: f64| -> (Vec<f64>, f64, f64) {
        let n = 20;
        let freqs: Vec<f64> = (1..=n).map(|k| f0 * k as f64).collect();
        let sigmas: Vec<f64> = (1..=n).map(|k| 1.2 + 0.04 * (k * k) as f64).collect();
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![800.0; n], // realistic cello C3 string: m_k = 1.25 g -> Z_0 ~= 0.65 N*s/m
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        let accesses: Vec<ModalAccess> = (0..3)
            .map(|j| {
                let x = beta + 0.004 * (j as f64 - 1.0);
                let shapes: Vec<f64> = (1..=n).map(|k| (PI * k as f64 * x).sin()).collect();
                ModalAccess::from_shapes(&shapes, &bank)
            })
            .collect();
        let mut bow = ElastoPlasticBowRibbon::new(3);
        bow.bow_force_n = bow_force;
        bow.bow_vel_m_s = 0.20;
        bow.refinement_iters = 1;

        let mut bridge_vel = Vec::with_capacity(24_000);
        let mut stick_sum = 0.0;
        let mut max_res = 0.0_f64;
        for step in 0..24_000 {
            let e0 = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
            let p = bow.step_with_modal(&mut bank, &accesses, dt);
            let e1 = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
            let res = ((e1 - e0) + p.bristle_dissipated_j + p.modal_dissipated_j
                - p.external_work_j)
                .abs();
            let scale = e1.max(e0).max(p.external_work_j.abs()).max(1e-6);
            max_res = max_res.max(res / scale);
            if step >= 12_000 {
                stick_sum += p.stick_fraction;
            }
            let bv: f64 = (0..n).map(|k| bank.p[k] / (k as f64 + 1.0)).sum();
            bridge_vel.push(bv);
        }
        (bridge_vel, stick_sum / 12_000.0, max_res)
    };

    let (sig_low, _, res_low) = sim_bow(0.02); // below Schelleng F_min
    let (sig_nom, stick_nom, res_nom) = sim_bow(1.00); // inside Schelleng Helmholtz window
    let (_, stick_hi, res_hi) = sim_bow(15.0); // above Schelleng F_max (choked stiction)

    let rms = |s: &[f64]| (s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64).sqrt();
    let rms_low = rms(&sig_low[12_000..]);
    let rms_nom = rms(&sig_nom[12_000..]);
    let pk_f = refine_spectral_peak(&sig_nom[12_000..], sr, f0 - 6.0, f0 + 6.0);
    let pitch_err_cents = 1200.0 * (pk_f / f0).log2().abs();
    println!(
        "[L2 Bow Helmholtz/Schelleng] f0={f0:.2}Hz measured={pk_f:.2}Hz (err={pitch_err_cents:.2}c); rms(F=0.02)={rms_low:.4} < rms(F=1.0)={rms_nom:.4}; stick(nom)={stick_nom:.3}, stick(choke=15N)={stick_hi:.3}; max_res={:.2e}",
        res_low.max(res_nom).max(res_hi)
    );
    assert!(res_low <= 1e-11 && res_nom <= 1e-11 && res_hi <= 1e-11);
    assert!(rms_nom > rms_low * 3.0);
    assert!(stick_nom > 0.20 && stick_nom < 0.96);
    assert!(stick_hi > stick_nom + 0.05 || stick_hi > 0.90);
    assert!(pitch_err_cents < 15.0);
}

#[test]
fn l2_unitary_fdn_parseval_norm_and_analytical_schroeder_rt60() {
    // 1. Exact orthogonality ||S^T S - I||_F < 1e-14 for all 3 unitary mixers.
    for mixer in [
        FdnMixerKind::Fwht64,
        FdnMixerKind::Fwht16,
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: FRAC_PI_4.cos(),
            couple_sin: FRAC_PI_4.sin(),
        },
    ] {
        let ch = mixer.channels();
        let mut cols = vec![vec![0.0_f64; ch]; ch];
        for (c, col) in cols.iter_mut().enumerate() {
            col[c] = 1.0;
            apply_unitary_mixer(mixer, col);
        }
        let mut err_sq = 0.0_f64;
        for a in 0..ch {
            for b in 0..ch {
                let dot: f64 = cols[a].iter().zip(&cols[b]).map(|(x, y)| x * y).sum();
                let target = if a == b { 1.0 } else { 0.0 };
                err_sq += (dot - target).powi(2);
            }
        }
        assert!(
            err_sq.sqrt() < 1e-14,
            "{mixer:?} orthogonality error {}",
            err_sq.sqrt()
        );
    }

    // 2. Exact analytical Schroeder RT60 decay slope (-60 dB / RT60).
    let sr = 48_000.0;
    let target_rt60 = 0.40_f64;
    let delays: Vec<f64> = (0..16).map(|c| 0.0023 + 0.00043 * c as f64).collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &[target_rt60; 16],
        0.0,
        sr,
        sr,
    )
    .unwrap();
    let mut drive = [0.0_f64; 16];
    drive[0] = 1.0;
    let total_samples = (0.36 * sr) as usize;
    let mut energies = Vec::with_capacity(total_samples);
    for n in 0..total_samples {
        let (l, r) = if n == 0 {
            fdn.step_with_drive(&drive)
        } else {
            fdn.step_free()
        };
        energies.push(l * l + r * r);
    }
    // Backward Schroeder integration E_sch(t) = sum_{k>=t} h^2[k]
    let mut sch = energies;
    for i in (0..sch.len() - 1).rev() {
        sch[i] += sch[i + 1];
    }
    // Linear regression of 10*log10(E_sch(t)) over [0.02s, 0.22s] (before truncation tail).
    let i0 = (0.02 * sr) as usize;
    let i1 = (0.22 * sr) as usize;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    let count = (i1 - i0) as f64;
    for (idx, &val) in sch[i0..i1].iter().enumerate() {
        let t = (i0 + idx) as f64 / sr;
        let db = 10.0 * val.max(1e-30).log10();
        sx += t;
        sy += db;
        sxx += t * t;
        sxy += t * db;
    }
    let measured_slope = (count * sxy - sx * sy) / (count * sxx - sx * sx);
    let exact_slope = -60.0 / target_rt60;
    // Note: finite truncation at 0.36s (~-54 dB) makes Schroeder curve slightly steeper near end;
    // check stored FDN Hamiltonian decay slope too (zero truncation bias!).
    let mut fdn2 = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &[target_rt60; 16],
        0.0,
        sr,
        sr,
    )
    .unwrap();
    fdn2.step_with_drive(&drive);
    for _ in 0..1_000 {
        fdn2.step_free();
    }
    let e_a = fdn2.hamiltonian_energy_j();
    let span = 9_600_usize; // 0.20 s
    for _ in 0..span {
        fdn2.step_free();
    }
    let e_b = fdn2.hamiltonian_energy_j();
    let exact_energy_slope = 10.0 * (e_b / e_a).log10() / (span as f64 / sr);
    println!(
        "[L2 UnitaryFdnBank RT60] exact={exact_slope:.2} dB/s, energy_slope={exact_energy_slope:.2} dB/s, schroeder_slope={measured_slope:.2} dB/s"
    );
    assert!((exact_energy_slope - exact_slope).abs() < 0.5);
    assert!((measured_slope - exact_slope).abs() < 4.0);
}

// ============================================================================
// Analytical Helper Utilities (DFT Peak Refinement & Complex Arithmetic)
// ============================================================================

fn dft_power(sig: &[f64], sr: f64, freq: f64) -> f64 {
    let n = sig.len();
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    let step = TAU * freq / sr;
    let w_step = TAU / n as f64;
    for (i, &s) in sig.iter().enumerate() {
        let win = 0.5 - 0.5 * (w_step * i as f64).cos();
        let ph = step * i as f64;
        re += s * win * ph.cos();
        im -= s * win * ph.sin();
    }
    re * re + im * im
}

fn refine_spectral_peak(sig: &[f64], sr: f64, f_lo: f64, f_hi: f64) -> f64 {
    let grid = 40;
    let mut best_f = f_lo;
    let mut best_p = -1.0_f64;
    for i in 0..=grid {
        let f = f_lo + (f_hi - f_lo) * (i as f64 / grid as f64);
        let p = dft_power(sig, sr, f);
        if p > best_p {
            best_p = p;
            best_f = f;
        }
    }
    let span = (f_hi - f_lo) / grid as f64;
    let (mut lo, mut hi) = ((best_f - span).max(f_lo), (best_f + span).min(f_hi));
    for _ in 0..24 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if dft_power(sig, sr, m1) > dft_power(sig, sr, m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    0.5 * (lo + hi)
}

#[inline]
fn complex_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn complex_sqrt(z: (f64, f64)) -> (f64, f64) {
    let r = z.0.hypot(z.1);
    let re = (0.5 * (r + z.0)).max(0.0).sqrt();
    let im = (0.5 * (r - z.0)).max(0.0).sqrt() * if z.1 < 0.0 { -1.0 } else { 1.0 };
    (re, im)
}
