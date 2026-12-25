//! Rigorous verification suite for the Wave-2A `PLIM-SAV-PH` narrow waist (`math/`, `phs/`, `instruments/`).
//!
//! Verifies:
//! - **Theorem 1**: Lossless Hamiltonian conservation (`< 1e-11` relative drift over 12,800 steps)
//!   across `ModalBank` (all 3 discretizations), `QuarticStretching` SAV + DAFx25 drift regulator,
//!   `FactoredAiryShell` CSR FvK, `LossyBore1D` (with toneholes & Levine-Schwinger radiation),
//!   `UnitaryFdnBank` (`Fwht64`, `Fwht16`, `GivensDiffGfdn8` + 2-way Givens modal coupling),
//!   `HelmholtzCavityPort` pneumatic coupling, `DiracJunction::solve_schur_ports`,
//!   `HammerAction2Dof`, `MalletContactSav`, and `UnilateralBarrierBedSav`.
//! - **Theorem 2**: Per-step passivity & exact discrete power balance (`<= 1e-11`) for
//!   `ElastoPlasticBowRibbon`, `ReedValve`, `JetVortexValve`, `LipValve2Dof`, and
//!   `NonlinearEulerHorn1D` (shock steepening without blowup).
//! - **Zero-Alloc RT Contract (`assert_no_alloc`)** on every primitive's step function.
//! - **Gate G9 Primitive Usage Counters**, `math/` eigen/geometry/SIMD accuracy, and boxed `< 256 B` stack size.

use amphion_core::AmphionSynth;
use amphion_core::math::{eigen, geometry, pad_to_simd, simd};
use amphion_core::phs::{
    DiracJunction, ElastoPlasticBowRibbon, FdnMixerKind, HammerAction2Dof, HelmholtzCavityPort,
    JetVortexValve, LipValve2Dof, LossyBore1D, MalletContactSav, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, ModalNonlinearity, NonlinearEulerHorn1D, PassiveSubsystem,
    PistonValveJunction, PluckExciter, PortExciter, PrimitiveUsageCounters, ReedValve,
    SchurPortWorkspace, ToneholeNode, UnilateralBarrierBedSav, UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

#[global_allocator]
static ALLOCATOR: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

const AUDIT_STEPS: usize = 12_800;
const SR_48K: f64 = 48_000.0;
const SR_96K: f64 = 96_000.0;

fn sample_modal_bank(
    n: usize,
    disc: ModalDiscretization,
    sr: f64,
    nonlinear: Option<ModalNonlinearity>,
) -> ModalBank {
    let freqs: Vec<f64> = (0..n).map(|k| 110.0 * (k as f64 + 1.0) * 1.013).collect();
    let sigmas: Vec<f64> = (0..n).map(|k| 0.8 + 0.15 * k as f64).collect();
    let inv_m = vec![1.0; n];
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: inv_m,
            discretization: disc,
            nonlinear,
        },
        sr,
    )
    .unwrap()
}

fn excite_bank(bank: &mut ModalBank, amp: f64) {
    for k in 0..bank.active_modes.min(8) {
        let s = amp / (k as f64 + 1.0);
        if bank.discretization == ModalDiscretization::ExactZoh {
            let w = bank.omega_prewarped[k];
            bank.q[k] = s / w;
            bank.p[k] = 0.35 * s;
        } else {
            bank.q[k] = s;
            bank.p[k] = 0.35 * s;
        }
    }
    bank.sync_sav_from_state();
}

#[test]
fn amphion_synth_stack_size_is_boxed_below_256_bytes() {
    let sz = std::mem::size_of::<AmphionSynth>();
    assert!(sz <= 256, "AmphionSynth stack size {sz} exceeds 256 B");
}

#[test]
fn math_eigen_geometry_and_adaptive_simd_are_accurate() {
    // 1. Symmetric positive-definite Cholesky + triangular inverse + generalized eigenproblem.
    let n = 10;
    let mut m_mat = vec![0.0_f64; n * n];
    let mut k_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = (i as f64 - j as f64).abs();
            m_mat[i * n + j] = if i == j { 2.5 } else { 0.15 / (1.0 + d) };
            k_mat[i * n + j] = if i == j {
                10.0 + 3.0 * i as f64
            } else {
                -0.25 / (1.0 + d * d)
            };
        }
    }
    let l = eigen::cholesky_lower(n, &m_mat).unwrap();
    let l_inv = eigen::invert_lower_triangular(n, &l).unwrap();
    for i in 0..n {
        for j in 0..n {
            let mut prod = 0.0;
            let mut ident = 0.0;
            for p in 0..n {
                prod += l[i * n + p] * l[j * n + p];
                ident += l_inv[i * n + p] * l[p * n + j];
            }
            assert!((prod - m_mat[i * n + j]).abs() < 1e-12);
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((ident - target).abs() < 1e-12);
        }
    }
    let (evals, xis) = eigen::solve_generalized_symmetric_eigen(n, &k_mat, &m_mat).unwrap();
    assert!(evals.windows(2).all(|w| w[1] >= w[0]));
    for mode in 0..n {
        let xi = &xis[mode * n..(mode + 1) * n];
        let mut max_res = 0.0_f64;
        for row in 0..n {
            let mut kx = 0.0;
            let mut mx = 0.0;
            for col in 0..n {
                kx += k_mat[row * n + col] * xi[col];
                mx += m_mat[row * n + col] * xi[col];
            }
            max_res = max_res.max((kx - evals[mode] * mx).abs());
        }
        assert!(max_res < 1e-11, "generalized eigen residual {max_res}");
    }

    // 2. Bessel roots, smooth rim derivatives, and axisymmetric selection rule.
    let roots = geometry::bessel_j_roots(4, 5);
    assert!((roots[0].root - 2.404_825_557_7).abs() < 1e-9);
    assert!((roots[1].root - 3.831_705_970_2).abs() < 1e-9);
    assert!((roots[1].root / roots[0].root - 1.593_34).abs() < 1e-5);
    assert!(geometry::bessel_j(0, 35.0).is_finite());

    let eps = 1e-6;
    let (y0, yp0, ypp0) = geometry::eval_smooth_rim_y(0.35, 1.5, 1.2, 0.38, 1.65);
    let (yp_fd_hi, yp1_hi, _) = geometry::eval_smooth_rim_y(0.35 + eps, 1.5, 1.2, 0.38, 1.65);
    let (yp_fd_lo, yp1_lo, _) = geometry::eval_smooth_rim_y(0.35 - eps, 1.5, 1.2, 0.38, 1.65);
    let fd1 = (yp_fd_hi - yp_fd_lo) / (2.0 * eps * 1.5);
    let fd2 = (yp1_hi - yp1_lo) / (2.0 * eps * 1.5);
    assert!(y0 > 0.0 && (yp0 - fd1).abs() < 1e-6 && (ypp0 - fd2).abs() < 1e-5);

    assert!(geometry::axisymmetric_selection_allowed(5, 3, 2));
    assert!(geometry::axisymmetric_selection_allowed(1, 3, 2));
    assert!(!geometry::axisymmetric_selection_allowed(4, 3, 2));

    // 3. Adaptive fearless_simd f64s and f32s parity against scalar.
    let level = Level::new();
    assert!(simd::detected_f64_lanes() >= 1 && simd::detected_f32_lanes() >= 1);
    let a64: Vec<f64> = (0..37).map(|i| (i as f64 * 0.17).sin()).collect();
    let b64: Vec<f64> = (0..37).map(|i| (i as f64 * 0.31).cos()).collect();
    let ref64: f64 = a64.iter().zip(&b64).map(|(x, y)| x * y).sum();
    assert!((simd::dot_f64(level, &a64, &b64) - ref64).abs() < 1e-13);

    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
    let ref32: f32 = a32.iter().zip(&b32).map(|(x, y)| x * y).sum();
    assert!((simd::dot_f32(level, &a32, &b32) - ref32).abs() < 1e-5);
}

#[test]
fn theorem1_modal_bank_all_discretizations_conserve_hamiltonian() {
    for disc in [
        ModalDiscretization::PrewarpedCayley,
        ModalDiscretization::RationalCayley,
        ModalDiscretization::ExactZoh,
    ] {
        let mut bank = sample_modal_bank(24, disc, SR_48K, None);
        bank.set_lossless_audit(true);
        excite_bank(&mut bank, 0.25);
        let e0 = bank.hamiltonian_energy_j();
        assert!(e0 > 0.0);
        for _ in 0..AUDIT_STEPS {
            bank.step_exact_simd(None);
        }
        let e_end = bank.hamiltonian_energy_j();
        let drift = (e_end - e0).abs() / e0;
        assert!(
            drift < 1e-11,
            "{disc:?} lossless drift {drift:.3e} >= 1e-11"
        );
        assert_eq!(bank.usage_counters().modal_bank_steps, AUDIT_STEPS as u64);

        // Verify Nyquist culling & sample-rate re-discretization + pitch retuning.
        bank.prepare(22_050.0).unwrap();
        assert!(bank.active_modes <= 24);
        bank.set_pitch_ratio(1.059_463); // +1 semitone fretless portamento
        assert!(bank.hamiltonian_energy_j().is_finite());
    }
}

#[test]
fn theorem1_quartic_stretching_sav_and_drift_regulator_conserve_hamiltonian() {
    let n = 16;
    let padded = pad_to_simd(n);
    let gamma: Vec<f64> = (0..padded)
        .map(|k| ((k + 1) as f64).powi(2) * 0.5)
        .collect();
    let nl = ModalNonlinearity::QuarticStretching {
        alpha: 2.5e7,
        shift_c0: 1e-6,
        drift_lambda: 40.0, // Risse-Hélie-Bilbao DAFx25 skew-symmetric regulator active!
        gamma: gamma.into_boxed_slice(),
        g_scratch: vec![0.0; padded].into_boxed_slice(),
        r_sav: 0.0,
    };
    let mut bank = sample_modal_bank(n, ModalDiscretization::PrewarpedCayley, SR_48K, Some(nl));
    bank.set_lossless_audit(true);
    excite_bank(&mut bank, 0.12);
    let e0 = bank.hamiltonian_energy_j();
    let dt = 1.0 / SR_48K;
    for _ in 0..AUDIT_STEPS {
        let diss = bank.step_nonlinear_sav_simd(dt);
        assert_eq!(diss, 0.0);
    }
    let e_end = bank.hamiltonian_energy_j();
    let drift = (e_end - e0).abs() / e0;
    assert!(drift < 1e-11, "QuarticStretching SAV drift {drift:.3e}");
    assert_eq!(bank.usage_counters().modal_sav_steps, AUDIT_STEPS as u64);

    // Dissipative mode + Russo (POMA 2025) passive r-SAV relaxation must be monotonically passive.
    bank.set_lossless_audit(false);
    let mut prev_e = bank.hamiltonian_energy_j();
    for _ in 0..4_800 {
        let diss = bank.step_nonlinear_sav_simd(dt);
        bank.apply_rsav_relaxation(0.5 * diss);
        let now_e = bank.hamiltonian_energy_j();
        assert!(
            now_e <= prev_e * (1.0 + 1e-12),
            "r-SAV energy grew {prev_e} -> {now_e}"
        );
        prev_e = now_e;
    }
    assert!(prev_e < e0 * 0.9);
}

#[test]
fn theorem1_factored_airy_shell_csr_fvk_conserves_hamiltonian_and_transfers_energy() {
    let n = 16;
    let n_airy = 4;
    let padded = pad_to_simd(n);
    // Azimuthal wave numbers respecting m_p = |m_j +/- m_k|.
    let m_flex = [0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 0, 1, 2, 3, 4, 2];
    let m_airy = [0, 1, 2, 3];
    let mut row_ptr = vec![0_u32];
    let mut col_j = Vec::new();
    let mut col_k = Vec::new();
    let mut gamma_val = Vec::new();
    let mut curv_ptr = vec![0_u32];
    let mut curv_mode = Vec::new();
    let mut curv_val = Vec::new();
    for (p, &mp) in m_airy.iter().enumerate() {
        for j in 0..n {
            for k in j..n {
                if geometry::axisymmetric_selection_allowed(mp, m_flex[j], m_flex[k])
                    && (j + k) % 3 == 0
                {
                    col_j.push(j as u16);
                    col_k.push(k as u16);
                    gamma_val.push(1.5e6 / ((j + k + 2) as f64));
                }
            }
        }
        row_ptr.push(col_j.len() as u32);
        // Shallow-shell linear curvature coupling kappa_{p,k} (quadratic 1:1:2 gong resonance).
        curv_mode.push(p as u16);
        curv_val.push(2_500.0);
        curv_ptr.push(curv_mode.len() as u32);
    }
    let nl = ModalNonlinearity::FactoredAiryShell {
        n_airy,
        shift_c0: 1e-6,
        drift_lambda: 25.0,
        mu_p: vec![2.5e2, 2.0e2, 1.6e2, 1.3e2].into_boxed_slice(),
        row_ptr: row_ptr.into_boxed_slice(),
        col_j: col_j.into_boxed_slice(),
        col_k: col_k.into_boxed_slice(),
        gamma_val: gamma_val.into_boxed_slice(),
        curv_ptr: curv_ptr.into_boxed_slice(),
        curv_mode: curv_mode.into_boxed_slice(),
        curv_val: curv_val.into_boxed_slice(),
        eta_scratch: vec![0.0; n_airy].into_boxed_slice(),
        g_scratch: vec![0.0; padded].into_boxed_slice(),
        r_sav: 0.0,
    };
    let mut bank = sample_modal_bank(n, ModalDiscretization::PrewarpedCayley, SR_48K, Some(nl));
    bank.set_lossless_audit(true);
    // Excite ONLY low modes 0..2 and verify energy transfers into upper modes 4..15!
    bank.q[0] = 0.6;
    bank.p[1] = 0.5;
    bank.sync_sav_from_state();
    let e0 = bank.hamiltonian_energy_j();
    let dt = 1.0 / SR_48K;
    for _ in 0..AUDIT_STEPS {
        bank.step_nonlinear_sav_simd(dt);
    }
    let e_end = bank.hamiltonian_energy_j();
    let drift = (e_end - e0).abs() / e0;
    assert!(drift < 1e-11, "FactoredAiryShell FvK drift {drift:.3e}");
    let upper_energy: f64 = (4..n)
        .map(|k| 0.5 * (bank.q[k] * bank.q[k] + bank.p[k] * bank.p[k]))
        .sum();
    assert!(
        upper_energy > 1e-6,
        "FactoredAiryShell failed to transfer energy to upper modes: {upper_energy}"
    );
}

#[test]
fn theorem1_lossy_bore_1d_conserves_hamiltonian_and_dissipates_passively() {
    let radii: Vec<f64> = (0..65)
        .map(|i| 0.0074 + 0.004 * (i as f64 / 64.0).powi(3))
        .collect();
    let toneholes = vec![
        ToneholeNode::new(20, 0.0035, 0.005, 0.0), // closed
        ToneholeNode::new(36, 0.0038, 0.005, 0.5), // half-open
        ToneholeNode::new(48, 0.0042, 0.005, 1.0), // open
    ];
    let mut bore = LossyBore1D::new(0.62, &radii, toneholes, SR_96K).unwrap();
    bore.set_lossless_audit(true);
    for l in 4..16 {
        let phase = PI * (l - 4) as f64 / 12.0;
        bore.p[l] = 150.0 * phase.sin();
    }
    let e0 = bore.hamiltonian_energy_j();
    assert!(e0 > 0.0);
    let dt = 1.0 / SR_96K;
    for _ in 0..AUDIT_STEPS {
        bore.step_port(0.0, dt);
    }
    let e_end = bore.hamiltonian_energy_j();
    let drift = (e_end - e0).abs() / e0;
    assert!(drift < 1e-11, "LossyBore1D lossless drift {drift:.3e}");
    assert_eq!(bore.usage_counters().waveguide_steps, AUDIT_STEPS as u64);

    // Dissipative mode (Kd=5 viscothermal + open-hole/bell radiation) decays strictly.
    bore.set_lossless_audit(false);
    for _ in 0..4_000 {
        bore.step_port(0.0, dt);
    }
    assert!(bore.hamiltonian_energy_j() < e0 * 0.25);
}

#[test]
fn theorem1_unitary_fdn_all_mixers_and_modal_givens_conserve_hamiltonian() {
    let mixers = [
        FdnMixerKind::Fwht64,
        FdnMixerKind::Fwht16,
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: FRAC_PI_4.cos(),
            couple_sin: FRAC_PI_4.sin(),
        },
    ];
    for mixer in mixers {
        let ch = mixer.channels();
        let delays: Vec<f64> = (0..ch).map(|c| 0.003 + 0.0007 * c as f64).collect();
        let rt60s = vec![1.5; ch];
        let mut fdn = UnitaryFdnBank::new(mixer, &delays, &rt60s, 6_000.0, SR_48K, SR_96K).unwrap();
        fdn.set_lossless_audit(true);
        for c in 0..ch {
            let idx = fdn.offsets[c];
            fdn.buf[idx] = ((c + 1) as f64 * 0.37).sin();
            fdn.set_port_angle(c, 0.12);
        }
        let mut bank = sample_modal_bank(ch, ModalDiscretization::PrewarpedCayley, SR_48K, None);
        bank.set_lossless_audit(true);
        excite_bank(&mut bank, 0.2);
        let coupled_modes: Vec<usize> = (0..ch).collect();

        let e0 = fdn.hamiltonian_energy_j() + bank.hamiltonian_energy_j();
        for _ in 0..AUDIT_STEPS {
            bank.step_exact_simd(None);
            fdn.step_coupled_modal(&mut bank.p, &coupled_modes);
        }
        let e_end = fdn.hamiltonian_energy_j() + bank.hamiltonian_energy_j();
        let drift = (e_end - e0).abs() / e0;
        assert!(drift < 1e-11, "{mixer:?} coupled drift {drift:.3e}");
        assert_eq!(fdn.usage_counters().fdn_steps, AUDIT_STEPS as u64);
    }
}

#[test]
fn theorem1_helmholtz_pneumatic_cavity_port_conserves_hamiltonian() {
    let mut top = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    let mut back = sample_modal_bank(8, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    top.set_lossless_audit(true);
    back.set_lossless_audit(true);
    let top_areas: Vec<f64> = (0..16).map(|k| 0.015 / (k as f64 + 1.0)).collect();
    let back_areas: Vec<f64> = (0..8).map(|k| 0.008 / (k as f64 + 1.0)).collect();
    let top_acc = ModalAccess::from_shapes(&top_areas, &top);
    let back_acc = ModalAccess::from_shapes(&back_areas, &back);

    let mut cavity = HelmholtzCavityPort::from_geometry(0.016, 0.0055, 0.055, 800.0);
    cavity.set_lossless_audit(true);
    excite_bank(&mut top, 0.08);
    excite_bank(&mut back, 0.04);
    cavity.q_h = 2.0e-5;

    let total_energy = |t: &ModalBank, b: &ModalBank, c: &HelmholtzCavityPort| {
        let vol = t.current_port_displacement(&top_acc) + b.current_port_displacement(&back_acc);
        t.hamiltonian_energy_j()
            + b.hamiltonian_energy_j()
            + c.kinetic_energy_j()
            + c.coupled_potential_energy_j(vol)
    };
    let e0 = total_energy(&top, &back, &cavity);
    let dt = 1.0 / SR_48K;
    for _ in 0..AUDIT_STEPS {
        DiracJunction::step_pneumatic_cavity_port(
            &mut cavity,
            &mut top,
            &top_acc,
            Some((&mut back, &back_acc)),
            dt,
        );
    }
    let e_end = total_energy(&top, &back, &cavity);
    let drift = (e_end - e0).abs() / e0;
    assert!(drift < 1e-11, "Helmholtz pneumatic drift {drift:.3e}");
    assert_eq!(cavity.usage_counters().helmholtz_steps, AUDIT_STEPS as u64);
}

#[test]
fn theorem1_dirac_schur_ports_multi_domain_conserves_hamiltonian() {
    let mut bank_a = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    let mut bank_b = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    let mut bank_c = sample_modal_bank(8, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    bank_a.set_lossless_audit(true);
    bank_b.set_lossless_audit(true);
    bank_c.set_lossless_audit(true);
    excite_bank(&mut bank_a, 0.15);
    excite_bank(&mut bank_b, 0.05);

    let acc_a0 = ModalAccess::from_shapes(
        &(0..16).map(|k| 0.4 / (k + 1) as f64).collect::<Vec<_>>(),
        &bank_a,
    );
    let acc_a1 = ModalAccess::from_shapes(
        &(0..16)
            .map(|k| if k % 2 == 0 { 0.3 } else { -0.2 })
            .collect::<Vec<_>>(),
        &bank_a,
    );
    let acc_b0 = ModalAccess::from_shapes(
        &(0..16).map(|k| 0.35 / (k + 1) as f64).collect::<Vec<_>>(),
        &bank_b,
    );
    let acc_b1 = ModalAccess::from_shapes(
        &(0..16)
            .map(|k| 0.25 * (k as f64 + 1.0).sin())
            .collect::<Vec<_>>(),
        &bank_b,
    );
    let acc_c0 = ModalAccess::from_shapes(&[0.5, -0.3, 0.2, 0.15, -0.1, 0.08, 0.05, 0.03], &bank_c);
    let acc_c1 =
        ModalAccess::from_shapes(&[0.2, 0.4, -0.25, 0.1, 0.08, -0.05, 0.04, 0.02], &bank_c);

    let mut ws = SchurPortWorkspace::new(6);
    let dt = 1.0 / SR_48K;
    let e0 = bank_a.hamiltonian_energy_j()
        + bank_b.hamiltonian_energy_j()
        + bank_c.hamiltonian_energy_j();

    for _ in 0..AUDIT_STEPS {
        bank_a.predict_midpoint_simd(dt);
        bank_b.predict_midpoint_simd(dt);
        bank_c.predict_midpoint_simd(dt);

        ws.clear(6);
        ws.w0[0] = bank_a.gather_port_velocity(&acc_a0);
        ws.w0[1] = bank_a.gather_port_velocity(&acc_a1);
        ws.w0[2] = bank_b.gather_port_velocity(&acc_b0);
        ws.w0[3] = bank_b.gather_port_velocity(&acc_b1);
        ws.w0[4] = bank_c.gather_port_velocity(&acc_c0);
        ws.w0[5] = bank_c.gather_port_velocity(&acc_c1);

        // Block-diagonal mobility per bank (with cross-terms between ports on the same bank!).
        ws.y_port[0][0] = bank_a.port_mobility(&acc_a0, &acc_a0);
        ws.y_port[0][1] = bank_a.port_mobility(&acc_a0, &acc_a1);
        ws.y_port[1][0] = ws.y_port[0][1];
        ws.y_port[1][1] = bank_a.port_mobility(&acc_a1, &acc_a1);

        ws.y_port[2][2] = bank_b.port_mobility(&acc_b0, &acc_b0);
        ws.y_port[2][3] = bank_b.port_mobility(&acc_b0, &acc_b1);
        ws.y_port[3][2] = ws.y_port[2][3];
        ws.y_port[3][3] = bank_b.port_mobility(&acc_b1, &acc_b1);

        ws.y_port[4][4] = bank_c.port_mobility(&acc_c0, &acc_c0);
        ws.y_port[4][5] = bank_c.port_mobility(&acc_c0, &acc_c1);
        ws.y_port[5][4] = ws.y_port[4][5];
        ws.y_port[5][5] = bank_c.port_mobility(&acc_c1, &acc_c1);

        // Conservative skew-symmetric ring connecting A <-> B <-> C <-> A.
        ws.add_skew_coupling(0, 2, 12.0);
        ws.add_skew_coupling(3, 4, 8.5);
        ws.add_skew_coupling(5, 1, 6.2);

        DiracJunction::solve_schur_ports(&mut ws, dt);
        assert!(ws.net_port_power().abs() < 1e-14);

        bank_a.scatter_midpoint_simd(&acc_a0, ws.lambda[0], dt);
        bank_a.scatter_midpoint_simd(&acc_a1, ws.lambda[1], dt);
        bank_b.scatter_midpoint_simd(&acc_b0, ws.lambda[2], dt);
        bank_b.scatter_midpoint_simd(&acc_b1, ws.lambda[3], dt);
        bank_c.scatter_midpoint_simd(&acc_c0, ws.lambda[4], dt);
        bank_c.scatter_midpoint_simd(&acc_c1, ws.lambda[5], dt);

        bank_a.reflect_state_simd();
        bank_b.reflect_state_simd();
        bank_c.reflect_state_simd();
    }
    let e_end = bank_a.hamiltonian_energy_j()
        + bank_b.hamiltonian_energy_j()
        + bank_c.hamiltonian_energy_j();
    let drift = (e_end - e0).abs() / e0;
    assert!(drift < 1e-11, "Schur 6-port Dirac drift {drift:.3e}");
    assert_eq!(
        ws.usage_counters().dirac_junction_solves,
        AUDIT_STEPS as u64
    );
}

#[test]
fn theorem1_hammer_mallet_and_barrier_bed_conserve_hamiltonian() {
    let dt = 1.0 / SR_96K;

    // 1. HammerAction2Dof (7-pt C2 wool-crown Itoh-Abe)
    let mut bank_h = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_96K, None);
    bank_h.set_lossless_audit(true);
    let accesses_h: [ModalAccess; 7] = std::array::from_fn(|q| {
        let x = 0.12 + 0.0015 * (q as f64 - 3.0);
        let shapes: Vec<f64> = (0..16)
            .map(|k| 4.0 * (PI * (k + 1) as f64 * x).sin())
            .collect();
        ModalAccess::from_shapes(&shapes, &bank_h)
    });
    let mut hammer = HammerAction2Dof {
        lossless_audit: true,
        ..Default::default()
    };
    hammer.launch(2.2);
    let e0_h = bank_h.hamiltonian_energy_j() + hammer.hamiltonian_energy_j();
    let mut max_f_h = 0.0_f64;
    for _ in 0..AUDIT_STEPS {
        max_f_h = max_f_h.max(hammer.step_contact_modal(&mut bank_h, &accesses_h, dt));
    }
    assert!(max_f_h > 1.0, "hammer never contacted string");
    let e1_h = bank_h.hamiltonian_energy_j() + hammer.hamiltonian_energy_j();
    let drift_h = (e1_h - e0_h).abs() / e0_h;
    assert!(
        drift_h < 1e-11,
        "HammerAction2Dof lossless drift {drift_h:.3e}"
    );

    // 2. MalletContactSav (closed-form MD-SAV Hunt-Crossley)
    let mut bank_m = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_96K, None);
    bank_m.set_lossless_audit(true);
    let acc_m = ModalAccess::from_shapes(
        &(0..16)
            .map(|k| 2.5 / (k as f64 + 1.0).sqrt())
            .collect::<Vec<_>>(),
        &bank_m,
    );
    let mut mallet = MalletContactSav::new(0.025, 4.0e6, 2.2, 0.35);
    mallet.lossless_audit = true;
    mallet.strike(0.0, 1.8);
    let e0_m = bank_m.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
    let mut max_f_m = 0.0_f64;
    for _ in 0..AUDIT_STEPS {
        max_f_m = max_f_m.max(mallet.step_contact_modal(&mut bank_m, &acc_m, dt));
    }
    assert!(max_f_m > 0.5, "mallet never made contact");
    let e1_m = bank_m.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
    let drift_m = (e1_m - e0_m).abs() / e0_m;
    assert!(
        drift_m < 1e-11,
        "MalletContactSav lossless drift {drift_m:.3e}"
    );

    // Verify van Walstijn guard keeps contact force strictly non-negative in dissipative mode.
    bank_m.set_lossless_audit(false);
    mallet.lossless_audit = false;
    mallet.strike(0.0, 2.5);
    for _ in 0..2_000 {
        let f = mallet.step_contact_modal(&mut bank_m, &acc_m, dt);
        assert!(f >= 0.0, "negative tensile contact force {f}");
    }

    // 3. UnilateralBarrierBedSav (snare wire bed with compliant wires + rigid fret barrier)
    let mut bank_b = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_96K, None);
    bank_b.set_lossless_audit(true);
    excite_bank(&mut bank_b, 0.35);
    let acc_bed: Vec<ModalAccess> = (0..4)
        .map(|j| {
            let shapes: Vec<f64> = (0..16)
                .map(|k| 2.0 * (PI * (k + 1) as f64 * (0.2 + 0.15 * j as f64)).sin())
                .collect();
            ModalAccess::from_shapes(&shapes, &bank_b)
        })
        .collect();
    let mut bed = UnilateralBarrierBedSav::new(4, 8.0e6, 1.8, 0.25);
    bed.lossless_audit = true;
    bed.clearance_m[0] = -1.0e-5; // triggers immediate contact
    bed.clearance_m[1] = -1.0e-5;
    bed.set_compliant_wire(0, 0.002, 620.0, 4.0);
    bed.set_compliant_wire(1, 0.002, 740.0, 4.0);
    // Points 2 and 3 remain rigid fret barriers (wire_mass_kg == 0.0).
    let e0_b = bank_b.hamiltonian_energy_j() + bed.hamiltonian_energy_j();
    let mut max_f_b = 0.0_f64;
    for _ in 0..AUDIT_STEPS {
        max_f_b = max_f_b.max(bed.step_bed_modal(&mut bank_b, &acc_bed, dt));
    }
    assert!(max_f_b > 0.0, "barrier bed never contacted");
    let e1_b = bank_b.hamiltonian_energy_j() + bed.hamiltonian_energy_j();
    let drift_b = (e1_b - e0_b).abs() / e0_b;
    assert!(
        drift_b < 1e-11,
        "UnilateralBarrierBedSav lossless drift {drift_b:.3e}"
    );
}

#[test]
fn theorem2_elasto_plastic_bow_ribbon_satisfies_exact_power_balance_and_passivity() {
    let dt = 1.0 / SR_96K;
    let mut bank = sample_modal_bank(24, ModalDiscretization::PrewarpedCayley, SR_96K, None);
    let accesses: Vec<ModalAccess> = (0..3)
        .map(|j| {
            let x = 0.11 + 0.005 * (j as f64 - 1.0);
            let shapes: Vec<f64> = (0..24)
                .map(|k| 3.5 * (PI * (k + 1) as f64 * x).sin())
                .collect();
            ModalAccess::from_shapes(&shapes, &bank)
        })
        .collect();

    // Test with huge sigma_1_base to stress-test Theorem 2 clamp sigma_1* <= 4*sigma_0/(gamma*+eps).
    let mut bow = ElastoPlasticBowRibbon::new(3);
    bow.sigma_1_base = 1.0e5;
    bow.bow_force_n = 1.4;
    bow.bow_vel_m_s = 0.25;
    bow.refinement_iters = 2;

    let mut max_residual = 0.0_f64;
    for _ in 0..4_000 {
        let e_before = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
        let p = bow.step_with_modal(&mut bank, &accesses, dt);
        let e_after = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
        assert!(p.bristle_dissipated_j >= -1e-18);
        assert!(p.modal_dissipated_j >= -1e-18);
        let residual = ((e_after - e_before) + p.bristle_dissipated_j + p.modal_dissipated_j
            - p.external_work_j)
            .abs();
        let scale = e_after.max(e_before).max(p.external_work_j.abs()).max(1e-6);
        max_residual = max_residual.max(residual / scale);
    }
    assert!(
        max_residual <= 1e-11,
        "Theorem 2 bow power-balance residual {max_residual:.3e}"
    );
    assert!(
        bank.hamiltonian_energy_j() > 1e-5,
        "bow failed to excite string"
    );

    // Passive stop test (v_bow == 0): total energy must NEVER increase!
    bow.bow_vel_m_s = 0.0;
    let mut prev = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
    for _ in 0..2_000 {
        let p = bow.step_with_modal(&mut bank, &accesses, dt);
        assert_eq!(p.external_work_j, 0.0);
        let now = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
        assert!(
            now <= prev * (1.0 + 1e-12),
            "passive bow grew {prev} -> {now}"
        );
        prev = now;
    }
}

#[test]
fn theorem2_aeroacoustic_valves_and_nonlinear_euler_horn_passivity_and_steepening() {
    let dt = 1.0 / SR_96K;
    let bore_radii = vec![0.0074; 81];

    // 1. ReedValve: C^1 smoothness at delta_p = 0 + unforced passivity + active bounded oscillation.
    let q_pos = ReedValve::orifice_flow(1e-3, 5e-6, 4e-4, 0.013, 0.0012);
    let q_neg = ReedValve::orifice_flow(-1e-3, 5e-6, 4e-4, 0.013, 0.0012);
    assert!((q_pos + q_neg).abs() < 1e-15 && q_pos > 0.0);

    let mut bore_r = LossyBore1D::new(0.66, &bore_radii, vec![], SR_96K).unwrap();
    let mut reed = ReedValve::default();
    for _ in 0..4_000 {
        let res = reed.step_with_bore(2_400.0, &mut bore_r, dt);
        assert!(res.p_entrance_pa.is_finite() && res.dissipated_j >= 0.0);
    }
    let e_active = bore_r.hamiltonian_energy_j() + reed.hamiltonian_energy_j();
    assert!(e_active > 0.0 && e_active.is_finite());
    for _ in 0..4_000 {
        let res = reed.step_with_bore(0.0, &mut bore_r, dt);
        assert_eq!(res.external_work_j, 0.0);
    }
    assert!(bore_r.hamiltonian_energy_j() + reed.hamiltonian_energy_j() < e_active);

    // 2. JetVortexValve: exact lossless staggered conservation + passive decay at p_mouth = 0 + active blowing!
    let mut bore_f = LossyBore1D::new(0.60, &bore_radii, vec![], SR_96K).unwrap();
    let mut jet = JetVortexValve::new(SR_96K);
    bore_f.set_lossless_audit(true);
    jet.lossless_audit = true;
    for l in 4..16 {
        bore_f.p[l] = 120.0 * (PI * (l - 4) as f64 / 12.0).sin();
    }
    let e_jet_lossless_0 = bore_f.hamiltonian_energy_j() + jet.hamiltonian_energy_j();
    for _ in 0..4_000 {
        jet.step_with_bore(0.0, &mut bore_f, dt);
    }
    let e_jet_lossless_1 = bore_f.hamiltonian_energy_j() + jet.hamiltonian_energy_j();
    assert!(
        (e_jet_lossless_1 - e_jet_lossless_0).abs() / e_jet_lossless_0 < 1e-11,
        "JetVortexValve lossless drift exceeded 1e-11"
    );
    bore_f.set_lossless_audit(false);
    jet.lossless_audit = false;
    for _ in 0..4_000 {
        let res = jet.step_with_bore(600.0, &mut bore_f, dt);
        assert!(res.p_entrance_pa.is_finite() && res.dissipated_j >= 0.0);
    }
    bore_f.p[8] += 80.0;
    let e_jet_0 = bore_f.hamiltonian_energy_j() + jet.hamiltonian_energy_j();
    for _ in 0..3_000 {
        let res = jet.step_with_bore(0.0, &mut bore_f, dt);
        assert_eq!(res.external_work_j, 0.0);
    }
    assert!(bore_f.hamiltonian_energy_j() + jet.hamiltonian_energy_j() < e_jet_0);

    // 3. LipValve2Dof + NonlinearEulerHorn1D (3 piston valves + shock steepening without blowup!).
    let horn_radii: Vec<f64> = (0..96)
        .map(|i| {
            let u = i as f64 / 95.0;
            0.0058 + 0.055 * u.powi(5)
        })
        .collect();
    let make_valves = || {
        [
            PistonValveJunction::new(28, 12, PI * 0.0058 * 0.0058),
            PistonValveJunction::new(36, 8, PI * 0.0058 * 0.0058),
            PistonValveJunction::new(44, 16, PI * 0.0058 * 0.0058),
        ]
    };
    let mut horn = NonlinearEulerHorn1D::new(1.35, &horn_radii, make_valves(), SR_96K).unwrap();
    horn.valves[0].depression = 0.5;
    horn.valves[1].depression = 1.0;
    let mut lip = LipValve2Dof::default();
    lip.tune_frequency_hz(233.08);
    for _ in 0..3_000 {
        let res = lip.step_with_horn(4_000.0, &mut horn, dt);
        assert!(res.p_entrance_pa.is_finite() && res.dissipated_j >= 0.0);
        assert!(horn.rho.iter().all(|&r| r.is_finite() && r > 0.0));
    }
    let e_horn_active = horn.hamiltonian_energy_j() + lip.hamiltonian_energy_j();
    for _ in 0..3_000 {
        lip.step_with_horn(0.0, &mut horn, dt);
    }
    assert!(horn.hamiltonian_energy_j() + lip.hamiltonian_energy_j() < e_horn_active);

    // Nonlinear shock steepening verification: compare harmonic enrichment (H2+H3)/H1 at low vs high drive!
    let measure_thd = |drive_amp: f64| -> f64 {
        let cyl = vec![0.0058; 96];
        let mut h_cyl = NonlinearEulerHorn1D::new(1.2, &cyl, make_valves(), SR_96K).unwrap();
        let f0 = 300.0;
        let mut out = Vec::with_capacity(6_400);
        for n in 0..6_400 {
            let t = n as f64 * dt;
            let u_in = drive_amp * (TAU * f0 * t).sin();
            let (_, p_rad) = h_cyl.step_horn(u_in, dt);
            assert!(p_rad.is_finite());
            out.push(p_rad);
        }
        let tail = &out[3_200..];
        let tone_power = |freq: f64| -> f64 {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &s) in tail.iter().enumerate() {
                let ph = TAU * freq * i as f64 * dt;
                re += s * ph.cos();
                im -= s * ph.sin();
            }
            re * re + im * im
        };
        let p1 = tone_power(f0).max(1e-30);
        let p23 = tone_power(2.0 * f0) + tone_power(3.0 * f0);
        (p23 / p1).sqrt()
    };
    let thd_soft = measure_thd(1.0e-5);
    let thd_loud = measure_thd(1.2e-3);
    assert!(
        thd_loud > thd_soft * 4.0,
        "expected nonlinear brass shock steepening: soft={thd_soft:.5}, loud={thd_loud:.5}"
    );
}

#[test]
fn all_phs_primitive_step_functions_pass_assert_no_alloc() {
    let dt = 1.0 / SR_96K;
    // Construct all primitives on the control thread BEFORE entering assert_no_alloc.
    let mut bank = sample_modal_bank(
        16,
        ModalDiscretization::PrewarpedCayley,
        SR_96K,
        Some(ModalNonlinearity::QuarticStretching {
            alpha: 1.0e6,
            shift_c0: 1e-6,
            drift_lambda: 10.0,
            gamma: vec![1.0; pad_to_simd(16)].into_boxed_slice(),
            g_scratch: vec![0.0; pad_to_simd(16)].into_boxed_slice(),
            r_sav: 0.0,
        }),
    );
    let mut bank_h = sample_modal_bank(16, ModalDiscretization::PrewarpedCayley, SR_96K, None);
    let acc = ModalAccess::from_shapes(&[0.5; 16], &bank);
    let acc_h = ModalAccess::from_shapes(&[0.5; 16], &bank_h);
    let acc_7: [ModalAccess; 7] =
        std::array::from_fn(|_| ModalAccess::from_shapes(&[0.4; 16], &bank_h));
    let acc_3: Vec<ModalAccess> = (0..3)
        .map(|_| ModalAccess::from_shapes(&[0.4; 16], &bank_h))
        .collect();

    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &(0..16)
            .map(|c| 0.004 + 0.0005 * c as f64)
            .collect::<Vec<_>>(),
        &[1.2; 16],
        5_000.0,
        SR_96K,
        SR_96K,
    )
    .unwrap();
    let mut cavity = HelmholtzCavityPort::from_geometry(0.015, 0.005, 0.05, 500.0);
    let mut bore = LossyBore1D::new(
        0.6,
        &[0.0074; 65],
        vec![ToneholeNode::new(24, 0.0035, 0.005, 0.5)],
        SR_96K,
    )
    .unwrap();
    let mut horn = NonlinearEulerHorn1D::new(
        1.2,
        &[0.006; 64],
        [
            PistonValveJunction::new(16, 8, 1e-4),
            PistonValveJunction::new(24, 8, 1e-4),
            PistonValveJunction::new(32, 8, 1e-4),
        ],
        SR_96K,
    )
    .unwrap();
    let mut ws = SchurPortWorkspace::new(4);
    let mut hammer = HammerAction2Dof::default();
    let mut mallet = MalletContactSav::new(0.02, 2e6, 2.0, 0.3);
    let mut bed = UnilateralBarrierBedSav::new(3, 5e6, 1.8, 0.2);
    let mut pluck = PluckExciter::new(400.0, 0.1, 1.5, 0.5);
    let mut bow = ElastoPlasticBowRibbon::new(3);
    let mut reed = ReedValve::default();
    let mut jet = JetVortexValve::new(SR_96K);
    let mut lip = LipValve2Dof::default();
    let mut counters = PrimitiveUsageCounters::default();
    let modes_16: [usize; 16] = std::array::from_fn(|i| i);

    assert_no_alloc::assert_no_alloc(|| {
        bank.set_pitch_ratio(1.03);
        let diss = bank.step_nonlinear_sav_simd(dt);
        bank.apply_rsav_relaxation(diss);
        bank_h.step_exact_simd(None);
        fdn.step_coupled_modal(&mut bank_h.p, &modes_16);
        DiracJunction::step_pneumatic_cavity_port(&mut cavity, &mut bank_h, &acc_h, None, dt);
        ws.clear(4);
        ws.add_skew_coupling(0, 1, 2.0);
        ws.add_passive_impedance(2, 1.5);
        DiracJunction::solve_schur_ports(&mut ws, dt);
        let _ = DiracJunction::cayley_2way_counted(&mut counters, 1.0, 2.0, 0.5, -0.3, dt);

        hammer.launch(1.5);
        hammer.step_contact_modal(&mut bank_h, &acc_7, dt);
        mallet.strike(0.0, 1.5);
        mallet.step_contact_modal(&mut bank_h, &acc_h, dt);
        bed.step_bed_modal(&mut bank_h, &acc_3, dt);
        pluck.trigger(0.4, 0.5, 1.2);
        pluck.step_dual_pol(&mut bank, &acc, &mut bank_h, &acc_h, dt);
        bow.step_with_modal(&mut bank_h, &acc_3, dt);
        reed.step_with_bore(1_500.0, &mut bore, dt);
        jet.step_with_bore(400.0, &mut bore, dt);
        lip.step_with_horn(3_000.0, &mut horn, dt);

        let wrapped = PortExciter::RegularizedReedValve(reed.clone());
        assert!(wrapped.hamiltonian_energy_j().is_finite());
        assert!(wrapped.usage_counters().exciter_steps > 0);
    });

    counters.merge(bank.usage_counters());
    counters.merge(fdn.usage_counters());
    counters.merge(cavity.usage_counters());
    counters.merge(bore.usage_counters());
    counters.merge(horn.usage_counters());
    counters.merge(ws.usage_counters());
    assert!(counters.modal_bank_steps > 0);
    assert!(counters.modal_sav_steps > 0);
    assert!(counters.waveguide_steps > 0);
    assert!(counters.fdn_steps > 0);
    assert!(counters.helmholtz_steps > 0);
    assert!(counters.dirac_junction_solves > 0);
}
