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

use amphion_core::instruments::{Instrument, InstrumentId};
use amphion_core::math::{eigen, geometry, pad_to_simd, simd};
use amphion_core::phs::{
    DiracJunction, ElastoPlasticBowRibbon, FdnMixerKind, HammerAction2Dof, HelmholtzCavityPort,
    JetVortexValve, LipValve2Dof, LossyBore1D, MalletContactSav, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, ModalNonlinearity, NonlinearEulerHorn1D, PassiveSubsystem,
    PistonValveJunction, PluckExciter, PortExciter, PrimitiveUsageCounters, ReedValve,
    SchurPortWorkspace, SubspaceFdnCoupler, ToneholeNode, UnilateralBarrierBedSav, UnitaryFdnBank,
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
fn modal_midpoint_long_run_lossless_roundoff() {
    for sample_rate in [44_100.0, SR_48K, SR_96K] {
        for discretization in [
            ModalDiscretization::PrewarpedCayley,
            ModalDiscretization::RationalCayley,
        ] {
            let mut bank = ModalBank::from_spec(
                ModalBankSpec {
                    // D2 carrier used by the sympathetic lossless audit.
                    freq_hz: vec![73.416_191_979_351_88],
                    sigma_s_inv: vec![0.0],
                    inv_mass: vec![1.0],
                    discretization,
                    nonlinear: None,
                },
                sample_rate,
            )
            .expect("lossless carrier");
            bank.set_lossless_audit(true);
            bank.q[0] = 0.1;
            bank.p[0] = 0.035;
            let e0 = bank.hamiltonian_energy_j();
            let mut max_drift = 0.0_f64;
            assert_no_alloc::assert_no_alloc(|| {
                for _ in 0..375 {
                    for _ in 0..128 {
                        bank.predict_midpoint_simd(sample_rate.recip());
                        bank.reflect_state_simd();
                    }
                    max_drift = max_drift.max((bank.hamiltonian_energy_j() - e0).abs() / e0);
                }
            });
            assert!(
                max_drift < 1.0e-12,
                "midpoint roundoff drift {max_drift:.3e} at {sample_rate} Hz for {discretization:?}"
            );
        }
    }
}

#[test]
fn instrument_trait_object_is_thin_and_registry_populated() {
    assert_eq!(
        std::mem::size_of::<Box<dyn Instrument>>(),
        2 * std::mem::size_of::<usize>()
    );
    assert!(InstrumentId::all().len() >= 10);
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

#[test]
fn subspace_fdn_coupler_dry_zero_leak_and_32khz_culled_mode_g2_g3() {
    let sr_48k = 48_000.0_f64;
    let sr_32k = 32_000.0_f64;
    let n_modes = 64_usize;
    let freqs: Vec<f64> = (0..n_modes).map(|k| 160.0 + 300.0 * k as f64).collect(); // up to 19.06 kHz
    let sigmas: Vec<f64> = (0..n_modes).map(|k| 6.0 + 0.4 * k as f64).collect();
    let mut bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs.clone(),
            sigma_s_inv: sigmas.clone(),
            inv_mass: vec![1.0; n_modes],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_48k,
    )
    .unwrap();

    let delays: Vec<f64> = (0..16).map(|c| (173 + 23 * c) as f64 / sr_48k).collect();
    let fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &[0.45; 16],
        3_200.0,
        sr_48k,
        96_000.0,
    )
    .unwrap();
    let mut coupler = SubspaceFdnCoupler::partitioned_zero_mean(
        fdn,
        0..n_modes,
        bank.padded_len,
        0.08,
        1.5,
        sr_48k,
    )
    .unwrap();

    // 1. Trigger mask sync and verify unit norm, zero mean, and pairwise orthogonality.
    bank.p[0] = 0.2;
    let _ = coupler.step_modal_bank(&mut bank);
    assert_eq!(coupler.active_channel_count(), 16);
    for c in 0..16 {
        let u = coupler.channel_basis(c);
        let norm2: f64 = u.iter().map(|v| v * v).sum();
        let mean: f64 = u.iter().sum();
        assert!((norm2 - 1.0).abs() < 1e-12, "channel {c} norm2={norm2}");
        assert!(mean.abs() < 1e-12, "channel {c} mean={mean}");
        for d in (c + 1)..16 {
            let v = coupler.channel_basis(d);
            let dot: f64 = u.iter().zip(v).map(|(a, b)| a * b).sum();
            assert!(dot.abs() < 1e-12, "channels {c},{d} dot={dot}");
        }
    }

    // 2. True dry room_mix == 0.0 decoupling: zero wet output AND zero echo leakage into ModalBank,
    //    even when FDN holds pre-existing wave energy!
    bank.reset();
    coupler.reset();
    coupler.set_room_mix(1.0);
    for k in 0..n_modes {
        if bank.is_mode_active(k) {
            bank.p[k] = 0.15 / (1.0 + 0.1 * k as f64);
        }
    }
    for _ in 0..120 {
        let _ = bank.step_exact_simd_with_dissipation(None);
        let _ = coupler.step_modal_bank(&mut bank);
    }
    assert!(
        coupler.hamiltonian_energy_j() > 1e-9,
        "FDN should hold pre-existing wave energy"
    );

    coupler.set_room_mix(0.0);
    let mut bank_uncoupled = bank.clone();
    let mut prev_e = bank.hamiltonian_energy_j() + coupler.hamiltonian_energy_j();
    for _ in 0..256 {
        let d_m = bank.step_exact_simd_with_dissipation(None);
        let ((wl, wr), d_f) = coupler.step_modal_bank(&mut bank);
        bank_uncoupled.step_exact_simd(None);
        assert_eq!(wl, 0.0);
        assert_eq!(wr, 0.0);
        // Modal bank must be bit-identical to an uncoupled bank (zero FDN echoes leak back!).
        assert_eq!(bank.p, bank_uncoupled.p);
        assert_eq!(bank.q, bank_uncoupled.q);
        let cur_e = bank.hamiltonian_energy_j() + coupler.hamiltonian_energy_j();
        let res = (cur_e - prev_e + d_m + d_f).abs();
        assert!(
            res < 1e-12 * prev_e.max(1e-12),
            "dry G3 power residual {res:.3e}"
        );
        prev_e = cur_e;
    }

    // 3. 32 kHz + +12st pitch bend culled-mode Gate-G2 (< 1e-11) & Gate-G3 (< 1e-10) + zero-alloc!
    coupler.set_room_mix(1.0);
    coupler.set_rt60_seconds(0.65);
    coupler.set_lp_cutoff_hz(2_800.0);
    bank.prepare(sr_32k).unwrap();
    coupler.prepare(sr_32k).unwrap();
    bank.set_pitch_ratio(2.0); // +12st pitch bend culls over half the modes!
    assert!(bank.active_modes < n_modes / 2);

    // Gate-G2 lossless conservation under heavy Nyquist culling (zero-alloc check included).
    bank.reset();
    coupler.reset();
    bank.set_lossless_audit(true);
    coupler.set_lossless_audit(true);
    for k in 0..n_modes {
        if bank.is_mode_active(k) {
            bank.p[k] = 0.25 * ((k as f64 + 1.0).sin());
        }
    }
    let e0 = bank.hamiltonian_energy_j() + coupler.hamiltonian_energy_j();
    assert!(e0 > 1e-6);
    let mut max_g2_drift = 0.0_f64;
    assert_no_alloc::assert_no_alloc(|| {
        for _ in 0..512 {
            let _ = bank.step_exact_simd_with_dissipation(None);
            let _ = coupler.step_modal_bank(&mut bank);
            for k in 0..n_modes {
                if !bank.is_mode_active(k) {
                    assert_eq!(bank.p[k], 0.0, "culled mode {k} leaked nonzero p");
                    assert_eq!(bank.q[k], 0.0, "culled mode {k} leaked nonzero q");
                }
            }
            let e = bank.hamiltonian_energy_j() + coupler.hamiltonian_energy_j();
            max_g2_drift = max_g2_drift.max((e - e0).abs() / e0);
        }
    });
    assert!(
        max_g2_drift < 1e-11,
        "SubspaceFdnCoupler 32kHz +12st lossless drift {max_g2_drift:.3e} >= 1e-11"
    );

    // Gate-G3 dissipative exact balance with LP absorption under 32 kHz + +12st culling.
    bank.set_lossless_audit(false);
    coupler.set_lossless_audit(false);
    let mut prev_e = bank.hamiltonian_energy_j() + coupler.hamiltonian_energy_j();
    let mut max_g3_rel = 0.0_f64;
    for _ in 0..512 {
        let d_m = bank.step_exact_simd_with_dissipation(None);
        let (_, d_f) = coupler.step_modal_bank(&mut bank);
        assert!(d_m >= 0.0 && d_f >= 0.0);
        let cur_e = bank.hamiltonian_energy_j() + coupler.hamiltonian_energy_j();
        let rel = (cur_e - prev_e + d_m + d_f).abs() / prev_e.max(1e-15);
        max_g3_rel = max_g3_rel.max(rel);
        prev_e = cur_e;
    }
    assert!(
        max_g3_rel < 1e-10,
        "SubspaceFdnCoupler 32kHz +12st dissipative G3 residual {max_g3_rel:.3e} >= 1e-10"
    );

    // 4. Multi-bank heterogeneous angles & per-channel radiation scaling preserves G2/G3.
    let mut heavy_bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..16).map(|k| 180.0 + 110.0 * k as f64).collect(),
            sigma_s_inv: vec![8.0; 16],
            inv_mass: vec![1.0; 16],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_48k,
    )
    .unwrap();
    let mut light_bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..16).map(|k| 1_800.0 + 420.0 * k as f64).collect(),
            sigma_s_inv: vec![18.0; 16],
            inv_mass: vec![1.0; 16],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_48k,
    )
    .unwrap();
    let mut raw_multi = vec![vec![0.0; 16]; 8];
    let ch_banks = [0, 0, 0, 0, 1, 1, 1, 1];
    let ch_angles = [0.03, 0.03, 0.03, 0.03, 0.18, 0.18, 0.18, 0.18];
    for c in 0..4 {
        for j in 0..4 {
            let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
            raw_multi[c][c + j * 4] = sgn;
            raw_multi[4 + c][c + j * 4] = sgn;
        }
    }
    let fdn8 = UnitaryFdnBank::new(
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 0.8,
            couple_sin: 0.6,
        },
        &(0..8)
            .map(|c| (131 + 19 * c) as f64 / sr_48k)
            .collect::<Vec<_>>(),
        &[0.40; 8],
        4_500.0,
        sr_48k,
        96_000.0,
    )
    .unwrap();
    let mut multi = SubspaceFdnCoupler::from_multi_bank_basis(
        fdn8, &ch_banks, &raw_multi, &ch_angles, 1.0, sr_48k,
    )
    .unwrap();
    // Boost lightweight-bank channels' acoustic radiation output relative to heavy-bank channels.
    for ch in 0..4 {
        multi.set_channel_radiation(ch, 0.25, -0.25);
        multi.set_channel_radiation(4 + ch, 4.0, 4.0);
    }
    heavy_bank.set_lossless_audit(true);
    light_bank.set_lossless_audit(true);
    multi.set_lossless_audit(true);
    heavy_bank.p[0] = 0.5;
    light_bank.p[1] = 0.05;
    let e_m0 = heavy_bank.hamiltonian_energy_j()
        + light_bank.hamiltonian_energy_j()
        + multi.hamiltonian_energy_j();
    let mut max_multi_drift = 0.0_f64;
    for _ in 0..256 {
        heavy_bank.step_exact_simd(None);
        light_bank.step_exact_simd(None);
        let _ = multi.step_modal_banks(&mut [&mut heavy_bank, &mut light_bank]);
        let e = heavy_bank.hamiltonian_energy_j()
            + light_bank.hamiltonian_energy_j()
            + multi.hamiltonian_energy_j();
        max_multi_drift = max_multi_drift.max((e - e_m0).abs() / e_m0);
    }
    assert!(
        max_multi_drift < 1e-12,
        "multi-bank SubspaceFdnCoupler drift {max_multi_drift:.3e}"
    );
}

#[test]
fn mallet_dual_layer_sav_conservation_and_rapid_restrike_surface_guard() {
    let sr = 48_000.0_f64;
    let dt = 1.0 / sr;
    let make_bank = || {
        ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (0..16).map(|k| 180.0 * (k + 1) as f64).collect(),
                sigma_s_inv: (0..16).map(|k| 5.0 + 0.8 * k as f64).collect(),
                inv_mass: vec![12.0; 16],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap()
    };

    // 1. Dual-layer SI MalletContactSav: exact lossless conservation & dissipative G3 balance.
    let mut bank_lossless = make_bank();
    let acc = ModalAccess::from_shapes(&[0.8; 16], &bank_lossless);
    let mut dual =
        MalletContactSav::new(0.025, 1.5e6, 2.0, 0.25).with_inner_core(8.0e10, 3.8, 0.12);
    bank_lossless.set_lossless_audit(true);
    dual.lossless_audit = true;
    dual.strike_surface(0.0, 3.5, 0.0);
    let e0 = bank_lossless.hamiltonian_energy_j() + dual.hamiltonian_energy_j();
    let mut max_drift = 0.0_f64;
    let mut peak_dual_force = 0.0_f64;
    for _ in 0..400 {
        let (f_c, d_c) = dual.step_contact_modal_with_dissipation(&mut bank_lossless, &acc, dt);
        assert_eq!(d_c, 0.0);
        peak_dual_force = peak_dual_force.max(f_c);
        let e = bank_lossless.hamiltonian_energy_j() + dual.hamiltonian_energy_j();
        max_drift = max_drift.max((e - e0).abs() / e0);
    }
    assert!(
        max_drift < 1e-11,
        "dual-layer MalletContactSav lossless drift {max_drift:.3e}"
    );

    // Hard strike engages inner core -> strictly higher peak contact force than outer-only mallet.
    let mut bank_outer = make_bank();
    let mut outer_only = MalletContactSav::new(0.025, 1.5e6, 2.0, 0.25);
    bank_outer.set_lossless_audit(true);
    outer_only.lossless_audit = true;
    outer_only.strike_surface(0.0, 3.5, 0.0);
    let mut peak_outer_force = 0.0_f64;
    for _ in 0..400 {
        let f_c = outer_only.step_contact_modal(&mut bank_outer, &acc, dt);
        peak_outer_force = peak_outer_force.max(f_c);
    }
    assert!(
        peak_dual_force > peak_outer_force * 1.15,
        "inner core failed to stiffen hard strike: dual={peak_dual_force:.1} N vs outer={peak_outer_force:.1} N"
    );

    // 2. Rapid 5-25 ms consecutive re-strikes against a positively displaced surface (w_curr > 5e-5 m):
    //    must initialize r_sav == sqrt(2*shift_c0) (zero phantom SAV energy) and obey exact G3 balance!
    let mut bank = make_bank();
    let mut mallet =
        MalletContactSav::new(0.020, 4.0e7, 2.2, 0.18).with_inner_core(2.0e11, 3.5, 0.08);
    let r_floor = (2.0 * mallet.shift_c0).sqrt();

    let mut hit1_peak_force = 0.0_f64;
    mallet.strike_surface(0.0, 4.0, 0.0);
    for _ in 0..480 {
        // 10 ms initial strike + oscillation
        let prev_e = bank.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
        let (fc, diss) = mallet.step_contact_modal_with_dissipation(&mut bank, &acc, dt);
        hit1_peak_force = hit1_peak_force.max(fc);
        let cur_e = bank.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
        let res = (cur_e - prev_e + diss).abs();
        assert!(
            res < 1e-11 * prev_e.max(1e-12),
            "hit1 G3 residual {res:.3e}"
        );
    }

    // Wait until surface displacement w_curr > 5e-5 m (within 5-25 ms rapid re-strike window).
    let mut w_curr = bank.current_port_displacement(&acc);
    let mut waited = 0_usize;
    while w_curr <= 5.0e-5 && waited < 720 {
        let _ = bank.step_exact_simd_with_dissipation(None);
        w_curr = bank.current_port_displacement(&acc);
        waited += 1;
    }
    assert!(
        w_curr > 5.0e-5,
        "expected positively displaced oscillating surface for rapid re-strike test, got {w_curr:.3e}"
    );

    for (idx, use_surface_api) in [(0_usize, true), (1_usize, false)] {
        let w_now = bank.current_port_displacement(&acc);
        let launch_pos = w_now - 1.0e-5;
        if use_surface_api {
            mallet.strike_surface(launch_pos, 4.0, w_now);
        } else {
            mallet.strike(launch_pos, 4.0);
        }
        assert!(
            (mallet.r_sav - r_floor).abs() < 1e-15,
            "rapid re-strike {idx} injected phantom SAV energy: r_sav={:.3e} vs floor={:.3e}",
            mallet.r_sav,
            r_floor
        );
        let mut rehit_peak = 0.0_f64;
        for _ in 0..480 {
            let prev_e = bank.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
            let (fc, diss) = mallet.step_contact_modal_with_dissipation(&mut bank, &acc, dt);
            rehit_peak = rehit_peak.max(fc);
            let cur_e = bank.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
            let res = (cur_e - prev_e + diss).abs();
            assert!(
                res < 1e-11 * prev_e.max(1e-12),
                "rapid re-strike {idx} G3 residual {res:.3e}"
            );
        }
        assert!(
            rehit_peak < hit1_peak_force * 3.0,
            "rapid re-strike {idx} produced phantom force spike: {rehit_peak:.1} N vs hit1={hit1_peak_force:.1} N"
        );
    }
}

#[test]
fn bridge_slope_schur_ports_and_primitive_dissipation_exact_balance() {
    let sr = 32_000.0_f64; // Includes Nyquist culling
    let dt = 1.0 / sr;

    // 1. Exact bridge-slope (`q_k`) Schur coupling between string bank and body bank (with culled modes).
    let mut string_bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (1..=32).map(|k| 660.0 * k as f64).collect(), // > 14.08 kHz culled at 32 kHz
            sigma_s_inv: (1..=32).map(|k| 1.5 + 0.15 * k as f64).collect(),
            inv_mass: vec![1.0; 32],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let mut body_bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..16).map(|k| 280.0 + 1_100.0 * k as f64).collect(),
            sigma_s_inv: vec![12.0; 16],
            inv_mass: vec![1.0; 16],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let beta: Vec<f64> = (0..32)
        .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 } * 8.5 / (1.0 + 0.01 * (k * k) as f64).sqrt())
        .collect();
    let body_acc = ModalAccess::from_shapes(&[0.45; 16], &body_bank);
    let mut ws = SchurPortWorkspace::new(2);

    // Lossless G2 test
    string_bank.set_lossless_audit(true);
    body_bank.set_lossless_audit(true);
    string_bank.p[0] = 0.4;
    string_bank.p[2] = -0.25;
    let e0 = string_bank.hamiltonian_energy_j() + body_bank.hamiltonian_energy_j();
    let mut max_g2 = 0.0_f64;
    for _ in 0..400 {
        string_bank.predict_midpoint_simd(dt);
        body_bank.predict_midpoint_simd(dt);
        ws.clear(2);
        ws.w0[0] = string_bank.gather_bridge_slope(&beta, 1.0);
        ws.y_port[0][0] = string_bank.bridge_slope_mobility(&beta, 1.0, dt);
        ws.w0[1] = body_bank.gather_port_velocity(&body_acc);
        ws.y_port[1][1] = body_bank.port_mobility(&body_acc, &body_acc);
        ws.add_skew_coupling(1, 0, 0.35);
        DiracJunction::solve_schur_ports(&mut ws, dt);
        string_bank.scatter_bridge_slope(&beta, 1.0, ws.lambda[0], dt);
        string_bank.reflect_state_simd();
        body_bank.scatter_and_reflect_simd(&body_acc, ws.lambda[1], dt);
        let e = string_bank.hamiltonian_energy_j() + body_bank.hamiltonian_energy_j();
        max_g2 = max_g2.max((e - e0).abs() / e0);
    }
    assert!(
        max_g2 < 1e-12,
        "bridge-slope Schur lossless drift {max_g2:.3e}"
    );

    let mut direct = sample_modal_bank(4, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    direct.q[0] = 0.25;
    direct.predict_midpoint_simd(dt);
    let q_before = direct.q[0];
    direct.q_mid[0] += 0.125;
    let q_mid_after = direct.q_mid[0];
    direct.scatter_and_reflect_simd(&ModalAccess::from_shapes(&[0.0; 4], &direct), 0.0, dt);
    assert!((direct.q[0] - (2.0 * q_mid_after - q_before)).abs() < 1e-14);

    let mut bridge = sample_modal_bank(4, ModalDiscretization::PrewarpedCayley, SR_48K, None);
    bridge.q[0] = 0.25;
    bridge.predict_midpoint_simd(dt);
    let q_before = bridge.q[0];
    let beta = [1.0; 4];
    bridge.scatter_bridge_slope(&beta, 1.0, 0.3, dt);
    let q_mid = bridge.q_mid[0];
    bridge.reflect_state_simd();
    assert!((bridge.q[0] - (2.0 * q_mid - q_before)).abs() < 1e-14);

    // Dissipative G3 test
    string_bank.set_lossless_audit(false);
    body_bank.set_lossless_audit(false);
    let mut prev_e = string_bank.hamiltonian_energy_j() + body_bank.hamiltonian_energy_j();
    for _ in 0..400 {
        string_bank.predict_midpoint_simd(dt);
        body_bank.predict_midpoint_simd(dt);
        ws.clear(2);
        ws.w0[0] = string_bank.gather_bridge_slope(&beta, 1.0);
        ws.y_port[0][0] = string_bank.bridge_slope_mobility(&beta, 1.0, dt);
        ws.w0[1] = body_bank.gather_port_velocity(&body_acc);
        ws.y_port[1][1] = body_bank.port_mobility(&body_acc, &body_acc);
        ws.add_skew_coupling(1, 0, 0.35);
        DiracJunction::solve_schur_ports(&mut ws, dt);
        string_bank.scatter_bridge_slope(&beta, 1.0, ws.lambda[0], dt);
        let d_s = string_bank.midpoint_dissipation_j(dt);
        string_bank.reflect_state_simd();
        body_bank.scatter_and_reflect_simd(&body_acc, ws.lambda[1], dt);
        let d_b = body_bank.midpoint_dissipation_j(dt);
        let cur_e = string_bank.hamiltonian_energy_j() + body_bank.hamiltonian_energy_j();
        let rel = (cur_e - prev_e + d_s + d_b).abs() / prev_e.max(1e-15);
        assert!(rel < 1e-11, "bridge-slope Schur G3 residual {rel:.3e}");
        prev_e = cur_e;
    }

    // 2. Exact genuine dissipation on ModalBank::step_exact_simd_with_dissipation (Cayley & ExactZoh).
    for disc in [
        ModalDiscretization::PrewarpedCayley,
        ModalDiscretization::ExactZoh,
    ] {
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![220.0, 580.0, 1_420.0, 3_900.0],
                sigma_s_inv: vec![4.0, 9.5, 18.0, 42.0],
                inv_mass: vec![1.0, 2.0, 0.5, 4.0],
                discretization: disc,
                nonlinear: None,
            },
            48_000.0,
        )
        .unwrap();
        bank.p[0] = 0.5;
        bank.q[1] = 0.002;
        bank.p[2] = -0.35;
        let mut pe = bank.hamiltonian_energy_j();
        for _ in 0..200 {
            let diss = bank.step_exact_simd_with_dissipation(None);
            let ce = bank.hamiltonian_energy_j();
            assert!(diss >= 0.0);
            let rel = (ce - pe + diss).abs() / pe.max(1e-15);
            assert!(
                rel < 1e-12,
                "step_exact_simd_with_dissipation ({disc:?}) rel={rel:.3e}"
            );
            pe = ce;
        }
    }

    // 3. Exact dissipation on pneumatic cavity coupling (top + back plate + Helmholtz neck).
    let mut top = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![210.0, 460.0, 920.0, 1_800.0],
            sigma_s_inv: vec![8.0, 12.0, 16.0, 24.0],
            inv_mass: vec![1.0; 4],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        48_000.0,
    )
    .unwrap();
    let mut back = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![250.0, 520.0, 1_050.0, 2_100.0],
            sigma_s_inv: vec![9.0, 14.0, 18.0, 26.0],
            inv_mass: vec![1.0; 4],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        48_000.0,
    )
    .unwrap();
    let top_acc = ModalAccess::from_shapes(&[0.03, 0.015, 0.005, 0.0], &top);
    let back_acc = ModalAccess::from_shapes(&[0.02, 0.01, 0.0, 0.0], &back);
    let mut cav = HelmholtzCavityPort::from_geometry(0.014, 0.005, 0.04, 650.0);
    top.p[0] = 0.6;
    back.p[0] = -0.25;
    let dt48 = 1.0 / 48_000.0;
    let total_cav_e = |t: &ModalBank, b: &ModalBank, c: &HelmholtzCavityPort| {
        let v = t.current_port_displacement(&top_acc) + b.current_port_displacement(&back_acc);
        t.hamiltonian_energy_j()
            + b.hamiltonian_energy_j()
            + c.kinetic_energy_j()
            + c.coupled_potential_energy_j(v)
    };
    let mut pe = total_cav_e(&top, &back, &cav);
    for _ in 0..300 {
        let (_, diss) = DiracJunction::step_pneumatic_cavity_port_with_dissipation(
            &mut cav,
            &mut top,
            &top_acc,
            Some((&mut back, &back_acc)),
            dt48,
        );
        let ce = total_cav_e(&top, &back, &cav);
        let rel = (ce - pe + diss).abs() / pe.max(1e-15);
        assert!(rel < 1e-12, "pneumatic cavity G3 residual {rel:.3e}");
        pe = ce;
    }

    // 4. Culled-mode guard on DiracJunction::cayley_couple_modal_banks & givens_couple_modal_mode.
    let mut b1 = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![500.0, 16_000.0],
            sigma_s_inv: vec![0.0; 2],
            inv_mass: vec![1.0; 2],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        48_000.0,
    )
    .unwrap();
    let mut b2 = b1.clone();
    let a1 = ModalAccess::from_shapes(&[0.7, 0.7], &b1);
    let a2 = ModalAccess::from_shapes(&[0.7, 0.7], &b2);
    // Re-prepare at 32 kHz so mode 1 (16 kHz > 14.08 kHz) is Nyquist-culled while a1/a2 carry stale phi[1]!
    b1.prepare(32_000.0).unwrap();
    b2.prepare(32_000.0).unwrap();
    b1.set_lossless_audit(true);
    b2.set_lossless_audit(true);
    b1.p[0] = 0.8;
    let e_c0 = b1.hamiltonian_energy_j() + b2.hamiltonian_energy_j();
    let mut ctr = PrimitiveUsageCounters::default();
    for _ in 0..100 {
        DiracJunction::cayley_couple_modal_banks(
            &mut b1,
            &a1,
            &mut b2,
            &a2,
            25.0,
            1.0 / 32_000.0,
            &mut ctr,
        );
        let w_out = DiracJunction::givens_couple_modal_mode(&mut b1, 1, 0.8, 0.6, 1.25);
        assert_eq!(w_out, 1.25, "culled mode must not alter incoming wave");
        assert_eq!(b1.p[1], 0.0);
        assert_eq!(b2.p[1], 0.0);
    }
    let e_c1 = b1.hamiltonian_energy_j() + b2.hamiltonian_energy_j();
    assert!((e_c1 - e_c0).abs() / e_c0 < 1e-13);
}

#[test]
fn subspace_fdn_coupler_degenerate_multibank_scale_room_sweep_and_exact_zoh() {
    let sr = 48_000.0_f64;
    let make_fdn8 = || {
        UnitaryFdnBank::new(
            FdnMixerKind::GivensDiffGfdn8 {
                couple_cos: 0.8,
                couple_sin: 0.6,
            },
            &(0..8)
                .map(|c| (113 + 17 * c) as f64 / sr)
                .collect::<Vec<_>>(),
            &[0.35; 8],
            3_500.0,
            sr,
            192_000.0,
        )
        .unwrap()
    };

    // 1. Multi-bank (4 simultaneous banks) immediate initialization + scale-invariant MGS rank rejection!
    //    - Bank 0: small-scale valid orthogonal vectors (1e-11) -> both MUST stay active!
    //    - Bank 1: large-scale near-dependent vectors (1e6 + 1e-8 noise) -> ch3 MUST be rejected as rank-deficient!
    //    - Bank 2 & Bank 3: valid orthogonal vectors -> MUST be active IMMEDIATELY upon construction!
    let ch_banks = [0, 0, 1, 1, 2, 2, 3, 3];
    let raw_basis = vec![
        vec![1e-11, -1e-11, 1e-11, -1e-11],
        vec![1e-11, 1e-11, -1e-11, -1e-11],
        vec![1e6, -1e6, 0.0, 0.0],
        vec![1e6, -1e6 + 1e-8, 0.0, 0.0], // relative residual ~1e-14 -> rank-deficient!
        vec![1.0, -1.0, 0.5, -0.5],
        vec![0.5, 0.5, -1.0, 0.0],
        vec![1.0, -1.0, 1.0, -1.0],
        vec![1.0, 0.0, -1.0, 0.0],
    ];
    let coupler = SubspaceFdnCoupler::from_multi_bank_basis(
        make_fdn8(),
        &ch_banks,
        &raw_basis,
        &[0.08; 8],
        1.0,
        sr,
    )
    .unwrap();
    // Immediately after construction (before any step_modal_banks), 7 of 8 channels must be active!
    assert_eq!(coupler.active_channel_count(), 7);
    assert!(coupler.is_channel_active(0) && coupler.is_channel_active(1));
    assert!(coupler.is_channel_active(2) && !coupler.is_channel_active(3));
    assert!(coupler.is_channel_active(4) && coupler.is_channel_active(5));
    assert!(coupler.is_channel_active(6) && coupler.is_channel_active(7));

    // 2. Zero active modes (all modes culled) + room_mix dynamic sweep 0.0 -> 0.5 -> 0.0 -> 0.8 -> 0.0.
    let mut bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..16).map(|k| 1_500.0 + 400.0 * k as f64).collect(),
            sigma_s_inv: vec![10.0; 16],
            inv_mass: vec![1.0; 16],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let mut sweep = SubspaceFdnCoupler::partitioned_zero_mean(
        make_fdn8(),
        0..16,
        bank.padded_len,
        0.10,
        1.2,
        sr,
    )
    .unwrap();
    bank.p[0] = 0.6;
    bank.p[3] = -0.3;
    let mut prev_e = bank.hamiltonian_energy_j() + sweep.hamiltonian_energy_j();
    for (phase, mix) in [0.0, 0.5, 0.0, 0.8, 0.0].into_iter().enumerate() {
        sweep.set_room_mix(mix);
        if mix <= 1e-6 {
            // Re-baseline after intentional wet -> dry FDN state flush.
            prev_e = bank.hamiltonian_energy_j() + sweep.hamiltonian_energy_j();
        }
        let mut dry_ref = bank.clone();
        for _ in 0..80 {
            let d_m = bank.step_exact_simd_with_dissipation(None);
            let ((wl, wr), d_f) = sweep.step_modal_bank(&mut bank);
            if mix == 0.0 {
                dry_ref.step_exact_simd(None);
                assert_eq!(wl, 0.0);
                assert_eq!(wr, 0.0);
                assert_eq!(bank.p, dry_ref.p, "phase {phase} leaked FDN into dry bank");
            }
            let cur_e = bank.hamiltonian_energy_j() + sweep.hamiltonian_energy_j();
            let rel = (cur_e - prev_e + d_m + d_f).abs() / prev_e.max(1e-15);
            assert!(rel < 1e-11, "room_mix sweep phase {phase} G3 rel={rel:.3e}");
            prev_e = cur_e;
        }
    }

    // Cull ALL modes via huge pitch bend -> active_channel_count == 0, finite & passive!
    bank.set_pitch_ratio(16.0);
    assert_eq!(bank.active_modes, 0);
    sweep.set_room_mix(1.0);
    let mut pe = bank.hamiltonian_energy_j() + sweep.hamiltonian_energy_j();
    for _ in 0..32 {
        let d_m = bank.step_exact_simd_with_dissipation(None);
        let ((wl, wr), d_f) = sweep.step_modal_bank(&mut bank);
        assert!(wl.is_finite() && wr.is_finite() && d_f >= 0.0);
        let ce = bank.hamiltonian_energy_j() + sweep.hamiltonian_energy_j();
        assert!((ce - pe + d_m + d_f).abs() <= 1e-11 * pe.max(1e-12));
        pe = ce;
    }
    assert_eq!(sweep.active_channel_count(), 0);

    // 3. ExactZoh ModalBank with non-unit modal masses preserves Gate-G2 (< 1e-12) across
    //    SubspaceFdnCoupler, UnitaryFdnBank::step_coupled_modal_bank, and DiracJunction Cayley/Givens!
    let mut zoh_a = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..16).map(|k| 220.0 + 180.0 * k as f64).collect(),
            sigma_s_inv: vec![8.0; 16],
            inv_mass: (0..16).map(|k| 0.25 + 0.75 * (k % 4) as f64).collect(),
            discretization: ModalDiscretization::ExactZoh,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let mut zoh_b = zoh_a.clone();
    zoh_a.set_lossless_audit(true);
    zoh_b.set_lossless_audit(true);
    zoh_a.p[0] = 0.7;
    zoh_a.p[3] = -0.45;
    zoh_b.p[1] = 0.35;

    let mut fdn_zoh = make_fdn8();
    fdn_zoh.set_lossless_audit(true);
    for ch in 0..8 {
        fdn_zoh.set_port_angle(ch, 0.12);
    }
    let mut sub_zoh = SubspaceFdnCoupler::partitioned_zero_mean(
        make_fdn8(),
        0..16,
        zoh_a.padded_len,
        0.12,
        1.0,
        sr,
    )
    .unwrap();
    sub_zoh.set_lossless_audit(true);

    let acc_a = ModalAccess::from_shapes(&[0.6; 16], &zoh_a);
    let acc_b = ModalAccess::from_shapes(&[0.5; 16], &zoh_b);
    let modes8: [usize; 8] = std::array::from_fn(|c| c * 2);
    let e0 = zoh_a.hamiltonian_energy_j()
        + zoh_b.hamiltonian_energy_j()
        + fdn_zoh.hamiltonian_energy_j()
        + sub_zoh.hamiltonian_energy_j();
    let mut ctr = PrimitiveUsageCounters::default();
    let dt = 1.0 / sr;
    for step in 0..200 {
        zoh_a.step_exact_simd(None);
        zoh_b.step_exact_simd(None);
        let _ = sub_zoh.step_modal_bank(&mut zoh_a);
        let _ = fdn_zoh.step_coupled_modal_bank(&mut zoh_b, &modes8);
        // Exercise both positive and negative signed skew coupling!
        let kappa = if step % 2 == 0 { 18.0 } else { -18.0 };
        DiracJunction::cayley_couple_modal_banks(
            &mut zoh_a, &acc_a, &mut zoh_b, &acc_b, kappa, dt, &mut ctr,
        );
        DiracJunction::givens_couple_modal_pair(&mut zoh_a, 1, &mut zoh_b, 2, 0.8, 0.6);
        let e = zoh_a.hamiltonian_energy_j()
            + zoh_b.hamiltonian_energy_j()
            + fdn_zoh.hamiltonian_energy_j()
            + sub_zoh.hamiltonian_energy_j();
        assert!(
            (e - e0).abs() / e0 < 1e-12,
            "ExactZoh heterogeneous-mass lossless drift {:.3e}",
            (e - e0).abs() / e0
        );
    }
}

#[test]
fn exact_zoh_dissipation_all_damping_regimes_and_low_lp_alpha_fdn() {
    // 1. ExactZoh analytical dissipation across underdamped, critically damped, and heavily overdamped!
    let sr = 32_000.0_f64;
    let f0 = 80.0_f64;
    let w0 = TAU * f0;
    let mut bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![f0, f0, f0, f0, 40.0],
            sigma_s_inv: vec![0.3 * w0, w0, 1.05 * w0, 10.0 * w0, 64_000.0], // last has sig*dt = 2.0!
            inv_mass: vec![1.0, 2.5, 0.5, 3.0, 1.5],
            discretization: ModalDiscretization::ExactZoh,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let acc = ModalAccess::from_shapes(&[0.8, -0.5, 0.6, 0.4, 0.7], &bank);
    for k in 0..5 {
        bank.q[k] = 0.002 * (k as f64 + 1.0);
        bank.p[k] = 0.4 * if k % 2 == 0 { 1.0 } else { -1.0 };
    }
    let mut prev_e = bank.hamiltonian_energy_j();
    for step in 0..100 {
        let f_ext = if step < 30 { 2.5 } else { 0.0 };
        let q_before = bank.current_port_displacement(&acc);
        let diss = bank.step_exact_simd_with_dissipation(if f_ext != 0.0 {
            Some((&acc, f_ext))
        } else {
            None
        });
        let q_after = bank.current_port_displacement(&acc);
        let w_ext = f_ext * (q_after - q_before);
        let cur_e = bank.hamiltonian_energy_j();
        let rel = (cur_e - prev_e + diss - w_ext).abs() / prev_e.max(w_ext.abs()).max(1e-12);
        assert!(
            rel < 1e-12,
            "ExactZoh multi-regime dissipation step {step} rel={rel:.3e}"
        );
        prev_e = cur_e;
    }

    // 2. UnitaryFdnBank extreme low lp_cutoff_hz = 10 Hz at 192 kHz closes Gate-G3 < 1e-10!
    let sr_192k = 192_000.0_f64;
    let delays: Vec<f64> = (0..16).map(|c| (211 + 19 * c) as f64 / 48_000.0).collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &[0.5; 16],
        10.0,
        sr_192k,
        sr_192k,
    )
    .unwrap();
    for ch in 0..16 {
        let idx = fdn.offsets[ch];
        fdn.buf[idx] = 0.5 * if ch % 2 == 0 { 1.0 } else { -1.0 };
    }
    let mut pe = fdn.hamiltonian_energy_j();
    for _ in 0..400 {
        let (_, diss) = fdn.step_free_with_dissipation();
        let ce = fdn.hamiltonian_energy_j();
        let rel = (ce - pe + diss).abs() / pe.max(1e-15);
        assert!(rel < 1e-11, "10 Hz @ 192 kHz FDN LP G3 rel={rel:.3e}");
        pe = ce;
    }
    // Direct mutation to lp_alpha == 0.0 / 1e-305 must stay finite (never divide by zero / Inf).
    fdn.lp_alpha = 0.0;
    assert!(fdn.hamiltonian_energy_j().is_finite());
    fdn.lp_alpha = 1e-305;
    assert!(fdn.hamiltonian_energy_j().is_finite());
}

#[test]
fn mallet_dual_layer_preindented_overlap_and_fortissimo_p4() {
    let sr = 48_000.0_f64;
    let dt = 1.0 / sr;
    let mut bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..16).map(|k| 150.0 * (k + 1) as f64).collect(),
            sigma_s_inv: (0..16).map(|k| 6.0 + 0.5 * k as f64).collect(),
            inv_mass: vec![10.0; 16],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let acc = ModalAccess::from_shapes(&[0.7; 16], &bank);
    let mut mallet =
        MalletContactSav::new(0.025, 2.0e6, 2.0, 0.2).with_inner_core(5.0e11, 4.0, 0.1);

    // Pre-indented overlap launch (pos_m > surface_disp_m, delta_0 = 2e-4 m) at fortissimo v = 12 m/s.
    let w_surf = 0.0_f64;
    let delta0 = 2.0e-4;
    mallet.strike_surface(w_surf + delta0, 12.0, w_surf);
    let expected_r = (2.0 * (mallet.potential(delta0) + mallet.shift_c0)).sqrt();
    assert!((mallet.r_sav - expected_r).abs() < 1e-14);

    for step in 0..300 {
        let pe = bank.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
        let (fc, diss) = mallet.step_contact_modal_with_dissipation(&mut bank, &acc, dt);
        assert!(fc.is_finite() && diss >= 0.0);
        let ce = bank.hamiltonian_energy_j() + mallet.hamiltonian_energy_j();
        let rel = (ce - pe + diss).abs() / pe.max(1e-12);
        assert!(
            rel < 1e-11,
            "pre-indented fortissimo p=4 G3 residual at step {step}: {rel:.3e}"
        );
    }
}

#[test]
fn thermal_elasto_plastic_compliant_hair_and_rosin_asperity_passivity_contracts() {
    use amphion_core::phs::exciter::friction::bound_passive_impulse;

    let dt = 1.0 / SR_96K;
    let mut bank = sample_modal_bank(24, ModalDiscretization::PrewarpedCayley, SR_96K, None);
    let accesses: Vec<ModalAccess> = (0..3)
        .map(|j| {
            let x = 0.11 + 0.004 * (j as f64 - 1.0);
            let shapes: Vec<f64> = (0..24)
                .map(|k| 3.5 * (PI * (k + 1) as f64 * x).sin())
                .collect();
            ModalAccess::from_shapes(&shapes, &bank)
        })
        .collect();

    // Configure full 2025-2026 SOTA thermal elasto-plastic + compliant bow-hair + spatial rosin.
    let mut bow = ElastoPlasticBowRibbon::new(3);
    bow.sigma_0 = 8_500.0;
    bow.sigma_1_base = 500.0; // Stress-test Theorem 2 clamp simultaneously!
    bow.sigma_2 = 0.015;
    bow.mu_s = 1.20;
    bow.mu_d = 0.34;
    bow.v_stribeck = 0.10;
    bow.thermal_cap_j_per_k = 6.0e-5;
    bow.thermal_res_k_per_w = 95.0;
    bow.thermal_softening_per_k = 0.018;
    bow.hair_mass_kg = 4.5e-4;
    bow.hair_stiffness_n_m = 2.4e4;
    bow.hair_damping_kg_s = 0.75;
    bow.rosin_grain_wavelength_m = 2.6e-5;
    bow.rosin_asperity_depth = 0.10;
    bow.rosin_long_coupling = 0.12;
    bow.bow_force_n = 0.9;
    bow.bow_vel_m_s = 0.28;
    bow.refinement_iters = 2;

    // 1. Active bowing: exact Theorem 2 discrete power balance (< 1e-11), real contact-patch
    //    heating (T > T_amb), thermal rosin softening (mu_s(T) < mu_s_cold, >= mu_d),
    //    compliant hair energy > 0, and nonzero broadband longitudinal rosin traction.
    let t_amb = bow.t_ambient_k;
    let mut max_residual = 0.0_f64;
    let mut max_temp = t_amb;
    let mut max_hair_e = 0.0_f64;
    let mut long_sq = 0.0_f64;
    for _ in 0..4_000 {
        let e_before = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
        let p = bow.step_with_modal(&mut bank, &accesses, dt);
        let e_after = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
        assert!(p.bristle_dissipated_j >= -1e-18);
        assert!(p.hair_dissipated_j >= -1e-18);
        assert!(p.modal_dissipated_j >= -1e-18);
        let total_diss = p.bristle_dissipated_j + p.hair_dissipated_j + p.modal_dissipated_j;
        let residual = ((e_after - e_before) + total_diss - p.external_work_j).abs();
        let scale = e_after.max(e_before).max(p.external_work_j.abs()).max(1e-6);
        max_residual = max_residual.max(residual / scale);
        max_temp = max_temp.max(p.contact_temp_k);
        max_hair_e = max_hair_e.max(bow.hair_energy_j());
        long_sq += p.f_rosin_long_n * p.f_rosin_long_n;
        for j in 0..3 {
            assert!(bow.effective_mu_s(j) >= bow.mu_d);
        }
    }
    assert!(
        max_residual <= 1e-11,
        "Thermal+compliant bow power-balance residual {max_residual:.3e}"
    );
    assert!(
        max_temp > t_amb + 0.5,
        "Contact-zone thermal ODE did not heat under active bowing: max_temp={max_temp:.3} K"
    );
    assert!(
        bow.thermal_softening_factor() < 0.99 && bow.effective_sigma_2() < bow.sigma_2,
        "Thermal softening did not engage: s_T={:.4}, s2={:.5}",
        bow.thermal_softening_factor(),
        bow.effective_sigma_2()
    );
    assert!(max_hair_e > 1e-9, "Compliant hair oscillator stayed inert");
    assert!(
        (long_sq / 4_000.0).sqrt() > 1e-4,
        "Longitudinal rosin asperity force inactive"
    );

    // 2. Passive stop (v_stick == 0): zero external work, strictly monotonic energy decay,
    //    and smooth thermal cooling back toward ambient temperature.
    let temp_hot = bow.contact_temp_k;
    bow.bow_vel_m_s = 0.0;
    let mut prev = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
    for _ in 0..3_000 {
        let p = bow.step_with_modal(&mut bank, &accesses, dt);
        assert_eq!(p.external_work_j, 0.0);
        let now = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
        assert!(
            now <= prev * (1.0 + 1e-12) + 1e-18,
            "Passive thermal/compliant bow grew energy: {prev:.6e} -> {now:.6e}"
        );
        prev = now;
    }
    assert!(
        bow.contact_temp_k < temp_hot,
        "Contact zone failed to cool at rest: hot={temp_hot:.3}, after={:.3}",
        bow.contact_temp_k
    );

    // 3. Exact lossless Theorem 1 conservation (< 1e-11) with compliant hair + elastic bristles!
    bank.reset();
    bank.set_lossless_audit(true);
    excite_bank(&mut bank, 0.15);
    bow.reset();
    bow.lossless_audit = true;
    bow.bow_vel_m_s = 0.0;
    bow.bow_force_n = 0.8;
    bow.hair_vel_m_s = 0.05;
    let e0 = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
    assert!(e0 > 1e-6);
    for _ in 0..AUDIT_STEPS {
        let p = bow.step_with_modal(&mut bank, &accesses, dt);
        assert_eq!(p.f_rosin_long_n, 0.0);
        assert_eq!(p.external_work_j, 0.0);
        assert_eq!(p.bristle_dissipated_j, 0.0);
        assert_eq!(p.hair_dissipated_j, 0.0);
    }
    let e1 = bank.hamiltonian_energy_j() + bow.hamiltonian_energy_j();
    let drift = (e1 - e0).abs() / e0;
    assert!(
        drift < 1e-11,
        "Compliant-hair elastic bow lossless drift {drift:.3e} >= 1e-11"
    );

    // 4. Passive longitudinal impulse energy cap guarantees work <= budget for all signs/states,
    //    and strictly rejects any non-finite input without leaking NaN/Inf.
    for &(i_raw, v_pre, y_p, budget) in &[
        (0.05, 0.2, 12.0, 1e-5),
        (-0.05, -0.2, 12.0, 1e-5),
        (0.05, -0.2, 12.0, 1e-5),
        (0.05, 0.0, 12.0, 0.0),
        (0.05, -10.0, 12.0, 1e-6),
        (f64::NAN, 0.1, 12.0, 1e-5),
        (0.05, f64::NAN, 12.0, 1e-5),
        (0.05, 0.1, f64::NAN, 1e-5),
        (0.05, 0.1, 12.0, f64::NAN),
        (f64::INFINITY, 0.1, 12.0, 1e-5),
    ] {
        let (ib, wb) = bound_passive_impulse(i_raw, v_pre, y_p, budget);
        assert!(
            ib.is_finite() && wb.is_finite(),
            "non-finite output ({ib}, {wb})"
        );
        if budget.is_finite() && budget >= 0.0 {
            assert!(
                wb <= budget + 1e-15,
                "work {wb:.3e} exceeded budget {budget:.3e}"
            );
        }
        if i_raw.is_finite() {
            assert!(ib * i_raw >= 0.0, "impulse sign flipped");
        } else {
            assert_eq!((ib, wb), (0.0, 0.0));
        }
    }

    // 5. Regression guard: unloaded bow (`bow_force_n == 0.0`) and zero-weighted quadrature
    //    points (`weights[2] == 0.0`) must produce zero phantom dissipation, zero mid-air thermal
    //    heating, zero phantom bristle energy, and exact `< 1e-11` Theorem-2 power balance!
    {
        let mut b_air = ElastoPlasticBowRibbon::new(3);
        b_air.sigma_2 = 0.08;
        b_air.thermal_cap_j_per_k = 6.5e-6;
        b_air.thermal_res_k_per_w = 520.0;
        b_air.thermal_softening_per_k = 0.02;
        b_air.bow_force_n = 0.0;
        b_air.bow_vel_m_s = 0.30;
        bank.reset();
        bank.set_lossless_audit(false);
        let t_init = b_air.contact_temp_k;
        for _ in 0..500 {
            let e0 = bank.hamiltonian_energy_j() + b_air.hamiltonian_energy_j();
            let p = b_air.step_with_modal(&mut bank, &accesses, dt);
            let e1 = bank.hamiltonian_energy_j() + b_air.hamiltonian_energy_j();
            assert_eq!(p.bristle_dissipated_j, 0.0);
            assert_eq!(p.external_work_j, 0.0);
            assert!(((e1 - e0) + p.modal_dissipated_j).abs() < 1e-15);
        }
        assert!(
            (b_air.contact_temp_k - t_init).abs() < 1e-12,
            "unloaded bow heated in mid-air: {:.4} K",
            b_air.contact_temp_k - t_init
        );

        let mut b_zw = ElastoPlasticBowRibbon::new(3);
        b_zw.weights = [0.5, 0.5, 0.0, 0.0, 0.0];
        b_zw.bow_force_n = 1.0;
        b_zw.bow_vel_m_s = 0.25;
        bank.reset();
        let mut max_zw_res = 0.0_f64;
        for _ in 0..500 {
            let e0 = bank.hamiltonian_energy_j() + b_zw.hamiltonian_energy_j();
            let p = b_zw.step_with_modal(&mut bank, &accesses, dt);
            let e1 = bank.hamiltonian_energy_j() + b_zw.hamiltonian_energy_j();
            let tot_d = p.bristle_dissipated_j + p.hair_dissipated_j + p.modal_dissipated_j;
            let res = ((e1 - e0) + tot_d - p.external_work_j).abs();
            let sc = e1.max(e0).max(p.external_work_j.abs()).max(1e-9);
            max_zw_res = max_zw_res.max(res / sc);
        }
        assert_eq!(
            b_zw.z[2], 0.0,
            "zero-weighted ribbon point accumulated phantom z[2]"
        );
        assert!(
            max_zw_res < 1e-11,
            "zero-weighted ribbon point violated Theorem 2: {max_zw_res:.3e}"
        );
    }

    // 6. Audio-thread zero-alloc contract with all SOTA thermal/hair/asperity paths active.
    bank.set_lossless_audit(false);
    bow.lossless_audit = false;
    bow.bow_vel_m_s = 0.22;
    assert_no_alloc::assert_no_alloc(|| {
        for _ in 0..64 {
            let _ = bow.step_with_modal(&mut bank, &accesses, dt);
        }
    });
}

#[test]
fn pluck_exciter_smooth_c2_slip_off_spectrum_and_energy_conservation() {
    let sr = SR_48K;
    let dt = 1.0 / sr;
    let n_modes = 24;
    let f0 = 196.0_f64;
    let len_m = 0.65_f64;
    let mu = 0.0032_f64;
    let norm = (2.0 / (mu * len_m)).sqrt();
    let beta = 0.14_f64;
    let make_string = |detune: f64, lossless: bool| {
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (1..=n_modes)
                    .map(|k| f0 * detune * k as f64 * (1.0 + 0.00018 * (k * k) as f64).sqrt())
                    .collect(),
                sigma_s_inv: (1..=n_modes).map(|k| 1.2 + 0.25 * k as f64).collect(),
                inv_mass: vec![1.0; n_modes],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        bank.set_lossless_audit(lossless);
        let shapes: Vec<f64> = (1..=n_modes)
            .map(|k| norm * (PI * k as f64 * beta).sin())
            .collect();
        let acc = ModalAccess::from_shapes(&shapes, &bank);
        (bank, acc)
    };

    let k_stiff = 1_800.0_f64;
    let c_damp = 0.08_f64;
    let f_slip = 4.5_f64;
    let angle = 0.55_f64;
    let pull_vel = 1.2_f64;

    // Reference 1-sample cliff pulse (old linear ramp dropping to 0.0 in 1 sample).
    let (mut cliff_v, cliff_av) = make_string(1.0, true);
    let (mut cliff_h, cliff_ah) = make_string(1.0008, true);
    let (sin_a, cos_a) = angle.sin_cos();
    let mut x_f = 0.0_f64;
    let mut cliff_forces = Vec::with_capacity(512);
    let mut cliff_engaged = true;
    for _ in 0..512 {
        if !cliff_engaged {
            cliff_v.step_exact_simd(None);
            cliff_h.step_exact_simd(None);
            cliff_forces.push(0.0);
            continue;
        }
        let wv = cliff_v.current_port_displacement(&cliff_av);
        let wh = cliff_h.current_port_displacement(&cliff_ah);
        cliff_v.predict_midpoint_simd(dt);
        cliff_h.predict_midpoint_simd(dt);
        let vv = cliff_v.gather_port_velocity(&cliff_av);
        let vh = cliff_h.gather_port_velocity(&cliff_ah);
        x_f += pull_vel * dt;
        let f_ax = k_stiff * (x_f - (cos_a * wv + sin_a * wh))
            + c_damp * (pull_vel - (cos_a * vv + sin_a * vh));
        if f_ax.abs() >= f_slip {
            cliff_engaged = false;
            cliff_v.reflect_state_simd();
            cliff_h.reflect_state_simd();
            cliff_forces.push(0.0);
        } else {
            cliff_v.scatter_and_reflect_simd(&cliff_av, cos_a * f_ax, dt);
            cliff_h.scatter_and_reflect_simd(&cliff_ah, sin_a * f_ax, dt);
            cliff_forces.push(f_ax);
        }
    }

    // Smooth C^2 quintic bevel slip-off + exact lossless and dissipative energy balance.
    for (lossless, pull_v, slip_w) in [
        (true, pull_vel, 0.0008),
        (false, pull_vel, 0.0008),
        (false, -pull_vel, 0.0008),
        (false, 0.8, 0.00022),
    ] {
        let (mut bv, av) = make_string(1.0, lossless);
        let (mut bh, ah) = make_string(1.0008, lossless);
        let mut pluck = PluckExciter::new(k_stiff, c_damp, f_slip, angle).with_slip_width_m(slip_w);
        pluck.lossless_audit = lossless;
        pluck.trigger(pull_v, angle, f_slip);

        let mut forces = Vec::with_capacity(512);
        let mut max_rel_err = 0.0_f64;
        let mut saw_stored_energy = false;
        let mut peak_abs_f = 0.0_f64;
        let mut peak_idx = 0_usize;

        let exact_unforced_diss = |bank: &ModalBank| -> f64 {
            let mut sum = 0.0_f64;
            for k in 0..bank.active_modes {
                let sig = bank.sigma_eff[k];
                if sig > 0.0 {
                    let w = 0.5 * (-(-2.0 * sig * dt).exp_m1());
                    sum += w * (bank.q[k] * bank.q[k] + bank.p[k] * bank.p[k]);
                }
            }
            sum
        };

        for n in 0..512 {
            let was_engaged = pluck.engaged;
            let pre_free_diss = if !lossless && !was_engaged {
                exact_unforced_diss(&bv) + exact_unforced_diss(&bh)
            } else {
                0.0
            };
            let e_before = bv.hamiltonian_energy_j() + bh.hamiltonian_energy_j();
            let (fv, fh) = pluck.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
            assert!(fv.is_finite() && fh.is_finite());
            let f_ax = cos_a * fv + sin_a * fh;
            if f_ax.abs() > peak_abs_f {
                peak_abs_f = f_ax.abs();
                peak_idx = n;
            }
            if pluck.engaged && pluck.hamiltonian_energy_j() > 0.0 {
                saw_stored_energy = true;
            }
            forces.push(f_ax);

            let vv_mid = bv.gather_port_velocity(&av);
            let vh_mid = bh.gather_port_velocity(&ah);
            let w_ext = dt * (fv * vv_mid + fh * vh_mid);
            let diss = if lossless {
                0.0
            } else if was_engaged {
                bv.midpoint_dissipation_j(dt) + bh.midpoint_dissipation_j(dt)
            } else {
                pre_free_diss
            };
            let e_after = bv.hamiltonian_energy_j() + bh.hamiltonian_energy_j();
            let scale = e_after.max(e_before).max(w_ext.abs()).max(1e-9);
            let rel = ((e_after - e_before) + diss - w_ext).abs() / scale;
            max_rel_err = max_rel_err.max(rel);
        }

        assert!(
            saw_stored_energy,
            "PluckExciter reported zero stored energy during engagement"
        );
        assert!(!pluck.engaged, "PluckExciter failed to disengage cleanly");
        assert_eq!(pluck.hamiltonian_energy_j(), 0.0);
        assert!(
            max_rel_err < 1e-12,
            "PluckExciter energy balance err {max_rel_err:.3e} >= 1e-12 (lossless={lossless}, pull_v={pull_v})"
        );
        assert!(
            peak_abs_f > 0.9 * f_slip,
            "expected force to reach slip threshold"
        );

        if lossless && slip_w == 0.0008 && pull_v > 0.0 {
            let max_release_jump = forces[peak_idx..]
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_release_jump < 0.15 * f_slip,
                "release sample-to-sample jump {max_release_jump:.4} N >= 0.15 * {f_slip:.2} N"
            );

            // Compare integrated 4-12 kHz force-pulse spectral energy against 1-sample cliff.
            let band_energy_4_12k = |sig: &[f64]| -> f64 {
                let mut total = 0.0_f64;
                for i in 0..80 {
                    let freq = 4_000.0 + (8_000.0 * i as f64) / 79.0;
                    let w = TAU * freq * dt;
                    let (mut re, mut im) = (0.0_f64, 0.0_f64);
                    for (n, &x) in sig.iter().enumerate() {
                        let (s, c) = (w * n as f64).sin_cos();
                        re += x * c;
                        im -= x * s;
                    }
                    total += re * re + im * im;
                }
                total
            };
            let e_cliff = band_energy_4_12k(&cliff_forces);
            let e_smooth = band_energy_4_12k(&forces);
            let drop_db = 10.0 * (e_cliff / e_smooth.max(1e-30)).log10();
            assert!(
                drop_db >= 10.0,
                "4-12 kHz force spectrum drop {drop_db:.2} dB < 10.0 dB (cliff={e_cliff:.3e}, smooth={e_smooth:.3e})"
            );
        }
    }

    // Zero finger velocity forced mid-unload must still finish cleanly (never stuck engaged).
    let (mut bv, av) = make_string(1.0, false);
    let (mut bh, ah) = make_string(1.0008, false);
    let mut pluck_zero_v =
        PluckExciter::new(k_stiff, c_damp, 0.10, angle).with_slip_width_m(0.0008);
    pluck_zero_v.trigger(2.0, angle, 0.10);
    let _ = pluck_zero_v.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
    assert!(pluck_zero_v.engaged);
    pluck_zero_v.finger_vel_m_s = 0.0;
    for _ in 0..1_024 {
        let (fv, fh) = pluck_zero_v.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
        assert!(fv.is_finite() && fh.is_finite());
    }
    assert!(!pluck_zero_v.engaged);
    assert_eq!(pluck_zero_v.hamiltonian_energy_j(), 0.0);
}

#[test]
fn modal_bank_set_pitch_ratio_preserves_displacement_continuity() {
    for disc in [
        ModalDiscretization::PrewarpedCayley,
        ModalDiscretization::RationalCayley,
        ModalDiscretization::ExactZoh,
    ] {
        let mut bank = sample_modal_bank(16, disc, SR_48K, None);
        excite_bank(&mut bank, 0.3);
        let acc = ModalAccess::from_shapes(
            &(0..16)
                .map(|k| 0.5 / (k as f64 + 1.0).sqrt())
                .collect::<Vec<_>>(),
            &bank,
        );
        for _ in 0..32 {
            bank.step_exact_simd(None);
        }

        // Lossless toggle keeps omega identical and leaves q bit-identical.
        let q_snap = bank.q.clone();
        bank.set_lossless_audit(true);
        assert_eq!(bank.q, q_snap);

        for &ratio in &[1.03_f64, 1.059_463, 0.943_874, 1.0, 1.5, 0.75] {
            let x_modes_before: Vec<f64> = (0..bank.padded_len)
                .map(|k| {
                    if disc == ModalDiscretization::ExactZoh {
                        bank.q[k]
                    } else if bank.omega_prewarped[k] > 0.0 {
                        bank.q[k] / bank.omega_prewarped[k]
                    } else {
                        0.0
                    }
                })
                .collect();
            let w_port_before = bank.current_port_displacement(&acc);
            bank.set_pitch_ratio(ratio);
            let w_port_after = bank.current_port_displacement(&acc);
            let port_scale = w_port_before.abs().max(1.0);
            assert!(
                (w_port_after - w_port_before).abs() < 1e-14 * port_scale,
                "{disc:?} ratio={ratio} port displacement jump {:.3e}",
                (w_port_after - w_port_before).abs()
            );
            for k in 0..bank.padded_len {
                if bank.omega_prewarped[k] > 0.0 {
                    let x_after = if disc == ModalDiscretization::ExactZoh {
                        bank.q[k]
                    } else {
                        bank.q[k] / bank.omega_prewarped[k]
                    };
                    let err = (x_after - x_modes_before[k]).abs();
                    let scale = x_modes_before[k].abs().max(1e-12);
                    assert!(
                        err < 1e-14 * scale,
                        "{disc:?} ratio={ratio} mode {k} displacement jump {err:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn modal_bank_set_pitch_ratio_work_and_sav_resync_are_exact() {
    let n = 16;
    let padded = pad_to_simd(n);
    let gamma: Vec<f64> = (0..padded)
        .map(|k| ((k + 1) as f64).powi(2) * 0.5)
        .collect();
    let shift_c0 = 1.0e-6;
    let nl = ModalNonlinearity::QuarticStretching {
        alpha: 2.5e7,
        shift_c0,
        drift_lambda: 30.0,
        gamma: gamma.into_boxed_slice(),
        g_scratch: vec![0.0; padded].into_boxed_slice(),
        r_sav: 0.0,
    };
    let mut bank = sample_modal_bank(n, ModalDiscretization::PrewarpedCayley, SR_48K, Some(nl));
    bank.set_lossless_audit(true);
    excite_bank(&mut bank, 0.25);

    for &ratio in &[1.122_462, 0.890_899, 12.0, 1.0] {
        let e_before = bank.hamiltonian_energy_j();
        let work_j = bank.set_pitch_ratio_work_j(ratio);
        let e_after = bank.hamiltonian_energy_j();
        let scale = e_before.max(e_after).max(1.0e-9);
        assert!(
            ((e_after - e_before) - work_j).abs() < 1.0e-13 * scale,
            "ratio={ratio} work mismatch: dE={}, work={work_j}",
            e_after - e_before
        );
        // Verify SAV state matches exact modal potential after pitch shift and Nyquist culling.
        let sav_before_resync = bank.sav_energy_j();
        bank.sync_sav_from_state();
        let sav_after_resync = bank.sav_energy_j();
        assert!(
            (sav_before_resync - sav_after_resync).abs() < 1.0e-14 * sav_after_resync.max(shift_c0),
            "ratio={ratio} SAV drift after set_pitch_ratio: {sav_before_resync:.6e} vs {sav_after_resync:.6e}"
        );
    }
}

#[test]
fn pluck_exciter_cantilever_bevel_width_and_repluck_sync() {
    let sr = SR_48K;
    let dt = 1.0 / sr;
    let n_modes = 24;
    let f0 = 196.0_f64;
    let len_m = 0.65_f64;
    let mu = 0.0032_f64;
    let norm = (2.0 / (mu * len_m)).sqrt();
    let beta = 0.14_f64;
    let angle = 0.55_f64;
    let (sin_a, cos_a) = angle.sin_cos();
    let make_pair = || {
        let mk = |detune: f64| {
            let bank = ModalBank::from_spec(
                ModalBankSpec {
                    freq_hz: (1..=n_modes)
                        .map(|k| f0 * detune * k as f64 * (1.0 + 0.00018 * (k * k) as f64).sqrt())
                        .collect(),
                    sigma_s_inv: (1..=n_modes).map(|k| 1.2 + 0.25 * k as f64).collect(),
                    inv_mass: vec![1.0; n_modes],
                    discretization: ModalDiscretization::PrewarpedCayley,
                    nonlinear: None,
                },
                sr,
            )
            .unwrap();
            let shapes: Vec<f64> = (1..=n_modes)
                .map(|k| norm * (PI * k as f64 * beta).sin())
                .collect();
            let acc = ModalAccess::from_shapes(&shapes, &bank);
            (bank, acc)
        };
        (mk(1.0), mk(1.0008))
    };

    // Larger physical bevel width produces a longer, softer high-frequency release.
    let hf_energy = |slip_w: f64| -> f64 {
        let ((mut bv, av), (mut bh, ah)) = make_pair();
        let mut pluck = PluckExciter::new(1_800.0, 0.08, 4.5, angle).with_slip_width_m(slip_w);
        pluck.trigger(1.2, angle, 4.5);
        let mut forces = Vec::with_capacity(512);
        for _ in 0..512 {
            let (fv, fh) = pluck.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
            forces.push(cos_a * fv + sin_a * fh);
        }
        assert!(!pluck.engaged);
        let mut total = 0.0_f64;
        for i in 0..64 {
            let w = TAU * (4_000.0 + (8_000.0 * i as f64) / 63.0) * dt;
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (n, &x) in forces.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                re += x * c;
                im -= x * s;
            }
            total += re * re + im * im;
        }
        total
    };
    let e_quill = hf_energy(0.00022);
    let e_pipa = hf_energy(0.00050);
    let e_guzheng = hf_energy(0.00140);
    assert!(
        e_quill > e_pipa && e_pipa > e_guzheng,
        "expected monotonic bevel HF energy: quill={e_quill:.3e} > pipa={e_pipa:.3e} > guzheng={e_guzheng:.3e}"
    );

    // Caller setting `finger_pos_m = w_0` right after `trigger()` must start with zero phantom cantilever energy.
    let ((mut bv, av), (mut bh, ah)) = make_pair();
    bv.q[0] = 0.002 * bv.omega_prewarped[0];
    let w0 = cos_a * bv.current_port_displacement(&av) + sin_a * bh.current_port_displacement(&ah);
    let mut repluck = PluckExciter::new(1_800.0, 0.08, 4.5, angle).with_slip_width_m(0.0008);
    repluck.trigger(1.2, angle, 4.5);
    repluck.finger_pos_m = w0;
    let (fv, fh) = repluck.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
    assert!(fv.is_finite() && fh.is_finite());
    assert!(
        (cos_a * fv + sin_a * fh).abs() < 0.25 * 4.5,
        "re-pluck synced at w_0 injected phantom snap force: {}",
        cos_a * fv + sin_a * fh
    );
}

#[test]
fn pluck_exciter_2d_polarization_rotation_and_mirror_symmetry() {
    let sr = SR_48K;
    let dt = 1.0 / sr;
    let n_modes = 24;
    let f0 = 196.0_f64;
    let len_m = 0.65_f64;
    let mu = 0.0032_f64;
    let norm = (2.0 / (mu * len_m)).sqrt();
    let beta = 0.14_f64;
    let make_pair = |lossless: bool| {
        let mk = |detune: f64| {
            let mut bank = ModalBank::from_spec(
                ModalBankSpec {
                    freq_hz: (1..=n_modes)
                        .map(|k| f0 * detune * k as f64 * (1.0 + 0.00018 * (k * k) as f64).sqrt())
                        .collect(),
                    sigma_s_inv: (1..=n_modes).map(|k| 1.2 + 0.25 * k as f64).collect(),
                    inv_mass: vec![1.0; n_modes],
                    discretization: ModalDiscretization::PrewarpedCayley,
                    nonlinear: None,
                },
                sr,
            )
            .unwrap();
            bank.set_lossless_audit(lossless);
            let shapes: Vec<f64> = (1..=n_modes)
                .map(|k| norm * (PI * k as f64 * beta).sin())
                .collect();
            let acc = ModalAccess::from_shapes(&shapes, &bank);
            (bank, acc)
        };
        (mk(1.0), mk(1.0008))
    };

    // 1. Dynamic 2D force-angle rotation around the curved nose (no fixed-axis projection!)
    //    plus zero-energy-jump lossless string + cantilever + SAV balance.
    let run_trace = |angle: f64, pull_v: f64, lossless: bool| {
        let ((mut bv, av), (mut bh, ah)) = make_pair(lossless);
        let mut pluck = PluckExciter::new(1_800.0, 0.08, 4.5, angle)
            .with_slip_width_m(0.0008)
            .with_tip_mass_kg(3.5e-4)
            .with_string_radius_m(0.0004)
            .with_friction(0.32, 0.20)
            .with_contact_stiffness_hertz(2.5e7)
            .with_bevel_angle_rad(0.65);
        pluck.lossless_audit = lossless;
        pluck.trigger(pull_v, angle, 4.5);

        let mut angles = Vec::new();
        let mut first_active = None;
        let mut max_str_rel = 0.0_f64;
        for _ in 0..512 {
            let was_engaged = pluck.engaged;
            let e_str_before = bv.hamiltonian_energy_j() + bh.hamiltonian_energy_j();
            let (fv, fh) = pluck.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
            assert!(fv.is_finite() && fh.is_finite());
            if was_engaged && f64::hypot(fv, fh) > 0.05 {
                if first_active.is_none() {
                    first_active = Some((fv, fh));
                }
                angles.push(fh.atan2(fv));
            }
            let e_str_after = bv.hamiltonian_energy_j() + bh.hamiltonian_energy_j();
            if lossless {
                let vv_mid = bv.gather_port_velocity(&av);
                let vh_mid = bh.gather_port_velocity(&ah);
                let w_ext = dt * (fv * vv_mid + fh * vh_mid);
                let scale = e_str_after.max(e_str_before).max(w_ext.abs()).max(1e-9);
                max_str_rel = max_str_rel.max((e_str_after - e_str_before - w_ext).abs() / scale);
            }
        }
        assert!(!pluck.engaged);
        assert_eq!(pluck.hamiltonian_energy_j(), 0.0);
        // Unwrap angle trace to measure true continuous rotation span.
        let mut min_a = f64::INFINITY;
        let mut max_a = f64::NEG_INFINITY;
        let mut prev = None;
        let mut unwrapped = 0.0_f64;
        for a in angles {
            if let Some(p) = prev {
                let mut d = a - p;
                while d > PI {
                    d -= TAU;
                }
                while d < -PI {
                    d += TAU;
                }
                unwrapped += d;
            } else {
                unwrapped = a;
            }
            prev = Some(a);
            min_a = min_a.min(unwrapped);
            max_a = max_a.max(unwrapped);
        }
        (
            max_a - min_a,
            first_active.unwrap_or((0.0, 0.0)),
            max_str_rel,
        )
    };

    let (span_ll, f0_ll, err_ll) = run_trace(0.55, 1.2, true);
    let (span_pos, f0_pos, _) = run_trace(0.55, 1.2, false);
    let (span_neg_ang, f0_neg_ang, _) = run_trace(-0.55, 1.2, false);
    let (span_neg_vel, f0_neg_vel, _) = run_trace(0.55, -1.2, false);

    assert!(
        err_ll < 1e-12,
        "lossless 2D curved-nose string balance error {err_ll:.3e} >= 1e-12"
    );
    assert!(
        span_ll.to_degrees() >= 30.0 && span_pos.to_degrees() >= 30.0,
        "expected >= 30 deg continuous 2D force-angle rotation: ll={:.1} deg, diss={:.1} deg",
        span_ll.to_degrees(),
        span_pos.to_degrees()
    );
    assert!(span_neg_ang.to_degrees() >= 30.0 && span_neg_vel.to_degrees() >= 30.0);
    // Exact mirror symmetry: +angle -> (+fv, +fh), -angle -> (+fv, -fh), -pull_vel -> (-fv, -fh).
    assert!(f0_ll.0 > 0.0 && f0_ll.1 > 0.0);
    assert!(f0_pos.0 > 0.0 && f0_pos.1 > 0.0);
    assert!(f0_neg_ang.0 > 0.0 && f0_neg_ang.1 < 0.0);
    assert!(f0_neg_vel.0 < 0.0 && f0_neg_vel.1 < 0.0);
}

#[test]
fn pluck_exciter_full_coupled_2x2_energy_balance_and_passivity() {
    let sr = SR_48K;
    let dt = 1.0 / sr;
    let n_modes = 24;
    let f0 = 196.0_f64;
    let len_m = 0.65_f64;
    let make_bank = |mu: f64, detune: f64, beta: f64, lossless: bool| {
        let mut bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (1..=n_modes)
                    .map(|k| f0 * detune * k as f64 * (1.0 + 0.00018 * (k * k) as f64).sqrt())
                    .collect(),
                sigma_s_inv: (1..=n_modes).map(|k| 1.2 + 0.25 * k as f64).collect(),
                inv_mass: vec![1.0; n_modes],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )
        .unwrap();
        bank.set_lossless_audit(lossless);
        let norm = (2.0 / (mu * len_m)).sqrt();
        let shapes: Vec<f64> = (1..=n_modes)
            .map(|k| norm * (PI * k as f64 * beta).sin())
            .collect();
        let acc = ModalAccess::from_shapes(&shapes, &bank);
        (bank, acc)
    };

    // Deliberately unequal V/H mobility (`y_str_v != y_str_h`) + anisotropic cantilever + friction.
    for (label, lossless, mu_s, mu_k, pull_v) in [
        ("lossless_aniso", true, 0.32, 0.20, 1.2),
        ("dissipative_stribeck", false, 0.45, 0.25, 1.2),
        ("dissipative_stick_heavy", false, 0.90, 0.65, 0.25),
    ] {
        let (mut bv, av) = make_bank(0.0018, 1.0, 0.16, lossless);
        let (mut bh, ah) = make_bank(0.0064, 1.003, 0.29, lossless);
        let mut pluck = PluckExciter::new(2_400.0, 0.06, 4.0, 0.58)
            .with_slip_width_m(0.00028)
            .with_tip_mass_kg(3.5e-4)
            .with_string_radius_m(0.0004)
            .with_friction(mu_s, mu_k)
            .with_contact_stiffness_hertz(2.5e7)
            .with_bevel_angle_rad(0.65);
        pluck.lossless_audit = lossless;
        pluck.trigger(pull_v, 0.58, 4.0);

        let mut max_rel_err = 0.0_f64;
        let mut max_active_excess = 0.0_f64;
        let mut engaged_contact_steps = 0_usize;
        for step in 0..800 {
            let was_engaged = pluck.engaged;
            let e_before = bv.hamiltonian_energy_j()
                + bh.hamiltonian_energy_j()
                + pluck.hamiltonian_energy_j();
            let (fv, fh) = pluck.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
            assert!(
                fv.is_finite() && fh.is_finite(),
                "{label} step {step}: non-finite force"
            );
            if was_engaged && pluck.engaged {
                let (d_exc, w_base) = pluck.last_step_energy_terms();
                let d_str = if lossless {
                    0.0
                } else {
                    bv.midpoint_dissipation_j(dt) + bh.midpoint_dissipation_j(dt)
                };
                let d_total = d_str + d_exc;
                assert!(
                    d_exc >= -1e-18,
                    "{label} step {step}: negative exciter dissipation {d_exc:.3e}"
                );
                let e_after = bv.hamiltonian_energy_j()
                    + bh.hamiltonian_energy_j()
                    + pluck.hamiltonian_energy_j();
                let residual = (e_after - e_before) + d_total - w_base;
                let scale = e_before
                    .max(e_after)
                    .max(w_base.abs())
                    .max(d_total)
                    .max(1e-9);
                max_rel_err = max_rel_err.max(residual.abs() / scale);
                max_active_excess = max_active_excess.max(residual);
                if f64::hypot(fv, fh) > 1e-4 {
                    engaged_contact_steps += 1;
                }
            }
        }
        assert!(
            engaged_contact_steps >= 10,
            "{label}: too few engaged contact steps ({engaged_contact_steps})"
        );
        assert!(
            max_rel_err < 1e-12,
            "{label}: coupled 2x2 relative energy error {max_rel_err:.3e} >= 1e-12"
        );
        assert!(
            max_active_excess <= 1e-11,
            "{label}: active energy creation detected ({max_active_excess:.3e} J > 1e-11 J)"
        );
    }
}

#[test]
fn pluck_exciter_continuous_slip_threshold_sweep_bass_and_treble() {
    let sr = SR_48K;
    let dt = 1.0 / sr;
    let beta = 0.155_f64;
    let angle = 0.55_f64;
    let (sin_a, cos_a) = angle.sin_cos();
    let thresholds = [0.2_f64, 0.5, 1.0, 2.0, 4.0];

    for (label, f0, len_m, tension_n, inharm_b, string_r_m) in [
        ("guzheng_D2_bass", 73.416_192, 1.18, 112.0, 1.2e-5, 0.00058),
        (
            "guzheng_D6_treble",
            1_174.659_072,
            0.24,
            58.0,
            6.24e-5,
            0.00018,
        ),
    ] {
        let c_wave = 2.0 * len_m * f0;
        let mu = tension_n / (c_wave * c_wave);
        let n_modes = (((0.44 * sr).min(16_000.0) / f0).ceil() as usize).clamp(16, 128);
        let norm = (2.0 / (mu * len_m)).sqrt();
        let make_bank = |detune: f64| {
            let bank = ModalBank::from_spec(
                ModalBankSpec {
                    freq_hz: (1..=n_modes)
                        .map(|k| f0 * detune * k as f64 * (1.0 + inharm_b * (k * k) as f64).sqrt())
                        .collect(),
                    sigma_s_inv: (1..=n_modes)
                        .map(|k| 1.55 + 0.0024 * f0 * k as f64)
                        .collect(),
                    inv_mass: vec![1.0; n_modes],
                    discretization: ModalDiscretization::PrewarpedCayley,
                    nonlinear: None,
                },
                sr,
            )
            .unwrap();
            let shapes: Vec<f64> = (1..=n_modes)
                .map(|k| norm * (PI * k as f64 * (1.0 - beta)).sin())
                .collect();
            let acc = ModalAccess::from_shapes(&shapes, &bank);
            (bank, acc)
        };

        let k_string = tension_n / (len_m * beta * (1.0 - beta));
        let k_pick = 3_200.0_f64;
        let k_eff = (k_pick * k_string) / (k_pick + k_string);
        let draw_t = 0.0022_f64.max(0.38 / f0);

        let mut peaks = Vec::with_capacity(thresholds.len());
        for &f_slip in &thresholds {
            let (mut bv, av) = make_bank(1.0);
            let (mut bh, ah) = make_bank(1.00045);
            let pull_v = (f_slip / (k_eff * draw_t)).clamp(0.015, 9.0);
            let mut pluck = PluckExciter::new(k_pick, 0.055, f_slip, angle)
                .with_slip_width_m(0.00028)
                .with_tip_mass_kg(3.5e-4)
                .with_string_radius_m(string_r_m)
                .with_friction(0.32, 0.20)
                .with_contact_stiffness_hertz(2.5e7)
                .with_bevel_angle_rad(0.65);
            pluck.trigger(pull_v, angle, f_slip);

            let mut peak_f_par = 0.0_f64;
            for _ in 0..1_200 {
                let (fv, fh) = pluck.step_dual_pol(&mut bv, &av, &mut bh, &ah, dt);
                let f_par = cos_a * fv + sin_a * fh;
                peak_f_par = peak_f_par.max(f_par);
                if !pluck.engaged {
                    break;
                }
            }
            let ratio = peak_f_par / f_slip;
            assert!(
                (0.50..=2.20).contains(&ratio),
                "{label} f_slip={f_slip:.2} N: peak_f_par={peak_f_par:.3} N (ratio={ratio:.3}) drifted off target"
            );
            peaks.push(peak_f_par);
        }

        for i in 1..peaks.len() {
            assert!(
                peaks[i] > peaks[i - 1],
                "{label}: non-monotonic peak force across slip_threshold_n: {peaks:?}"
            );
        }
    }
}

#[test]
fn theorem1_coupled_quartic_sav_and_barrier_conserve_hamiltonian_and_cross_couple() {
    use amphion_core::phs::modal_bank::CoupledQuarticSav;

    let dt = 1.0 / SR_48K;
    let n = 16;
    let padded = pad_to_simd(n);
    let make_bank = |detune: f64| {
        let mut b = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (0..n).map(|k| 110.0 * detune * (k as f64 + 1.0)).collect(),
                sigma_s_inv: (0..n).map(|k| 1.5 + 0.3 * k as f64).collect(),
                inv_mass: vec![1.0; n],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            SR_48K,
        )
        .unwrap();
        b.set_lossless_audit(true);
        b
    };

    let shift_c0 = 1.0e-6;
    let tension_n = 100.0;
    // Preserve the original integrated modal slope weights n^2 / 2 at L = 1 m.
    let linear_mass_kg_m = 2.0 * PI * PI;
    let ea_eff = 5.0e7 + tension_n;
    let make_sav = |bv: &ModalBank, bh: &ModalBank| {
        CoupledQuarticSav::new(
            ea_eff,
            tension_n,
            linear_mass_kg_m,
            1.0,
            shift_c0,
            30.0,
            bv,
            bh,
        )
        .unwrap()
    };

    // 1. Verify strong cross-polarization potential at realistic ~3 mm deflection
    //    (at 110 Hz, omega ~= 691 rad/s so q ~= 2.1 corresponds to x = q/omega ~= 3 mm).
    let mut bv = make_bank(1.0);
    let mut bh = make_bank(1.0005);
    let mut kc = make_sav(&bv, &bh);
    assert!(
        CoupledQuarticSav::new(
            -1.0,
            tension_n,
            linear_mass_kg_m,
            1.0,
            shift_c0,
            0.0,
            &bv,
            &bh,
        )
        .is_err()
    );
    assert!(
        CoupledQuarticSav::new(ea_eff, tension_n, linear_mass_kg_m, 1.0, 0.0, 0.0, &bv, &bh,)
            .is_err()
    );
    assert!(
        CoupledQuarticSav::new(ea_eff, tension_n, f64::NAN, 1.0, shift_c0, 0.0, &bv, &bh,).is_err()
    );
    bv.q[0] = 2.0;
    bv.p[1] = 0.3;
    bh.q[0] = 2.5;
    bh.p[0] = -0.2;
    let v_both = kc.potential(&bv, &bh);
    let mut bv_only = bv.clone();
    let mut bh_only = bh.clone();
    bh_only.q.fill(0.0);
    let v_v = kc.potential(&bv_only, &bh_only);
    bv_only.q.fill(0.0);
    let v_h = kc.potential(&bv_only, &bh);
    let cross = v_both - v_v - v_h;
    assert!(
        cross > 0.25 * v_both.min(v_v + v_h),
        "expected strong exact-strain cross-polarization potential: v_both={v_both:.3e}, v_v={v_v:.3e}, v_h={v_h:.3e}"
    );

    // 2. Lossless coupled 2-polarization free evolution: < 1e-12 drift over 12,800 steps
    //    AND clear cross-polarization effect (whirling phase/frequency shift) vs decoupled h=0 run.
    let mut bv_dec = bv.clone();
    let mut bh_dec = make_bank(1.0005);
    let mut kc_dec = make_sav(&bv_dec, &bh_dec);
    kc.sync_from_state(&bv, &bh);
    kc_dec.sync_from_state(&bv_dec, &bh_dec);
    let e0 = bv.hamiltonian_energy_j() + bh.hamiltonian_energy_j() + kc.sav_energy_j();
    let mut max_drift = 0.0_f64;
    for _ in 0..AUDIT_STEPS {
        let d = kc.step_dual_pol(&mut bv, &mut bh, dt);
        assert_eq!(d, 0.0);
        let _ = kc_dec.step_dual_pol(&mut bv_dec, &mut bh_dec, dt);
        let e = bv.hamiltonian_energy_j() + bh.hamiltonian_energy_j() + kc.sav_energy_j();
        max_drift = max_drift.max((e - e0).abs() / e0);
    }
    assert!(
        max_drift < 1e-12,
        "CoupledQuarticSav lossless drift {max_drift:.3e} >= 1e-12"
    );
    let vert_diff: f64 =
        bv.q.iter()
            .zip(&bv_dec.q)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
    assert!(
        vert_diff > 1e-2,
        "CoupledQuarticSav exact-strain cross-polarization had negligible effect on vert state: {vert_diff:.3e}"
    );
    assert_eq!(kc.steps_executed, AUDIT_STEPS as u64);
    assert_eq!(bv.usage_counters().modal_sav_steps, AUDIT_STEPS as u64);
    assert_eq!(bh.usage_counters().modal_sav_steps, AUDIT_STEPS as u64);

    // 3. Simultaneous CoupledQuarticSav + UnilateralBarrierBedSav fret collision:
    //    lossless Hamiltonian conservation < 1e-12, r_kc moves dynamically (NOT frozen!),
    //    and dissipative mode satisfies exact power balance < 1e-12.
    let mut bv_f = make_bank(1.0);
    let mut bh_f = make_bank(1.0005);
    excite_bank(&mut bv_f, 0.35);
    excite_bank(&mut bh_f, 0.25);
    let mut kc_f = make_sav(&bv_f, &bh_f);
    kc_f.sync_from_state(&bv_f, &bh_f);
    let fret_shapes: Vec<f64> = (0..n)
        .map(|k| 2.0 * (PI * (k + 1) as f64 * 0.22).sin())
        .collect();
    let fret_acc = [ModalAccess::from_shapes(&fret_shapes, &bv_f)];
    let mut bed = UnilateralBarrierBedSav::new(1, 8.0e6, 1.8, 0.25);
    bed.lossless_audit = true;
    bed.clearance_m[0] = 1.0e-5; // tight clearance forces repeated collisions!
    let r_kc_init = kc_f.r_sav;
    let mut max_f = 0.0_f64;
    let mut max_r_kc_delta = 0.0_f64;
    let e0_f = bv_f.hamiltonian_energy_j()
        + bh_f.hamiltonian_energy_j()
        + kc_f.sav_energy_j()
        + bed.hamiltonian_energy_j();
    let mut max_drift_f = 0.0_f64;
    for _ in 0..AUDIT_STEPS {
        let (f_c, d_m, d_hc) =
            bed.step_bed_with_coupled_quartic_sav(&mut kc_f, &mut bv_f, &mut bh_f, &fret_acc, dt);
        assert_eq!(d_m, 0.0);
        assert_eq!(d_hc, 0.0);
        max_f = max_f.max(f_c);
        max_r_kc_delta = max_r_kc_delta.max((kc_f.r_sav - r_kc_init).abs());
        let e = bv_f.hamiltonian_energy_j()
            + bh_f.hamiltonian_energy_j()
            + kc_f.sav_energy_j()
            + bed.hamiltonian_energy_j();
        max_drift_f = max_drift_f.max((e - e0_f).abs() / e0_f);
    }
    assert!(max_f > 0.0, "coupled KC-SAV barrier never made contact");
    assert!(
        max_r_kc_delta > 1e-6,
        "CoupledQuarticSav r_sav froze during fret contact: delta={max_r_kc_delta:.3e}"
    );
    assert!(
        max_drift_f < 1e-12,
        "coupled KC-SAV + barrier lossless drift {max_drift_f:.3e} >= 1e-12"
    );

    // Dissipative power balance across active fret buzz + coupled KC-SAV.
    bv_f.set_lossless_audit(false);
    bh_f.set_lossless_audit(false);
    bed.lossless_audit = false;
    let mut max_g3 = 0.0_f64;
    let mut prev_e = bv_f.hamiltonian_energy_j()
        + bh_f.hamiltonian_energy_j()
        + kc_f.sav_energy_j()
        + bed.hamiltonian_energy_j();
    for _ in 0..4_800 {
        let (_, d_m, d_hc) =
            bed.step_bed_with_coupled_quartic_sav(&mut kc_f, &mut bv_f, &mut bh_f, &fret_acc, dt);
        assert!(d_m >= 0.0 && d_hc >= 0.0);
        let now_e = bv_f.hamiltonian_energy_j()
            + bh_f.hamiltonian_energy_j()
            + kc_f.sav_energy_j()
            + bed.hamiltonian_energy_j();
        let res = (now_e - prev_e + d_m + d_hc).abs();
        let scale = prev_e.max(now_e).max(1e-9);
        max_g3 = max_g3.max(res / scale);
        prev_e = now_e;
    }
    assert!(
        max_g3 < 1e-12,
        "coupled KC-SAV + barrier dissipative balance residual {max_g3:.3e} >= 1e-12"
    );

    // 4. Directly mutating pub friction fields to NaN in PluckExciter stays finite.
    let mut bv_nan = make_bank(1.0);
    let mut bh_nan = make_bank(1.0008);
    bv_nan.set_lossless_audit(false);
    bh_nan.set_lossless_audit(false);
    let acc_v = ModalAccess::from_shapes(&vec![1.0; padded][..n], &bv_nan);
    let acc_h = ModalAccess::from_shapes(&vec![1.0; padded][..n], &bh_nan);
    let mut pluck = PluckExciter::new(2_000.0, 0.06, 3.0, 0.55);
    pluck.trigger(1.2, 0.55, 3.0);
    pluck.friction_mu_kinetic = f64::NAN;
    pluck.friction_mu_static = f64::NAN;
    for _ in 0..256 {
        let (fv, fh) = pluck.step_dual_pol(&mut bv_nan, &acc_v, &mut bh_nan, &acc_h, dt);
        assert!(
            fv.is_finite() && fh.is_finite(),
            "NaN friction leaked non-finite force"
        );
    }
}
