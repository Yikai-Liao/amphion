//! 2D curved-bight Reissner-Mindlin ribbed soundboard FEM solver and modal-bank builder.
//!
//! Delegates all dense symmetric linear algebra (`cholesky_lower_clamped`,
//! `invert_lower_triangular`, `symmetric_eigen_tred2_tql2`) to [`crate::math::eigen`].

mod assembly;
mod radiation;

use super::piano_spec::{
    FDN_CHANNELS, FDN_DELAY_SAMPLES, NUM_KEYS, PianoPhysicalSpec, RR_NX, RR_NY, SB_MODES, SR_HOST,
};
use crate::math::{eigen, geometry::eval_smooth_rim_y};
use crate::phs::cavity_fdn::apply_unitary_mixer;
use crate::phs::{FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, UnitaryFdnBank};
use assembly::{
    BasisPoint, add_cavity_ribs_and_bridges, assemble_panel_matrices, compute_mindlin_rotations,
    eval_basis_point,
};
use radiation::{compute_c4_mobility, compute_patch_sinc_rayleigh, verify_eigen_quality};
use std::f64::consts::{PI, SQRT_2};
use std::thread;
use std::time::Instant;

const MAX_FDN_SR: f64 = 192_000.0;

/// Diagnostic summary of the solved 560-mode Reissner-Mindlin generalized eigenproblem.
#[derive(Clone, Debug)]
pub struct SoundboardEigenDiagnostics {
    /// Number of Rayleigh-Ritz basis functions solved (`560`).
    pub rr_modes: usize,
    /// Lowest 10 soundboard eigenfrequencies (`Hz`).
    pub lowest_freqs_hz: Vec<f64>,
    /// Highest solved soundboard eigenfrequency (`Hz`).
    pub highest_rr_freq_hz: f64,
    /// Maximum relative generalized residual `||K xi - lambda M xi|| / ||K xi||`.
    pub max_relative_eigen_residual: f64,
    /// Maximum `M`-orthonormality error `max |xi_i^T M xi_j - delta_ij|`.
    pub max_mass_orthonormality_err: f64,
    /// Mean C4 bridge driving-point mobility across 100..3000 Hz (`m / (N*s)`).
    pub mean_mobility_c4_m_ns: f64,
    /// Wall-clock startup solve duration (`ms`).
    pub startup_solve_ms: f64,
}

/// Solved continuous-time 560-mode Reissner-Mindlin soundboard and Rayleigh radiation operators.
#[derive(Clone, Debug)]
pub struct SoundboardModel {
    /// Sorted ascending modal eigenfrequencies (`Hz`).
    pub freqs_hz: [f64; SB_MODES],
    /// Rayleigh-quotient viscoelastic loss factor `eta_i` per mode.
    pub loss_eta: [f64; SB_MODES],
    /// Uncalibrated Patch-Sinc left velocity radiation weights (`Pa / (m/s)`).
    pub base_rad_lv: [f64; SB_MODES],
    /// Uncalibrated Patch-Sinc left displacement radiation weights (`Pa / m`).
    pub base_rad_ld: [f64; SB_MODES],
    /// Uncalibrated Patch-Sinc right velocity radiation weights (`Pa / (m/s)`).
    pub base_rad_rv: [f64; SB_MODES],
    /// Uncalibrated Patch-Sinc right displacement radiation weights (`Pa / m`).
    pub base_rad_rd: [f64; SB_MODES],
    /// Vertical bridge coupling mode shapes `[NUM_KEYS][SB_MODES]`.
    pub key_phi: Vec<[f64; SB_MODES]>,
    /// Horizontal bridge-pin rocking mode shapes `[NUM_KEYS][SB_MODES]`.
    pub key_phi_h: Vec<[f64; SB_MODES]>,
    /// RMS base velocity radiation weight across all 560 core modes.
    pub mean_rad_vel_rms: f64,
    /// Mean C4 bridge driving-point mobility (`m / (N*s)`).
    pub mean_mobility_c4_m_ns: f64,
    /// Startup FEM + Rayleigh wall-clock solve time (`ms`).
    pub startup_solve_ms: f64,
}

/// Evaluates bridge coordinates `(u, v, f_bar_hz)` for 0-based piano key index `ki`.
pub fn bridge_coord(spec: &PianoPhysicalSpec, ki: usize) -> (f64, f64, f64) {
    if ki < 24 {
        let s = ki as f64 / 23.0;
        (
            0.35 + 0.22 * s,
            0.43 + 0.20 * s,
            spec.ribs_bridge.bridge_cutoff_bass_hz * (0.75 + 0.65 * s),
        )
    } else {
        let s = (ki - 24) as f64 / 63.0;
        (
            0.29 + 0.56 * s,
            0.35 + 0.46 * s.powf(0.90),
            spec.ribs_bridge.bridge_cutoff_bass_hz * 1.4
                + spec.ribs_bridge.bridge_cutoff_treble_hz * s,
        )
    }
}

impl SoundboardModel {
    /// Solves the 2D Mindlin-Reissner curved-bight ribbed soundboard and Patch-Sinc radiation.
    pub fn solve(spec: &PianoPhysicalSpec, sr: f64) -> Result<Self, &'static str> {
        let (model, _) = solve_internal(spec, sr, false)?;
        Ok(model)
    }

    /// Solves the soundboard and computes full `560x560` eigenresidual and M-orthonormality audits.
    pub fn solve_with_diagnostics(
        spec: &PianoPhysicalSpec,
        sr: f64,
    ) -> Result<(Self, SoundboardEigenDiagnostics), &'static str> {
        let (model, diag) = solve_internal(spec, sr, true)?;
        Ok((model, diag.expect("diagnostics requested")))
    }

    /// Builds the 560-mode `ExactZoh` [`ModalBank`] from solved continuous frequencies and losses.
    pub fn build_core_modal_bank(&self, sr: f64) -> Result<ModalBank, &'static str> {
        let sigma_s_inv: Vec<f64> = self
            .freqs_hz
            .iter()
            .zip(self.loss_eta.iter())
            .map(|(&f, &eta)| 0.5 * eta * (2.0 * PI * f))
            .collect();
        ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: self.freqs_hz.to_vec(),
                sigma_s_inv,
                inv_mass: vec![1.0; SB_MODES],
                discretization: ModalDiscretization::ExactZoh,
                nonlinear: None,
            },
            sr,
        )
    }

    /// Builds the core 64-channel unitary FWHT [`UnitaryFdnBank`] coupled to 64 core board modes.
    pub fn build_core_fdn(
        &self,
        spec: &PianoPhysicalSpec,
        sr: f64,
    ) -> Result<(UnitaryFdnBank, [usize; FDN_CHANNELS]), &'static str> {
        let mut live_top = SB_MODES - 1;
        while live_top > 64 && self.freqs_hz[live_top] > 7600.0 {
            live_top -= 1;
        }
        let (mut sb_idx, mut delays_s, mut rt60s) = (
            [0usize; FDN_CHANNELS],
            [0.0; FDN_CHANNELS],
            [0.0; FDN_CHANNELS],
        );
        let (mut angles, mut rad_l, mut rad_r) = (
            [0.0; FDN_CHANNELS],
            [0.0; FDN_CHANNELS],
            [0.0; FDN_CHANNELS],
        );
        for c in 0..FDN_CHANNELS {
            let frac = c as f64 / (FDN_CHANNELS - 1) as f64;
            let idx = (4 + (frac * (live_top - 6) as f64).round() as usize).min(SB_MODES - 1);
            sb_idx[c] = idx;
            let fc = self.freqs_hz[idx].max(50.0);
            let band_shape = 1.0 / (1.0 + (fc / 4200.0).powi(2)).sqrt();
            angles[c] = (spec.radiation.room_fdn_coupling * band_shape).clamp(0.0, 0.65);
            let hf_ratio = fc / spec.radiation.room_fdn_hf_damping_hz.max(400.0);
            rt60s[c] = (spec.radiation.room_fdn_t60_s / (1.0 + hf_ratio.powf(1.25))).max(0.06);
            delays_s[c] = FDN_DELAY_SAMPLES[c] as f64 / SR_HOST;
            let ang_lr = (c as f64 + 0.5) * PI * 0.618_033_988_749_894_9 * 2.0;
            let wet = spec.radiation.room_fdn_wet_mix * self.mean_rad_vel_rms
                / (FDN_CHANNELS as f64).sqrt();
            (rad_l[c], rad_r[c]) = (
                wet * ang_lr.cos() * band_shape,
                wet * ang_lr.sin() * band_shape,
            );
        }
        apply_unitary_mixer(FdnMixerKind::Fwht64, &mut rad_l);
        apply_unitary_mixer(FdnMixerKind::Fwht64, &mut rad_r);
        let mut fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht64,
            &delays_s,
            &rt60s,
            0.0,
            sr,
            sr.max(MAX_FDN_SR),
        )?;
        for c in 0..FDN_CHANNELS {
            fdn.set_port_angle(c, angles[c]);
            (fdn.rad_l[c], fdn.rad_r[c]) = (rad_l[c], rad_r[c]);
        }
        Ok((fdn, sb_idx))
    }
}

fn solve_internal(
    spec: &PianoPhysicalSpec,
    sr: f64,
    with_diag: bool,
) -> Result<(SoundboardModel, Option<SoundboardEigenDiagnostics>), &'static str> {
    let t0 = Instant::now();
    let n_threads = spec.solver.worker_threads.max(1);
    let rot_r = compute_mindlin_rotations(spec);
    let (mut k_mat, mut kl_mat, mut m_mat, vol) = assemble_panel_matrices(spec, &rot_r, n_threads);
    add_cavity_ribs_and_bridges(spec, &vol, &mut k_mat, &mut kl_mat, &mut m_mat);
    add_rim_clamping_and_symmetrize(spec, &mut k_mat, &mut kl_mat, &mut m_mat);
    let (evals, xi_cols) = solve_generalized_eigen(&k_mat, &m_mat, n_threads)?;
    let (raw_freqs, raw_etas) = extract_modal_freqs_and_etas(&evals, &xi_cols, &kl_mat);
    let (raw_phi, raw_phi_h) = project_bridge_couplings(spec, sr, &raw_freqs, &xi_cols);
    let mut perm: Vec<usize> = (0..SB_MODES).collect();
    perm.sort_by(|&a, &b| raw_freqs[a].total_cmp(&raw_freqs[b]));

    let mean_mob = compute_c4_mobility(&raw_freqs, &raw_etas, &raw_phi[39]);
    let (base_rad_lv, base_rad_ld, base_rad_rv, base_rad_rd) =
        compute_patch_sinc_rayleigh(spec, sr, &perm, &raw_freqs, &xi_cols, n_threads);
    let (freqs_hz, loss_eta, key_phi, key_phi_h) =
        reorder_modal_tables(&perm, &raw_freqs, &raw_etas, &raw_phi, &raw_phi_h);
    let mean_rad_vel_rms = (base_rad_lv
        .iter()
        .zip(base_rad_rv.iter())
        .map(|(l, r)| 0.5 * (l * l + r * r))
        .sum::<f64>()
        / SB_MODES as f64)
        .sqrt()
        .max(1.0e-4);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let diag = with_diag.then(|| {
        let (max_res, max_ortho) = verify_eigen_quality(&raw_freqs, &xi_cols, &k_mat, &m_mat);
        SoundboardEigenDiagnostics {
            rr_modes: SB_MODES,
            lowest_freqs_hz: freqs_hz[..10].to_vec(),
            highest_rr_freq_hz: freqs_hz[SB_MODES - 1],
            max_relative_eigen_residual: max_res,
            max_mass_orthonormality_err: max_ortho,
            mean_mobility_c4_m_ns: mean_mob,
            startup_solve_ms: elapsed_ms,
        }
    });
    let model = SoundboardModel {
        freqs_hz,
        loss_eta,
        base_rad_lv,
        base_rad_ld,
        base_rad_rv,
        base_rad_rd,
        key_phi,
        key_phi_h,
        mean_rad_vel_rms,
        mean_mobility_c4_m_ns: mean_mob,
        startup_solve_ms: elapsed_ms,
    };
    Ok((model, diag))
}

fn extract_modal_freqs_and_etas(
    evals: &[f64],
    xi_cols: &[f64],
    kl_mat: &[f64],
) -> ([f64; SB_MODES], [f64; SB_MODES]) {
    let (mut freqs, mut etas) = ([0.0; SB_MODES], [0.0; SB_MODES]);
    for i in 0..SB_MODES {
        let lam = evals[i].max(1.0);
        freqs[i] = lam.sqrt() / (2.0 * PI);
        let xi = &xi_cols[i * SB_MODES..(i + 1) * SB_MODES];
        let mut loss_num = 0.0_f64;
        for (r, &xr) in xi.iter().enumerate() {
            let row = &kl_mat[r * SB_MODES..(r + 1) * SB_MODES];
            loss_num += xr * row.iter().zip(xi).map(|(a, b)| a * b).sum::<f64>();
        }
        etas[i] = (loss_num / lam).clamp(0.006, 0.14);
    }
    (freqs, etas)
}

type OrderedModalTables = (
    [f64; SB_MODES],
    [f64; SB_MODES],
    Vec<[f64; SB_MODES]>,
    Vec<[f64; SB_MODES]>,
);

fn reorder_modal_tables(
    perm: &[usize],
    raw_freqs: &[f64; SB_MODES],
    raw_etas: &[f64; SB_MODES],
    raw_phi: &[[f64; SB_MODES]],
    raw_phi_h: &[[f64; SB_MODES]],
) -> OrderedModalTables {
    let (mut freqs, mut etas) = ([0.0; SB_MODES], [0.0; SB_MODES]);
    for (si, &oi) in perm.iter().enumerate() {
        (freqs[si], etas[si]) = (raw_freqs[oi], raw_etas[oi]);
    }
    let (mut key_phi, mut key_phi_h) = (
        vec![[0.0; SB_MODES]; NUM_KEYS],
        vec![[0.0; SB_MODES]; NUM_KEYS],
    );
    for ki in 0..NUM_KEYS {
        for (si, &oi) in perm.iter().enumerate() {
            (key_phi[ki][si], key_phi_h[ki][si]) = (raw_phi[ki][oi], raw_phi_h[ki][oi]);
        }
    }
    (freqs, etas, key_phi, key_phi_h)
}

fn solve_generalized_eigen(
    k_mat: &[f64],
    m_mat: &[f64],
    n_threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let l_chol = eigen::cholesky_lower_clamped(SB_MODES, m_mat, 1.0e-15)?;
    let l_inv = eigen::invert_lower_triangular(SB_MODES, &l_chol)?;
    let mut temp_lk = vec![0.0_f64; SB_MODES * SB_MODES];
    let chunk = SB_MODES.div_ceil(n_threads);
    thread::scope(|s| {
        for (cid, slice) in temp_lk.chunks_mut(chunk * SB_MODES).enumerate() {
            let (r0, li) = (cid * chunk, &l_inv);
            s.spawn(move || {
                for (r, out_row) in slice.chunks_exact_mut(SB_MODES).enumerate() {
                    let i = r0 + r;
                    for (j, cell) in out_row.iter_mut().enumerate() {
                        *cell = (0..=i)
                            .map(|k| li[i * SB_MODES + k] * k_mat[k * SB_MODES + j])
                            .sum();
                    }
                }
            });
        }
    });
    let mut k_tilde = vec![0.0_f64; SB_MODES * SB_MODES];
    thread::scope(|s| {
        for (cid, slice) in k_tilde.chunks_mut(chunk * SB_MODES).enumerate() {
            let (r0, tlk, li) = (cid * chunk, &temp_lk, &l_inv);
            s.spawn(move || {
                for (r, out_row) in slice.chunks_exact_mut(SB_MODES).enumerate() {
                    let i = r0 + r;
                    for (j, cell) in out_row.iter_mut().take(i + 1).enumerate() {
                        *cell = (0..=j)
                            .map(|k| tlk[i * SB_MODES + k] * li[j * SB_MODES + k])
                            .sum();
                    }
                }
            });
        }
    });
    for a in 0..SB_MODES {
        for b in 0..a {
            k_tilde[b * SB_MODES + a] = k_tilde[a * SB_MODES + b];
        }
    }
    let (evals, y_cols) = eigen::symmetric_eigen_tred2_tql2(SB_MODES, &k_tilde)?;
    let mut xi_cols = vec![0.0_f64; SB_MODES * SB_MODES];
    for mode_i in 0..SB_MODES {
        let y_col = &y_cols[mode_i * SB_MODES..(mode_i + 1) * SB_MODES];
        let out = &mut xi_cols[mode_i * SB_MODES..(mode_i + 1) * SB_MODES];
        for (row, slot) in out.iter_mut().enumerate() {
            *slot = y_col
                .iter()
                .enumerate()
                .skip(row)
                .map(|(k, &yk)| l_inv[k * SB_MODES + row] * yk)
                .sum();
        }
    }
    Ok((evals, xi_cols))
}

fn project_bridge_couplings(
    spec: &PianoPhysicalSpec,
    sr: f64,
    raw_freqs: &[f64; SB_MODES],
    xi_cols: &[f64],
) -> (Vec<[f64; SB_MODES]>, Vec<[f64; SB_MODES]>) {
    let (mut phi_v, mut phi_h) = (
        vec![[0.0; SB_MODES]; NUM_KEYS],
        vec![[0.0; SB_MODES]; NUM_KEYS],
    );
    let mut bp = BasisPoint::zeroed();
    for ki in 0..NUM_KEYS {
        let (u, v_raw, f_bar) = bridge_coord(spec, ki);
        let v = v_raw.clamp(0.04, 0.95);
        let (y_r, _, _) = eval_smooth_rim_y(
            u,
            spec.panel.length_x_m,
            spec.panel.width_y_m,
            spec.panel.bight_curve_depth,
            spec.panel.bight_curve_exp,
        );
        let (h_br, tb_ang) = if ki < 24 {
            (
                spec.ribs_bridge.bass_bridge_height_m,
                (0.20 * y_r).atan2(0.22 * spec.panel.length_x_m),
            )
        } else {
            let s = (ki - 24) as f64 / 63.0;
            (
                spec.ribs_bridge.treble_bridge_height_m
                    * (1.0 - spec.ribs_bridge.treble_bridge_taper * s),
                (0.46 * 0.90 * y_r).atan2(0.56 * spec.panel.length_x_m),
            )
        };
        let (nx_b, ny_b) = (-tb_ang.sin(), tb_ang.cos());
        eval_basis_point(spec, u, v, &mut bp);
        let rock_arm = 0.5 * h_br * spec.ribs_bridge.bridge_horiz_admittance_ratio;
        for (i, &fm) in raw_freqs.iter().enumerate() {
            if fm >= 0.45 * sr {
                continue;
            }
            let xi = &xi_cols[i * SB_MODES..(i + 1) * SB_MODES];
            let (mut ph, mut dph_dn) = (0.0, 0.0);
            for a in 0..SB_MODES {
                ph += xi[a] * bp.psi[a];
                dph_dn += xi[a] * (nx_b * bp.px[a] + ny_b * bp.py[a]);
            }
            let tf_v = 1.0 / (1.0 + (fm / f_bar).powi(2)).powf(0.55);
            let tf_h = 1.0 / (1.0 + (fm / (0.85 * f_bar)).powi(2)).powf(0.65);
            phi_v[ki][i] = ph * tf_v;
            phi_h[ki][i] = (rock_arm * dph_dn * tf_h).clamp(-4.0, 4.0);
        }
    }
    (phi_v, phi_h)
}

fn add_rim_clamping_and_symmetrize(
    spec: &PianoPhysicalSpec,
    k_mat: &mut [f64],
    kl_mat: &mut [f64],
    m_mat: &mut [f64],
) {
    let p = &spec.panel;
    let nqx = spec.solver.quad_nx.max(32);
    let ds = p.length_x_m / nqx as f64;
    for ix in 0..nqx {
        let u = (ix as f64 + 0.5) / nqx as f64;
        let (y_r, _, _) = eval_smooth_rim_y(
            u,
            p.length_x_m,
            p.width_y_m,
            p.bight_curve_depth,
            p.bight_curve_exp,
        );
        for sign_edge in [1.0_f64, -1.0_f64] {
            let mut dn = [0.0_f64; SB_MODES];
            for m in 0..RR_NX {
                let su_m = SQRT_2 * ((m + 1) as f64 * PI * u).sin();
                for n in 0..RR_NY {
                    let par = if sign_edge < 0.0 && (n + 1) % 2 == 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    dn[m * RR_NY + n] = su_m * SQRT_2 * (n + 1) as f64 * PI * par / y_r;
                }
            }
            for a in 0..SB_MODES {
                let row = a * SB_MODES;
                for b in 0..=a {
                    let ke = p.rim_rot_stiffness_nm_rad_m * ds * dn[a] * dn[b];
                    k_mat[row + b] += ke;
                    kl_mat[row + b] += spec.ribs_bridge.bridge_loss_eta * ke;
                }
            }
        }
    }
    for a in 0..SB_MODES {
        for b in 0..a {
            k_mat[b * SB_MODES + a] = k_mat[a * SB_MODES + b];
            kl_mat[b * SB_MODES + a] = kl_mat[a * SB_MODES + b];
            m_mat[b * SB_MODES + a] = m_mat[a * SB_MODES + b];
        }
    }
}
