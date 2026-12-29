//! Shared 2D curved-bight Reissner-Mindlin ribbed soundboard FEM solver and modal-bank builder.
//!
//! # Information Hiding & Invariants
//! - **Hides**: Curved-bight coordinate mapping, orthotropic Reissner-Mindlin shear condensation,
//!   parallel quadrature assembly of `(K, K_loss, M)`, cavity/rib/bridge/rim contributions, dense
//!   generalized eigensolve `K xi = lambda M xi` (delegated to [`crate::math::eigen`]), and
//!   Patch-Sinc anti-aliased Rayleigh stereo radiation with rim dipole & lid specular reflection.
//! - **Contract**: Parameterized over arbitrary `(rr_nx, rr_ny)` mode grids and arbitrary
//!   per-key [`BridgeKeyPoint`] layouts via [`SoundboardFemConfig`], serving [`super::ConcertPiano`],
//!   [`super::Harpsichord`], and future ribbed-soundboard keyboard instruments identically.
//! - **Failure**: Returns `Err(&'static str)` on degenerate grids, empty bridge tables, non-positive
//!   sample rates, or non-SPD mass matrices.

mod assembly;
mod radiation;

use super::piano_spec::{
    FDN_CHANNELS, FDN_DELAY_SAMPLES, NUM_KEYS, PianoPhysicalSpec, RR_NX, RR_NY,
    RadiationAndCavitySpec, RibAndBridgeSpec, SR_HOST, SolverConfigSpec, SoundboardPanelSpec,
};
use crate::math::{eigen, geometry::eval_smooth_rim_y};
use crate::phs::cavity_fdn::apply_unitary_mixer;
use crate::phs::{FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, UnitaryFdnBank};
use assembly::{
    BasisPoint, add_cavity_ribs_and_bridges, assemble_panel_matrices, compute_mindlin_rotations,
    eval_basis_point,
};
use radiation::{compute_patch_sinc_rayleigh, compute_ref_mobility, verify_eigen_quality};
use std::f64::consts::{PI, SQRT_2};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

const MAX_FDN_SR: f64 = 192_000.0;

/// Per-key physical bridge position, cross-section, tangent angle, and transfer cutoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeKeyPoint {
    /// Normalized longitudinal bridge position `u in (0, 1)`.
    pub u: f64,
    /// Normalized lateral bridge position `v in (0, 1)` across the curved bight.
    pub v: f64,
    /// Bridge cross-section width (`m`).
    pub width_m: f64,
    /// Bridge cross-section height (`m`).
    pub height_m: f64,
    /// Effective bridge arc length represented by this key (`m`).
    pub segment_len_m: f64,
    /// Local bridge tangent angle in the `(x, y)` soundboard plane (`rad`).
    pub tangent_angle_rad: f64,
    /// Bridge transfer-function roll-off frequency (`Hz`).
    pub cutoff_hz: f64,
    /// Horizontal bridge-pin rocking admittance ratio.
    pub horiz_admittance_ratio: f64,
}

/// Instrument-agnostic continuous SI geometry & material configuration for [`SoundboardModel`].
#[derive(Clone, Copy, Debug)]
pub struct SoundboardFemConfig<'a> {
    /// Orthotropic spruce soundboard panel geometry & elastic/loss constants.
    pub panel: &'a SoundboardPanelSpec,
    /// Rib & bridge material and cross-section defaults.
    pub ribs_bridge: &'a RibAndBridgeSpec,
    /// Air cavity, rim diffraction, open lid, microphone, and FDN parameters.
    pub radiation: &'a RadiationAndCavitySpec,
    /// Quadrature, radiation grid, and worker thread configuration.
    pub solver: &'a SolverConfigSpec,
    /// Rayleigh-Ritz basis count along x (`rr_nx * rr_ny = n_modes`).
    pub rr_nx: usize,
    /// Rayleigh-Ritz basis count along y.
    pub rr_ny: usize,
    /// Per-key curved bridge layout along the soundboard (`len == num_keys`).
    pub bridge_points: &'a [BridgeKeyPoint],
    /// Key index used to compute reference driving-point mobility diagnostics.
    pub mobility_ref_key: usize,
}

impl SoundboardFemConfig<'_> {
    /// Total number of Rayleigh-Ritz FEM modes (`rr_nx * rr_ny`).
    #[inline]
    pub const fn n_modes(&self) -> usize {
        self.rr_nx * self.rr_ny
    }
}

/// Diagnostic summary of the solved Reissner-Mindlin generalized eigenproblem.
#[derive(Clone, Debug)]
pub struct SoundboardEigenDiagnostics {
    /// Number of Rayleigh-Ritz basis functions solved (`rr_nx * rr_ny`).
    pub rr_modes: usize,
    /// Lowest 10 soundboard eigenfrequencies (`Hz`).
    pub lowest_freqs_hz: Vec<f64>,
    /// Highest solved soundboard eigenfrequency (`Hz`).
    pub highest_rr_freq_hz: f64,
    /// Maximum relative generalized residual `||K xi - lambda M xi|| / ||K xi||`.
    pub max_relative_eigen_residual: f64,
    /// Maximum `M`-orthonormality error `max |xi_i^T M xi_j - delta_ij|`.
    pub max_mass_orthonormality_err: f64,
    /// Mean reference-key (e.g. C4) bridge driving-point mobility across 100..3000 Hz (`m / (N*s)`).
    pub mean_mobility_c4_m_ns: f64,
    /// Wall-clock startup solve duration (`ms`).
    pub startup_solve_ms: f64,
}

/// Solved continuous-time Reissner-Mindlin soundboard and Patch-Sinc Rayleigh radiation operators.
#[derive(Clone, Debug)]
pub struct SoundboardModel {
    /// Number of solved Rayleigh-Ritz modes (`rr_nx * rr_ny`).
    pub n_modes: usize,
    /// Sorted ascending modal eigenfrequencies (`Hz`, `[n_modes]`).
    pub freqs_hz: Box<[f64]>,
    /// Rayleigh-quotient viscoelastic loss factor `eta_i` per mode (`[n_modes]`).
    pub loss_eta: Box<[f64]>,
    /// Uncalibrated Patch-Sinc left velocity radiation weights (`Pa / (m/s)`, `[n_modes]`).
    pub base_rad_lv: Box<[f64]>,
    /// Uncalibrated Patch-Sinc left displacement radiation weights (`Pa / m`, `[n_modes]`).
    pub base_rad_ld: Box<[f64]>,
    /// Uncalibrated Patch-Sinc right velocity radiation weights (`Pa / (m/s)`, `[n_modes]`).
    pub base_rad_rv: Box<[f64]>,
    /// Uncalibrated Patch-Sinc right displacement radiation weights (`Pa / m`, `[n_modes]`).
    pub base_rad_rd: Box<[f64]>,
    /// Vertical bridge coupling mode shapes `[num_keys][n_modes]`.
    pub key_phi: Vec<Box<[f64]>>,
    /// Horizontal bridge-pin rocking mode shapes `[num_keys][n_modes]`.
    pub key_phi_h: Vec<Box<[f64]>>,
    /// RMS base velocity radiation weight across all solved core modes.
    pub mean_rad_vel_rms: f64,
    /// Mean reference-key bridge driving-point mobility (`m / (N*s)`).
    pub mean_mobility_c4_m_ns: f64,
    /// Startup FEM + Rayleigh wall-clock solve time (`ms`).
    pub startup_solve_ms: f64,
}

/// Evaluates bridge coordinates `(u, v, f_bar_hz)` for 0-based concert-grand piano key index `ki`.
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

/// Builds the 88-key overstrung bass/treble [`BridgeKeyPoint`] layout for [`PianoPhysicalSpec`].
pub fn build_piano_bridge_points(spec: &PianoPhysicalSpec) -> Vec<BridgeKeyPoint> {
    let (p, rb) = (&spec.panel, &spec.ribs_bridge);
    let mut pts = Vec::with_capacity(NUM_KEYS);
    for ki in 0..NUM_KEYS {
        let (u, v_raw, cutoff_hz) = bridge_coord(spec, ki);
        let (y_r, _, _) = eval_smooth_rim_y(
            u,
            p.length_x_m,
            p.width_y_m,
            p.bight_curve_depth,
            p.bight_curve_exp,
        );
        let (width_m, height_m, segment_len_m, tangent_angle_rad) = if ki < 24 {
            (
                rb.bass_bridge_width_m,
                rb.bass_bridge_height_m,
                0.44 / 24.0,
                (0.20 * y_r).atan2(0.22 * p.length_x_m),
            )
        } else {
            let s = (ki - 24) as f64 / 63.0;
            (
                rb.treble_bridge_width_m,
                rb.treble_bridge_height_m * (1.0 - rb.treble_bridge_taper * s),
                1.18 / 64.0,
                (0.46 * 0.90 * y_r).atan2(0.56 * p.length_x_m),
            )
        };
        pts.push(BridgeKeyPoint {
            u,
            v: v_raw,
            width_m,
            height_m,
            segment_len_m,
            tangent_angle_rad,
            cutoff_hz,
            horiz_admittance_ratio: rb.bridge_horiz_admittance_ratio,
        });
    }
    pts
}

impl SoundboardModel {
    /// Solves a general 2D Mindlin-Reissner curved-bight ribbed soundboard and Patch-Sinc radiation.
    pub fn solve_general(cfg: &SoundboardFemConfig<'_>, sr: f64) -> Result<Self, &'static str> {
        let (model, _) = solve_internal(cfg, sr, false)?;
        Ok(model)
    }

    /// Solves a general soundboard and computes full eigenresidual and M-orthonormality diagnostics.
    pub fn solve_general_with_diagnostics(
        cfg: &SoundboardFemConfig<'_>,
        sr: f64,
    ) -> Result<(Self, SoundboardEigenDiagnostics), &'static str> {
        let (model, diag) = solve_internal(cfg, sr, true)?;
        Ok((model, diag.expect("diagnostics requested")))
    }

    /// Solves the 560-mode concert-grand piano soundboard from [`PianoPhysicalSpec`].
    pub fn solve(spec: &PianoPhysicalSpec, sr: f64) -> Result<Self, &'static str> {
        let bridge_points = build_piano_bridge_points(spec);
        let cfg = SoundboardFemConfig {
            panel: &spec.panel,
            ribs_bridge: &spec.ribs_bridge,
            radiation: &spec.radiation,
            solver: &spec.solver,
            rr_nx: RR_NX,
            rr_ny: RR_NY,
            bridge_points: &bridge_points,
            mobility_ref_key: 39,
        };
        Self::solve_general(&cfg, sr)
    }

    /// Solves the 560-mode concert-grand soundboard with full eigenresidual and M-orthonormality audits.
    pub fn solve_with_diagnostics(
        spec: &PianoPhysicalSpec,
        sr: f64,
    ) -> Result<(Self, SoundboardEigenDiagnostics), &'static str> {
        let bridge_points = build_piano_bridge_points(spec);
        let cfg = SoundboardFemConfig {
            panel: &spec.panel,
            ribs_bridge: &spec.ribs_bridge,
            radiation: &spec.radiation,
            solver: &spec.solver,
            rr_nx: RR_NX,
            rr_ny: RR_NY,
            bridge_points: &bridge_points,
            mobility_ref_key: 39,
        };
        Self::solve_general_with_diagnostics(&cfg, sr)
    }

    /// Builds an `ExactZoh` [`ModalBank`] from solved continuous frequencies and losses.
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
                inv_mass: vec![1.0; self.n_modes],
                discretization: ModalDiscretization::ExactZoh,
                nonlinear: None,
            },
            sr,
        )
    }

    /// Builds the core 64-channel unitary FWHT [`UnitaryFdnBank`], coupled mode indices, and
    /// base 48 kHz port angles (applying `sqrt(48_000 / sr)` scaling for SR-invariant drain).
    pub fn build_core_fdn_with_angles(
        &self,
        rad: &RadiationAndCavitySpec,
        sr: f64,
    ) -> Result<(UnitaryFdnBank, [usize; FDN_CHANNELS], [f64; FDN_CHANNELS]), &'static str> {
        let n_modes = self.n_modes;
        let mut live_top = n_modes.saturating_sub(1);
        while live_top > FDN_CHANNELS && self.freqs_hz[live_top] > 7600.0 {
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
        let span = live_top.saturating_sub(6).max(1);
        for c in 0..FDN_CHANNELS {
            let frac = c as f64 / (FDN_CHANNELS - 1) as f64;
            let idx = (4 + (frac * span as f64).round() as usize).min(n_modes - 1);
            sb_idx[c] = idx;
            let fc = self.freqs_hz[idx].max(50.0);
            let band_shape = 1.0 / (1.0 + (fc / 4200.0).powi(2)).sqrt();
            angles[c] = (rad.room_fdn_coupling * band_shape).clamp(0.0, 0.65);
            let hf_ratio = fc / rad.room_fdn_hf_damping_hz.max(400.0);
            rt60s[c] = (rad.room_fdn_t60_s / (1.0 + hf_ratio.powf(1.25))).max(0.06);
            delays_s[c] = FDN_DELAY_SAMPLES[c] as f64 / SR_HOST;
            let ang_lr = (c as f64 + 0.5) * PI * 0.618_033_988_749_894_9 * 2.0;
            let wet = rad.room_fdn_wet_mix * self.mean_rad_vel_rms / (FDN_CHANNELS as f64).sqrt();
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
        let sr_scale = (SR_HOST / sr).sqrt();
        for c in 0..FDN_CHANNELS {
            let phi = (angles[c] * sr_scale).clamp(0.0, std::f64::consts::FRAC_PI_4);
            fdn.set_port_angle(c, phi);
            (fdn.rad_l[c], fdn.rad_r[c]) = (rad_l[c], rad_r[c]);
        }
        Ok((fdn, sb_idx, angles))
    }
}

fn solve_internal(
    cfg: &SoundboardFemConfig<'_>,
    sr: f64,
    with_diag: bool,
) -> Result<(SoundboardModel, Option<SoundboardEigenDiagnostics>), &'static str> {
    if cfg.rr_nx < 4 || cfg.rr_ny < 4 || cfg.bridge_points.is_empty() {
        return Err("SoundboardFemConfig requires rr_nx >= 4, rr_ny >= 4, and non-empty bridges");
    }
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let n_modes = cfg.n_modes();
    let n_threads = cfg.solver.worker_threads.max(1);
    let rot_r = compute_mindlin_rotations(cfg);
    let (mut k_mat, mut kl_mat, mut m_mat, vol) = assemble_panel_matrices(cfg, &rot_r, n_threads);
    add_cavity_ribs_and_bridges(cfg, &vol, &mut k_mat, &mut kl_mat, &mut m_mat);
    add_rim_clamping_and_symmetrize(cfg, &mut k_mat, &mut kl_mat, &mut m_mat);
    let (evals, xi_cols) = solve_generalized_eigen(n_modes, &k_mat, &m_mat, n_threads)?;
    let (raw_freqs, raw_etas) = extract_modal_freqs_and_etas(n_modes, &evals, &xi_cols, &kl_mat);
    let (raw_phi, raw_phi_h) = project_bridge_couplings(cfg, sr, &raw_freqs, &xi_cols);
    let mut perm: Vec<usize> = (0..n_modes).collect();
    perm.sort_by(|&a, &b| raw_freqs[a].total_cmp(&raw_freqs[b]));

    let ref_key = cfg.mobility_ref_key.min(cfg.bridge_points.len() - 1);
    let mean_mob = compute_ref_mobility(&raw_freqs, &raw_etas, &raw_phi[ref_key]);
    let (base_rad_lv, base_rad_ld, base_rad_rv, base_rad_rd) =
        compute_patch_sinc_rayleigh(cfg, sr, &perm, &raw_freqs, &xi_cols, n_threads);
    let (freqs_hz, loss_eta, key_phi, key_phi_h) =
        reorder_modal_tables(&perm, &raw_freqs, &raw_etas, &raw_phi, &raw_phi_h);
    let mean_rad_vel_rms = (base_rad_lv
        .iter()
        .zip(base_rad_rv.iter())
        .map(|(l, r)| 0.5 * (l * l + r * r))
        .sum::<f64>()
        / n_modes as f64)
        .sqrt()
        .max(1.0e-4);
    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0_f64;
    let diag = with_diag.then(|| {
        let (max_res, max_ortho) = verify_eigen_quality(&raw_freqs, &xi_cols, &k_mat, &m_mat);
        SoundboardEigenDiagnostics {
            rr_modes: n_modes,
            lowest_freqs_hz: freqs_hz[..10.min(n_modes)].to_vec(),
            highest_rr_freq_hz: freqs_hz[n_modes - 1],
            max_relative_eigen_residual: max_res,
            max_mass_orthonormality_err: max_ortho,
            mean_mobility_c4_m_ns: mean_mob,
            startup_solve_ms: elapsed_ms,
        }
    });
    let model = SoundboardModel {
        n_modes,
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
    n_modes: usize,
    evals: &[f64],
    xi_cols: &[f64],
    kl_mat: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (mut freqs, mut etas) = (vec![0.0; n_modes], vec![0.0; n_modes]);
    for i in 0..n_modes {
        let lam = evals[i].max(1.0);
        freqs[i] = lam.sqrt() / (2.0 * PI);
        let xi = &xi_cols[i * n_modes..(i + 1) * n_modes];
        let mut loss_num = 0.0_f64;
        for (r, &xr) in xi.iter().enumerate() {
            let row = &kl_mat[r * n_modes..(r + 1) * n_modes];
            loss_num += xr * row.iter().zip(xi).map(|(a, b)| a * b).sum::<f64>();
        }
        etas[i] = (loss_num / lam).clamp(0.006, 0.14);
    }
    (freqs, etas)
}

type OrderedModalTables = (Box<[f64]>, Box<[f64]>, Vec<Box<[f64]>>, Vec<Box<[f64]>>);

fn reorder_modal_tables(
    perm: &[usize],
    raw_freqs: &[f64],
    raw_etas: &[f64],
    raw_phi: &[Box<[f64]>],
    raw_phi_h: &[Box<[f64]>],
) -> OrderedModalTables {
    let n_modes = perm.len();
    let num_keys = raw_phi.len();
    let (mut freqs, mut etas) = (
        vec![0.0; n_modes].into_boxed_slice(),
        vec![0.0; n_modes].into_boxed_slice(),
    );
    for (si, &oi) in perm.iter().enumerate() {
        (freqs[si], etas[si]) = (raw_freqs[oi], raw_etas[oi]);
    }
    let mut key_phi = Vec::with_capacity(num_keys);
    let mut key_phi_h = Vec::with_capacity(num_keys);
    for ki in 0..num_keys {
        let mut pv = vec![0.0; n_modes].into_boxed_slice();
        let mut ph = vec![0.0; n_modes].into_boxed_slice();
        for (si, &oi) in perm.iter().enumerate() {
            (pv[si], ph[si]) = (raw_phi[ki][oi], raw_phi_h[ki][oi]);
        }
        key_phi.push(pv);
        key_phi_h.push(ph);
    }
    (freqs, etas, key_phi, key_phi_h)
}

fn solve_generalized_eigen(
    n_modes: usize,
    k_mat: &[f64],
    m_mat: &[f64],
    n_threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let l_chol = eigen::cholesky_lower_clamped(n_modes, m_mat, 1.0e-15)?;
    let l_inv = eigen::invert_lower_triangular(n_modes, &l_chol)?;
    let mut temp_lk = vec![0.0_f64; n_modes * n_modes];
    let chunk = n_modes.div_ceil(n_threads);
    #[cfg(not(target_arch = "wasm32"))]
    thread::scope(|s| {
        for (cid, slice) in temp_lk.chunks_mut(chunk * n_modes).enumerate() {
            let (r0, li) = (cid * chunk, &l_inv);
            s.spawn(move || {
                for (r, out_row) in slice.chunks_exact_mut(n_modes).enumerate() {
                    let i = r0 + r;
                    for (j, cell) in out_row.iter_mut().enumerate() {
                        *cell = (0..=i)
                            .map(|k| li[i * n_modes + k] * k_mat[k * n_modes + j])
                            .sum();
                    }
                }
            });
        }
    });
    #[cfg(target_arch = "wasm32")]
    for (i, out_row) in temp_lk.chunks_exact_mut(n_modes).enumerate() {
        for (j, cell) in out_row.iter_mut().enumerate() {
            *cell = (0..=i)
                .map(|k| l_inv[i * n_modes + k] * k_mat[k * n_modes + j])
                .sum();
        }
    }
    let mut k_tilde = vec![0.0_f64; n_modes * n_modes];
    #[cfg(not(target_arch = "wasm32"))]
    thread::scope(|s| {
        for (cid, slice) in k_tilde.chunks_mut(chunk * n_modes).enumerate() {
            let (r0, tlk, li) = (cid * chunk, &temp_lk, &l_inv);
            s.spawn(move || {
                for (r, out_row) in slice.chunks_exact_mut(n_modes).enumerate() {
                    let i = r0 + r;
                    for (j, cell) in out_row.iter_mut().take(i + 1).enumerate() {
                        *cell = (0..=j)
                            .map(|k| tlk[i * n_modes + k] * li[j * n_modes + k])
                            .sum();
                    }
                }
            });
        }
    });
    #[cfg(target_arch = "wasm32")]
    {
        let _ = chunk;
        for (i, out_row) in k_tilde.chunks_exact_mut(n_modes).enumerate() {
            for (j, cell) in out_row.iter_mut().take(i + 1).enumerate() {
                *cell = (0..=j)
                    .map(|k| temp_lk[i * n_modes + k] * l_inv[j * n_modes + k])
                    .sum();
            }
        }
    }
    for a in 0..n_modes {
        for b in 0..a {
            k_tilde[b * n_modes + a] = k_tilde[a * n_modes + b];
        }
    }
    let (evals, y_cols) = eigen::symmetric_eigen_tred2_tql2(n_modes, &k_tilde)?;
    let mut xi_cols = vec![0.0_f64; n_modes * n_modes];
    for mode_i in 0..n_modes {
        let y_col = &y_cols[mode_i * n_modes..(mode_i + 1) * n_modes];
        let out = &mut xi_cols[mode_i * n_modes..(mode_i + 1) * n_modes];
        for (row, slot) in out.iter_mut().enumerate() {
            *slot = y_col
                .iter()
                .enumerate()
                .skip(row)
                .map(|(k, &yk)| l_inv[k * n_modes + row] * yk)
                .sum();
        }
    }
    Ok((evals, xi_cols))
}

type BridgeShapePair = (Vec<Box<[f64]>>, Vec<Box<[f64]>>);

fn project_bridge_couplings(
    cfg: &SoundboardFemConfig<'_>,
    sr: f64,
    raw_freqs: &[f64],
    xi_cols: &[f64],
) -> BridgeShapePair {
    let n_modes = cfg.n_modes();
    let num_keys = cfg.bridge_points.len();
    let (mut phi_v, mut phi_h) = (Vec::with_capacity(num_keys), Vec::with_capacity(num_keys));
    let mut bp = BasisPoint::zeroed(cfg.rr_nx, cfg.rr_ny);
    for pt in cfg.bridge_points {
        let u = pt.u.clamp(0.03, 0.97);
        let v = pt.v.clamp(0.04, 0.95);
        let (nx_b, ny_b) = (-pt.tangent_angle_rad.sin(), pt.tangent_angle_rad.cos());
        eval_basis_point(cfg, u, v, &mut bp);
        let rock_arm = 0.5 * pt.height_m * pt.horiz_admittance_ratio;
        let f_bar = pt.cutoff_hz.max(100.0);
        let mut pv = vec![0.0; n_modes].into_boxed_slice();
        let mut ph_arr = vec![0.0; n_modes].into_boxed_slice();
        for (i, &fm) in raw_freqs.iter().enumerate() {
            if fm >= 0.45 * sr {
                continue;
            }
            let xi = &xi_cols[i * n_modes..(i + 1) * n_modes];
            let (mut ph, mut dph_dn) = (0.0, 0.0);
            for a in 0..n_modes {
                ph += xi[a] * bp.psi[a];
                dph_dn += xi[a] * (nx_b * bp.px[a] + ny_b * bp.py[a]);
            }
            let tf_v = 1.0 / (1.0 + (fm / f_bar).powi(2)).powf(0.55);
            let tf_h = 1.0 / (1.0 + (fm / (0.85 * f_bar)).powi(2)).powf(0.65);
            pv[i] = ph * tf_v;
            ph_arr[i] = (rock_arm * dph_dn * tf_h).clamp(-4.0, 4.0);
        }
        phi_v.push(pv);
        phi_h.push(ph_arr);
    }
    (phi_v, phi_h)
}

fn add_rim_clamping_and_symmetrize(
    cfg: &SoundboardFemConfig<'_>,
    k_mat: &mut [f64],
    kl_mat: &mut [f64],
    m_mat: &mut [f64],
) {
    let (rr_nx, rr_ny, n_modes) = (cfg.rr_nx, cfg.rr_ny, cfg.n_modes());
    let p = cfg.panel;
    let nqx = cfg.solver.quad_nx.max(24);
    let ds = p.length_x_m / nqx as f64;
    let mut dn = vec![0.0_f64; n_modes];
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
            for m in 0..rr_nx {
                let su_m = SQRT_2 * ((m + 1) as f64 * PI * u).sin();
                for n in 0..rr_ny {
                    let par = if sign_edge < 0.0 && (n + 1) % 2 == 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    dn[m * rr_ny + n] = su_m * SQRT_2 * (n + 1) as f64 * PI * par / y_r;
                }
            }
            for a in 0..n_modes {
                let row = a * n_modes;
                for b in 0..=a {
                    let ke = p.rim_rot_stiffness_nm_rad_m * ds * dn[a] * dn[b];
                    k_mat[row + b] += ke;
                    kl_mat[row + b] += cfg.ribs_bridge.bridge_loss_eta * ke;
                }
            }
        }
    }
    for a in 0..n_modes {
        for b in 0..a {
            k_mat[b * n_modes + a] = k_mat[a * n_modes + b];
            kl_mat[b * n_modes + a] = kl_mat[a * n_modes + b];
            m_mat[b * n_modes + a] = m_mat[a * n_modes + b];
        }
    }
}
