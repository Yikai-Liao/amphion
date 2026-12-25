//! Patch-Sinc anti-aliased curved-rim Rayleigh soundboard radiation and eigen diagnostics.

use super::super::piano_spec::{PianoPhysicalSpec, RR_NX, RR_NY, SB_MODES};
use super::assembly::KAPPA_MINDLIN;
use crate::math::geometry::eval_smooth_rim_y;
use std::f64::consts::{PI, SQRT_2};
use std::thread;

struct RadCol {
    dl: f64,
    dr: f64,
    dld: f64,
    drd: f64,
    dll: f64,
    drl: f64,
    sv: [f64; RR_NY],
}

struct RadRow {
    su: [f64; RR_NX],
    cols: Vec<RadCol>,
}

pub(crate) type RayleighTuple = (
    [f64; SB_MODES],
    [f64; SB_MODES],
    [f64; SB_MODES],
    [f64; SB_MODES],
);

pub(crate) fn compute_patch_sinc_rayleigh(
    spec: &PianoPhysicalSpec,
    sr: f64,
    perm: &[usize],
    raw_freqs: &[f64; SB_MODES],
    xi_cols: &[f64],
    n_threads: usize,
) -> RayleighTuple {
    let (rows, ds_elem, max_cell) = build_radiation_rows(spec);
    let c_rt = (KAPPA_MINDLIN * spec.panel.shear_rt_pa / spec.panel.density_kg_m3).sqrt();
    let sub_ratio = (1.0 - c_rt / spec.radiation.air_sound_speed_m_s).max(0.05);
    let chunk = SB_MODES.div_ceil(n_threads);
    let results: Vec<[f64; 4]> = thread::scope(|s| {
        (0..n_threads)
            .filter_map(|cid| {
                let (i0, i1) = (cid * chunk, ((cid + 1) * chunk).min(SB_MODES));
                (i0 < i1).then(|| {
                    let rows_ref = &rows;
                    s.spawn(move || {
                        (i0..i1)
                            .map(|si| {
                                let oi = perm[si];
                                eval_mode_rayleigh(
                                    spec,
                                    sr,
                                    raw_freqs[oi],
                                    &xi_cols[oi * SB_MODES..(oi + 1) * SB_MODES],
                                    rows_ref,
                                    ds_elem,
                                    max_cell,
                                    sub_ratio,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().expect("rayleigh thread panicked"))
            .collect()
    });
    let (mut lv, mut ld, mut rv, mut rd) = (
        [0.0; SB_MODES],
        [0.0; SB_MODES],
        [0.0; SB_MODES],
        [0.0; SB_MODES],
    );
    for (i, arr) in results.into_iter().enumerate() {
        (lv[i], ld[i], rv[i], rd[i]) = (arr[0], arr[1], arr[2], arr[3]);
    }
    (lv, ld, rv, rd)
}

fn build_rim_samples(spec: &PianoPhysicalSpec) -> (Vec<(f64, f64)>, Vec<f64>, Vec<f64>) {
    let (lx, ly) = (spec.panel.length_x_m, spec.panel.width_y_m);
    let (mic_l, mic_r) = (spec.radiation.mic_l_xyz_m, spec.radiation.mic_r_xyz_m);
    let mut rim = Vec::with_capacity(48 * 3);
    for ip in 0..48 {
        let s = ip as f64 / 47.0;
        let (yr, _, _) = eval_smooth_rim_y(
            s,
            lx,
            ly,
            spec.panel.bight_curve_depth,
            spec.panel.bight_curve_exp,
        );
        rim.push((s * lx, yr));
        rim.push((s * lx, 0.0));
        rim.push((0.0, s * ly));
    }
    let dist_mic = |rx: f64, ry: f64, m: [f64; 3]| {
        ((rx - m[0]).powi(2) + (ry - m[1]).powi(2) + (m[2] + 0.12).powi(2)).sqrt()
    };
    let rim_ml = rim
        .iter()
        .map(|&(rx, ry)| dist_mic(rx, ry, mic_l))
        .collect();
    let rim_mr = rim
        .iter()
        .map(|&(rx, ry)| dist_mic(rx, ry, mic_r))
        .collect();
    (rim, rim_ml, rim_mr)
}

fn build_radiation_rows(spec: &PianoPhysicalSpec) -> (Vec<RadRow>, f64, f64) {
    let (lx, ly) = (spec.panel.length_x_m, spec.panel.width_y_m);
    let (nx_g, ny_g) = (spec.solver.rad_grid_nx, spec.solver.rad_grid_ny);
    let (dx_cell, dy_cell) = (lx / nx_g as f64, ly / ny_g as f64);
    let (mic_l, mic_r) = (spec.radiation.mic_l_xyz_m, spec.radiation.mic_r_xyz_m);
    let (sin_2l, cos_2l) = (2.0 * spec.radiation.lid_angle_deg).to_radians().sin_cos();
    let (rim, rim_ml, rim_mr) = build_rim_samples(spec);
    let skirt_sq = spec.radiation.rim_skirt_depth_m.powi(2);
    let mut rows = Vec::with_capacity(nx_g);
    for ix in 0..nx_g {
        let x = (ix as f64 + 0.5) * dx_cell;
        let u = x / lx;
        let (yr, _, _) = eval_smooth_rim_y(
            u,
            lx,
            ly,
            spec.panel.bight_curve_depth,
            spec.panel.bight_curve_exp,
        );
        let mut su = [0.0; RR_NX];
        for (m, slot) in su.iter_mut().enumerate() {
            *slot = SQRT_2 * ((m + 1) as f64 * PI * u).sin();
        }
        let mut cols = Vec::with_capacity(ny_g);
        for iy in 0..ny_g {
            let y = (iy as f64 + 0.5) * dy_cell;
            if y > yr {
                continue;
            }
            let v = (y / yr.max(0.15)).clamp(0.0, 1.0);
            let dl = ((x - mic_l[0]).powi(2) + (y - mic_l[1]).powi(2) + mic_l[2].powi(2)).sqrt();
            let dr = ((x - mic_r[0]).powi(2) + (y - mic_r[1]).powi(2) + mic_r[2].powi(2)).sqrt();
            let (mut dld, mut drd) = (10.0_f64, 10.0_f64);
            for (pi, &(rx, ry)) in rim.iter().enumerate() {
                let db = ((rx - x).powi(2) + (ry - y).powi(2) + skirt_sq).sqrt();
                dld = dld.min(db + rim_ml[pi]);
                drd = drd.min(db + rim_mr[pi]);
            }
            let (xi, zi) = (x * cos_2l, x * sin_2l + 0.18);
            let dll =
                ((xi - mic_l[0]).powi(2) + (y - mic_l[1]).powi(2) + (zi - mic_l[2]).powi(2) + 0.36)
                    .sqrt();
            let drl =
                ((xi - mic_r[0]).powi(2) + (y - mic_r[1]).powi(2) + (zi - mic_r[2]).powi(2) + 0.36)
                    .sqrt();
            let mut sv = [0.0; RR_NY];
            for (n, slot) in sv.iter_mut().enumerate() {
                *slot = SQRT_2 * ((n + 1) as f64 * PI * v).sin();
            }
            cols.push(RadCol {
                dl,
                dr,
                dld,
                drd,
                dll,
                drl,
                sv,
            });
        }
        rows.push(RadRow { su, cols });
    }
    (rows, dx_cell * dy_cell, dx_cell.max(dy_cell))
}

#[allow(clippy::too_many_arguments)]
fn eval_mode_rayleigh(
    spec: &PianoPhysicalSpec,
    sr: f64,
    fm: f64,
    xi: &[f64],
    rows: &[RadRow],
    ds_elem: f64,
    max_cell: f64,
    sub_ratio: f64,
) -> [f64; 4] {
    if fm >= 0.45 * sr {
        return [0.0; 4];
    }
    let w = 2.0 * PI * fm;
    let k_air = w / spec.radiation.air_sound_speed_m_s;
    let arg = 0.5 * k_air * max_cell;
    let sinc = if arg < 1.0e-4 {
        1.0
    } else {
        (arg.sin() / arg).powi(2)
    };
    let mindlin_eff = 1.0
        / (1.0
            + (1.0 + sub_ratio)
                * (fm / spec.panel.mindlin_ref_freq_hz).powf(spec.panel.mindlin_soft_exp));
    let dip_lp =
        spec.radiation.dipole_gain / (1.0 + (fm / spec.radiation.dipole_lowpass_hz).powi(2)).sqrt();
    let lid_g = spec.radiation.lid_reflect_gain;
    let (mut gl_re, mut gl_im, mut gr_re, mut gr_im) = (0.0, 0.0, 0.0, 0.0);
    for row in rows {
        let mut contracted = [0.0_f64; RR_NY];
        for (m, &sm) in row.su.iter().enumerate() {
            let base = m * RR_NY;
            for (n, dst) in contracted.iter_mut().enumerate() {
                *dst += xi[base + n] * sm;
            }
        }
        for col in &row.cols {
            let phi: f64 = contracted.iter().zip(&col.sv).map(|(a, b)| a * b).sum();
            if phi.abs() < 1.0e-7 {
                continue;
            }
            let (sl, cl) = (-k_air * col.dl).sin_cos();
            let (sld, cld) = (-k_air * col.dld).sin_cos();
            let (sll, cll) = (-k_air * col.dll).sin_cos();
            gl_re += phi * (cl / col.dl - dip_lp * cld / col.dld + lid_g * cll / col.dll);
            gl_im += phi * (sl / col.dl - dip_lp * sld / col.dld + lid_g * sll / col.dll);
            let (sr_, cr) = (-k_air * col.dr).sin_cos();
            let (srd, crd) = (-k_air * col.drd).sin_cos();
            let (srl, crl) = (-k_air * col.drl).sin_cos();
            gr_re += phi * (cr / col.dr - dip_lp * crd / col.drd + lid_g * crl / col.drl);
            gr_im += phi * (sr_ / col.dr - dip_lp * srd / col.drd + lid_g * srl / col.drl);
        }
    }
    let coeff = spec.radiation.air_density_kg_m3 * w * ds_elem * sinc * mindlin_eff / (2.0 * PI);
    let (l_re, l_im, r_re, r_im) = (-coeff * gl_im, coeff * gl_re, -coeff * gr_im, coeff * gr_re);
    [l_re, -w * l_im, r_re, -w * r_im]
}

pub(crate) fn compute_c4_mobility(
    freqs: &[f64; SB_MODES],
    etas: &[f64; SB_MODES],
    phi_c4: &[f64; SB_MODES],
) -> f64 {
    let mut sum = 0.0_f64;
    for ip in 0..64 {
        let fp = 100.0 * (3000.0_f64 / 100.0).powf(ip as f64 / 63.0);
        let w = 2.0 * PI * fp;
        let mut y_re = 0.0;
        for i in 0..SB_MODES {
            let wn = 2.0 * PI * freqs[i];
            let (dr, di) = (wn * wn - w * w, etas[i] * wn * wn);
            y_re += phi_c4[i] * phi_c4[i] * (w * di) / (dr * dr + di * di);
        }
        sum += y_re / 64.0;
    }
    sum
}

pub(crate) fn verify_eigen_quality(
    raw_freqs: &[f64; SB_MODES],
    xi_cols: &[f64],
    k_mat: &[f64],
    m_mat: &[f64],
) -> (f64, f64) {
    let mut mx_all = vec![0.0_f64; SB_MODES * SB_MODES];
    let mut max_res = 0.0_f64;
    for (pi, &f) in raw_freqs.iter().enumerate() {
        let lam = (2.0 * PI * f).powi(2);
        let xi = &xi_cols[pi * SB_MODES..(pi + 1) * SB_MODES];
        let mx_out = &mut mx_all[pi * SB_MODES..(pi + 1) * SB_MODES];
        let (mut num_sq, mut den_sq) = (0.0, 0.0);
        for (r, mx_slot) in mx_out.iter_mut().enumerate() {
            let (k_row, m_row) = (
                &k_mat[r * SB_MODES..(r + 1) * SB_MODES],
                &m_mat[r * SB_MODES..(r + 1) * SB_MODES],
            );
            let kx: f64 = k_row.iter().zip(xi).map(|(a, b)| a * b).sum();
            let mx: f64 = m_row.iter().zip(xi).map(|(a, b)| a * b).sum();
            *mx_slot = mx;
            num_sq += (kx - lam * mx).powi(2);
            den_sq += kx * kx;
        }
        max_res = max_res.max((num_sq / den_sq.max(1.0e-20)).sqrt());
    }
    let mut max_ortho = 0.0_f64;
    for pi in 0..SB_MODES {
        let mx_vec = &mx_all[pi * SB_MODES..(pi + 1) * SB_MODES];
        for pj in 0..SB_MODES {
            let xj = &xi_cols[pj * SB_MODES..(pj + 1) * SB_MODES];
            let dot: f64 = xj.iter().zip(mx_vec).map(|(a, b)| a * b).sum();
            max_ortho = max_ortho.max((dot - if pi == pj { 1.0 } else { 0.0 }).abs());
        }
    }
    (max_res, max_ortho)
}
