//! Curved-bight Reissner-Mindlin plate, rib, bridge, cavity, and rim FEM matrix assembly.

use super::SoundboardFemConfig;
use crate::math::geometry::eval_smooth_rim_y;
use std::f64::consts::{PI, SQRT_2};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

pub(crate) const KAPPA_MINDLIN: f64 = 5.0 / 6.0;

pub(crate) struct BasisPoint {
    pub psi: Box<[f64]>,
    pub px: Box<[f64]>,
    pub py: Box<[f64]>,
    pub kxx: Box<[f64]>,
    pub kyy: Box<[f64]>,
    pub kxy2: Box<[f64]>,
    su: Box<[f64]>,
    du: Box<[f64]>,
    d2u: Box<[f64]>,
    sv: Box<[f64]>,
    dv: Box<[f64]>,
    d2v: Box<[f64]>,
}

impl BasisPoint {
    pub(crate) fn zeroed(rr_nx: usize, rr_ny: usize) -> Self {
        let n_modes = rr_nx * rr_ny;
        let z = |n| vec![0.0_f64; n].into_boxed_slice();
        Self {
            psi: z(n_modes),
            px: z(n_modes),
            py: z(n_modes),
            kxx: z(n_modes),
            kyy: z(n_modes),
            kxy2: z(n_modes),
            su: z(rr_nx),
            du: z(rr_nx),
            d2u: z(rr_nx),
            sv: z(rr_ny),
            dv: z(rr_ny),
            d2v: z(rr_ny),
        }
    }
}

struct LocalMindlinFields {
    k11: Box<[f64]>,
    k22: Box<[f64]>,
    k12: Box<[f64]>,
    g13: Box<[f64]>,
    g23: Box<[f64]>,
    th1: Box<[f64]>,
    th2: Box<[f64]>,
}

impl LocalMindlinFields {
    fn zeroed(n_modes: usize) -> Self {
        let z = || vec![0.0_f64; n_modes].into_boxed_slice();
        Self {
            k11: z(),
            k22: z(),
            k12: z(),
            g13: z(),
            g23: z(),
            th1: z(),
            th2: z(),
        }
    }
}

pub(crate) fn eval_basis_point(
    cfg: &SoundboardFemConfig<'_>,
    u: f64,
    v: f64,
    out: &mut BasisPoint,
) {
    let (rr_nx, rr_ny) = (cfg.rr_nx, cfg.rr_ny);
    let lx = cfg.panel.length_x_m;
    let (y_r, yp, ypp) = eval_smooth_rim_y(
        u,
        lx,
        cfg.panel.width_y_m,
        cfg.panel.bight_curve_depth,
        cfg.panel.bight_curve_exp,
    );
    let alpha = yp / y_r;
    for m in 0..rr_nx {
        let mp = (m + 1) as f64 * PI;
        let (sn, cs) = (mp * u).sin_cos();
        (out.su[m], out.du[m], out.d2u[m]) = (SQRT_2 * sn, SQRT_2 * mp * cs, -SQRT_2 * mp * mp * sn);
    }
    for n in 0..rr_ny {
        let np = (n + 1) as f64 * PI;
        let (sn, cs) = (np * v).sin_cos();
        (out.sv[n], out.dv[n], out.d2v[n]) = (SQRT_2 * sn, SQRT_2 * np * cs, -SQRT_2 * np * np * sn);
    }
    let (inv_lx, inv_y) = (1.0 / lx, 1.0 / y_r);
    let geom_v = (2.0 * alpha * alpha - ypp * inv_y) * v;
    for m in 0..rr_nx {
        for n in 0..rr_ny {
            let a = m * rr_ny + n;
            let (p, pu, pv) = (
                out.su[m] * out.sv[n],
                out.du[m] * out.sv[n],
                out.su[m] * out.dv[n],
            );
            let (puu, puv, pvv) = (
                out.d2u[m] * out.sv[n],
                out.du[m] * out.dv[n],
                out.su[m] * out.d2v[n],
            );
            out.psi[a] = p;
            out.px[a] = pu * inv_lx - alpha * v * pv;
            out.py[a] = pv * inv_y;
            out.kxx[a] = puu * inv_lx * inv_lx - 2.0 * alpha * v * inv_lx * puv
                + (alpha * v).powi(2) * pvv
                + geom_v * pv;
            out.kyy[a] = pvv * inv_y * inv_y;
            out.kxy2[a] = 2.0 * (puv * inv_lx * inv_y - alpha * inv_y * (pv + v * pvv));
        }
    }
}

pub(crate) fn compute_mindlin_rotations(cfg: &SoundboardFemConfig<'_>) -> Vec<[f64; 4]> {
    let p = cfg.panel;
    let (rr_nx, rr_ny) = (cfg.rr_nx, cfg.rr_ny);
    let n_modes = rr_nx * rr_ny;
    let (sg, cg) = p.grain_angle_deg.to_radians().sin_cos();
    let nu_rl = p.poisson_lr * p.young_r_pa / p.young_l_pa;
    let denom = (1.0 - p.poisson_lr * nu_rl).max(0.1);
    let h_ref = p.thickness_edge_m + 0.5 * p.thickness_crown_add_m;
    let h3_12 = h_ref.powi(3) / 12.0;
    let (d11, d22, d12, d66) = (
        p.young_l_pa * h3_12 / denom,
        p.young_r_pa * h3_12 / denom,
        p.poisson_lr * p.young_r_pa * h3_12 / denom,
        p.shear_lr_pa * h3_12,
    );
    let (a55, a44) = (
        KAPPA_MINDLIN * p.shear_lt_pa * h_ref,
        KAPPA_MINDLIN * p.shear_rt_pa * h_ref,
    );
    let (y_ref, _, _) = eval_smooth_rim_y(
        0.5,
        p.length_x_m,
        p.width_y_m,
        p.bight_curve_depth,
        p.bight_curve_exp,
    );
    let mut rot_r = vec![[0.0_f64; 4]; n_modes];
    for m_i in 0..rr_nx {
        let kxm = (m_i + 1) as f64 * PI / p.length_x_m;
        for n_i in 0..rr_ny {
            let kyn = (n_i + 1) as f64 * PI / y_ref;
            let (kw1, kw2) = (cg * kxm + sg * kyn, -sg * kxm + cg * kyn);
            let s11 = d11 * kw1 * kw1 + d66 * kw2 * kw2 + a55;
            let s22 = d66 * kw1 * kw1 + d22 * kw2 * kw2 + a44;
            let s12 = (d12 + d66) * kw1 * kw2;
            let det = (s11 * s22 - s12 * s12).max(1.0e-12);
            rot_r[m_i * rr_ny + n_i] = [
                (s22 * a55) / det,
                -(s12 * a44) / det,
                -(s12 * a55) / det,
                (s11 * a44) / det,
            ];
        }
    }
    rot_r
}

pub(crate) fn assemble_panel_matrices(
    cfg: &SoundboardFemConfig<'_>,
    rot_r: &[[f64; 4]],
    n_threads: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_modes = cfg.n_modes();
    let nqx = cfg.solver.quad_nx.max(24);
    let chunks = n_threads.min(nqx);
    let rows_per = nqx.div_ceil(chunks);
    #[cfg(not(target_arch = "wasm32"))]
    let partials: Vec<_> = thread::scope(|s| {
        (0..chunks)
            .map(|cid| {
                let (ix0, ix1) = (cid * rows_per, ((cid + 1) * rows_per).min(nqx));
                s.spawn(move || assemble_panel_chunk(cfg, rot_r, ix0, ix1, nqx))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("panel FEM thread panicked"))
            .collect()
    });
    #[cfg(target_arch = "wasm32")]
    let partials: Vec<_> = (0..chunks)
        .map(|cid| {
            let (ix0, ix1) = (cid * rows_per, ((cid + 1) * rows_per).min(nqx));
            assemble_panel_chunk(cfg, rot_r, ix0, ix1, nqx)
        })
        .collect();
    let (mut k, mut kl, mut m, mut vol) = (
        vec![0.0; n_modes * n_modes],
        vec![0.0; n_modes * n_modes],
        vec![0.0; n_modes * n_modes],
        vec![0.0; n_modes],
    );
    for (kl_c, kll_c, ml_c, vl_c) in partials {
        for a in 0..n_modes {
            vol[a] += vl_c[a];
            let row = a * n_modes;
            for b in 0..=a {
                k[row + b] += kl_c[row + b];
                kl[row + b] += kll_c[row + b];
                m[row + b] += ml_c[row + b];
            }
        }
    }
    (k, kl, m, vol)
}

fn assemble_panel_chunk(
    cfg: &SoundboardFemConfig<'_>,
    rot_r: &[[f64; 4]],
    ix0: usize,
    ix1: usize,
    nqx: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_modes = cfg.n_modes();
    let p = cfg.panel;
    let nqy = cfg.solver.quad_ny.max(18);
    let (sg, cg) = p.grain_angle_deg.to_radians().sin_cos();
    let nu_rl = p.poisson_lr * p.young_r_pa / p.young_l_pa;
    let denom = (1.0 - p.poisson_lr * nu_rl).max(0.1);
    let arch_c = if p.crown_radius_l_m > 0.0 && p.crown_radius_r_m > 0.0 {
        (p.young_l_pa / p.crown_radius_l_m.powi(2)
            + 2.0 * p.poisson_lr * p.young_r_pa / (p.crown_radius_l_m * p.crown_radius_r_m)
            + p.young_r_pa / p.crown_radius_r_m.powi(2))
            / denom
    } else {
        0.0
    };
    let (du_w, dv_w) = (1.0 / nqx as f64, 1.0 / nqy as f64);
    let (mut k_loc, mut kl_loc, mut m_loc, mut vol_loc) = (
        vec![0.0; n_modes * n_modes],
        vec![0.0; n_modes * n_modes],
        vec![0.0; n_modes * n_modes],
        vec![0.0; n_modes],
    );
    let mut bp = BasisPoint::zeroed(cfg.rr_nx, cfg.rr_ny);
    let mut mf = LocalMindlinFields::zeroed(n_modes);
    for ix in ix0..ix1 {
        let u = (ix as f64 + 0.5) * du_w;
        let (y_r, _, _) = eval_smooth_rim_y(
            u,
            p.length_x_m,
            p.width_y_m,
            p.bight_curve_depth,
            p.bight_curve_exp,
        );
        for iy in 0..nqy {
            let v = (iy as f64 + 0.5) * dv_w;
            let da = p.length_x_m * y_r * du_w * dv_w;
            eval_basis_point(cfg, u, v, &mut bp);
            project_local_mindlin(n_modes, cg, sg, da, rot_r, &bp, &mut mf, &mut vol_loc);
            accumulate_quad_point(
                cfg,
                u,
                v,
                da,
                denom,
                arch_c,
                &bp,
                &mf,
                &mut k_loc,
                &mut kl_loc,
                &mut m_loc,
            );
        }
    }
    (k_loc, kl_loc, m_loc, vol_loc)
}

#[allow(clippy::too_many_arguments)]
fn project_local_mindlin(
    n_modes: usize,
    cg: f64,
    sg: f64,
    da: f64,
    rot_r: &[[f64; 4]],
    bp: &BasisPoint,
    mf: &mut LocalMindlinFields,
    vol_loc: &mut [f64],
) {
    for a in 0..n_modes {
        let [r11, r12, r21, r22] = rot_r[a];
        let (p1, p2) = (
            cg * bp.px[a] + sg * bp.py[a],
            -sg * bp.px[a] + cg * bp.py[a],
        );
        let rk11 = cg * cg * bp.kxx[a] + sg * sg * bp.kyy[a] + cg * sg * bp.kxy2[a];
        let rk22 = sg * sg * bp.kxx[a] + cg * cg * bp.kyy[a] - cg * sg * bp.kxy2[a];
        let rk12 = -2.0 * cg * sg * bp.kxx[a]
            + 2.0 * cg * sg * bp.kyy[a]
            + (cg * cg - sg * sg) * bp.kxy2[a];
        mf.k11[a] = r11 * rk11 + 0.5 * r12 * rk12;
        mf.k22[a] = 0.5 * r21 * rk12 + r22 * rk22;
        mf.k12[a] = r21 * rk11 + r12 * rk22 + 0.5 * (r11 + r22) * rk12;
        mf.g13[a] = (1.0 - r11) * p1 - r12 * p2;
        mf.g23[a] = -r21 * p1 + (1.0 - r22) * p2;
        mf.th1[a] = r11 * p1 + r12 * p2;
        mf.th2[a] = r21 * p1 + r22 * p2;
        vol_loc[a] += da * bp.psi[a];
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_quad_point(
    cfg: &SoundboardFemConfig<'_>,
    u: f64,
    v: f64,
    da: f64,
    denom: f64,
    arch_c: f64,
    bp: &BasisPoint,
    mf: &LocalMindlinFields,
    k_loc: &mut [f64],
    kl_loc: &mut [f64],
    m_loc: &mut [f64],
) {
    let n_modes = cfg.n_modes();
    let p = cfg.panel;
    let crown = ((PI * u).sin() * (PI * v).sin())
        .max(0.0)
        .powf(p.crown_shape_exp);
    let h = p.thickness_edge_m + p.thickness_crown_add_m * crown;
    let h3_12 = h.powi(3) / 12.0;
    let (d11, d22, d12) = (
        p.young_l_pa * h3_12 / denom * da,
        p.young_r_pa * h3_12 / denom * da,
        p.poisson_lr * p.young_r_pa * h3_12 / denom * da,
    );
    let (d66, a55, a44) = (
        p.shear_lr_pa * h3_12 * da,
        KAPPA_MINDLIN * p.shear_lt_pa * h * da,
        KAPPA_MINDLIN * p.shear_rt_pa * h * da,
    );
    let (k_arch, m_da, j_rot) = (
        arch_c * h * da * crown,
        p.density_kg_m3 * h * da,
        p.density_kg_m3 * h3_12 * da,
    );
    let eta_12 = 0.5 * (p.loss_eta_l + p.loss_eta_r);
    for a in 0..n_modes {
        let row = a * n_modes;
        for b in 0..=a {
            let e1 = d11 * mf.k11[a] * mf.k11[b];
            let e2 = d22 * mf.k22[a] * mf.k22[b];
            let e12 = d12 * (mf.k11[a] * mf.k22[b] + mf.k22[a] * mf.k11[b]);
            let e66 = d66 * mf.k12[a] * mf.k12[b];
            let esh_lt = a55 * mf.g13[a] * mf.g13[b];
            let esh_rt = a44 * mf.g23[a] * mf.g23[b];
            let e_arch = k_arch * bp.psi[a] * bp.psi[b];
            k_loc[row + b] += e1 + e2 + e12 + e66 + esh_lt + esh_rt + e_arch;
            kl_loc[row + b] += p.loss_eta_l * (e1 + e_arch)
                + p.loss_eta_r * e2
                + eta_12 * e12
                + p.loss_eta_lr * (e66 + esh_lt)
                + p.loss_eta_rt_shear * esh_rt;
            m_loc[row + b] += m_da * bp.psi[a] * bp.psi[b]
                + j_rot * (mf.th1[a] * mf.th1[b] + mf.th2[a] * mf.th2[b]);
        }
    }
}

pub(crate) fn add_cavity_ribs_and_bridges(
    cfg: &SoundboardFemConfig<'_>,
    vol_vec: &[f64],
    k_mat: &mut [f64],
    kl_mat: &mut [f64],
    m_mat: &mut [f64],
) {
    let n_modes = cfg.n_modes();
    for a in 0..n_modes {
        let row = a * n_modes;
        for b in 0..=a {
            let kc = cfg.radiation.cavity_stiffness_n_m5 * vol_vec[a] * vol_vec[b];
            k_mat[row + b] += kc;
            kl_mat[row + b] += cfg.radiation.cavity_loss_eta * kc;
        }
    }
    add_ribs(cfg, k_mat, kl_mat, m_mat);
    add_bridges(cfg, k_mat, kl_mat, m_mat);
}

fn add_ribs(
    cfg: &SoundboardFemConfig<'_>,
    k_mat: &mut [f64],
    kl_mat: &mut [f64],
    m_mat: &mut [f64],
) {
    let (p, rb) = (cfg.panel, cfg.ribs_bridge);
    let (rr_nx, rr_ny, n_modes) = (cfg.rr_nx, cfg.rr_ny, cfg.n_modes());
    let (sg, cg) = p.grain_angle_deg.to_radians().sin_cos();
    let (sr_r, cr) = (p.grain_angle_deg.to_radians() + 0.5 * PI).sin_cos();
    let mut bp = BasisPoint::zeroed(cfg.rr_nx, cfg.rr_ny);
    let mut k_proj = vec![0.0_f64; n_modes];
    let n_ribs = rb.rib_count;
    for ir in 0..n_ribs {
        let c_off = -0.56 + 1.12 * (ir as f64 / n_ribs.saturating_sub(1).max(1) as f64);
        let ds = 1.72 / 48.0;
        for iseg in 0..48 {
            let s_param = -0.86 + (iseg as f64 + 0.5) * ds;
            let x = 0.50 * p.length_x_m + c_off * cg * p.length_x_m * 0.64 + s_param * cr;
            let y = 0.45 * p.width_y_m + c_off * sg * p.width_y_m * 0.64 + s_param * sr_r;
            if x <= 0.025 * p.length_x_m || x >= 0.975 * p.length_x_m {
                continue;
            }
            let u = x / p.length_x_m;
            let (y_r, _, _) = eval_smooth_rim_y(
                u,
                p.length_x_m,
                p.width_y_m,
                p.bight_curve_depth,
                p.bight_curve_exp,
            );
            if y <= 0.025 * y_r || y >= 0.975 * y_r {
                continue;
            }
            let v = y / y_r;
            let scallop =
                (u.min(1.0 - u).min(v).min(1.0 - v) / rb.rib_scallop_margin).clamp(0.0, 1.0);
            let h_rib = rb.rib_height_center_m * scallop.powf(0.80);
            let ei = rb.rib_young_pa * rb.rib_width_m * h_rib.powi(3) / 12.0;
            let ga = KAPPA_MINDLIN * p.shear_lt_pa * rb.rib_width_m * h_rib;
            let (ei_ds, m_ds) = (ei * ds, rb.rib_density_kg_m3 * rb.rib_width_m * h_rib * ds);
            eval_basis_point(cfg, u, v, &mut bp);
            for m_i in 0..rr_nx {
                let kxm = (m_i + 1) as f64 * PI / p.length_x_m;
                for n_i in 0..rr_ny {
                    let a = m_i * rr_ny + n_i;
                    let k_al = (cr * kxm + sr_r * (n_i + 1) as f64 * PI / y_r).abs();
                    let timo = (ga / (ga + ei * k_al * k_al).max(1.0e-12)).sqrt();
                    k_proj[a] = timo
                        * (cr * cr * bp.kxx[a] + sr_r * sr_r * bp.kyy[a] + cr * sr_r * bp.kxy2[a]);
                }
            }
            for a in 0..n_modes {
                let row = a * n_modes;
                for b in 0..=a {
                    let ke = ei_ds * k_proj[a] * k_proj[b];
                    k_mat[row + b] += ke;
                    kl_mat[row + b] += rb.rib_loss_eta * ke;
                    m_mat[row + b] += m_ds * bp.psi[a] * bp.psi[b];
                }
            }
        }
    }
}

fn add_bridges(
    cfg: &SoundboardFemConfig<'_>,
    k_mat: &mut [f64],
    kl_mat: &mut [f64],
    m_mat: &mut [f64],
) {
    let (p, rb) = (cfg.panel, cfg.ribs_bridge);
    let (rr_nx, rr_ny, n_modes) = (cfg.rr_nx, cfg.rr_ny, cfg.n_modes());
    let mut bp = BasisPoint::zeroed(cfg.rr_nx, cfg.rr_ny);
    let (mut k_proj, mut k_tors) = (vec![0.0_f64; n_modes], vec![0.0_f64; n_modes]);
    for pt in cfg.bridge_points {
        let u = pt.u.clamp(0.03, 0.97);
        let v = pt.v.clamp(0.05, 0.94);
        let (y_r, _, _) = eval_smooth_rim_y(
            u,
            p.length_x_m,
            p.width_y_m,
            p.bight_curve_depth,
            p.bight_curve_exp,
        );
        let (w_br, h_br, ds_br, ang) = (
            pt.width_m,
            pt.height_m,
            pt.segment_len_m,
            pt.tangent_angle_rad,
        );
        let (sb, cb) = ang.sin_cos();
        let ei = rb.bridge_young_pa * w_br * h_br.powi(3) / 12.0;
        let ga = KAPPA_MINDLIN * (0.12 * rb.bridge_young_pa) * w_br * h_br;
        let (ei_ds, gj_ds, m_ds) = (
            ei * ds_br,
            0.28 * ei * ds_br,
            rb.bridge_density_kg_m3 * w_br * h_br * ds_br,
        );
        eval_basis_point(cfg, u, v, &mut bp);
        for m_i in 0..rr_nx {
            let kxm = (m_i + 1) as f64 * PI / p.length_x_m;
            for n_i in 0..rr_ny {
                let a = m_i * rr_ny + n_i;
                let k_al = (cb * kxm + sb * (n_i + 1) as f64 * PI / y_r).abs();
                let timo = (ga / (ga + ei * k_al * k_al).max(1.0e-12)).sqrt();
                k_proj[a] =
                    timo * (cb * cb * bp.kxx[a] + sb * sb * bp.kyy[a] + cb * sb * bp.kxy2[a]);
                k_tors[a] = timo
                    * (-2.0 * cb * sb * bp.kxx[a]
                        + 2.0 * cb * sb * bp.kyy[a]
                        + (cb * cb - sb * sb) * bp.kxy2[a]);
            }
        }
        for a in 0..n_modes {
            let row = a * n_modes;
            for b in 0..=a {
                let ke = ei_ds * k_proj[a] * k_proj[b] + gj_ds * k_tors[a] * k_tors[b];
                k_mat[row + b] += ke;
                kl_mat[row + b] += rb.bridge_loss_eta * ke;
                m_mat[row + b] += m_ds * bp.psi[a] * bp.psi[b];
            }
        }
    }
}
