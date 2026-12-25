//! Shared-memory-fused general Airy-FvK shallow-shell solver path for `N_m = 512..=1,024`
//! (`modes_per_thread > 1`) and WebGPU WGSL fallback adapters lacking subgroup `plane_sum`.
//!
//! # Design & Information Hiding
//! - **Hides**: Radix-4 shared-memory block reductions (`reduce_*_r4`) and compact `<= 28 KiB`
//!   workgroup staging arrays so `N_m = 1,024` fits cleanly inside WebGPU's 32 KiB limit.
//! - **Contract**: Numerically identical nonnegative complete-square Airy-FvK + Hunt-Crossley
//!   MD-SAV + per-frame r-SAV equations to [`crate::airy_fvk_kernel::run_airy_shell_reg256_plane`].

use crate::airy_fvk_math::{eval_airy_potential, pow_contact};
use crate::airy_fvk_spec::AIRY_RSAV_FRAME_STRIDE;
use cubecl::prelude::*;

#[cube]
fn reduce_pair_256_r4<F: Float>(a: &mut Shared<[F]>, b: &mut Shared<[F]>, tid: usize) {
    if tid < 64usize {
        a[tid] = a[tid] + a[tid + 64usize] + a[tid + 128usize] + a[tid + 192usize];
        b[tid] = b[tid] + b[tid + 64usize] + b[tid + 128usize] + b[tid + 192usize];
    }
    sync_cube();
    if tid < 16usize {
        a[tid] = a[tid] + a[tid + 16usize] + a[tid + 32usize] + a[tid + 48usize];
        b[tid] = b[tid] + b[tid + 16usize] + b[tid + 32usize] + b[tid + 48usize];
    }
    sync_cube();
    if tid < 4usize {
        a[tid] = a[tid] + a[tid + 4usize] + a[tid + 8usize] + a[tid + 12usize];
        b[tid] = b[tid] + b[tid + 4usize] + b[tid + 8usize] + b[tid + 12usize];
    }
    sync_cube();
}

#[cube]
fn reduce_five_256_r4<F: Float>(
    r0: &mut Shared<[F]>,
    r1: &mut Shared<[F]>,
    r2: &mut Shared<[F]>,
    r3: &mut Shared<[F]>,
    r4: &mut Shared<[F]>,
    tid: usize,
) {
    if tid < 64usize {
        r0[tid] = r0[tid] + r0[tid + 64usize] + r0[tid + 128usize] + r0[tid + 192usize];
        r1[tid] = r1[tid] + r1[tid + 64usize] + r1[tid + 128usize] + r1[tid + 192usize];
        r2[tid] = r2[tid] + r2[tid + 64usize] + r2[tid + 128usize] + r2[tid + 192usize];
        r3[tid] = r3[tid] + r3[tid + 64usize] + r3[tid + 128usize] + r3[tid + 192usize];
        r4[tid] = r4[tid] + r4[tid + 64usize] + r4[tid + 128usize] + r4[tid + 192usize];
    }
    sync_cube();
    if tid < 16usize {
        r0[tid] = r0[tid] + r0[tid + 16usize] + r0[tid + 32usize] + r0[tid + 48usize];
        r1[tid] = r1[tid] + r1[tid + 16usize] + r1[tid + 32usize] + r1[tid + 48usize];
        r2[tid] = r2[tid] + r2[tid + 16usize] + r2[tid + 32usize] + r2[tid + 48usize];
        r3[tid] = r3[tid] + r3[tid + 16usize] + r3[tid + 32usize] + r3[tid + 48usize];
        r4[tid] = r4[tid] + r4[tid + 16usize] + r4[tid + 32usize] + r4[tid + 48usize];
    }
    sync_cube();
    if tid < 4usize {
        r0[tid] = r0[tid] + r0[tid + 4usize] + r0[tid + 8usize] + r0[tid + 12usize];
        r1[tid] = r1[tid] + r1[tid + 4usize] + r1[tid + 8usize] + r1[tid + 12usize];
        r2[tid] = r2[tid] + r2[tid + 4usize] + r2[tid + 8usize] + r2[tid + 12usize];
        r3[tid] = r3[tid] + r3[tid + 4usize] + r3[tid + 8usize] + r3[tid + 12usize];
        r4[tid] = r4[tid] + r4[tid + 4usize] + r4[tid + 8usize] + r4[tid + 12usize];
    }
    sync_cube();
}

#[cube]
fn reduce_four_256_r4<F: Float>(
    r0: &mut Shared<[F]>,
    r1: &mut Shared<[F]>,
    r2: &mut Shared<[F]>,
    r3: &mut Shared<[F]>,
    tid: usize,
) {
    if tid < 64usize {
        r0[tid] = r0[tid] + r0[tid + 64usize] + r0[tid + 128usize] + r0[tid + 192usize];
        r1[tid] = r1[tid] + r1[tid + 64usize] + r1[tid + 128usize] + r1[tid + 192usize];
        r2[tid] = r2[tid] + r2[tid + 64usize] + r2[tid + 128usize] + r2[tid + 192usize];
        r3[tid] = r3[tid] + r3[tid + 64usize] + r3[tid + 128usize] + r3[tid + 192usize];
    }
    sync_cube();
    if tid < 16usize {
        r0[tid] = r0[tid] + r0[tid + 16usize] + r0[tid + 32usize] + r0[tid + 48usize];
        r1[tid] = r1[tid] + r1[tid + 16usize] + r1[tid + 32usize] + r1[tid + 48usize];
        r2[tid] = r2[tid] + r2[tid + 16usize] + r2[tid + 32usize] + r2[tid + 48usize];
        r3[tid] = r3[tid] + r3[tid + 16usize] + r3[tid + 32usize] + r3[tid + 48usize];
    }
    sync_cube();
    if tid < 4usize {
        r0[tid] = r0[tid] + r0[tid + 4usize] + r0[tid + 8usize] + r0[tid + 12usize];
        r1[tid] = r1[tid] + r1[tid + 4usize] + r1[tid + 8usize] + r1[tid + 12usize];
        r2[tid] = r2[tid] + r2[tid + 4usize] + r2[tid + 8usize] + r2[tid + 12usize];
        r3[tid] = r3[tid] + r3[tid + 4usize] + r3[tid + 8usize] + r3[tid + 12usize];
    }
    sync_cube();
}

#[cube]
fn reduce_one_64_r4<F: Float>(r0: &mut Shared<[F]>, tid: usize) {
    if tid < 16usize {
        r0[tid] = r0[tid] + r0[tid + 16usize] + r0[tid + 32usize] + r0[tid + 48usize];
    }
    sync_cube();
    if tid < 4usize {
        r0[tid] = r0[tid] + r0[tid + 4usize] + r0[tid + 8usize] + r0[tid + 12usize];
    }
    sync_cube();
}

#[allow(clippy::too_many_arguments)]
#[cube]
pub(crate) fn run_airy_shell_general<F: Float>(
    q_state: &mut Tensor<F>,
    v_state: &mut Tensor<F>,
    mallet_sav_state: &mut Tensor<F>,
    sim_params: &Tensor<F>,
    mode_params: &Tensor<F>,
    mu_p: &Tensor<F>,
    row_ptr: &Tensor<u32>,
    col_j: &Tensor<u32>,
    col_k: &Tensor<u32>,
    gamma_val: &Tensor<F>,
    curv_ptr: &Tensor<u32>,
    curv_mode: &Tensor<u32>,
    curv_val: &Tensor<F>,
    adj_ptr: &Tensor<u32>,
    adj_airy: &Tensor<u32>,
    adj_partner: &Tensor<u32>,
    adj_weight: &Tensor<F>,
    adj_curv_ptr: &Tensor<u32>,
    adj_curv_airy: &Tensor<u32>,
    adj_curv_weight: &Tensor<F>,
    audio_diag_out: &mut Tensor<F>,
    #[comptime] modes_per_thread: u32,
    #[comptime] n_airy: u32,
    #[comptime] frames: u32,
    #[comptime] oversample: u32,
    #[comptime] lossless: bool,
    #[comptime] alpha_half_int: u32,
    #[comptime] avoid_spirv_pow: bool,
) {
    let tid = UNIT_POS_X as usize;
    let mpt = modes_per_thread as usize;
    let nm = comptime!((modes_per_thread * 256u32) as usize);
    let na = n_airy as usize;
    let zero = F::new(0.0_f32);
    let half = F::new(0.5_f32);
    let one = F::new(1.0_f32);
    let two = F::new(2.0_f32);
    let eps = F::new(1.0e-30_f32);
    let dt = sim_params[0usize];
    let c0_s = sim_params[1usize];
    let c0_h = sim_params[2usize];
    let m_h = sim_params[3usize];
    let k_h = sim_params[4usize];
    let alpha_h = sim_params[5usize];
    let eta_h = sim_params[6usize];
    let inv_mh = sim_params[7usize];
    let half_dt = half * dt;
    let qdt2 = half_dt * half_dt;

    let mut sh_q = Shared::<[F]>::new_slice(nm);
    let mut sh_v = Shared::<[F]>::new_slice(nm);
    let mut sh_q_star = Shared::<[F]>::new_slice(nm);
    let mut sh_g_s = Shared::<[F]>::new_slice(nm);
    let mut sh_y0 = Shared::<[F]>::new_slice(nm);
    let mut sh_inv_d = Shared::<[F]>::new_slice(nm);
    let mut sh_om2h = Shared::<[F]>::new_slice(nm);
    let mut sh_mu_eta = Shared::<[F]>::new_slice(64usize);
    let mut sh_r0 = Shared::<[F]>::new_slice(256usize);
    let mut sh_r1 = Shared::<[F]>::new_slice(256usize);
    let mut sh_r2 = Shared::<[F]>::new_slice(256usize);
    let mut sh_r3 = Shared::<[F]>::new_slice(256usize);
    let mut sh_r4 = Shared::<[F]>::new_slice(256usize);
    let mut sh_sc = Shared::<[F]>::new_slice(16usize);

    let mut r_s = 0usize;
    let mut r_e = 0usize;
    let mut c_s = 0usize;
    let mut c_e = 0usize;
    let mut mu_val = zero;
    if tid < na {
        r_s = row_ptr[tid] as usize;
        r_e = row_ptr[tid + 1usize] as usize;
        c_s = curv_ptr[tid] as usize;
        c_e = curv_ptr[tid + 1usize] as usize;
        mu_val = mu_p[tid];
    }
    #[unroll]
    for slot in 0..mpt {
        let m = slot * 256usize + tid;
        sh_q[m] = q_state[m];
        sh_v[m] = v_state[m];
        let om = mode_params[m];
        let sig = if lossless { zero } else { mode_params[nm + m] };
        let oh = half_dt * om;
        sh_inv_d[m] = one / (one + dt * sig + oh * oh);
        sh_om2h[m] = half_dt * om * om;
    }
    if tid < 4usize {
        sh_sc[tid] = mallet_sav_state[tid];
    }
    if tid == 0usize {
        sh_sc[12usize] = zero;
    }
    sync_cube();

    let total_substeps = comptime!(frames * oversample);
    let mut d_mod_reg = zero;
    for step in 0..total_substeps {
        let mut wh_acc = zero;
        #[unroll]
        for slot in 0..mpt {
            let m = slot * 256usize + tid;
            let qs = sh_q[m] + half_dt * sh_v[m];
            sh_q_star[m] = qs;
            wh_acc += mode_params[2usize * nm + m] * qs;
        }
        sh_r1[tid] = wh_acc;
        sync_cube();
        sh_r0[tid] = eval_airy_potential(
            tid,
            na,
            r_s,
            r_e,
            c_s,
            c_e,
            mu_val,
            &sh_q_star,
            &mut sh_mu_eta,
            col_j,
            col_k,
            gamma_val,
            curv_mode,
            curv_val,
            true,
        );
        sync_cube();
        reduce_pair_256_r4(&mut sh_r0, &mut sh_r1, tid);
        if tid == 0usize {
            let vs = sh_r0[0usize] + sh_r0[1usize] + sh_r0[2usize] + sh_r0[3usize];
            let ws = sh_r1[0usize] + sh_r1[1usize] + sh_r1[2usize] + sh_r1[3usize];
            let ds = (sh_sc[0usize] + half_dt * sh_sc[1usize]) - ws;
            let mut gh = zero;
            let mut rhc = zero;
            if ds > zero {
                let dvh = k_h * pow_contact::<F>(ds, alpha_h, alpha_half_int, avoid_spirv_pow);
                let vh_p = dvh * ds / (alpha_h + one);
                gh = dvh / (two * (vh_p + c0_h)).max(eps).sqrt();
                if !lossless {
                    rhc = eta_h * dvh;
                }
            }
            sh_sc[4usize] = one / (two * (vs + c0_s)).max(eps).sqrt();
            sh_sc[5usize] = gh;
            sh_sc[6usize] = half_dt * gh * gh + rhc;
            sh_sc[7usize] = rhc;
            sh_sc[8usize] = sh_sc[1usize] - half_dt * inv_mh * gh * sh_sc[3usize];
        }
        sync_cube();
        let inv_sqrt_s = sh_sc[4usize];
        let rs = sh_sc[2usize];
        let rh = sh_sc[3usize];
        let gh = sh_sc[5usize];
        let mut s_gg = zero;
        let mut s_gp = zero;
        let mut s_pp = zero;
        let mut s_gy = zero;
        let mut s_py = zero;
        #[unroll]
        for slot in 0..mpt {
            let m = slot * 256usize + tid;
            let mut dv = zero;
            for idx in (adj_ptr[m] as usize)..(adj_ptr[m + 1usize] as usize) {
                dv += adj_weight[idx]
                    * sh_mu_eta[adj_airy[idx] as usize]
                    * sh_q_star[adj_partner[idx] as usize];
            }
            for idx in (adj_curv_ptr[m] as usize)..(adj_curv_ptr[m + 1usize] as usize) {
                dv += adj_curv_weight[idx] * sh_mu_eta[adj_curv_airy[idx] as usize];
            }
            let gs = dv * inv_sqrt_s;
            sh_g_s[m] = gs;
            let phi = mode_params[2usize * nm + m];
            let inv_d = sh_inv_d[m];
            let y0 = inv_d
                * (sh_v[m] - sh_om2h[m] * sh_q[m] - half_dt * gs * rs + half_dt * phi * gh * rh);
            sh_y0[m] = y0;
            s_gg += inv_d * gs * gs;
            s_gp += inv_d * gs * phi;
            s_pp += inv_d * phi * phi;
            s_gy += gs * y0;
            s_py += phi * y0;
        }
        sh_r0[tid] = s_gg;
        sh_r1[tid] = s_gp;
        sh_r2[tid] = s_pp;
        sh_r3[tid] = s_gy;
        sh_r4[tid] = s_py;
        sync_cube();
        reduce_five_256_r4(
            &mut sh_r0, &mut sh_r1, &mut sh_r2, &mut sh_r3, &mut sh_r4, tid,
        );
        if tid == 0usize {
            let gg = sh_r0[0usize] + sh_r0[1usize] + sh_r0[2usize] + sh_r0[3usize];
            let gp = sh_r1[0usize] + sh_r1[1usize] + sh_r1[2usize] + sh_r1[3usize];
            let pp = sh_r2[0usize] + sh_r2[1usize] + sh_r2[2usize] + sh_r2[3usize];
            let gy = sh_r3[0usize] + sh_r3[1usize] + sh_r3[2usize] + sh_r3[3usize];
            let py = sh_r4[0usize] + sh_r4[1usize] + sh_r4[2usize] + sh_r4[3usize];
            let bh = sh_sc[6usize];
            let gh_loc = sh_sc[5usize];
            let rhc_loc = sh_sc[7usize];
            let vh0_loc = sh_sc[8usize];
            let m00 = one + qdt2 * gg;
            let m01 = -half_dt * bh * gp;
            let m10 = -qdt2 * gp;
            let m11 = one + half_dt * bh * (inv_mh + pp);
            let det = m00 * m11 - m01 * m10;
            let rhs = vh0_loc - py;
            let as_s = (m11 * gy - m01 * rhs) / det;
            let ah_s = (m00 * rhs - m10 * gy) / det;
            let vhm = vh0_loc - half_dt * inv_mh * bh * ah_s;
            let prev_v = sh_sc[1usize];
            sh_sc[0usize] += dt * vhm;
            sh_sc[1usize] = two * vhm - prev_v;
            sh_sc[2usize] += dt * as_s;
            sh_sc[3usize] += dt * gh_loc * ah_s;
            sh_sc[9usize] = as_s;
            sh_sc[10usize] = ah_s;
            if !lossless {
                let prev = sh_sc[12usize];
                sh_sc[12usize] = prev + dt * rhc_loc * ah_s * ah_s;
            }
        }
        sync_cube();
        let as_s = sh_sc[9usize];
        let ah_s = sh_sc[10usize];
        let bh = sh_sc[6usize];
        let mut out_l = zero;
        let mut out_r = zero;
        let mut wh_next = zero;
        let is_frame_end = (step + 1u32) % oversample == 0u32;
        let is_rsav_step = (step + 1u32) % comptime!(oversample * AIRY_RSAV_FRAME_STRIDE) == 0u32;
        #[unroll]
        for slot in 0..mpt {
            let m = slot * 256usize + tid;
            let phi = mode_params[2usize * nm + m];
            let inv_d = sh_inv_d[m];
            let vm = sh_y0[m] - qdt2 * inv_d * sh_g_s[m] * as_s + half_dt * inv_d * bh * phi * ah_s;
            let qn = sh_q[m] + dt * vm;
            sh_q[m] = qn;
            sh_v[m] = two * vm - sh_v[m];
            if !lossless {
                d_mod_reg += two * dt * mode_params[nm + m] * vm * vm;
            }
            if is_frame_end {
                out_l += vm * mode_params[3usize * nm + m];
                out_r += vm * mode_params[4usize * nm + m];
                if !lossless && is_rsav_step {
                    wh_next += phi * qn;
                }
            }
        }
        if is_frame_end {
            sh_r0[tid] = out_l;
            sh_r1[tid] = out_r;
            sh_r2[tid] = if !lossless && is_rsav_step {
                d_mod_reg
            } else {
                zero
            };
            sh_r3[tid] = wh_next;
            if !lossless && is_rsav_step {
                d_mod_reg = zero;
            }
            sync_cube();
            reduce_four_256_r4(&mut sh_r0, &mut sh_r1, &mut sh_r2, &mut sh_r3, tid);
            if tid == 0usize {
                let fi = ((step + 1u32) / oversample - 1u32) as usize;
                audio_diag_out[fi * 2usize] =
                    sh_r0[0usize] + sh_r0[1usize] + sh_r0[2usize] + sh_r0[3usize];
                audio_diag_out[fi * 2usize + 1usize] =
                    sh_r1[0usize] + sh_r1[1usize] + sh_r1[2usize] + sh_r1[3usize];
                if !lossless && is_rsav_step {
                    let prev = sh_sc[12usize];
                    sh_sc[12usize] =
                        prev + sh_r2[0usize] + sh_r2[1usize] + sh_r2[2usize] + sh_r2[3usize];
                    sh_sc[13usize] = sh_r3[0usize] + sh_r3[1usize] + sh_r3[2usize] + sh_r3[3usize];
                }
            }
            sync_cube();
            if !lossless && is_rsav_step {
                sh_r0[tid] = eval_airy_potential(
                    tid,
                    na,
                    r_s,
                    r_e,
                    c_s,
                    c_e,
                    mu_val,
                    &sh_q,
                    &mut sh_mu_eta,
                    col_j,
                    col_k,
                    gamma_val,
                    curv_mode,
                    curv_val,
                    false,
                );
                sync_cube();
                reduce_one_64_r4(&mut sh_r0, tid);
                if tid == 0usize {
                    let d_tot = sh_sc[12usize].max(zero);
                    sh_sc[12usize] = zero;
                    let dn = sh_sc[0usize] - sh_sc[13usize];
                    let vhn = if dn > zero {
                        k_h * dn * pow_contact::<F>(dn, alpha_h, alpha_half_int, avoid_spirv_pow)
                            / (alpha_h + one)
                    } else {
                        zero
                    };
                    let rh_c = sh_sc[3usize];
                    let rh_n = (two * (vhn + c0_h))
                        .max(eps)
                        .sqrt()
                        .min((rh_c * rh_c + d_tot).max(eps).sqrt());
                    let used = (half * (rh_n * rh_n - rh_c * rh_c)).max(zero);
                    sh_sc[3usize] = rh_n;
                    let vs_n = sh_r0[0usize] + sh_r0[1usize] + sh_r0[2usize] + sh_r0[3usize];
                    let rs_c = sh_sc[2usize];
                    let rem = (d_tot - used).max(zero);
                    sh_sc[2usize] = (two * (vs_n + c0_s))
                        .max(eps)
                        .sqrt()
                        .min((rs_c * rs_c + two * rem).max(eps).sqrt());
                }
                sync_cube();
            }
        }
    }

    let mut e_mod = zero;
    #[unroll]
    for slot in 0..mpt {
        let m = slot * 256usize + tid;
        let qv = sh_q[m];
        let vv = sh_v[m];
        q_state[m] = qv;
        v_state[m] = vv;
        let oq = mode_params[m] * qv;
        e_mod += half * (oq * oq + vv * vv);
    }
    sh_r0[tid] = e_mod;
    sh_r1[tid] = zero;
    sync_cube();
    reduce_pair_256_r4(&mut sh_r0, &mut sh_r1, tid);
    if tid == 0usize {
        let zh = sh_sc[0usize];
        let vh = sh_sc[1usize];
        let rs = sh_sc[2usize];
        let rh = sh_sc[3usize];
        let e_lin =
            sh_r0[0usize] + sh_r0[1usize] + sh_r0[2usize] + sh_r0[3usize] + half * m_h * vh * vh;
        let e_rs = half * rs * rs;
        let e_rh = half * rh * rh;
        let db = (frames as usize) * 2usize;
        mallet_sav_state[0usize] = zh;
        mallet_sav_state[1usize] = vh;
        mallet_sav_state[2usize] = rs;
        mallet_sav_state[3usize] = rh;
        audio_diag_out[db] = zh;
        audio_diag_out[db + 1usize] = vh;
        audio_diag_out[db + 2usize] = rs;
        audio_diag_out[db + 3usize] = rh;
        audio_diag_out[db + 4usize] = e_lin + e_rs + e_rh;
        audio_diag_out[db + 5usize] = e_lin;
        audio_diag_out[db + 6usize] = e_rs;
        audio_diag_out[db + 7usize] = e_rh;
    }
}
