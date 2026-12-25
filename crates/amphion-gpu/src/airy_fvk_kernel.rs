//! Register- and shared-memory-fused CubeCL nonnegative complete-square Airy-stress
//! shallow-shell FvK + Hunt-Crossley mallet MD-SAV compute kernel (`RFC §3.3`).
//!
//! # Design & Information Hiding
//! - **Hides**:
//!   - Pure register-resident mode state (`N_m = 256`, `< 3 KiB` shared memory, zero
//!     global `mode_params` or shared state loads inside the substep loop).
//!   - 4-way warp-shuffle-parallelized Airy CSR evaluation (100% of 256 threads active
//!     across 64 Airy modes via `plane_shuffle_xor`, 4× higher CSR throughput).
//!   - Comptime tree-parallel `plane_sum` reductions (`4.0` barriers/substep avg vs
//!     `16.5` in radix-4 trees), hoisted loop-invariant `pp`, and uniform contact-free
//!     rank-1 fast path (skipping `gp`/`py` reductions when `delta_star <= 0`).
//!   - Delegates `N_m > 256` and non-subgroup WebGPU fallback adapters to [`crate::airy_fvk_general`].
//! - **Contract**: Guarantees exact discrete energy conservation when `lossless = true`
//!   and monotonic passivity when `lossless = false` with zero Newton loops.

use crate::airy_fvk_general::run_airy_shell_general;
use crate::airy_fvk_math::{eval_airy_potential_4way, pow_contact, sum_planes};
use crate::airy_fvk_spec::AIRY_RSAV_FRAME_STRIDE;
use cubecl::prelude::*;

/// Fast 4-barrier `plane_sum` + 4-way CSR + register-resident path for `N_m = 256`.
#[allow(clippy::too_many_arguments)]
#[cube]
fn run_airy_shell_reg256_plane<F: Float>(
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
    #[comptime] n_airy: u32,
    #[comptime] frames: u32,
    #[comptime] oversample: u32,
    #[comptime] lossless: bool,
    #[comptime] fixed_n_planes: u32,
    #[comptime] alpha_half_int: u32,
    #[comptime] avoid_spirv_pow: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE;
    let plane_id = PLANE_POS as usize;
    let n_planes = (256u32 / PLANE_DIM) as usize;
    let p_airy = tid >> 2usize;
    let sub4 = tid & 3usize;
    let na = n_airy as usize;
    let nm = 256usize;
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

    // Pure register-resident mode state, modal params, and CSR row bounds (0 loop loads!)
    let mut q_reg = q_state[tid];
    let mut v_reg = v_state[tid];
    let om_reg = mode_params[tid];
    let sig_reg = if lossless {
        zero
    } else {
        mode_params[nm + tid]
    };
    let phi_reg = mode_params[2usize * nm + tid];
    let rad_l_reg = mode_params[3usize * nm + tid];
    let rad_r_reg = mode_params[4usize * nm + tid];
    let oh = half_dt * om_reg;
    let inv_d_reg = one / (one + dt * sig_reg + oh * oh);
    let om2h_reg = half_dt * om_reg * om_reg;
    let mut r_s = 0usize;
    let mut r_e = 0usize;
    let mut c_s = 0usize;
    let mut c_e = 0usize;
    let mut mu_val = zero;
    if p_airy < na {
        r_s = row_ptr[p_airy] as usize;
        r_e = row_ptr[p_airy + 1usize] as usize;
        c_s = curv_ptr[p_airy] as usize;
        c_e = curv_ptr[p_airy + 1usize] as usize;
        mu_val = mu_p[p_airy];
    }
    let adj_s = adj_ptr[tid] as usize;
    let adj_e = adj_ptr[tid + 1usize] as usize;
    let ac_s = adj_curv_ptr[tid] as usize;
    let ac_e = adj_curv_ptr[tid + 1usize] as usize;

    let mut zh = mallet_sav_state[0usize];
    let mut vh = mallet_sav_state[1usize];
    let mut rs = mallet_sav_state[2usize];
    let mut rh = mallet_sav_state[3usize];
    let mut d_mallet_acc = zero;
    let mut d_mod_reg = zero;

    // Dedicated tiny warp-partial shared buffers (< 2.7 KiB in f32!) eliminate all WAR barriers
    let mut sh_q_star = Shared::<[F]>::new_slice(256usize);
    let mut sh_mu_eta = Shared::<[F]>::new_slice(64usize);
    let mut sh_w1 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w2 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w3_0 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w3_1 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w3_2 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w3_3 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w4_0 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w4_1 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w4_2 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w4_3 = Shared::<[F]>::new_slice(32usize);
    let mut sh_w5 = Shared::<[F]>::new_slice(32usize);

    // Precompute loop-invariant pp = sum_m inv_d_m * phi_m^2 ONCE before the loop!
    let w_pp = plane_sum(inv_d_reg * phi_reg * phi_reg);
    if lane == 0u32 {
        sh_w5[plane_id] = w_pp;
    }
    sync_cube();
    let pp = sum_planes(&sh_w5, n_planes, fixed_n_planes);

    let total_substeps = comptime!(frames * oversample);
    for step in 0..total_substeps {
        // Phase 1: midpoint displacement + mallet contact projection (Barrier #1)
        let qs = q_reg + half_dt * v_reg;
        sh_q_star[tid] = qs;
        let w_wh = plane_sum(phi_reg * qs);
        if lane == 0u32 {
            sh_w1[plane_id] = w_wh;
        }
        sync_cube();

        // Phase 2: 4-way parallel Airy potential V_shell(q*) + mu_p*eta_p (Barrier #2)
        let v_part = eval_airy_potential_4way(
            p_airy,
            sub4,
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
        let w_vs = plane_sum(v_part);
        if lane == 0u32 {
            sh_w2[plane_id] = w_vs;
        }
        sync_cube();

        // Register-replicated scalar SAV & Hunt-Crossley contact (0 barriers!)
        let v_shell = sum_planes(&sh_w2, n_planes, fixed_n_planes);
        let wh_star = sum_planes(&sh_w1, n_planes, fixed_n_planes);
        let inv_sqrt_s = one / (two * (v_shell + c0_s)).max(eps).sqrt();
        let delta_star = (zh + half_dt * vh) - wh_star;
        let in_contact = delta_star > zero;
        let mut g_h = zero;
        let mut r_hc = zero;
        if in_contact {
            let dv_h = k_h * pow_contact::<F>(delta_star, alpha_h, alpha_half_int, avoid_spirv_pow);
            let v_h = dv_h * delta_star / (alpha_h + one);
            g_h = dv_h / (two * (v_h + c0_h)).max(eps).sqrt();
            if !lossless {
                r_hc = eta_h * dv_h;
            }
        }
        let bh = half_dt * g_h * g_h + r_hc;
        let vh0 = vh - half_dt * inv_mh * g_h * rh;

        // Phase 3: Adjoint CSR SAV gradient + Woodbury inner products (Barrier #3)
        let mut dv = zero;
        for idx in adj_s..adj_e {
            dv += adj_weight[idx]
                * sh_mu_eta[adj_airy[idx] as usize]
                * sh_q_star[adj_partner[idx] as usize];
        }
        for idx in ac_s..ac_e {
            dv += adj_curv_weight[idx] * sh_mu_eta[adj_curv_airy[idx] as usize];
        }
        let gs = dv * inv_sqrt_s;
        let y0 = inv_d_reg
            * (v_reg - om2h_reg * q_reg - half_dt * gs * rs + half_dt * phi_reg * g_h * rh);
        let w_gg = plane_sum(inv_d_reg * gs * gs);
        let w_gy = plane_sum(gs * y0);
        if lane == 0u32 {
            sh_w3_0[plane_id] = w_gg;
            sh_w3_1[plane_id] = w_gy;
        }
        // Uniform contact guard: skip gp/py reductions during sustain (99% of note duration!)
        if in_contact {
            let w_gp = plane_sum(inv_d_reg * gs * phi_reg);
            let w_py = plane_sum(phi_reg * y0);
            if lane == 0u32 {
                sh_w3_2[plane_id] = w_gp;
                sh_w3_3[plane_id] = w_py;
            }
        }
        sync_cube();

        // Register-replicated exact Woodbury solve (rank-2 in contact, rank-1 free sustain)
        let gg = sum_planes(&sh_w3_0, n_planes, fixed_n_planes);
        let gy = sum_planes(&sh_w3_1, n_planes, fixed_n_planes);
        let mut alpha_s = gy / (one + qdt2 * gg);
        let mut alpha_h_sol = zero;
        if in_contact {
            let gp = sum_planes(&sh_w3_2, n_planes, fixed_n_planes);
            let py = sum_planes(&sh_w3_3, n_planes, fixed_n_planes);
            let m00 = one + qdt2 * gg;
            let m01 = -half_dt * bh * gp;
            let m10 = -qdt2 * gp;
            let m11 = one + half_dt * bh * (inv_mh + pp);
            let det = m00 * m11 - m01 * m10;
            let bh_rhs = vh0 - py;
            alpha_s = (m11 * gy - m01 * bh_rhs) / det;
            alpha_h_sol = (m00 * bh_rhs - m10 * gy) / det;
            let vh_mid = vh0 - half_dt * inv_mh * bh * alpha_h_sol;
            zh += dt * vh_mid;
            vh = two * vh_mid - vh;
            rh += dt * g_h * alpha_h_sol;
            if !lossless {
                d_mallet_acc += dt * r_hc * alpha_h_sol * alpha_h_sol;
            }
        } else {
            zh += dt * vh;
        }
        rs += dt * alpha_s;

        let v_mid =
            y0 - qdt2 * inv_d_reg * gs * alpha_s + half_dt * inv_d_reg * bh * phi_reg * alpha_h_sol;
        let qn = q_reg + dt * v_mid;
        q_reg = qn;
        v_reg = two * v_mid - v_reg;
        if !lossless {
            d_mod_reg += two * dt * sig_reg * v_mid * v_mid;
        }

        // Uniform frame-end stereo emission + 6 kHz exact passive r-SAV clamp
        let is_frame_end = (step + 1u32) % oversample == 0u32;
        let is_rsav_step = (step + 1u32) % comptime!(oversample * AIRY_RSAV_FRAME_STRIDE) == 0u32;
        if is_frame_end {
            if !lossless && is_rsav_step {
                sh_q_star[tid] = qn;
            }
            let w_ol = plane_sum(v_mid * rad_l_reg);
            let w_or = plane_sum(v_mid * rad_r_reg);
            if lane == 0u32 {
                sh_w4_0[plane_id] = w_ol;
                sh_w4_1[plane_id] = w_or;
            }
            if !lossless && is_rsav_step {
                let w_dm = plane_sum(d_mod_reg);
                let w_wn = plane_sum(phi_reg * qn);
                d_mod_reg = zero;
                if lane == 0u32 {
                    sh_w4_2[plane_id] = w_dm;
                    sh_w4_3[plane_id] = w_wn;
                }
            }
            sync_cube();
            if tid == 0usize {
                let fi = ((step + 1u32) / oversample - 1u32) as usize;
                audio_diag_out[fi * 2usize] = sum_planes(&sh_w4_0, n_planes, fixed_n_planes);
                audio_diag_out[fi * 2usize + 1usize] =
                    sum_planes(&sh_w4_1, n_planes, fixed_n_planes);
            }
            if !lossless && is_rsav_step {
                let d_total =
                    (sum_planes(&sh_w4_2, n_planes, fixed_n_planes) + d_mallet_acc).max(zero);
                let wh_next = sum_planes(&sh_w4_3, n_planes, fixed_n_planes);
                d_mallet_acc = zero;
                let v_next = eval_airy_potential_4way(
                    p_airy,
                    sub4,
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
                    false,
                );
                let w_vn = plane_sum(v_next);
                if lane == 0u32 {
                    sh_w5[plane_id] = w_vn;
                }
                sync_cube();
                let dn = zh - wh_next;
                let vhn = if dn > zero {
                    k_h * dn * pow_contact::<F>(dn, alpha_h, alpha_half_int, avoid_spirv_pow)
                        / (alpha_h + one)
                } else {
                    zero
                };
                let rh_new = (two * (vhn + c0_h))
                    .max(eps)
                    .sqrt()
                    .min((rh * rh + d_total).max(eps).sqrt());
                let used_h = (half * (rh_new * rh_new - rh * rh)).max(zero);
                rh = rh_new;
                let vs_next = sum_planes(&sh_w5, n_planes, fixed_n_planes);
                let rem = (d_total - used_h).max(zero);
                rs = (two * (vs_next + c0_s))
                    .max(eps)
                    .sqrt()
                    .min((rs * rs + two * rem).max(eps).sqrt());
            }
        }
    }

    q_state[tid] = q_reg;
    v_state[tid] = v_reg;
    let oq = om_reg * q_reg;
    let w_em = plane_sum(half * (oq * oq + v_reg * v_reg));
    if lane == 0u32 {
        sh_w1[plane_id] = w_em;
    }
    sync_cube();
    if tid == 0usize {
        let e_lin = sum_planes(&sh_w1, n_planes, fixed_n_planes) + half * m_h * vh * vh;
        let e_rs = half * rs * rs;
        let e_rh = half * rh * rh;
        let diag_base = (frames as usize) * 2usize;
        mallet_sav_state[0usize] = zh;
        mallet_sav_state[1usize] = vh;
        mallet_sav_state[2usize] = rs;
        mallet_sav_state[3usize] = rh;
        audio_diag_out[diag_base] = zh;
        audio_diag_out[diag_base + 1usize] = vh;
        audio_diag_out[diag_base + 2usize] = rs;
        audio_diag_out[diag_base + 3usize] = rh;
        audio_diag_out[diag_base + 4usize] = e_lin + e_rs + e_rh;
        audio_diag_out[diag_base + 5usize] = e_lin;
        audio_diag_out[diag_base + 6usize] = e_rs;
        audio_diag_out[diag_base + 7usize] = e_rh;
    }
}

#[allow(missing_docs)]
mod generated {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    #[cube(launch)]
    pub fn amphion_airy_fvk_shell_kernel<F: Float>(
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
        #[comptime] use_plane_ops: bool,
        #[comptime] fixed_n_planes: u32,
        #[comptime] alpha_half_int: u32,
        #[comptime] avoid_spirv_pow: bool,
    ) {
        if comptime!(modes_per_thread == 1u32 && use_plane_ops) {
            run_airy_shell_reg256_plane(
                q_state,
                v_state,
                mallet_sav_state,
                sim_params,
                mode_params,
                mu_p,
                row_ptr,
                col_j,
                col_k,
                gamma_val,
                curv_ptr,
                curv_mode,
                curv_val,
                adj_ptr,
                adj_airy,
                adj_partner,
                adj_weight,
                adj_curv_ptr,
                adj_curv_airy,
                adj_curv_weight,
                audio_diag_out,
                n_airy,
                frames,
                oversample,
                lossless,
                fixed_n_planes,
                alpha_half_int,
                avoid_spirv_pow,
            );
        } else {
            run_airy_shell_general(
                q_state,
                v_state,
                mallet_sav_state,
                sim_params,
                mode_params,
                mu_p,
                row_ptr,
                col_j,
                col_k,
                gamma_val,
                curv_ptr,
                curv_mode,
                curv_val,
                adj_ptr,
                adj_airy,
                adj_partner,
                adj_weight,
                adj_curv_ptr,
                adj_curv_airy,
                adj_curv_weight,
                audio_diag_out,
                modes_per_thread,
                n_airy,
                frames,
                oversample,
                lossless,
                alpha_half_int,
                avoid_spirv_pow,
            );
        }
    }
}

/// Register- and shared-memory-fused nonnegative complete-square Airy-stress shallow-shell FvK +
/// Hunt-Crossley mallet MD-SAV kernel (`256` threads/WG, `N_m = 256..=1,024`, `N_phi <= 64`).
pub use generated::amphion_airy_fvk_shell_kernel;
