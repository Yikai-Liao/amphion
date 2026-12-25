//! Generalized pure-Rust CubeCL modal body + unitary FDN compute kernel and engine.
//!
//! # Design & Information Hiding
//! - **Hides**: Cancellation-free Cayley rotation (`q_rot = q0 + (dm1*q0 + sn*p0)`),
//!   coalesced split-SoA register-fused modal stepping, compile-time FDN mixer
//!   specialization (`Fwht64`, `Fwht16`, `GivensDiffGfdn8`), on-GPU final stereo
//!   reduction (`<= 3 KiB` PCIe per 128f `f32` block in port-only mode), and dual
//!   `f32`/`f64` precision dispatch across CUDA, Vulkan SPIR-V, Metal, and WebGPU.
//! - **Contract**: Serves both `ConcertPiano` and all general instrument bodies via
//!   one generic `<F: Float>` kernel with zero hand-written shaders.
//! - **Failure**: Construction validates precision & tables before GPU allocation.

pub use crate::modal_body_engine::ModalBodyGpuEngine;
pub use crate::modal_body_spec::{
    FdnMixerKind, MODAL_WORKGROUP_THREADS, ModalBodyConfig, ModalBodyTables,
};
use cubecl::prelude::*;

#[cube]
fn apply_fdn_mixer<F: Float>(
    sh_wmix: &mut Shared<[F]>,
    tid: usize,
    is_fdn: bool,
    couple_cos: F,
    couple_sin: F,
    #[comptime] mixer_kind: u32,
) -> F {
    let mut wm = F::new(0.0_f32);
    if comptime!(mixer_kind == 0u32) {
        #[unroll]
        for lvl in 0..6usize {
            let h = 1usize << lvl;
            if tid < 32usize {
                let base = (tid / h) * (2usize * h) + (tid % h);
                let va = sh_wmix[base];
                let vb = sh_wmix[base + h];
                sh_wmix[base] = va + vb;
                sh_wmix[base + h] = va - vb;
            }
            sync_cube();
        }
        if is_fdn {
            wm = sh_wmix[tid] * F::new(0.125_f32);
        }
    } else if comptime!(mixer_kind == 1u32) {
        #[unroll]
        for lvl in 0..4usize {
            let h = 1usize << lvl;
            if tid < 8usize {
                let base = (tid / h) * (2usize * h) + (tid % h);
                let va = sh_wmix[base];
                let vb = sh_wmix[base + h];
                sh_wmix[base] = va + vb;
                sh_wmix[base + h] = va - vb;
            }
            sync_cube();
        }
        if is_fdn {
            wm = sh_wmix[tid] * F::new(0.25_f32);
        }
    } else if is_fdn {
        let s0 = F::new(0.5_f32)
            * (sh_wmix[0usize] + sh_wmix[1usize] + sh_wmix[2usize] + sh_wmix[3usize]);
        let s1 = F::new(0.5_f32)
            * (sh_wmix[4usize] + sh_wmix[5usize] + sh_wmix[6usize] + sh_wmix[7usize]);
        let proj = (couple_cos * s0 + couple_sin * s1)
            / (couple_cos * couple_cos + couple_sin * couple_sin);
        let delta = if tid < 4usize {
            couple_cos * proj
        } else {
            couple_sin * proj
        };
        wm = sh_wmix[tid] - delta;
    }
    wm
}

#[cube]
fn reduce_stereo_256<F: Float>(sh_pl: &mut Shared<[F]>, sh_pr: &mut Shared<[F]>, tid: usize) {
    if tid < 64usize {
        sh_pl[tid] =
            sh_pl[tid] + sh_pl[tid + 64usize] + sh_pl[tid + 128usize] + sh_pl[tid + 192usize];
        sh_pr[tid] =
            sh_pr[tid] + sh_pr[tid + 64usize] + sh_pr[tid + 128usize] + sh_pr[tid + 192usize];
    }
    sync_cube();
    if tid < 16usize {
        sh_pl[tid] =
            sh_pl[tid] + sh_pl[tid + 16usize] + sh_pl[tid + 32usize] + sh_pl[tid + 48usize];
        sh_pr[tid] =
            sh_pr[tid] + sh_pr[tid + 16usize] + sh_pr[tid + 32usize] + sh_pr[tid + 48usize];
    }
    sync_cube();
    if tid < 4usize {
        sh_pl[tid] = sh_pl[tid] + sh_pl[tid + 4usize] + sh_pl[tid + 8usize] + sh_pl[tid + 12usize];
        sh_pr[tid] = sh_pr[tid] + sh_pr[tid + 4usize] + sh_pr[tid + 8usize] + sh_pr[tid + 12usize];
    }
    sync_cube();
}

#[allow(missing_docs)]
mod generated {
    use super::*;

    /// Generalized pure-Rust CubeCL modal body + unitary FDN kernel (`<F: Float>`, cancellation-free Cayley).
    #[allow(clippy::too_many_arguments)]
    #[cube(launch)]
    pub fn amphion_modal_body_fdn_kernel<F: Float>(
        upper_q: &mut Tensor<F>,
        upper_p: &mut Tensor<F>,
        upper_params: &Tensor<F>,
        core_rad: &Tensor<F>,
        fdn_buf: &mut Tensor<F>,
        fdn_lens: &Tensor<u32>,
        fdn_ptrs: &mut Tensor<u32>,
        fdn_params: &Tensor<F>,
        core_q: &Tensor<F>,
        core_v: &Tensor<F>,
        drive: &Tensor<F>,
        wg_audio_lr: &mut Tensor<F>,
        #[comptime] upper_modes: u32,
        #[comptime] core_modes: u32,
        #[comptime] fdn_channels: u32,
        #[comptime] fdn_stride: u32,
        #[comptime] mixer_kind: u32,
        #[comptime] frames: u32,
        #[comptime] lossless: bool,
    ) {
        let tid = UNIT_POS_X as usize;
        let wg_global = CUBE_POS_X as usize;
        let um = upper_modes as usize;
        let cm = core_modes as usize;
        let fc = fdn_channels as usize;
        let fstride = fdn_stride as usize;
        let wgs_per_inst = comptime!((upper_modes + core_modes).div_ceil(256u32) as usize);
        let inst = wg_global / wgs_per_inst;
        let wg_local = wg_global % wgs_per_inst;
        let mode_id = wg_local * 256usize + tid;
        let is_upper = mode_id < um;
        let is_core = !is_upper && (mode_id < (um + cm));
        let is_fdn = comptime!(fdn_channels > 0u32) && (wg_local == 0usize) && (tid < fc);

        let inst_u_off = inst * um;
        let inst_fdn_off = inst * (fc * fstride);
        let inst_fptr_off = inst * fc;
        let wg_out_base = (wg_global * (frames as usize)) * 2usize;
        let zero = F::new(0.0_f32);
        let one = F::new(1.0_f32);

        let mut q_reg = zero;
        let mut p_reg = zero;
        let mut dm1_reg = zero;
        let mut sn_reg = zero;
        let mut dc_reg = one;
        let mut bwv_reg = zero;
        let mut bwh_reg = zero;
        let mut rl_reg = zero;
        let mut rr_reg = zero;
        if comptime!(upper_modes > 0u32) && is_upper {
            q_reg = upper_q[inst_u_off + mode_id];
            p_reg = upper_p[inst_u_off + mode_id];
            dm1_reg = upper_params[mode_id];
            sn_reg = upper_params[um + mode_id];
            if !lossless {
                dc_reg = upper_params[2usize * um + mode_id];
            }
            bwv_reg = upper_params[3usize * um + mode_id];
            bwh_reg = upper_params[4usize * um + mode_id];
            rl_reg = upper_params[5usize * um + mode_id];
            rr_reg = upper_params[6usize * um + mode_id];
        }

        let mut clv_reg = zero;
        let mut cld_reg = zero;
        let mut crv_reg = zero;
        let mut crd_reg = zero;
        if comptime!(core_modes > 0u32) && is_core {
            let c_idx = mode_id - um;
            clv_reg = core_rad[c_idx];
            cld_reg = core_rad[cm + c_idx];
            crv_reg = core_rad[2usize * cm + c_idx];
            crd_reg = core_rad[3usize * cm + c_idx];
        }

        let mut loc_fptr = 0u32;
        let mut loc_flen = 1u32;
        let mut loc_fcos = one;
        let mut loc_fsin = zero;
        let mut loc_fgain = one;
        let mut loc_frad_l = zero;
        let mut loc_frad_r = zero;
        let mut couple_cos = one;
        let mut couple_sin = zero;
        if comptime!(fdn_channels > 0u32) && is_fdn {
            loc_fptr = fdn_ptrs[inst_fptr_off + tid];
            loc_flen = fdn_lens[tid];
            loc_fcos = fdn_params[tid];
            loc_fsin = fdn_params[fc + tid];
            if !lossless {
                loc_fgain = fdn_params[2usize * fc + tid];
            }
            loc_frad_l = fdn_params[3usize * fc + tid];
            loc_frad_r = fdn_params[4usize * fc + tid];
            couple_cos = fdn_params[5usize * fc];
            couple_sin = fdn_params[5usize * fc + 1usize];
        }

        let sh_fdn_len = comptime!(if fdn_channels > 0u32 {
            fdn_channels as usize
        } else {
            1usize
        });
        let mut sh_wmix = Shared::<[F]>::new_slice(sh_fdn_len);
        let mut sh_pl = Shared::<[F]>::new_slice(256usize);
        let mut sh_pr = Shared::<[F]>::new_slice(256usize);

        for f in 0..frames {
            let fi = f as usize;
            let drv_base = fi * 4usize;
            if comptime!(upper_modes > 0u32) && is_upper {
                let q0 = q_reg;
                let p0 = p_reg;
                // Cancellation-free Cayley rotation: dm1 = -2a^2/(1+a^2) preserves 24-bit mantissa!
                let q_rot = q0 + (dm1_reg * q0 + sn_reg * p0);
                let p_rot = p0 + (dm1_reg * p0 - sn_reg * q0);
                if lossless {
                    q_reg = q_rot;
                    p_reg = p_rot;
                } else {
                    q_reg = dc_reg * q_rot;
                    p_reg = dc_reg * p_rot
                        + drive[drv_base] * bwv_reg
                        + drive[drv_base + 1usize] * bwh_reg;
                }
            }

            let mut fdn_pl = zero;
            let mut fdn_pr = zero;
            if comptime!(fdn_channels > 0u32) {
                if tid < fc {
                    if wg_local == 0usize {
                        sh_wmix[tid] = fdn_buf[inst_fdn_off + tid * fstride + (loc_fptr as usize)];
                    } else {
                        sh_wmix[tid] = zero;
                    }
                }
                sync_cube();
                let wm = apply_fdn_mixer(
                    &mut sh_wmix,
                    tid,
                    is_fdn,
                    couple_cos,
                    couple_sin,
                    mixer_kind,
                );
                if is_fdn {
                    let vb = p_reg;
                    p_reg = loc_fcos * vb + loc_fsin * wm;
                    fdn_buf[inst_fdn_off + tid * fstride + (loc_fptr as usize)] =
                        loc_fgain * (loc_fcos * wm - loc_fsin * vb);
                    loc_fptr += 1u32;
                    if loc_fptr >= loc_flen {
                        loc_fptr = 0u32;
                    }
                    fdn_pl = wm * loc_frad_l;
                    fdn_pr = wm * loc_frad_r;
                }
            }

            let mut my_pl = zero;
            let mut my_pr = zero;
            if !lossless {
                if comptime!(upper_modes > 0u32) && is_upper {
                    my_pl = p_reg * rl_reg + fdn_pl;
                    my_pr = p_reg * rr_reg + fdn_pr;
                    if mode_id == 0usize {
                        my_pl += drive[drv_base + 2usize];
                        my_pr += drive[drv_base + 3usize];
                    }
                } else if comptime!(core_modes > 0u32) && is_core {
                    let c_idx = mode_id - um;
                    let qb = core_q[fi * cm + c_idx];
                    let vb = core_v[fi * cm + c_idx];
                    my_pl = vb * clv_reg + qb * cld_reg;
                    my_pr = vb * crv_reg + qb * crd_reg;
                }
            }

            sh_pl[tid] = my_pl;
            sh_pr[tid] = my_pr;
            sync_cube();
            reduce_stereo_256(&mut sh_pl, &mut sh_pr, tid);
            if tid == 0usize {
                wg_audio_lr[wg_out_base + fi * 2usize] =
                    sh_pl[0usize] + sh_pl[1usize] + sh_pl[2usize] + sh_pl[3usize];
                wg_audio_lr[wg_out_base + fi * 2usize + 1usize] =
                    sh_pr[0usize] + sh_pr[1usize] + sh_pr[2usize] + sh_pr[3usize];
            }
            sync_cube();
        }

        if comptime!(upper_modes > 0u32) && is_upper {
            upper_q[inst_u_off + mode_id] = q_reg;
            upper_p[inst_u_off + mode_id] = p_reg;
        }
        if comptime!(fdn_channels > 0u32) && is_fdn {
            fdn_ptrs[inst_fptr_off + tid] = loc_fptr;
        }
    }

    /// On-GPU final stereo reduction across workgroups (`16 KiB -> 1 KiB` PCIe readback per 128f!).
    #[cube(launch)]
    pub fn reduce_workgroups_stereo_kernel<F: Float>(
        wg_audio_lr: &Tensor<F>,
        final_stereo_lr: &mut Tensor<F>,
        #[comptime] wgs_per_inst: u32,
        #[comptime] frames: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let inst = CUBE_POS_X as usize;
        let f_len = frames as usize;
        let wpi = wgs_per_inst as usize;
        let stride = CUBE_DIM_X as usize;
        let wg_base = inst * wpi;
        let out_base = inst * f_len * 2usize;
        let mut fi = tid;
        while fi < f_len {
            let mut pl = F::new(0.0_f32);
            let mut pr = F::new(0.0_f32);
            for wg in 0..wpi {
                let idx = ((wg_base + wg) * f_len + fi) * 2usize;
                pl += wg_audio_lr[idx];
                pr += wg_audio_lr[idx + 1usize];
            }
            final_stereo_lr[out_base + fi * 2usize] = pl;
            final_stereo_lr[out_base + fi * 2usize + 1usize] = pr;
            fi += stride;
        }
    }
}

/// Generalized pure-Rust CubeCL modal body + unitary FDN compute kernel.
pub use generated::amphion_modal_body_fdn_kernel;
/// On-GPU workgroup-to-stereo final reduction kernel minimizing PCIe readback bandwidth.
pub use generated::reduce_workgroups_stereo_kernel;
