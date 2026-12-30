//! Generalized pure-Rust CubeCL modal body + unitary FDN compute kernel and engine.
//!
//! # Design & Information Hiding
//! - **Hides**: Cancellation-free Cayley rotation (`q_rot = q0 + (dm1*q0 + sn*p0)`),
//!   multi-instance heterogeneous batching along `CUBE_POS_Y` (`inst = active_inst_map[batch_pos]`
//!   with in-kernel per-instance reset bit 31), strict **8-storage-buffer WebGPU baseline
//!   packing** (`<= 8` bindings/stage, `2.25 KiB` workgroup shared memory `<< 32 KiB`),
//!   optional 3rd longitudinal bridge drive port (`has_port3`), passive in-kernel 1-pole
//!   FDN HF absorption (`fdn_lp_state`, `fdn_lp_alpha`), live smooth passive per-block
//!   `room_mix` ramping with true-dry FDN flush, compile-time FDN mixer specialization
//!   (`Fwht64`, `Fwht16`, `GivensDiffGfdn8`), on-GPU final stereo reduction (`<= 3 KiB`
//!   PCIe per 128f `f32` 2-port instance), and dual `f32`/`f64` precision dispatch across
//!   CUDA, Vulkan SPIR-V, Metal MSL, and WebGPU WGSL.
//! - **Contract**: Serves `ConcertPiano` and all heterogeneous batched modal bodies via
//!   one generic `<F: Float>` kernel with zero hand-written shaders and zero `std::thread`
//!   coupling (`wasm32` + WebGPU ready).
//! - **Failure**: Construction validates precision & tables before GPU allocation.

pub use super::engine::ModalBodyGpuEngine;
pub use super::spec::{
    FdnMixerKind, MODAL_WORKGROUP_THREADS, ModalBodyConfig, ModalBodyTables,
    apply_unitary_mixer_f64,
};
use cubecl::prelude::*;

/// Bit flag on `active_inst_map[batch_pos]` requesting in-kernel reset of `inst` before stepping.
pub const ACTIVE_INST_RESET_FLAG: u32 = 0x8000_0000;

/// Mask extracting the persistent instance slot index from `active_inst_map[batch_pos]`.
pub const ACTIVE_INST_INDEX_MASK: u32 = 0x7FFF_FFFF;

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
    } else {
        // Two full 4x4 normalized Hadamard blocks (H_4 / 2) in shared memory
        // coupled by symmetric orthogonal reflection [[ca*I_4, sa*I_4], [sa*I_4, -ca*I_4]]
        // (Das, Schlecht & Välimäki, IEEE TASLP 2021). Matches phs::cavity_fdn & spec.rs exactly.
        #[unroll]
        for lvl in 0..2usize {
            let h = 1usize << lvl;
            if tid < 4usize {
                let grp = tid / 2usize;
                let sub = tid % 2usize;
                let base = grp * 4usize + (sub / h) * (2usize * h) + (sub % h);
                let va = sh_wmix[base];
                let vb = sh_wmix[base + h];
                sh_wmix[base] = va + vb;
                sh_wmix[base + h] = va - vb;
            }
            sync_cube();
        }
        if is_fdn {
            let inv_norm =
                F::new(1.0_f32) / (couple_cos * couple_cos + couple_sin * couple_sin).sqrt();
            let ca = couple_cos * inv_norm;
            let sa = couple_sin * inv_norm;
            let partner = if tid < 4usize {
                tid + 4usize
            } else {
                tid - 4usize
            };
            let self_g = sh_wmix[tid] * F::new(0.5_f32);
            let other_g = sh_wmix[partner] * F::new(0.5_f32);
            if tid < 4usize {
                wm = ca * self_g + sa * other_g;
            } else {
                wm = sa * other_g - ca * self_g;
            }
        }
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

    /// Generalized pure-Rust CubeCL multi-instance modal body + unitary FDN kernel
    /// (`<F: Float>`, strictly **8 storage buffer bindings** for universal WebGPU baseline
    /// compliance, cancellation-free Cayley, heterogeneous batching along `CUBE_POS_Y`).
    #[allow(clippy::too_many_arguments)]
    #[cube(launch)]
    pub fn amphion_modal_body_fdn_kernel<F: Float>(
        // Binding 0: [cap * 2 * um] -> per-instance [q[um], p[um]]
        upper_state: &mut Tensor<F>,
        // Binding 1: [cap * (upper_planes*um + (5*fc+3) + 4*cm)] -> per-instance tables
        body_params: &Tensor<F>,
        // Binding 2: [cap * fc * fstride | cap * fc] -> [fdn_buf | fdn_lp_state]
        fdn_state: &mut Tensor<F>,
        // Binding 3: [cap * fc | cap * fc | cap] -> [fdn_ptrs | fdn_lens | active_inst_map]
        fdn_u32: &mut Tensor<u32>,
        // Binding 4: [cap * frames * drive_stride] -> compact batch drive
        drive: &Tensor<F>,
        // Binding 5: [cap * 2] -> compact batch [room_mix_start, room_mix_end]
        room_mix: &Tensor<F>,
        // Binding 6: [cap * frames * 2 * cm] -> compact batch [core_q, core_v] ([1] if cm == 0)
        core_qv: &Tensor<F>,
        // Binding 7: [cap * wgs_per_inst * frames * 2] -> compact batch stereo partial sums
        wg_audio_lr: &mut Tensor<F>,
        capacity: u32,
        #[comptime] upper_modes: u32,
        #[comptime] core_modes: u32,
        #[comptime] fdn_channels: u32,
        #[comptime] fdn_stride: u32,
        #[comptime] mixer_kind: u32,
        #[comptime] frames: u32,
        #[comptime] lossless: bool,
        #[comptime] has_port3: bool,
    ) {
        let tid = UNIT_POS_X as usize;
        let wg_local = CUBE_POS_X as usize;
        let batch_pos = CUBE_POS_Y as usize;
        let cap = capacity as usize;
        let um = upper_modes as usize;
        let cm = core_modes as usize;
        let fc = fdn_channels as usize;
        let fstride = fdn_stride as usize;
        let f_len = frames as usize;
        let wgs_per_inst = comptime!((upper_modes + core_modes).div_ceil(256u32) as usize);
        let wg_global = batch_pos * wgs_per_inst + wg_local;

        // Compact `batch_pos` addresses drive/room_mix/output buffers; persistent `inst`
        // addresses per-instance tables & state in VRAM (bit 31 requests in-kernel reset).
        let active_map_off = 2usize * cap * fc;
        let raw_entry = fdn_u32[active_map_off + batch_pos];
        let inst = (raw_entry & 0x7FFF_FFFFu32) as usize;
        let do_reset = (raw_entry & 0x8000_0000u32) != 0u32;

        let mode_id = wg_local * 256usize + tid;
        let is_upper = mode_id < um;
        let is_core = !is_upper && (mode_id < (um + cm));
        let is_fdn = comptime!(fdn_channels > 0u32) && (wg_local == 0usize) && (tid < fc);

        let upper_planes = comptime!(if has_port3 { 8usize } else { 7usize });
        let drive_stride = comptime!(if has_port3 { 5usize } else { 4usize });
        let per_inst_params = upper_planes * um + (5usize * fc + 3usize) + 4usize * cm;

        let inst_u_off = inst * (2usize * um);
        let inst_bp_off = inst * per_inst_params;
        let inst_fp_off = inst_bp_off + upper_planes * um;
        let inst_cr_off = inst_fp_off + (5usize * fc + 3usize);
        let inst_fdn_off = inst * (fc * fstride);
        let inst_lp_off = cap * (fc * fstride) + inst * fc;
        let inst_fptr_off = inst * fc;
        let inst_flen_off = cap * fc + inst * fc;

        let batch_drv_base = batch_pos * f_len * drive_stride;
        let batch_core_base = batch_pos * f_len * (2usize * cm);
        let wg_out_base = (wg_global * f_len) * 2usize;
        let zero = F::new(0.0_f32);
        let one = F::new(1.0_f32);
        let lp_bypass_thresh = F::new(0.999_999_f32);
        let rm_dry_thresh = F::new(1e-6_f32);
        let rm_inv_frames = one / F::cast_from(frames);

        let mut q_reg = zero;
        let mut p_reg = zero;
        let mut dm1_reg = zero;
        let mut sn_reg = zero;
        let mut dc_reg = one;
        let mut bwv_reg = zero;
        let mut bwh_reg = zero;
        let mut bwl_reg = zero;
        let mut rl_reg = zero;
        let mut rr_reg = zero;
        if comptime!(upper_modes > 0u32) && is_upper {
            if !do_reset {
                q_reg = upper_state[inst_u_off + mode_id];
                p_reg = upper_state[inst_u_off + um + mode_id];
            }
            dm1_reg = body_params[inst_bp_off + mode_id];
            sn_reg = body_params[inst_bp_off + um + mode_id];
            if !lossless {
                dc_reg = body_params[inst_bp_off + 2usize * um + mode_id];
            }
            bwv_reg = body_params[inst_bp_off + 3usize * um + mode_id];
            bwh_reg = body_params[inst_bp_off + 4usize * um + mode_id];
            rl_reg = body_params[inst_bp_off + 5usize * um + mode_id];
            rr_reg = body_params[inst_bp_off + 6usize * um + mode_id];
            if comptime!(has_port3) {
                bwl_reg = body_params[inst_bp_off + 7usize * um + mode_id];
            }
        }

        let mut clv_reg = zero;
        let mut cld_reg = zero;
        let mut crv_reg = zero;
        let mut crd_reg = zero;
        if comptime!(core_modes > 0u32) && is_core {
            let c_idx = mode_id - um;
            clv_reg = body_params[inst_cr_off + c_idx];
            cld_reg = body_params[inst_cr_off + cm + c_idx];
            crv_reg = body_params[inst_cr_off + 2usize * cm + c_idx];
            crd_reg = body_params[inst_cr_off + 3usize * cm + c_idx];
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
        let mut loc_lp_alpha = one;
        let mut loc_lp_state = zero;
        let mut rm_start = one;
        let mut rm_end = one;
        if comptime!(fdn_channels > 0u32) && is_fdn {
            loc_flen = fdn_u32[inst_flen_off + tid];
            if do_reset {
                let ch_base = inst_fdn_off + tid * fstride;
                for i in 0..fstride {
                    fdn_state[ch_base + i] = zero;
                }
            } else {
                loc_fptr = fdn_u32[inst_fptr_off + tid];
                loc_lp_state = fdn_state[inst_lp_off + tid];
            }
            loc_fcos = body_params[inst_fp_off + tid];
            loc_fsin = body_params[inst_fp_off + fc + tid];
            if !lossless {
                loc_fgain = body_params[inst_fp_off + 2usize * fc + tid];
                loc_lp_alpha = body_params[inst_fp_off + 5usize * fc + 2usize];
                rm_start = room_mix[batch_pos * 2usize];
                rm_end = room_mix[batch_pos * 2usize + 1usize];
            }
            loc_frad_l = body_params[inst_fp_off + 3usize * fc + tid];
            loc_frad_r = body_params[inst_fp_off + 4usize * fc + tid];
            couple_cos = body_params[inst_fp_off + 5usize * fc];
            couple_sin = body_params[inst_fp_off + 5usize * fc + 1usize];
        }
        let rm_is_unity = (rm_start == one) && (rm_end == one);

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
            let drv_base = batch_drv_base + fi * drive_stride;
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
                    let mut p_next = dc_reg * p_rot
                        + drive[drv_base] * bwv_reg
                        + drive[drv_base + 1usize] * bwh_reg;
                    if comptime!(has_port3) {
                        p_next += drive[drv_base + 4usize] * bwl_reg;
                    }
                    p_reg = p_next;
                }
            }

            let mut fdn_pl = zero;
            let mut fdn_pr = zero;
            if comptime!(fdn_channels > 0u32) {
                if tid < fc {
                    if wg_local == 0usize {
                        let mut sample =
                            fdn_state[inst_fdn_off + tid * fstride + (loc_fptr as usize)];
                        #[allow(clippy::collapsible_if)]
                        if !lossless {
                            if loc_lp_alpha < lp_bypass_thresh {
                                loc_lp_state =
                                    loc_lp_state + loc_lp_alpha * (sample - loc_lp_state);
                                sample = loc_lp_state;
                            }
                        }
                        sh_wmix[tid] = sample;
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
                    if lossless || rm_is_unity {
                        p_reg = loc_fcos * vb + loc_fsin * wm;
                        fdn_state[inst_fdn_off + tid * fstride + (loc_fptr as usize)] =
                            loc_fgain * (loc_fcos * wm - loc_fsin * vb);
                        fdn_pl = wm * loc_frad_l;
                        fdn_pr = wm * loc_frad_r;
                    } else {
                        let frac = F::cast_from(f + 1u32) * rm_inv_frames;
                        let mix = rm_start + (rm_end - rm_start) * frac;
                        if mix <= rm_dry_thresh {
                            // True dry bypass: decouple Givens port and flush delay/LP state so
                            // re-enabling room_mix later never bursts stale trapped tail energy.
                            fdn_state[inst_fdn_off + tid * fstride + (loc_fptr as usize)] = zero;
                            loc_lp_state = zero;
                            fdn_pl = zero;
                            fdn_pr = zero;
                        } else {
                            // Align with ConcertPiano's room_mix law ([0.0, 2.0] wet, <= 1.5 angle
                            // scale, |sin(phi)| <= sin(pi/4)) so macro > 0.5 never saturates at 1.0
                            // while preserving strict passivity (`1 - eff_sin^2 >= 0.5`).
                            let angle_mix = F::min(mix, F::new(1.5_f32));
                            let sin_cap = F::new(std::f32::consts::FRAC_1_SQRT_2);
                            let eff_sin = F::max(F::min(loc_fsin * angle_mix, sin_cap), zero - sin_cap);
                            let eff_cos = F::sqrt(F::max(one - eff_sin * eff_sin, zero));
                            p_reg = eff_cos * vb + eff_sin * wm;
                            fdn_state[inst_fdn_off + tid * fstride + (loc_fptr as usize)] =
                                loc_fgain * (eff_cos * wm - eff_sin * vb);
                            fdn_pl = wm * loc_frad_l * mix;
                            fdn_pr = wm * loc_frad_r * mix;
                        }
                    }
                    loc_fptr += 1u32;
                    if loc_fptr >= loc_flen {
                        loc_fptr = 0u32;
                    }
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
                    let core_base = batch_core_base + fi * (2usize * cm);
                    let qb = core_qv[core_base + c_idx];
                    let vb = core_qv[core_base + cm + c_idx];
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
            upper_state[inst_u_off + mode_id] = q_reg;
            upper_state[inst_u_off + um + mode_id] = p_reg;
        }
        if comptime!(fdn_channels > 0u32) && is_fdn {
            if !lossless && (rm_end <= rm_dry_thresh) {
                // Ensure the entire FDN delay line and LP state are completely flushed whenever
                // room_mix reaches true dry (0.0) so re-enabling room_mix later never emits
                // trapped stale tail energy even after a single dry block.
                let ch_base = inst_fdn_off + tid * fstride;
                let flen_usize = loc_flen as usize;
                for i in 0..flen_usize {
                    fdn_state[ch_base + i] = zero;
                }
                loc_lp_state = zero;
            }
            fdn_u32[inst_fptr_off + tid] = loc_fptr;
            fdn_state[inst_lp_off + tid] = loc_lp_state;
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
        let batch_pos = CUBE_POS_X as usize;
        let f_len = frames as usize;
        let wpi = wgs_per_inst as usize;
        let stride = CUBE_DIM_X as usize;
        let wg_base = batch_pos * wpi;
        let out_base = batch_pos * f_len * 2usize;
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

    /// On-GPU zeroing of persistent modal + FDN + LP state for `inst_start..(inst_start + CUBE_COUNT_X)`
    /// using only 3 storage buffer bindings, zero host allocations, and zero PCIe upload.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch)]
    pub fn reset_modal_body_state_kernel<F: Float>(
        upper_state: &mut Tensor<F>,
        fdn_state: &mut Tensor<F>,
        fdn_u32: &mut Tensor<u32>,
        capacity: u32,
        inst_start: u32,
        #[comptime] upper_modes: u32,
        #[comptime] fdn_channels: u32,
        #[comptime] fdn_stride: u32,
    ) {
        let tid = UNIT_POS_X as usize;
        let stride = CUBE_DIM_X as usize;
        let cap = capacity as usize;
        let inst = (inst_start as usize) + (CUBE_POS_X as usize);
        let um = upper_modes as usize;
        let fc = fdn_channels as usize;
        let fstride = fdn_stride as usize;
        let zero = F::new(0.0_f32);

        if comptime!(upper_modes > 0u32) {
            let base = inst * (2usize * um);
            let mut m = tid;
            while m < um {
                upper_state[base + m] = zero;
                upper_state[base + um + m] = zero;
                m += stride;
            }
        }
        if comptime!(fdn_channels > 0u32) {
            let fptr_base = inst * fc;
            let lp_base = cap * (fc * fstride) + inst * fc;
            if tid < fc {
                fdn_u32[fptr_base + tid] = 0u32;
                fdn_state[lp_base + tid] = zero;
            }
            let fdn_total = fc * fstride;
            let fdn_base = inst * fdn_total;
            let mut idx = tid;
            while idx < fdn_total {
                fdn_state[fdn_base + idx] = zero;
                idx += stride;
            }
        }
    }
}

/// Generalized pure-Rust CubeCL multi-instance modal body + unitary FDN compute kernel.
pub use generated::amphion_modal_body_fdn_kernel;
/// On-GPU workgroup-to-stereo final reduction kernel minimizing PCIe readback bandwidth.
pub use generated::reduce_workgroups_stereo_kernel;
/// On-GPU zero-alloc persistent modal + FDN state reset kernel.
pub use generated::reset_modal_body_state_kernel;
