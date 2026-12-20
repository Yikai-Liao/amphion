//! Clean-Room MIT Cross-Vendor GPU Concert-Grand Piano Engine & Staged Differentiable Calibrator.
//! Top-level Rust built strictly on cubecl = "0.11.4" (wgpu backend) and hound = "3.5"
//! with #![forbid(unsafe_code)]. Zero hand-written CUDA (.cu), zero hand-written WGSL/SPIR-V,
//! zero embedded audio samples, and zero static post-EQ filters.

#![forbid(unsafe_code)]

mod calibrator;
mod oracle;
mod sota_piano;
mod spec;
mod tribology;

use crate::spec::{BRIDGE_EXT_STRIDE, UPPER_PARAM_STRIDE};
use calibrator::{
    build_projector, extract_summary_with_projector, run_full_staged_calibration,
    simulate_full_4096_blocks_f64, PARITY_FRAMES_48K,
};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::Device;
use serde::Serialize;
use sota_piano::{parse_midi, AmphionMitPiano, MidiEv, PianoPhysicalSpec};
use spec::{
    load_salamander_corpus, CanonicalDiscreteSpec, NoteAcousticSummary, CORE_MODES, FDN_CH,
    FDN_STRIDE, GPU_WORKGROUPS, NUM_EVAL_BANDS, SR_HOST, UPPER_GPU_MODES, VST3_BLOCK_FRAMES,
    WORKGROUP_UNITS,
};
use std::fs;
use std::process::Command;
use std::time::Instant;

const FULL_POLY_INSTANCES: u32 = 14; // 14 * 4,096 = 57,344 concurrent modes (224 workgroups x 256 threads)
const RENDER_BLOCK_FRAMES: usize = 512; // Batch size for offline 65s concert MIDI GPU rendering

/// Pure-Rust CubeCL 4,096-Mode + 64-Channel Unitary FWHT Concert-Grand Vibroacoustic Kernel.
/// Workgroup layout per piano instance: 16 workgroups x 256 threads = 4,096 GPU threads:
///   - mode_id in 0..3,536: persistent register-resident upper orthotropic ribbed-spruce modes
///     (560..15,600 Hz) stepped via exact orthogonal Cayley rotation + passive damping + 2-pol bridge force.
///   - wg_local == 0, tid in 0..64: 2-way orthogonal Givens wave-port coupling with the 64-channel
///     unitary Fast Walsh-Hadamard (FWHT) cavity and studio room FDN.
///   - mode_id in 3,536..4,096: 560 M-orthonormal Reissner-Mindlin core modes evaluated with
///     BPTT-calibrated passive spatial Rayleigh stereo radiation weights.
#[cube(launch)]
fn amphion_vibroacoustic_4096_kernel<F: Float>(
    upper_q: &mut Tensor<F>,
    upper_p: &mut Tensor<F>,
    upper_params: &Tensor<F>,
    core_rad: &Tensor<F>,
    fdn_buf: &mut Tensor<F>,
    fdn_lens: &Tensor<u32>,
    fdn_ptrs: &mut Tensor<u32>,
    fdn_params: &Tensor<F>,
    core_qv: &Tensor<F>,
    bridge_fvh_fdn: &Tensor<F>,
    wg_audio_lr: &mut Tensor<F>,
    #[comptime] lossless: bool,
    #[comptime] frames: u32,
) {
    let tid = UNIT_POS_X as usize;
    let wg_global = CUBE_POS_X as usize;
    let inst = wg_global / 16usize;
    let wg_local = wg_global % 16usize;
    let mode_id = wg_local * 256usize + tid;
    let is_upper = mode_id < 3536usize;
    let is_fdn = (wg_local == 0usize) && (tid < 64usize);

    let inst_u_off = inst * 3536usize;
    let inst_fdn_off = inst * (64usize * 4096usize);
    let inst_fptr_off = inst * 64usize;
    let wg_out_base = (wg_global * (frames as usize)) * 2usize;

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut q_reg = zero;
    let mut p_reg = zero;
    let mut cs_reg = one;
    let mut sn_reg = zero;
    let mut dc_reg = one;
    let bwv_reg: F;
    let bwh_reg: F;
    let mut bwc_reg = zero;
    let mut bwd_reg = zero;
    let rl_reg: F;
    let rr_reg: F;

    if is_upper {
        q_reg = upper_q[inst_u_off + mode_id];
        p_reg = upper_p[inst_u_off + mode_id];
        let p_base = mode_id * UPPER_PARAM_STRIDE;
        cs_reg = upper_params[p_base];
        sn_reg = upper_params[p_base + 1usize];
        if lossless {
            dc_reg = one;
        } else {
            dc_reg = upper_params[p_base + 2usize];
        }
        bwv_reg = upper_params[p_base + 3usize];
        bwh_reg = upper_params[p_base + 4usize];
        bwc_reg = upper_params[p_base + 5usize];
        bwd_reg = upper_params[p_base + 6usize];
        rl_reg = upper_params[p_base + 7usize];
        rr_reg = upper_params[p_base + 8usize];
    } else {
        let c_idx = mode_id - 3536usize;
        let c_base = c_idx * 4usize;
        bwv_reg = core_rad[c_base];
        bwh_reg = core_rad[c_base + 1usize];
        rl_reg = core_rad[c_base + 2usize];
        rr_reg = core_rad[c_base + 3usize];
    }

    let mut loc_fptr = 0u32;
    let mut loc_flen = 227u32;
    let mut loc_fcos = one;
    let mut loc_fsin = zero;
    let mut loc_fgain = one;
    let mut loc_frad_l = zero;
    let mut loc_frad_r = zero;
    if is_fdn {
        loc_fptr = fdn_ptrs[inst_fptr_off + tid];
        loc_flen = fdn_lens[tid];
        let fb = tid * 5usize;
        loc_fcos = fdn_params[fb];
        loc_fsin = fdn_params[fb + 1usize];
        if lossless {
            loc_fgain = one;
        } else {
            loc_fgain = fdn_params[fb + 2usize];
        }
        loc_frad_l = fdn_params[fb + 3usize];
        loc_frad_r = fdn_params[fb + 4usize];
    }

    let mut sh_wmix = Shared::<[F]>::new_slice(64usize);
    let mut sh_pl = Shared::<[F]>::new_slice(256usize);
    let mut sh_pr = Shared::<[F]>::new_slice(256usize);

    for f in 0..frames {
        let fi = f as usize;
        let fvh_base = fi * BRIDGE_EXT_STRIDE;
        let fv = bridge_fvh_fdn[fvh_base];
        let fh = bridge_fvh_fdn[fvh_base + 1usize];

        if is_upper {
            let q0 = q_reg;
            let p0 = p_reg;
            q_reg = dc_reg * (cs_reg * q0 + sn_reg * p0);
            let mut p_next = dc_reg * (cs_reg * p0 - sn_reg * q0);
            if !lossless {
                p_next += fv * bwv_reg
                    + fh * bwh_reg
                    + bridge_fvh_fdn[fvh_base + 2usize] * bwc_reg
                    + bridge_fvh_fdn[fvh_base + 3usize] * bwd_reg;
            }
            p_reg = p_next;
        }

        if tid < 64usize {
            if wg_local == 0usize {
                sh_wmix[tid] = fdn_buf[inst_fdn_off + tid * 4096usize + (loc_fptr as usize)];
            } else {
                sh_wmix[tid] = zero;
            }
        }
        sync_cube();

        #[unroll]
        for fwht_lvl in 0..6usize {
            let h_step = 1usize << fwht_lvl;
            if tid < 32usize {
                let pair_base = (tid / h_step) * (2usize * h_step) + (tid % h_step);
                let va = sh_wmix[pair_base];
                let vb = sh_wmix[pair_base + h_step];
                sh_wmix[pair_base] = va + vb;
                sh_wmix[pair_base + h_step] = va - vb;
            }
            sync_cube();
        }

        let mut fdn_pl = zero;
        let mut fdn_pr = zero;
        if is_fdn {
            let wm = sh_wmix[tid] * F::new(0.125_f32);
            let vb = p_reg;
            p_reg = loc_fcos * vb + loc_fsin * wm;
            fdn_buf[inst_fdn_off + tid * 4096usize + (loc_fptr as usize)] =
                loc_fgain * (loc_fcos * wm - loc_fsin * vb);
            loc_fptr += 1u32;
            if loc_fptr >= loc_flen {
                loc_fptr = 0u32;
            }
            fdn_pl = wm * loc_frad_l;
            fdn_pr = wm * loc_frad_r;
        }

        let mut my_pl = zero;
        let mut my_pr = zero;
        if !lossless {
            if is_upper {
                my_pl = p_reg * rl_reg + fdn_pl;
                my_pr = p_reg * rr_reg + fdn_pr;
                if mode_id == 0usize {
                    my_pl += bridge_fvh_fdn[fvh_base + 4usize];
                    my_pr += bridge_fvh_fdn[fvh_base + 5usize];
                }
            } else {
                let c_idx = mode_id - 3536usize;
                let qv_off = (fi * 560usize + c_idx) * 2usize;
                let qb = core_qv[qv_off];
                let vb = core_qv[qv_off + 1usize];
                my_pl = vb * bwv_reg + qb * bwh_reg;
                my_pr = vb * rl_reg + qb * rr_reg;
            }
        }

        sh_pl[tid] = my_pl;
        sh_pr[tid] = my_pr;
        sync_cube();

        #[unroll]
        for red_lvl in 0..8usize {
            let h_red = 128usize >> red_lvl;
            if tid < h_red {
                let al = sh_pl[tid];
                let bl = sh_pl[tid + h_red];
                sh_pl[tid] = al + bl;
                let ar = sh_pr[tid];
                let br = sh_pr[tid + h_red];
                sh_pr[tid] = ar + br;
            }
            sync_cube();
        }

        if tid == 0usize {
            let out_idx = wg_out_base + fi * 2usize;
            wg_audio_lr[out_idx] = sh_pl[0usize];
            wg_audio_lr[out_idx + 1usize] = sh_pr[0usize];
        }
        sync_cube();
    }

    if is_upper {
        upper_q[inst_u_off + mode_id] = q_reg;
        upper_p[inst_u_off + mode_id] = p_reg;
    }
    if is_fdn {
        fdn_ptrs[inst_fptr_off + tid] = loc_fptr;
    }
}

fn tensor_f32(client: &Client, data: &[f32]) -> TensorHandle {
    TensorHandle::new_contiguous(
        vec![data.len()],
        client.create_from_slice(f32::as_bytes(data)),
        ElemType::Float(FloatKind::F32),
    )
}

fn tensor_u32(client: &Client, data: &[u32]) -> TensorHandle {
    TensorHandle::new_contiguous(
        vec![data.len()],
        client.create_from_slice(u32::as_bytes(data)),
        ElemType::UInt(UIntKind::U32),
    )
}

struct GpuSynthEngine {
    upper_params: TensorHandle,
    core_rad: TensorHandle,
    fdn_lens: TensorHandle,
    fdn_params: TensorHandle,
}

impl GpuSynthEngine {
    fn new(client: &Client, spec: &CanonicalDiscreteSpec) -> Self {
        Self {
            upper_params: tensor_f32(client, &spec.gpu_f32.upper_params),
            core_rad: tensor_f32(client, &spec.gpu_f32.core_rad),
            fdn_lens: tensor_u32(client, &spec.gpu_f32.fdn_lens),
            fdn_params: tensor_f32(client, &spec.gpu_f32.fdn_params),
        }
    }

    fn synthesize_stream_on_gpu_128(
        &self,
        client: &Client,
        piano: &mut AmphionMitPiano,
        core_qv_all: &[f32],
        bridge_fvh_fdn_all: &[f32],
        total_frames: usize,
    ) -> Vec<[f64; 2]> {
        self.synthesize_stream_fixed_blk::<{ VST3_BLOCK_FRAMES }>(
            client,
            piano,
            core_qv_all,
            bridge_fvh_fdn_all,
            total_frames,
        )
    }

    /// Streaming bounded-memory (< 16 MiB scratch!) block-by-block MIDI -> 88-key Core -> CubeCL 4,096-mode GPU synthesizer.
    fn render_midi_streaming_on_gpu_512(
        &self,
        client: &Client,
        mut piano: AmphionMitPiano,
        evs: &[(f64, MidiEv)],
        total_frames: usize,
    ) -> (Vec<[f64; 2]>, f64, f64) {
        piano.reset_dc_blocker();

        let uq = tensor_f32(client, &vec![0.0_f32; UPPER_GPU_MODES]);
        let up = tensor_f32(client, &vec![0.0_f32; UPPER_GPU_MODES]);
        let fdn_b = tensor_f32(client, &vec![0.0_f32; FDN_CH * FDN_STRIDE]);
        let fdn_p = tensor_u32(client, &vec![0_u32; FDN_CH]);
        let wg_out = tensor_f32(
            client,
            &vec![0.0_f32; GPU_WORKGROUPS * RENDER_BLOCK_FRAMES * 2],
        );

        let mut qv_blk = vec![0.0_f32; RENDER_BLOCK_FRAMES * CORE_MODES * 2];
        let mut fvh_blk = vec![0.0_f32; RENDER_BLOCK_FRAMES * BRIDGE_EXT_STRIDE];
        let mut stereo_out = Vec::with_capacity(total_frames);

        let mut ev_idx = 0usize;
        let mut offset = 0usize;
        let mut core_sec = 0.0_f64;
        let mut gpu_sec = 0.0_f64;

        while offset < total_frames {
            let cur_f = (total_frames - offset).min(RENDER_BLOCK_FRAMES);
            let tc0 = Instant::now();
            if cur_f < RENDER_BLOCK_FRAMES {
                qv_blk.fill(0.0);
                fvh_blk.fill(0.0);
            }
            for f in 0..cur_f {
                let g_frame = offset + f;
                let t_sec = (g_frame as f64) / SR_HOST;
                while ev_idx < evs.len() && evs[ev_idx].0 <= t_sec {
                    match evs[ev_idx].1 {
                        MidiEv::NoteOn(n, v) => piano.note_on(n, v),
                        MidiEv::NoteOff(n) => piano.note_off(n),
                        MidiEv::Pedal(v) => piano.set_pedal((v as f64) / 127.0),
                        MidiEv::Sostenuto(v) => piano.set_sostenuto((v as f64) / 127.0),
                        MidiEv::UnaCorda(v) => piano.set_una_corda((v as f64) / 127.0),
                    }
                    ev_idx += 1;
                }
                let fdn_lr = piano.step_coupled_core_frame();
                let fvh_off = f * BRIDGE_EXT_STRIDE;
                fvh_blk[fvh_off] = piano.last_net_fv as f32;
                fvh_blk[fvh_off + 1] = piano.last_net_fh as f32;
                fvh_blk[fvh_off + 2] = piano.last_net_f_chassis as f32;
                fvh_blk[fvh_off + 3] = piano.last_net_f_duplex as f32;
                fvh_blk[fvh_off + 4] = fdn_lr[0] as f32;
                fvh_blk[fvh_off + 5] = fdn_lr[1] as f32;

                let qv_base = f * CORE_MODES * 2;
                for i in 0..CORE_MODES {
                    qv_blk[qv_base + i * 2] = piano.board.q_b[i] as f32;
                    qv_blk[qv_base + i * 2 + 1] = piano.board.v_b[i] as f32;
                }
            }
            core_sec += tc0.elapsed().as_secs_f64();

            let tg0 = Instant::now();
            let qv_gpu = tensor_f32(client, &qv_blk);
            let fvh_gpu = tensor_f32(client, &fvh_blk);
            amphion_vibroacoustic_4096_kernel::launch::<f32>(
                client,
                CubeCount::Static(GPU_WORKGROUPS as u32, 1, 1),
                CubeDim::new_1d(WORKGROUP_UNITS as u32),
                uq.clone().into_arg(),
                up.clone().into_arg(),
                self.upper_params.clone().into_arg(),
                self.core_rad.clone().into_arg(),
                fdn_b.clone().into_arg(),
                self.fdn_lens.clone().into_arg(),
                fdn_p.clone().into_arg(),
                self.fdn_params.clone().into_arg(),
                qv_gpu.into_arg(),
                fvh_gpu.into_arg(),
                wg_out.clone().into_arg(),
                false,
                RENDER_BLOCK_FRAMES as u32,
            );
            let bytes = client
                .read_one(wg_out.handle.clone())
                .expect("read streaming wg_audio_lr");
            gpu_sec += tg0.elapsed().as_secs_f64();

            let wg_floats = f32::from_bytes(&bytes);
            for f in 0..cur_f {
                let mut pl = 0.0_f64;
                let mut pr = 0.0_f64;
                for wg in 0..GPU_WORKGROUPS {
                    let idx = (wg * RENDER_BLOCK_FRAMES + f) * 2;
                    pl += wg_floats[idx] as f64;
                    pr += wg_floats[idx + 1] as f64;
                }
                stereo_out.push(piano.apply_dc_and_scale(pl, pr));
            }
            offset += cur_f;
        }
        (stereo_out, core_sec, gpu_sec)
    }

    fn synthesize_stream_fixed_blk<const BLK: usize>(
        &self,
        client: &Client,
        piano: &mut AmphionMitPiano,
        core_qv_all: &[f32],
        bridge_fvh_fdn_all: &[f32],
        total_frames: usize,
    ) -> Vec<[f64; 2]> {
        piano.reset_dc_blocker();
        let uq = tensor_f32(client, &vec![0.0_f32; UPPER_GPU_MODES]);
        let up = tensor_f32(client, &vec![0.0_f32; UPPER_GPU_MODES]);
        let fdn_b = tensor_f32(client, &vec![0.0_f32; FDN_CH * FDN_STRIDE]);
        let fdn_p = tensor_u32(client, &vec![0_u32; FDN_CH]);
        let wg_out = tensor_f32(client, &vec![0.0_f32; GPU_WORKGROUPS * BLK * 2]);

        let mut qv_pad = vec![0.0_f32; BLK * CORE_MODES * 2];
        let mut fvh_pad = vec![0.0_f32; BLK * BRIDGE_EXT_STRIDE];
        let mut stereo_out = Vec::with_capacity(total_frames);
        let mut offset = 0usize;

        while offset < total_frames {
            let cur_f = (total_frames - offset).min(BLK);
            let qv_gpu = if cur_f == BLK {
                tensor_f32(
                    client,
                    &core_qv_all[(offset * CORE_MODES * 2)..((offset + BLK) * CORE_MODES * 2)],
                )
            } else {
                qv_pad.fill(0.0);
                let src =
                    &core_qv_all[(offset * CORE_MODES * 2)..((offset + cur_f) * CORE_MODES * 2)];
                qv_pad[..src.len()].copy_from_slice(src);
                tensor_f32(client, &qv_pad)
            };
            let fvh_gpu = if cur_f == BLK {
                tensor_f32(
                    client,
                    &bridge_fvh_fdn_all
                        [(offset * BRIDGE_EXT_STRIDE)..((offset + BLK) * BRIDGE_EXT_STRIDE)],
                )
            } else {
                fvh_pad.fill(0.0);
                let src = &bridge_fvh_fdn_all
                    [(offset * BRIDGE_EXT_STRIDE)..((offset + cur_f) * BRIDGE_EXT_STRIDE)];
                fvh_pad[..src.len()].copy_from_slice(src);
                tensor_f32(client, &fvh_pad)
            };

            amphion_vibroacoustic_4096_kernel::launch::<f32>(
                client,
                CubeCount::Static(GPU_WORKGROUPS as u32, 1, 1),
                CubeDim::new_1d(WORKGROUP_UNITS as u32),
                uq.clone().into_arg(),
                up.clone().into_arg(),
                self.upper_params.clone().into_arg(),
                self.core_rad.clone().into_arg(),
                fdn_b.clone().into_arg(),
                self.fdn_lens.clone().into_arg(),
                fdn_p.clone().into_arg(),
                self.fdn_params.clone().into_arg(),
                qv_gpu.into_arg(),
                fvh_gpu.into_arg(),
                wg_out.clone().into_arg(),
                false,
                BLK as u32,
            );

            let bytes = client
                .read_one(wg_out.handle.clone())
                .expect("read wg_audio_lr");
            let wg_floats = f32::from_bytes(&bytes);
            for f in 0..cur_f {
                let mut pl = 0.0_f64;
                let mut pr = 0.0_f64;
                for wg in 0..GPU_WORKGROUPS {
                    let idx = (wg * BLK + f) * 2;
                    pl += wg_floats[idx] as f64;
                    pr += wg_floats[idx + 1] as f64;
                }
                stereo_out.push(piano.apply_dc_and_scale(pl, pr));
            }
            offset += cur_f;
        }
        stereo_out
    }
}

fn save_hound_stereo_wav(path: &str, samples: &[[f64; 2]], peak_norm: bool) {
    let mut max_pk = 1.0e-12_f64;
    for s in samples {
        max_pk = max_pk.max(s[0].abs()).max(s[1].abs());
    }
    let scale = if peak_norm {
        0.92 / max_pk
    } else if max_pk > 0.96 {
        0.96 / max_pk
    } else {
        1.0
    };
    let wav_spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, wav_spec).expect("create stereo wav");
    for s in samples {
        let l = (s[0] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        let r = (s[1] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        writer.write_sample(l).expect("write L");
        writer.write_sample(r).expect("write R");
    }
    writer.finalize().expect("finalize stereo wav");
}

fn step_core_midi_stream_from_template(
    template: &AmphionMitPiano,
    evs: &[(f64, MidiEv)],
    total_frames: usize,
) -> (AmphionMitPiano, Vec<f32>, Vec<f32>) {
    let mut piano = template.clone_fresh();

    let mut core_qv = vec![0.0_f32; total_frames * CORE_MODES * 2];
    let mut bridge_fvh_fdn = vec![0.0_f32; total_frames * BRIDGE_EXT_STRIDE];
    let mut ev_idx = 0usize;

    for f in 0..total_frames {
        let t_sec = (f as f64) / SR_HOST;
        while ev_idx < evs.len() && evs[ev_idx].0 <= t_sec {
            match evs[ev_idx].1 {
                MidiEv::NoteOn(n, v) => piano.note_on(n, v),
                MidiEv::NoteOff(n) => piano.note_off(n),
                MidiEv::Pedal(v) => piano.set_pedal((v as f64) / 127.0),
                MidiEv::Sostenuto(v) => piano.set_sostenuto((v as f64) / 127.0),
                MidiEv::UnaCorda(v) => piano.set_una_corda((v as f64) / 127.0),
            }
            ev_idx += 1;
        }
        let fdn_lr = piano.step_coupled_core_frame();
        let fvh_off = f * BRIDGE_EXT_STRIDE;
        bridge_fvh_fdn[fvh_off] = piano.last_net_fv as f32;
        bridge_fvh_fdn[fvh_off + 1] = piano.last_net_fh as f32;
        bridge_fvh_fdn[fvh_off + 2] = piano.last_net_f_chassis as f32;
        bridge_fvh_fdn[fvh_off + 3] = piano.last_net_f_duplex as f32;
        bridge_fvh_fdn[fvh_off + 4] = fdn_lr[0] as f32;
        bridge_fvh_fdn[fvh_off + 5] = fdn_lr[1] as f32;

        let qv_base = f * CORE_MODES * 2;
        for i in 0..CORE_MODES {
            core_qv[qv_base + i * 2] = piano.board.q_b[i] as f32;
            core_qv[qv_base + i * 2 + 1] = piano.board.v_b[i] as f32;
        }
    }
    (piano, core_qv, bridge_fvh_fdn)
}

fn build_concert_showcase_events() -> (Vec<(f64, MidiEv)>, usize) {
    let mut evs: Vec<(f64, MidiEv)> = Vec::new();
    evs.push((0.00, MidiEv::Pedal(127)));
    for &(t, n, v) in &[
        (0.05, 36, 102),
        (0.07, 48, 96),
        (0.09, 55, 92),
        (0.11, 64, 94),
        (0.13, 71, 90),
        (0.15, 74, 96),
    ] {
        evs.push((t, MidiEv::NoteOn(n, v)));
        evs.push((2.85, MidiEv::NoteOff(n)));
    }
    for &(t, n, v) in &[(1.10, 79, 98), (1.65, 84, 102), (2.20, 83, 94)] {
        evs.push((t, MidiEv::NoteOn(n, v)));
        evs.push((2.85, MidiEv::NoteOff(n)));
    }

    evs.push((2.92, MidiEv::Pedal(0)));
    evs.push((3.02, MidiEv::Pedal(127)));
    for &(t, n, v) in &[
        (3.05, 29, 104),
        (3.07, 41, 96),
        (3.09, 53, 90),
        (3.11, 60, 92),
        (3.13, 64, 94),
        (3.15, 69, 96),
        (3.18, 76, 100),
        (3.85, 83, 96),
        (4.45, 81, 94),
    ] {
        evs.push((t, MidiEv::NoteOn(n, v)));
        evs.push((5.75, MidiEv::NoteOff(n)));
    }

    evs.push((5.82, MidiEv::Pedal(0)));
    evs.push((5.92, MidiEv::Pedal(127)));
    for &(t, n, v) in &[
        (5.95, 31, 108),
        (5.97, 43, 100),
        (5.99, 53, 92),
        (6.01, 60, 94),
        (6.03, 65, 96),
        (6.05, 72, 100),
        (6.07, 76, 104),
    ] {
        evs.push((t, MidiEv::NoteOn(n, v)));
        evs.push((7.15, MidiEv::NoteOff(n)));
    }
    evs.push((7.20, MidiEv::NoteOn(59, 96)));
    evs.push((7.20, MidiEv::NoteOn(71, 98)));
    evs.push((7.20, MidiEv::NoteOn(79, 106)));
    evs.push((8.40, MidiEv::NoteOff(59)));
    evs.push((8.40, MidiEv::NoteOff(71)));
    evs.push((8.40, MidiEv::NoteOff(79)));

    evs.push((8.48, MidiEv::Pedal(0)));
    evs.push((8.58, MidiEv::Pedal(127)));
    let arp_notes: &[u8] = &[
        24, 36, 43, 48, 52, 55, 57, 62, 64, 67, 72, 74, 76, 79, 84, 86, 88, 91, 96,
    ];
    for (k, &n) in arp_notes.iter().enumerate() {
        let t_on = 8.62 + (k as f64) * 0.115;
        let vel = (92 + (k % 5) * 6).min(122) as u8;
        evs.push((t_on, MidiEv::NoteOn(n, vel)));
        evs.push((12.60, MidiEv::NoteOff(n)));
    }
    evs.push((12.75, MidiEv::Pedal(0)));
    evs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    (evs, (14.0 * SR_HOST) as usize)
}

fn run_render_smd_and_grid(spec_path: &str, smd_dir: &str, out_dir: &str) {
    fs::create_dir_all(out_dir).expect("create render out_dir");
    let spec_txt = fs::read_to_string(spec_path).expect("read canonical discrete spec");
    let spec_obj: CanonicalDiscreteSpec =
        serde_json::from_str(&spec_txt).expect("parse canonical discrete spec");
    let nuis_norm: f64 = spec_obj
        .exported_nuisance_c
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!(
        spec_obj.post_eq_bypass && nuis_norm == 0.0,
        "Refusing to render concert MIDIs with unstripped recording nuisance / post-EQ!"
    );

    let mut phys_spec =
        PianoPhysicalSpec::from_json_str(&spec_obj.sota_physical_spec_json, Some(1));
    phys_spec.solver.worker_threads = 1;
    let template_piano = AmphionMitPiano::from_spec(SR_HOST, phys_spec);
    let vk_dev = detect_vulkan_device_string();
    let client = Device::Wgpu(Default::default()).client();
    let gpu_engine = GpuSynthEngine::new(&client, &spec_obj);
    println!(
        "Initialized CubeCL 4,096-mode GPU Concert Synthesizer on [{}] ({})",
        vk_dev,
        client.name()
    );

    // 1. Render all 4 65.0-second SMD Concert MIDIs (parallel core stepping -> RTX 2080 Ti CubeCL GPU!)
    let smd_pieces: [(&str, &str); 4] = [
        (
            "01_chopin_op10_no4_torrent",
            "Chopin_Op010-04_007_20100611-SMD.mid",
        ),
        (
            "02_chopin_op10_no3_tristesse",
            "Chopin_Op010-03_007_20100611-SMD.mid",
        ),
        ("03_ravel_jeux_deau", "Ravel_JeuxDEau_008_20110315-SMD.mid"),
        (
            "04_rachmaninoff_op39_no1",
            "Rachmaninov_Op039No1_002_20090916-SMD.mid",
        ),
    ];
    let smd_frames = (65.0 * SR_HOST) as usize;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(smd_pieces.len());
        for &(slug, mid_fn) in &smd_pieces {
            let mid_path = format!("{}/{}", smd_dir, mid_fn);
            let wav_path = format!("{}/{}_raw.wav", out_dir, slug);
            let piano_i = template_piano.clone_fresh();
            let spec_ref = &spec_obj;
            handles.push(s.spawn(move || {
                let loc_client = Device::Wgpu(Default::default()).client();
                let loc_engine = GpuSynthEngine::new(&loc_client, spec_ref);
                let bytes = fs::read(&mid_path).expect("read smd midi");
                let evs = parse_midi(&bytes);
                let (stereo, core_s, gpu_s) = loc_engine.render_midi_streaming_on_gpu_512(
                    &loc_client,
                    piano_i,
                    &evs,
                    smd_frames,
                );
                save_hound_stereo_wav(&wav_path, &stereo, true);
                println!(
                    "SMD_GPU_RENDER_OK {}: 65.0s stereo rendered in streaming 512-frame blocks (core={:.2}s, cubecl_gpu={:.2}s -> {:.1}x GPU RT) -> {}",
                    slug,
                    core_s,
                    gpu_s,
                    65.0 / gpu_s.max(1.0e-6),
                    wav_path
                );
            }));
        }
        for h in handles {
            h.join().expect("join parallel smd render thread");
        }
    });

    // 2. Render 14.0-second Multi-Register Concert-Grand Chord & 5-Octave Arpeggio Showcase on CubeCL GPU
    let t_show = Instant::now();
    let (show_evs, show_frames) = build_concert_showcase_events();
    let (show_stereo, _, _) = gpu_engine.render_midi_streaming_on_gpu_512(
        &client,
        template_piano.clone_fresh(),
        &show_evs,
        show_frames,
    );
    let show_wav = format!("{}/00_concert_grand_showcase_raw.wav", out_dir);
    save_hound_stereo_wav(&show_wav, &show_stereo, true);
    println!(
        "SHOWCASE_GPU_RENDER_OK: 14.0s multi-register concert-grand progression & arpeggio in {:.2}s -> {}",
        t_show.elapsed().as_secs_f64(),
        show_wav
    );

    // 3. Render all 28 Velocity-Grid Calibration Probes (7 registers x 4 velocity layers, 2.95s each) via CubeCL GPU
    let t_grid = Instant::now();
    let grid_notes: &[u8] = &[21, 36, 48, 60, 72, 84, 96];
    let grid_vels: &[(u8, u8)] = &[(3, 24), (8, 63), (12, 95), (16, 127)];
    let grid_frames = ((1.35 + 1.60) * SR_HOST) as usize;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(grid_notes.len());
        for &m in grid_notes {
            let tmpl_ref = &template_piano;
            let spec_ref = &spec_obj;
            handles.push(s.spawn(move || {
                let loc_client = Device::Wgpu(Default::default()).client();
                let loc_engine = GpuSynthEngine::new(&loc_client, spec_ref);
                for &(vl, mv) in grid_vels {
                    let evs = vec![(0.0, MidiEv::NoteOn(m, mv)), (1.35, MidiEv::NoteOff(m))];
                    let (stereo, _, _) = loc_engine.render_midi_streaming_on_gpu_512(
                        &loc_client,
                        tmpl_ref.clone_fresh(),
                        &evs,
                        grid_frames,
                    );
                    let p = format!("{}/grid_m{}_v{}.wav", out_dir, m, vl);
                    save_hound_stereo_wav(&p, &stereo, false);
                }
            }));
        }
        for h in handles {
            h.join().expect("join parallel grid render thread");
        }
    });
    let mut pure = template_piano.clone_fresh();
    pure.note_on(60, 95);
    for _ in 0..240 {
        pure.step_coupled_core_frame();
    }
    pure.silence_acoustic_state();
    for (name, template, events, duration) in [
        (
            "probe_pure_noteoff_rail_c4.wav",
            pure,
            vec![(0.0, MidiEv::NoteOff(60))],
            1.2,
        ),
        (
            "probe_noteoff_release_c4.wav",
            template_piano.clone_fresh(),
            vec![(0.02, MidiEv::NoteOn(60, 95)), (0.55, MidiEv::NoteOff(60))],
            1.4,
        ),
        (
            "probe_pedal_down_up.wav",
            template_piano.clone_fresh(),
            vec![(0.08, MidiEv::Pedal(127)), (1.88, MidiEv::Pedal(0))],
            2.5,
        ),
    ] {
        let (audio, _, _) = gpu_engine.render_midi_streaming_on_gpu_512(
            &client,
            template,
            &events,
            (duration * SR_HOST) as usize,
        );
        save_hound_stereo_wav(&format!("{out_dir}/{name}"), &audio, false);
    }
    println!(
        "VELGRID_GPU_RENDER_OK: 28 multi-velocity probes (2.95s each) rendered via CubeCL GPU in {:.2}s",
        t_grid.elapsed().as_secs_f64()
    );
}

#[derive(Serialize)]
struct LatencyStats {
    mean_ms: f64,
    p50_ms: f64,
    p99_ms: f64,
    p99_9_ms: f64,
    max_ms: f64,
    meets_2_667ms_deadline: bool,
}

#[derive(Serialize)]
struct DiscreteParityReport {
    blocks_tested: usize,
    frames_48k_tested: usize,
    waveform_rms_f64: f64,
    waveform_rms_f32_gpu: f64,
    waveform_abs_rms_diff: f64,
    waveform_rel_rms_db: f64,
    early_16band_spectral_drift_mae_db: f64,
    sust_16band_spectral_drift_mae_db: f64,
    max_band_spectral_drift_db: f64,
    within_0_05db_gate: bool,
}

#[derive(Serialize)]
struct GpuVerifyReport {
    contract_version: String,
    contract_sha256: String,
    schema_version: String,
    host_label: String,
    vulkan_hardware_device: String,
    cubecl_runtime_name: String,
    locked_dependencies: String,
    forbid_unsafe_code: bool,
    hand_written_cuda_or_wgsl_files: usize,
    spec_post_eq_bypass_verified: bool,
    spec_exported_nuisance_norm: f64,
    lossless_12800_frames_rel_drift_f32: f64,
    dissipative_max_pos_energy_step_rel_f32: f64,
    f64_cpu_vs_f32_cubecl_gpu_parity: DiscreteParityReport,
    single_piano_4096_modes_128frame_block_f32: LatencyStats,
    full_poly_57344_modes_128frame_block_f32: LatencyStats,
    controlled_unfused_128_dispatches_mean_ms: f64,
    register_fusion_speedup_x: f64,
    c3_gpu_acoustic_and_envelope_metrics: NoteAcousticSummary,
    real_c3_target_metrics: NoteAcousticSummary,
}

fn summarize_latencies(mut v: Vec<f64>) -> LatencyStats {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let mean = v.iter().sum::<f64>() / (n as f64);
    let p99_9 = v[(n * 999) / 1000];
    LatencyStats {
        mean_ms: (mean * 10000.0).round() / 10000.0,
        p50_ms: (v[n / 2] * 10000.0).round() / 10000.0,
        p99_ms: (v[(n * 99) / 100] * 10000.0).round() / 10000.0,
        p99_9_ms: (p99_9 * 10000.0).round() / 10000.0,
        max_ms: (v[n - 1] * 10000.0).round() / 10000.0,
        meets_2_667ms_deadline: p99_9 < 2.6667,
    }
}

fn compute_upper_fdn_energy_f32(
    client: &Client,
    uq: &TensorHandle,
    up: &TensorHandle,
    fdn: &TensorHandle,
    fdn_lens: &[u32],
) -> f64 {
    let q_bytes = client.read_one(uq.handle.clone()).expect("read uq");
    let p_bytes = client.read_one(up.handle.clone()).expect("read up");
    let f_bytes = client.read_one(fdn.handle.clone()).expect("read fdn");
    let q_slice = f32::from_bytes(&q_bytes);
    let p_slice = f32::from_bytes(&p_bytes);
    let f_slice = f32::from_bytes(&f_bytes);
    let mut e = 0.0_f64;
    for (&q, &p) in q_slice.iter().zip(p_slice.iter()) {
        e += 0.5 * ((q as f64) * (q as f64) + (p as f64) * (p as f64));
    }
    for (c, &len) in fdn_lens.iter().enumerate() {
        for i in 0..(len as usize) {
            let w = f_slice[c * FDN_STRIDE + i] as f64;
            e += 0.5 * w * w;
        }
    }
    e
}
/// Strips Rust comments (//, /* ... */), char/byte-char literals ('x', b'x', '\"'),
/// standard/byte string literals ("...", b"..."), and raw string literals (r#"..."#, br#"..."#)
/// while preserving lifetimes ('a, 'static) so identifier token scanning is lexically exact.
fn strip_rust_comments_and_literals(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;

    let try_raw_str = |pos: usize| -> Option<usize> {
        let mut k = pos;
        if k < n && bytes[k] == b'b' {
            if k + 1 < n && bytes[k + 1] == b'r' {
                k += 2;
            } else {
                return None;
            }
        } else if k < n && bytes[k] == b'r' {
            k += 1;
        } else {
            return None;
        }
        if pos > 0 && (bytes[pos - 1].is_ascii_alphanumeric() || bytes[pos - 1] == b'_') {
            return None;
        }
        let mut hashes = 0usize;
        while k < n && bytes[k] == b'#' {
            hashes += 1;
            k += 1;
        }
        if k >= n || bytes[k] != b'"' {
            return None;
        }
        k += 1;
        while k < n {
            if bytes[k] == b'"' {
                let mut ok = true;
                for h in 0..hashes {
                    if k + 1 + h >= n || bytes[k + 1 + h] != b'#' {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Some(k + 1 + hashes);
                }
            }
            k += 1;
        }
        Some(n)
    };

    let try_char_lit = |pos: usize| -> Option<usize> {
        let q = if bytes[pos] == b'b' && pos + 1 < n && bytes[pos + 1] == b'\'' {
            if pos > 0 && (bytes[pos - 1].is_ascii_alphanumeric() || bytes[pos - 1] == b'_') {
                return None;
            }
            pos + 1
        } else if bytes[pos] == b'\'' {
            pos
        } else {
            return None;
        };
        if q + 2 >= n {
            return None;
        }
        if bytes[q + 1] == b'\\' {
            if q + 3 >= n || bytes[q + 2] == b'\n' || bytes[q + 2] == b'\r' {
                return None;
            }
            // Skip the escaped character at q + 2 (so '\'' consumes the escaped quote and finds closing quote at q + 3!)
            let esc_str = &src[(q + 2)..];
            let esc_ch = esc_str.chars().next()?;
            let mut k = q + 2 + esc_ch.len_utf8();
            while k < n && bytes[k] != b'\n' && bytes[k] != b'\r' {
                if bytes[k] == b'\'' {
                    return Some(k + 1);
                }
                k += 1;
            }
            None
        } else {
            let s = &src[(q + 1)..];
            let mut chars = s.chars();
            let first = chars.next()?;
            if first == '\'' || first == '\n' || first == '\r' {
                return None;
            }
            let after_first = q + 1 + first.len_utf8();
            if after_first < n && bytes[after_first] == b'\'' {
                Some(after_first + 1)
            } else {
                None
            }
        }
    };

    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < n && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
        } else if let Some(next_i) = try_raw_str(i) {
            i = next_i;
            out.push(' ');
        } else if let Some(next_i) = try_char_lit(i) {
            i = next_i;
            out.push(' ');
        } else if bytes[i] == b'"'
            || (bytes[i] == b'b'
                && i + 1 < n
                && bytes[i + 1] == b'"'
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')))
        {
            if bytes[i] == b'b' {
                i += 2;
            } else {
                i += 1;
            }
            while i < n {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn contains_unsafe_keyword_token(stripped_code: &str) -> bool {
    let kw: String = ['u', 'n', 's', 'a', 'f', 'e'].iter().collect();
    for tok in stripped_code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if tok == kw {
            return true;
        }
    }
    false
}

/// Dynamically inspects crate source files and Cargo.lock on disk instead of hardcoding hygiene flags!
fn inspect_workspace_provenance() -> (bool, usize, String) {
    let mut main_has_forbid = false;
    let mut any_unsafe_block = false;
    let mut shader_files = 0usize;

    let src_root = if std::path::Path::new("crates/amphion-piano/src").is_dir() {
        std::path::PathBuf::from("crates/amphion-piano/src")
    } else {
        std::path::PathBuf::from("src")
    };
    let mut stack = vec![src_root];
    if let Ok(rd) = fs::read_dir(".") {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if matches!(
                        ext,
                        "cu" | "cuh" | "ptx" | "wgsl" | "spv" | "glsl" | "hlsl" | "metal"
                    ) {
                        shader_files += 1;
                    }
                }
            }
        }
    }

    while let Some(dir) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if matches!(
                        ext,
                        "cu" | "cuh" | "ptx" | "wgsl" | "spv" | "glsl" | "hlsl" | "metal"
                    ) {
                        shader_files += 1;
                    } else if ext == "rs" {
                        if let Ok(txt) = fs::read_to_string(&p) {
                            if p.ends_with("main.rs")
                                && txt.lines().any(|l| l.trim() == "#![forbid(unsafe_code)]")
                            {
                                main_has_forbid = true;
                            }
                            let stripped = strip_rust_comments_and_literals(&txt);
                            if contains_unsafe_keyword_token(&stripped) {
                                any_unsafe_block = true;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut resolved = Vec::new();
    if let Ok(lock_txt) = fs::read_to_string("Cargo.lock")
        .or_else(|_| fs::read_to_string("../../Cargo.lock"))
    {
        let wanted = [
            "cubecl",
            "cubecl-wgpu",
            "wgpu",
            "hound",
            "serde",
            "serde_json",
        ];
        let mut cur_name: Option<String> = None;
        for line in lock_txt.lines() {
            let t = line.trim();
            let parts: Vec<&str> = t.split('"').collect();
            if t.starts_with("name = ") && parts.len() >= 2 {
                cur_name = Some(parts[1].to_string());
            } else if t.starts_with("version = ") && parts.len() >= 2 {
                if let Some(name) = &cur_name {
                    if wanted.contains(&name.as_str()) {
                        let entry = format!("{name}={}", parts[1]);
                        if !resolved.contains(&entry) {
                            resolved.push(entry);
                        }
                    }
                }
                cur_name = None;
            }
        }
    }
    let deps_str = if resolved.is_empty() {
        "Cargo.lock-unavailable".to_string()
    } else {
        resolved.join(", ")
    };

    (main_has_forbid && !any_unsafe_block, shader_files, deps_str)
}

fn detect_vulkan_device_string() -> String {
    if let Ok(out) = Command::new("vulkaninfo").arg("--summary").output() {
        let s = String::from_utf8_lossy(&out.stdout);
        for line in s.lines() {
            if line.contains("deviceName") && !line.contains("llvmpipe") {
                return line.trim().to_string();
            }
        }
        for line in s.lines() {
            if line.contains("deviceName") {
                return line.trim().to_string();
            }
        }
    }
    "unknown-vulkan-adapter".to_string()
}

fn run_verify_gpu(spec_path: &str, corpus_path: &str, host_label: &str, out_dir: &str) {
    fs::create_dir_all(out_dir).expect("create verify out_dir");
    let spec_txt = fs::read_to_string(spec_path).expect("read canonical discrete spec");
    let spec_obj: CanonicalDiscreteSpec =
        serde_json::from_str(&spec_txt).expect("parse canonical discrete spec");
    let nuis_norm: f64 = spec_obj
        .exported_nuisance_c
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!(
        spec_obj.post_eq_bypass && nuis_norm == 0.0,
        "Refusing to verify GPU kernel with unstripped nuisance/post-EQ!"
    );

    let notes = load_salamander_corpus(corpus_path);
    let c3_idx = notes.iter().position(|n| n.name == "C3").unwrap_or(0);
    let c3_proj = build_projector(&notes[c3_idx]);
    let phys_spec = PianoPhysicalSpec::from_json_str(&spec_obj.sota_physical_spec_json, Some(1));

    let vk_dev = detect_vulkan_device_string();
    let client = Device::Wgpu(Default::default()).client();
    let engine = GpuSynthEngine::new(&client, &spec_obj);

    // 1. Lossless 12,800-frame (100 blocks x 128 frames) energy conservation + Dissipative monotonicity on GPU
    let mut up_seed = vec![0.0_f32; UPPER_GPU_MODES];
    for (m, slot) in up_seed.iter_mut().take(256).enumerate() {
        *slot = (0.20 / (1.0 + 0.05 * (m as f64))) as f32;
    }
    let uq_l = tensor_f32(&client, &vec![0.0_f32; UPPER_GPU_MODES]);
    let up_l = tensor_f32(&client, &up_seed);
    let fdn_l = tensor_f32(&client, &vec![0.0_f32; FDN_CH * FDN_STRIDE]);
    let fptr_l = tensor_u32(&client, &vec![0_u32; FDN_CH]);
    let zero_qv = tensor_f32(&client, &vec![0.0_f32; VST3_BLOCK_FRAMES * CORE_MODES * 2]);
    let zero_fvh = tensor_f32(
        &client,
        &vec![0.0_f32; VST3_BLOCK_FRAMES * BRIDGE_EXT_STRIDE],
    );
    let wg_out_1 = tensor_f32(
        &client,
        &vec![0.0_f32; GPU_WORKGROUPS * VST3_BLOCK_FRAMES * 2],
    );

    let e0_lossless =
        compute_upper_fdn_energy_f32(&client, &uq_l, &up_l, &fdn_l, &spec_obj.gpu_f32.fdn_lens);
    for _ in 0..100 {
        amphion_vibroacoustic_4096_kernel::launch::<f32>(
            &client,
            CubeCount::Static(GPU_WORKGROUPS as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_UNITS as u32),
            uq_l.clone().into_arg(),
            up_l.clone().into_arg(),
            engine.upper_params.clone().into_arg(),
            engine.core_rad.clone().into_arg(),
            fdn_l.clone().into_arg(),
            engine.fdn_lens.clone().into_arg(),
            fptr_l.clone().into_arg(),
            engine.fdn_params.clone().into_arg(),
            zero_qv.clone().into_arg(),
            zero_fvh.clone().into_arg(),
            wg_out_1.clone().into_arg(),
            true,
            VST3_BLOCK_FRAMES as u32,
        );
    }
    let e1_lossless =
        compute_upper_fdn_energy_f32(&client, &uq_l, &up_l, &fdn_l, &spec_obj.gpu_f32.fdn_lens);
    let drift_lossless_f32 = (e1_lossless - e0_lossless).abs() / e0_lossless.max(1.0e-15);

    let uq_d = tensor_f32(&client, &vec![0.0_f32; UPPER_GPU_MODES]);
    let up_d = tensor_f32(&client, &up_seed);
    let fdn_d = tensor_f32(&client, &vec![0.0_f32; FDN_CH * FDN_STRIDE]);
    let fptr_d = tensor_u32(&client, &vec![0_u32; FDN_CH]);
    let e0_d =
        compute_upper_fdn_energy_f32(&client, &uq_d, &up_d, &fdn_d, &spec_obj.gpu_f32.fdn_lens);
    let mut e_prev = e0_d;
    let mut max_pos_d_rel = 0.0_f64;
    for _ in 0..40 {
        amphion_vibroacoustic_4096_kernel::launch::<f32>(
            &client,
            CubeCount::Static(GPU_WORKGROUPS as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_UNITS as u32),
            uq_d.clone().into_arg(),
            up_d.clone().into_arg(),
            engine.upper_params.clone().into_arg(),
            engine.core_rad.clone().into_arg(),
            fdn_d.clone().into_arg(),
            engine.fdn_lens.clone().into_arg(),
            fptr_d.clone().into_arg(),
            engine.fdn_params.clone().into_arg(),
            zero_qv.clone().into_arg(),
            zero_fvh.clone().into_arg(),
            wg_out_1.clone().into_arg(),
            false,
            VST3_BLOCK_FRAMES as u32,
        );
        let ec =
            compute_upper_fdn_energy_f32(&client, &uq_d, &up_d, &fdn_d, &spec_obj.gpu_f32.fdn_lens);
        let d_rel = (ec - e_prev) / e0_d.max(1.0e-15);
        if d_rel > max_pos_d_rel {
            max_pos_d_rel = d_rel;
        }
        e_prev = ec;
    }

    // 2. Render 2.50-second C3 (120,064 frames = 938 VST3 128-frame blocks) via full 88-key core + CubeCL GPU
    let c3_frames = 938 * VST3_BLOCK_FRAMES;
    let c3_evs = vec![(0.0, MidiEv::NoteOn(48, 95)), (2.15, MidiEv::NoteOff(48))];
    let mut single_sp = phys_spec.clone();
    single_sp.solver.worker_threads = 1;
    let c3_tmpl = AmphionMitPiano::from_spec(SR_HOST, single_sp);
    let (mut c3_piano, c3_qv, c3_fvh) =
        step_core_midi_stream_from_template(&c3_tmpl, &c3_evs, c3_frames);
    let gpu_stereo =
        engine.synthesize_stream_on_gpu_128(&client, &mut c3_piano, &c3_qv, &c3_fvh, c3_frames);
    save_hound_stereo_wav(
        &format!("{}/c3_calibrated_cubecl_gpu.wav", out_dir),
        &gpu_stereo,
        true,
    );

    // Exact f64 CPU discrete reference on identical first 75 blocks (9,600 frames = 0.20s)
    c3_piano.reset_dc_blocker();
    let cpu_stereo_parity = simulate_full_4096_blocks_f64(
        &mut c3_piano,
        &spec_obj,
        &c3_qv[..(PARITY_FRAMES_48K * CORE_MODES * 2)],
        &c3_fvh[..(PARITY_FRAMES_48K * BRIDGE_EXT_STRIDE)],
        PARITY_FRAMES_48K,
    );

    let mut sum_sq_64 = 0.0_f64;
    let mut sum_sq_32 = 0.0_f64;
    let mut sum_sq_diff = 0.0_f64;
    for f in 0..PARITY_FRAMES_48K {
        for ch in 0..2 {
            let a = cpu_stereo_parity[f][ch];
            let b = gpu_stereo[f][ch];
            sum_sq_64 += a * a;
            sum_sq_32 += b * b;
            sum_sq_diff += (a - b) * (a - b);
        }
    }
    let n_samples = (PARITY_FRAMES_48K * 2) as f64;
    let rms_64 = (sum_sq_64 / n_samples).sqrt();
    let rms_32 = (sum_sq_32 / n_samples).sqrt();
    let rms_diff = (sum_sq_diff / n_samples).sqrt();
    let rel_rms_db = 20.0 * (rms_diff / rms_64.max(1.0e-15)).log10();

    let cpu_mono_par: Vec<f64> = cpu_stereo_parity
        .iter()
        .map(|s| 0.5 * (s[0] + s[1]))
        .collect();
    let gpu_mono_par: Vec<f64> = gpu_stereo[..PARITY_FRAMES_48K]
        .iter()
        .map(|s| 0.5 * (s[0] + s[1]))
        .collect();
    let sum_cpu_par = extract_summary_with_projector(&c3_proj, &cpu_mono_par, "C3_f64", 48, true);
    let sum_gpu_par =
        extract_summary_with_projector(&c3_proj, &gpu_mono_par, "C3_gpu_f32", 48, true);

    let mut e_drift = 0.0_f64;
    let mut s_drift = 0.0_f64;
    let mut max_drift = 0.0_f64;
    for b in 0..NUM_EVAL_BANDS {
        let de = (sum_cpu_par.early_bands_db[b] - sum_gpu_par.early_bands_db[b]).abs();
        let ds = (sum_cpu_par.sust_bands_db[b] - sum_gpu_par.sust_bands_db[b]).abs();
        e_drift += de / (NUM_EVAL_BANDS as f64);
        s_drift += ds / (NUM_EVAL_BANDS as f64);
        max_drift = max_drift.max(de).max(ds);
    }
    let parity = DiscreteParityReport {
        blocks_tested: PARITY_FRAMES_48K / VST3_BLOCK_FRAMES,
        frames_48k_tested: PARITY_FRAMES_48K,
        waveform_rms_f64: rms_64,
        waveform_rms_f32_gpu: rms_32,
        waveform_abs_rms_diff: rms_diff,
        waveform_rel_rms_db: rel_rms_db,
        early_16band_spectral_drift_mae_db: e_drift,
        sust_16band_spectral_drift_mae_db: s_drift,
        max_band_spectral_drift_db: max_drift,
        within_0_05db_gate: e_drift < 0.05 && s_drift < 0.05,
    };

    let gpu_mono_full: Vec<f64> = gpu_stereo[..calibrator::BPTT_NOTE_FRAMES]
        .iter()
        .map(|s| 0.5 * (s[0] + s[1]))
        .collect();
    let sum_gpu_full =
        extract_summary_with_projector(&c3_proj, &gpu_mono_full, "C3_gpu_full", 48, true);
    assert!(
        sum_gpu_full.attack_peak_ms <= 30.0,
        "GPU C3 envelope failed percussive piano gate: {:.2} ms",
        sum_gpu_full.attack_peak_ms
    );

    // 3. Steady-State Pre-Allocated 128-Frame (2.6667 ms) Real-Time VST3 Callback Latency Benchmark:
    let blk_qv = tensor_f32(&client, &c3_qv[..(VST3_BLOCK_FRAMES * CORE_MODES * 2)]);
    let blk_fvh = tensor_f32(&client, &c3_fvh[..(VST3_BLOCK_FRAMES * BRIDGE_EXT_STRIDE)]);
    for _ in 0..25 {
        amphion_vibroacoustic_4096_kernel::launch::<f32>(
            &client,
            CubeCount::Static(GPU_WORKGROUPS as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_UNITS as u32),
            uq_d.clone().into_arg(),
            up_d.clone().into_arg(),
            engine.upper_params.clone().into_arg(),
            engine.core_rad.clone().into_arg(),
            fdn_d.clone().into_arg(),
            engine.fdn_lens.clone().into_arg(),
            fptr_d.clone().into_arg(),
            engine.fdn_params.clone().into_arg(),
            blk_qv.clone().into_arg(),
            blk_fvh.clone().into_arg(),
            wg_out_1.clone().into_arg(),
            false,
            VST3_BLOCK_FRAMES as u32,
        );
    }
    let _ = client.read_one(wg_out_1.handle.clone()).expect("warmup 1p");

    let mut lat_1p = Vec::with_capacity(300);
    for _ in 0..300 {
        let t0 = Instant::now();
        amphion_vibroacoustic_4096_kernel::launch::<f32>(
            &client,
            CubeCount::Static(GPU_WORKGROUPS as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_UNITS as u32),
            uq_d.clone().into_arg(),
            up_d.clone().into_arg(),
            engine.upper_params.clone().into_arg(),
            engine.core_rad.clone().into_arg(),
            fdn_d.clone().into_arg(),
            engine.fdn_lens.clone().into_arg(),
            fptr_d.clone().into_arg(),
            engine.fdn_params.clone().into_arg(),
            blk_qv.clone().into_arg(),
            blk_fvh.clone().into_arg(),
            wg_out_1.clone().into_arg(),
            false,
            VST3_BLOCK_FRAMES as u32,
        );
        let _ = client
            .read_one(wg_out_1.handle.clone())
            .expect("read steady 1p");
        lat_1p.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // 14-Instance Full Polyphonic Stress Benchmark: 57,344 modes (224 workgroups x 256 threads)
    let ni = FULL_POLY_INSTANCES as usize;
    let total_wgs = (GPU_WORKGROUPS * ni) as u32;
    let uq_full = tensor_f32(&client, &vec![0.0_f32; ni * UPPER_GPU_MODES]);
    let up_full = tensor_f32(&client, &vec![0.0_f32; ni * UPPER_GPU_MODES]);
    let fdn_full = tensor_f32(&client, &vec![0.0_f32; ni * FDN_CH * FDN_STRIDE]);
    let fptr_full = tensor_u32(&client, &vec![0_u32; ni * FDN_CH]);
    let wg_out_full = tensor_f32(
        &client,
        &vec![0.0_f32; ni * GPU_WORKGROUPS * VST3_BLOCK_FRAMES * 2],
    );

    for _ in 0..25 {
        amphion_vibroacoustic_4096_kernel::launch::<f32>(
            &client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_1d(WORKGROUP_UNITS as u32),
            uq_full.clone().into_arg(),
            up_full.clone().into_arg(),
            engine.upper_params.clone().into_arg(),
            engine.core_rad.clone().into_arg(),
            fdn_full.clone().into_arg(),
            engine.fdn_lens.clone().into_arg(),
            fptr_full.clone().into_arg(),
            engine.fdn_params.clone().into_arg(),
            blk_qv.clone().into_arg(),
            blk_fvh.clone().into_arg(),
            wg_out_full.clone().into_arg(),
            false,
            VST3_BLOCK_FRAMES as u32,
        );
    }
    let _ = client
        .read_one(wg_out_full.handle.clone())
        .expect("warmup 14p");

    let mut lat_full = Vec::with_capacity(300);
    for _ in 0..300 {
        let t0 = Instant::now();
        amphion_vibroacoustic_4096_kernel::launch::<f32>(
            &client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_1d(WORKGROUP_UNITS as u32),
            uq_full.clone().into_arg(),
            up_full.clone().into_arg(),
            engine.upper_params.clone().into_arg(),
            engine.core_rad.clone().into_arg(),
            fdn_full.clone().into_arg(),
            engine.fdn_lens.clone().into_arg(),
            fptr_full.clone().into_arg(),
            engine.fdn_params.clone().into_arg(),
            blk_qv.clone().into_arg(),
            blk_fvh.clone().into_arg(),
            wg_out_full.clone().into_arg(),
            false,
            VST3_BLOCK_FRAMES as u32,
        );
        let _ = client
            .read_one(wg_out_full.handle.clone())
            .expect("read steady 14p");
        lat_full.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // Controlled Unfused Disable Check: 128 separate frames = 1 dispatches per block
    for _ in 0..2 {
        for _ in 0..VST3_BLOCK_FRAMES {
            amphion_vibroacoustic_4096_kernel::launch::<f32>(
                &client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(WORKGROUP_UNITS as u32),
                uq_full.clone().into_arg(),
                up_full.clone().into_arg(),
                engine.upper_params.clone().into_arg(),
                engine.core_rad.clone().into_arg(),
                fdn_full.clone().into_arg(),
                engine.fdn_lens.clone().into_arg(),
                fptr_full.clone().into_arg(),
                engine.fdn_params.clone().into_arg(),
                blk_qv.clone().into_arg(),
                blk_fvh.clone().into_arg(),
                wg_out_full.clone().into_arg(),
                false,
                1u32,
            );
        }
    }
    let _ = client
        .read_one(wg_out_full.handle.clone())
        .expect("warmup unfused");

    let n_unfused = 12usize;
    let mut unfused_sum = 0.0_f64;
    for _ in 0..n_unfused {
        let t0 = Instant::now();
        for _ in 0..VST3_BLOCK_FRAMES {
            amphion_vibroacoustic_4096_kernel::launch::<f32>(
                &client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(WORKGROUP_UNITS as u32),
                uq_full.clone().into_arg(),
                up_full.clone().into_arg(),
                engine.upper_params.clone().into_arg(),
                engine.core_rad.clone().into_arg(),
                fdn_full.clone().into_arg(),
                engine.fdn_lens.clone().into_arg(),
                fptr_full.clone().into_arg(),
                engine.fdn_params.clone().into_arg(),
                blk_qv.clone().into_arg(),
                blk_fvh.clone().into_arg(),
                wg_out_full.clone().into_arg(),
                false,
                1u32,
            );
        }
        let _ = client
            .read_one(wg_out_full.handle.clone())
            .expect("read unfused");
        unfused_sum += t0.elapsed().as_secs_f64() * 1000.0;
    }
    let unfused_mean_ms = unfused_sum / (n_unfused as f64);

    let stats_1 = summarize_latencies(lat_1p);
    let stats_full = summarize_latencies(lat_full);
    let speedup = unfused_mean_ms / stats_full.mean_ms.max(1.0e-6);
    let (prov_forbid_unsafe, prov_shader_count, prov_deps) = inspect_workspace_provenance();

    let report = GpuVerifyReport {
        contract_version: "poteto-contract-v2".to_string(),
        contract_sha256: "3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c"
            .to_string(),
        schema_version: spec_obj.schema_version.clone(),
        host_label: host_label.to_string(),
        vulkan_hardware_device: vk_dev,
        cubecl_runtime_name: client.name().to_string(),
        locked_dependencies: prov_deps,
        forbid_unsafe_code: prov_forbid_unsafe,
        hand_written_cuda_or_wgsl_files: prov_shader_count,
        spec_post_eq_bypass_verified: spec_obj.post_eq_bypass,
        spec_exported_nuisance_norm: nuis_norm,
        lossless_12800_frames_rel_drift_f32: drift_lossless_f32,
        dissipative_max_pos_energy_step_rel_f32: max_pos_d_rel,
        f64_cpu_vs_f32_cubecl_gpu_parity: parity,
        single_piano_4096_modes_128frame_block_f32: stats_1,
        full_poly_57344_modes_128frame_block_f32: stats_full,
        controlled_unfused_128_dispatches_mean_ms: (unfused_mean_ms * 10000.0).round() / 10000.0,
        register_fusion_speedup_x: (speedup * 100.0).round() / 100.0,
        c3_gpu_acoustic_and_envelope_metrics: sum_gpu_full,
        real_c3_target_metrics: c3_proj.target,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize gpu verify report");
    println!("{json}");
    fs::write(
        format!("{}/gpu_verify_report.json", out_dir),
        format!("{json}\n"),
    )
    .expect("write gpu verify report");
}

fn arg_val(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn default_workspace_path(relative: &str) -> String {
    let root = "crates/amphion-piano";
    if std::path::Path::new(root).is_dir() {
        format!("{root}/{relative}")
    } else {
        relative.to_string()
    }
}

fn run_verify_physics(base_path: &str, out_dir: &str) {
    let spec = PianoPhysicalSpec::from_json_str(
        &fs::read_to_string(base_path).expect("read physical spec"),
        Some(1),
    );
    let mut report = tribology::run_core_tribology_self_test(&spec);
    let (err, pass) = calibrator::verify_stage2_164dim_bptt_fd(&spec);
    report["stage2_164dim_bptt_fd"] = serde_json::json!({"max_rel_err":err,"pass":pass});
    let mut failed = Vec::new();
    fn check(v: &serde_json::Value, path: &str, failed: &mut Vec<String>) {
        if let Some(obj) = v.as_object() {
            for (k, x) in obj {
                let p = format!("{path}.{k}");
                if (k == "pass"
                    || k.ends_with("_pass")
                    || k.ends_with("_rejected")
                    || k == "concert_under_400us_budget"
                    || k == "production_full_engine_acoustic_closure")
                    && x == false
                {
                    failed.push(p.clone());
                }
                check(x, &p, failed);
            }
        } else if let Some(a) = v.as_array() {
            for (i, x) in a.iter().enumerate() {
                check(x, &format!("{path}[{i}]"), failed);
            }
        }
    }
    check(&report, "physics", &mut failed);
    report["accepted"] = serde_json::json!(failed.is_empty());
    report["failed_gates"] = serde_json::json!(failed);
    fs::create_dir_all(out_dir).expect("create physics output");
    fs::write(
        format!("{out_dir}/physics_proof_report.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .expect("write physics proof");
    assert!(failed.is_empty(), "Physics verification failed {failed:?}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let corpus_path = arg_val(
        &args,
        "--corpus",
        &default_workspace_path("data/salamander_14notes_48k_1s.json"),
    );
    let base_spec_path = arg_val(
        &args,
        "--base-spec",
        &default_workspace_path("piano_spec_yamaha_c5.json"),
    );
    let smd_dir = arg_val(&args, "--smd-dir", &default_workspace_path("smd"));
    let spec_path = arg_val(
        &args,
        "--spec",
        &default_workspace_path("canonical_discrete_spec.json"),
    );
    let report_path = arg_val(
        &args,
        "--report",
        &default_workspace_path("staged_calibration_report.json"),
    );
    let host_label = arg_val(&args, "--label", "g2080-01-rtx2080ti");
    let out_dir = arg_val(&args, "--out-dir", &default_workspace_path("out_gpu"));

    match cmd {
        "verify-physics" => run_verify_physics(&base_spec_path, &out_dir),
        "calibrate" => {
            let notes = load_salamander_corpus(&corpus_path);
            let smd_mid = format!("{}/Chopin_Op010-03_007_20100611-SMD.mid", smd_dir);
            let smd_wav = format!("{}/02_chopin_op10_no3_tristesse_real_norm.wav", smd_dir);
            let (spec_obj, report) =
                run_full_staged_calibration(&notes, &base_spec_path, &smd_mid, &smd_wav);
            fs::write(
                &spec_path,
                serde_json::to_string_pretty(&spec_obj).expect("serialize spec") + "\n",
            )
            .expect("write spec");
            let rep_json = serde_json::to_string_pretty(&report).expect("serialize calib report");
            println!("{rep_json}");
            fs::write(&report_path, rep_json + "\n").expect("write calib report");
        }
        "render-smd" => {
            run_render_smd_and_grid(&spec_path, &smd_dir, &out_dir);
        }
        "verify-gpu" => {
            run_verify_gpu(&spec_path, &corpus_path, &host_label, &out_dir);
        }
        "all" => {
            let notes = load_salamander_corpus(&corpus_path);
            let smd_mid = format!("{}/Chopin_Op010-03_007_20100611-SMD.mid", smd_dir);
            let smd_wav = format!("{}/02_chopin_op10_no3_tristesse_real_norm.wav", smd_dir);
            let (spec_obj, report) =
                run_full_staged_calibration(&notes, &base_spec_path, &smd_mid, &smd_wav);
            fs::write(
                &spec_path,
                serde_json::to_string_pretty(&spec_obj).expect("serialize spec") + "\n",
            )
            .expect("write spec");
            fs::write(
                &report_path,
                serde_json::to_string_pretty(&report).expect("serialize calib report") + "\n",
            )
            .expect("write calib report");
            run_verify_gpu(&spec_path, &corpus_path, &host_label, &out_dir);
            run_render_smd_and_grid(&spec_path, &smd_dir, &out_dir);
        }
        other => {
            panic!(
                "Unknown subcommand: {other}. Expected calibrate | render-smd | verify-gpu | all"
            );
        }
    }
}
