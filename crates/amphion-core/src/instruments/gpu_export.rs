//! Single authoritative live-SR GPU modal-body + unitary FDN table export.
//!
//! # Information Hiding & Invariants
//! - **Hides**:
//!   - Live sample-rate Cayley modal discretization (`PrewarpedCayley` / `RationalCayley`)
//!     with cancellation-free `dm1 = cs - 1.0 = -2a^2 / (1 + a^2)` retaining full 24-bit
//!     `f32` mantissa down to sub-20 Hz.
//!   - Zero-cent SR-invariant prewarping of Piano `VibroOperatorsF64` (preserving bit-exact
//!     `233b249` `RationalCayley` poles at `48 kHz` while eliminating `+118 cent` pitch drift
//!     at `44.1 / 96 kHz`).
//!   - Strict Nyquist culling (`f <= 0` or `f >= 0.44 * sr` or culled `ModalBank` modes)
//!     zeroing drive, radiation, and coupled FDN Givens angles.
//!   - Energy-isometric mode expansion (every active source mode appears exactly once,
//!     never double-counted across FDN slots `0..fdn_channels` and `fdn_channels..upper_modes`).
//!   - Unconditional **`PostMixer`** FDN radiation tap layout (`out = frad^T (U x)`, matching
//!     CubeCL `amphion_modal_body_fdn_kernel`): `PreMixer` sources (`UnitaryFdnBank`,
//!     `ChordophoneGpuBodyTables`) are transformed ONCE at construction via the exact
//!     symmetric orthogonal involution `apply_unitary_mixer` (`U^T = U = U^-1`).
//!   - Distinct odd-prime FDN delay snapping at `sr != 48 kHz` (preventing `gcd = 2` even-delay
//!     comb degeneracy at `96 kHz`) paired with continuous RT60 gain preservation and
//!     `sqrt(48_000 / sr)` Givens port-angle energy-drain invariance.
//!   - Optional 3rd longitudinal bridge-traction drive port (`bw_l`) without changing the
//!     fixed 7-wide layout of `upper_params_f32`.
//!   - Scalar passive 1-pole FDN HF absorption `fdn_lp_alpha` in `(0, 1]` matching
//!     [`UnitaryFdnBank::lp_alpha`] and CubeCL `modal_body/kernel.rs`.
//! - **Contract**:
//!   - ONE canonical type ([`ModalBodyTableExport`]) feeds `amphion-gpu::ModalBodyTables`
//!     and `SharedGpuScheduler`, while keeping `amphion-core` 100% independent of
//!     `amphion-gpu` and `cubecl`.
//!   - `room_mix` (`[0.0, 1.0]`) is passed at construction time and smoothly scales BOTH
//!     Givens port angles and FDN wet radiation so `room_mix == 0.0` achieves continuous
//!     true-dry decoupling (`fcos = 1`, `fsin = 0`, `frad = 0`) with zero phantom damping.
//!   - Drive-unit convention: [`Self::from_modal_and_fdn`] exports raw modal admittance
//!     weights `bw_{v,h,l}` (callers feed physical impulse `F * dt`), while
//!     [`Self::from_piano_vibro_operators`] exports `dt`-scaled weights (`bw_{v,h} * SR_HOST / sr`,
//!     matching `ConcertPiano::step_core_frame_for_gpu` raw force `[fv, fh]` at arbitrary SR).
//!   - [`Self::required_fdn_stride`] computes the exact power-of-two delay stride needed
//!     by `amphion-gpu` so high sample rates (`88.2 / 96 / 192 kHz`) never overflow static strides.
//! - **Failure**: Builders and [`Self::validate`] return `Err(&'static str)` on invalid sample
//!   rates, out-of-range `room_mix`, unsupported [`ModalDiscretization::ExactZoh`], slice
//!   mismatches, non-finite values, or passivity violations.

use crate::instruments::chordophones::ChordophoneGpuBodyTables;
use crate::instruments::keyboard::{
    FDN_CHANNELS, SB_MODES, SR_HOST, UPPER_GPU_MODES, VibroOperatorsF64,
};
use crate::phs::cavity_fdn::apply_unitary_mixer;
use crate::phs::{FdnMixerKind, ModalBank, ModalDiscretization, UnitaryFdnBank};
use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Number of calibrated upper spruce prototype families in Piano [`VibroOperatorsF64`].
const PIANO_UPPER_PROTOS: usize = 192;

/// Borrowed modal driving-point and stereo radiation slices for
/// [`ModalBodyTableExport::from_modal_and_fdn`].
#[derive(Clone, Copy, Debug)]
pub struct ModalBodyCouplingSlices<'a> {
    /// Vertical bridge or exciter driving-point modal weights (`[>= n_modes]`).
    pub bridge_v: &'a [f64],
    /// Horizontal bridge or rocking driving-point modal weights (`[>= n_modes]`).
    pub bridge_h: &'a [f64],
    /// Optional 3rd longitudinal rosin-traction driving-point modal weights (`[>= n_modes]`).
    pub bridge_l: Option<&'a [f64]>,
    /// Left stereo acoustic radiation weights (`[>= n_modes]`).
    pub rad_l: &'a [f64],
    /// Right stereo acoustic radiation weights (`[>= n_modes]`).
    pub rad_r: &'a [f64],
}

/// Single authoritative live-SR GPU modal-body and unitary FDN parameter table export.
///
/// Pure data container with zero dependency on `amphion-gpu` or `cubecl`.
/// FDN stereo radiation taps (`frad_l`, `frad_r`) are ALWAYS stored in canonical
/// **PostMixer** order (`out = frad^T (U x)`, matching CubeCL `amphion_modal_body_fdn_kernel`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModalBodyTableExport {
    /// Live sample rate in hertz used to compute discrete rotations, decays, and FDN lengths.
    pub sample_rate_hz: f64,
    /// Linear Cayley discretization scheme reflected in `upper_params_f32` and `upper_dm1_f32`
    /// (`PrewarpedCayley` or `RationalCayley`; `ExactZoh` is rejected).
    pub discretization: ModalDiscretization,
    /// Number of GPU-stepped radiating body modes (`>= fdn_channels`).
    pub upper_modes: usize,
    /// Optional CPU-coupled core modes (`0` in port-only mode; `560` for full Piano core rad).
    pub core_modes: usize,
    /// Explicit driving-point port count (`2` = `[bw_v, bw_h]`, `3` = `[bw_v, bw_h, bw_l]`).
    pub n_drive_ports: u8,
    /// Number of coupled unitary FDN channels (`0`, `8`, `16`, or `64`).
    pub fdn_channels: usize,
    /// Unitary orthogonal FDN feedback mixer family.
    pub fdn_mixer: FdnMixerKind,
    /// Fixed 7-wide packed upper modal parameters `[upper_modes * 7]`:
    /// `[cs, sn, dc, bw_v, bw_h, rad_l, rad_r]`.
    pub upper_params_f32: Vec<f32>,
    /// Cancellation-free rotation delta `[upper_modes]` (`dm1 = cs - 1.0 = -2a^2 / (1 + a^2)`,
    /// preserving full 24-bit `f32` precision at low frequencies).
    pub upper_dm1_f32: Vec<f32>,
    /// Optional 3rd longitudinal drive port weights `[upper_modes]` (`empty` when `n_drive_ports == 2`).
    pub upper_bw_l_f32: Vec<f32>,
    /// Optional packed core Rayleigh radiation weights `[core_modes * 4]`:
    /// `[rad_lv, rad_ld, rad_rv, rad_rd]` (`empty` when `core_modes == 0`).
    pub core_rad_f32: Vec<f32>,
    /// Live-SR coprime delay-line lengths `[fdn_channels]` (`>= 1`).
    pub fdn_lens: Vec<u32>,
    /// Packed `[fdn_channels * 5]` FDN parameters in canonical **PostMixer** radiation order:
    /// `[fcos, fsin, fgain, frad_l_post, frad_r_post]`.
    pub fdn_params_f32: Vec<f32>,
    /// Scalar passive 1-pole FDN HF absorption coefficient in `(0, 1]`
    /// (`1.0` = 1-pole LP bypassed; matches [`UnitaryFdnBank::lp_alpha`]).
    pub fdn_lp_alpha: f32,
}

impl ModalBodyTableExport {
    /// Exports a live Cayley [`ModalBank`] + [`UnitaryFdnBank`] into canonical **PostMixer**
    /// GPU tables at `sample_rate_hz` with continuous `room_mix` in `[0.0, 1.0]`.
    ///
    /// # Contract
    /// - `bank` and `fdn` must already be prepared at `sample_rate_hz`.
    /// - Rejects [`ModalDiscretization::ExactZoh`] (symmetric Cayley GPU kernel cannot represent
    ///   asymmetric ZOH `(sigma/wd)*sin` and `zoh_q` terms faithfully).
    /// - Every active source mode in `bank` is emitted exactly once (FDN-coupled modes in
    ///   `0..fdn.channels`, remaining active modes expanded energy-isometrically with
    ///   `1 / sqrt(mult)` weights across `fdn.channels..upper_modes`).
    /// - Emits raw un-folded passive `fdn.gain[ch]` alongside scalar `fdn_lp_alpha` for
    ///   exact in-kernel 1-pole LP absorption (never double-applying `|H_lp|^2`).
    /// - Continuously scales both Givens port angles (`phi * room_mix`) and FDN wet radiation
    ///   (`rad * room_mix`), reaching exact dry decoupling `(fcos=1, fsin=0, frad=0)` at `0.0`.
    pub fn from_modal_and_fdn(
        bank: &ModalBank,
        coupling: ModalBodyCouplingSlices<'_>,
        fdn: &UnitaryFdnBank,
        fdn_modes: &[usize],
        target_upper_modes: usize,
        sample_rate_hz: f64,
        room_mix: f64,
    ) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        validate_room_mix(room_mix)?;
        if bank.discretization == ModalDiscretization::ExactZoh {
            return Err("ExactZoh modal banks are not supported by the symmetric Cayley GPU kernel");
        }
        let dt = 1.0 / sample_rate_hz;
        let nyquist_cap = 0.44 * sample_rate_hz;
        let mut src_modes = bank
            .freq_hz
            .len()
            .min(coupling.bridge_v.len())
            .min(coupling.bridge_h.len())
            .min(coupling.rad_l.len())
            .min(coupling.rad_r.len());
        if let Some(bl) = coupling.bridge_l {
            src_modes = src_modes.min(bl.len());
        }
        let fdn_ch = fdn.channels;
        if fdn_ch != fdn.mixer.channels() {
            return Err("UnitaryFdnBank channel count mismatch with mixer kind");
        }
        let upper_modes = target_upper_modes.max(src_modes).max(fdn_ch);
        if upper_modes == 0 {
            return Err("ModalBodyTableExport requires at least one upper mode");
        }

        let has_long = coupling.bridge_l.is_some();
        let n_drive_ports = if has_long { 3 } else { 2 };
        let mut builder = UpperTableBuilder::new(
            upper_modes,
            has_long,
            bank.discretization,
            dt,
            nyquist_cap,
        );

        let pitch_ratio = bank.pitch_ratio;
        let eff_freq = |k: usize| -> f64 { bank.freq_hz[k] * pitch_ratio };
        let is_mode_active = |k: usize| -> bool {
            if k >= src_modes || bank.omega_prewarped[k] <= 0.0 {
                return false;
            }
            let f = eff_freq(k);
            f.is_finite() && f > 0.0 && f < nyquist_cap
        };

        // Slots 0..fdn_ch: each FDN-coupled active source mode appears at most once.
        let mut used_in_fdn = vec![false; src_modes];
        let mut fdn_slot_active = vec![false; fdn_ch];
        for (ch, slot_active) in fdn_slot_active.iter_mut().enumerate() {
            if let Some(&m_idx) = fdn_modes.get(ch)
                && is_mode_active(m_idx)
                && !used_in_fdn[m_idx]
            {
                used_in_fdn[m_idx] = true;
                *slot_active = true;
                builder.push_active(
                    eff_freq(m_idx),
                    bank.sigma_s_inv[m_idx],
                    coupling.bridge_v[m_idx],
                    coupling.bridge_h[m_idx],
                    coupling.bridge_l.map(|s| s[m_idx]),
                    coupling.rad_l[m_idx],
                    coupling.rad_r[m_idx],
                );
            } else {
                builder.push_silent();
            }
        }

        // Slots fdn_ch..upper_modes: non-FDN active modes expanded energy-isometrically.
        let non_fdn_active: Vec<usize> = (0..src_modes)
            .filter(|&k| !used_in_fdn[k] && is_mode_active(k))
            .collect();
        let rem_slots = upper_modes - fdn_ch;
        if non_fdn_active.is_empty() {
            for _ in 0..rem_slots {
                builder.push_silent();
            }
        } else {
            let n_rem = non_fdn_active.len();
            let base_mult = rem_slots / n_rem;
            let extra = rem_slots % n_rem;
            let mut emitted = 0_usize;
            for (pos, &k) in non_fdn_active.iter().enumerate() {
                let mult = base_mult + usize::from(pos < extra);
                if mult == 0 {
                    continue;
                }
                let inv_sqrt = 1.0 / (mult as f64).sqrt();
                let f0 = eff_freq(k).max(1.0);
                let bl0 = coupling.bridge_l.map(|s| s[k] * inv_sqrt);
                for j in 0..mult {
                    let u = if mult > 1 {
                        j as f64 / (mult - 1) as f64 - 0.5
                    } else {
                        0.0
                    };
                    let fj = (f0 * (1.0 + 0.0024 * u)).min(nyquist_cap * 0.999);
                    builder.push_active(
                        fj,
                        bank.sigma_s_inv[k],
                        coupling.bridge_v[k] * inv_sqrt,
                        coupling.bridge_h[k] * inv_sqrt,
                        bl0,
                        coupling.rad_l[k] * inv_sqrt,
                        coupling.rad_r[k] * inv_sqrt,
                    );
                    emitted += 1;
                }
            }
            for _ in emitted..rem_slots {
                builder.push_silent();
            }
        }

        let UpperTableBuilder {
            upper_params_f32,
            upper_dm1_f32,
            upper_bw_l_f32,
            ..
        } = builder;

        let dry = room_mix <= 1e-12;
        let lp_alpha = fdn.lp_alpha.clamp(1e-4, 1.0) as f32;
        let mut fdn_lens = Vec::with_capacity(fdn_ch);
        let mut fdn_params_f32 = Vec::with_capacity(fdn_ch * 5);
        let mut rad_l_post = vec![0.0_f64; fdn_ch];
        let mut rad_r_post = vec![0.0_f64; fdn_ch];
        if !dry {
            for ch in 0..fdn_ch {
                rad_l_post[ch] = fdn.rad_l[ch] * room_mix;
                rad_r_post[ch] = fdn.rad_r[ch] * room_mix;
            }
            apply_unitary_mixer(fdn.mixer, &mut rad_l_post);
            apply_unitary_mixer(fdn.mixer, &mut rad_r_post);
        }

        for ch in 0..fdn_ch {
            fdn_lens.push(fdn.lens[ch].max(1) as u32);
            let (fcos, fsin) = if !dry && fdn_slot_active[ch] {
                let phi0 = fdn.sin_port[ch].atan2(fdn.cos_port[ch]);
                let phi = (phi0 * room_mix).clamp(-FRAC_PI_4 + 1e-6, FRAC_PI_4 - 1e-6);
                let (s, c) = phi.sin_cos();
                (c, s)
            } else {
                (1.0, 0.0)
            };
            let fgain = fdn.gain[ch].clamp(1e-6, 0.999_999);
            fdn_params_f32.push(fcos as f32);
            fdn_params_f32.push(fsin as f32);
            fdn_params_f32.push(fgain as f32);
            fdn_params_f32.push(rad_l_post[ch] as f32);
            fdn_params_f32.push(rad_r_post[ch] as f32);
        }

        let export = Self {
            sample_rate_hz,
            discretization: bank.discretization,
            upper_modes,
            core_modes: 0,
            n_drive_ports,
            fdn_channels: fdn_ch,
            fdn_mixer: fdn.mixer,
            upper_params_f32,
            upper_dm1_f32,
            upper_bw_l_f32,
            core_rad_f32: Vec::new(),
            fdn_lens,
            fdn_params_f32,
            fdn_lp_alpha: lp_alpha,
        };
        export.validate()?;
        Ok(export)
    }

    /// Exports Piano/Keyboard [`VibroOperatorsF64`] discretized at the **live `sample_rate_hz`**
    /// with continuous `room_mix` in `[0.0, 1.0]`.
    ///
    /// Cures all `48 kHz` (`DT_HOST`) freeze defects:
    /// - Maps every calibrated `48 kHz` `RationalCayley` mode frequency `f_0` to its exact
    ///   physical pole frequency `f_res = (SR_HOST / pi) * atan(pi * f_0 / SR_HOST)` and
    ///   discretizes via `PrewarpedCayley` at live `sample_rate_hz`: **bit-identical** to
    ///   `233b249` at `48 kHz`, with **0.00-cent** SR pitch invariance across `44.1 / 96 kHz`.
    /// - Scales continuous bridge-drive weights `bw_v`, `bw_h` by `SR_HOST / sample_rate_hz`
    ///   so modal force-impulse integration stays invariant across sample rates.
    /// - Snaps rescaled FDN delay lengths at `sr != 48 kHz` to distinct odd primes
    ///   (preserving `gcd = 1` coprimality at `96 kHz` instead of `2 * prime` even comb
    ///   degeneracy) while preserving exact per-channel continuous RT60 in `fgain`.
    /// - Scales FDN Givens port angles continuously by `room_mix * sqrt(SR_HOST / sample_rate_hz)`
    ///   so continuous mode-to-FDN energy drain rate `fs * sin^2(phi)` stays SR-invariant and
    ///   smoothly decouples at `room_mix == 0.0`.
    /// - Preserves Piano [`VibroOperatorsF64`]'s canonical **PostMixer** radiation tap layout.
    pub fn from_piano_vibro_operators(
        ops: &VibroOperatorsF64,
        sample_rate_hz: f64,
        room_mix: f64,
        include_core_rad: bool,
    ) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        validate_room_mix(room_mix)?;
        if ops.proto_freqs_hz.len() < PIANO_UPPER_PROTOS
            || ops.proto_decay.len() < PIANO_UPPER_PROTOS
            || ops.proto_bw_v.len() < PIANO_UPPER_PROTOS
            || ops.proto_bw_h.len() < PIANO_UPPER_PROTOS
            || ops.proto_rad_l.len() < PIANO_UPPER_PROTOS
            || ops.proto_rad_r.len() < PIANO_UPPER_PROTOS
        {
            return Err("VibroOperatorsF64 prototype vectors shorter than 192");
        }
        if ops.fdn_lens.len() < FDN_CHANNELS
            || ops.fdn_cos.len() < FDN_CHANNELS
            || ops.fdn_sin.len() < FDN_CHANNELS
            || ops.fdn_gain.len() < FDN_CHANNELS
            || ops.fdn_rad_l.len() < FDN_CHANNELS
            || ops.fdn_rad_r.len() < FDN_CHANNELS
        {
            return Err("VibroOperatorsF64 FDN vectors shorter than 64");
        }
        if include_core_rad
            && (ops.core_rad_lv.len() < SB_MODES
                || ops.core_rad_ld.len() < SB_MODES
                || ops.core_rad_rv.len() < SB_MODES
                || ops.core_rad_rd.len() < SB_MODES)
        {
            return Err("VibroOperatorsF64 core radiation vectors shorter than 560");
        }

        let dt = 1.0 / sample_rate_hz;
        let nyquist_cap = 0.44 * sample_rate_hz;
        let drive_scale = SR_HOST / sample_rate_hz;
        let sr_angle_scale = (SR_HOST / sample_rate_hz).sqrt();
        let is_ref_sr = (sample_rate_hz - SR_HOST).abs() <= 1e-6;

        let mut upper_params_f32 = Vec::with_capacity(UPPER_GPU_MODES * 7);
        let mut upper_dm1_f32 = Vec::with_capacity(UPPER_GPU_MODES);
        let mut fdn_slot_active = [false; FDN_CHANNELS];

        let mut push_piano_mode =
            |f_0: f64, decay_48k: f64, bv: f64, bh: f64, rl: f64, rr: f64| -> bool {
                if !f_0.is_finite() || f_0 <= 0.0 {
                    upper_params_f32.extend_from_slice(&[1.0, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0]);
                    upper_dm1_f32.push(0.0);
                    return false;
                }
                // Exact physical resonant frequency of the 48 kHz RationalCayley calibration pole:
                // at sr == 48 kHz, tan(pi * f_res / 48k) == pi * f_0 / 48k identically;
                // at 44.1 / 96 kHz, PrewarpedCayley locks pitch to 0.00 cents drift.
                let f_res = (SR_HOST / PI) * (PI * f_0 / SR_HOST).atan();
                if f_res >= nyquist_cap {
                    upper_params_f32.extend_from_slice(&[1.0, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0]);
                    upper_dm1_f32.push(0.0);
                    return false;
                }
                let sigma = -decay_48k.clamp(1e-9, 0.999_999_999).ln() * SR_HOST;
                let (dm1, cs, sn, dc_live) =
                    discretize_cayley_coeffs(ModalDiscretization::PrewarpedCayley, f_res, sigma, dt);
                let dc = if is_ref_sr {
                    decay_48k.clamp(1e-6, 0.999_999)
                } else {
                    dc_live
                };
                upper_params_f32.push(cs as f32);
                upper_params_f32.push(sn as f32);
                upper_params_f32.push(dc as f32);
                upper_params_f32.push((bv * drive_scale) as f32);
                upper_params_f32.push((bh * drive_scale) as f32);
                upper_params_f32.push(rl as f32);
                upper_params_f32.push(rr as f32);
                upper_dm1_f32.push(dm1 as f32);
                true
            };

        // First 64 slots: FDN-coupled prototypes `0..FDN_CHANNELS`.
        for (p, slot_active) in fdn_slot_active.iter_mut().enumerate() {
            *slot_active = push_piano_mode(
                ops.proto_freqs_hz[p],
                ops.proto_decay[p],
                ops.proto_bw_v[p],
                ops.proto_bw_h[p],
                ops.proto_rad_l[p],
                ops.proto_rad_r[p],
            );
        }

        // Remaining 128 prototypes expanded energy-isometrically into 3,472 slots (total 3,536).
        for idx in 0..128 {
            let p = FDN_CHANNELS + idx;
            let mult = if idx < 16 { 28_usize } else { 27_usize };
            let inv_sqrt_m = 1.0 / (mult as f64).sqrt();
            let f_base = ops.proto_freqs_hz[p];
            for j in 0..mult {
                let cent_jit = (j as f64 / (mult - 1).max(1) as f64 - 0.5) * 0.0028;
                let fj = (f_base * (1.0 + cent_jit)).min(20_500.0);
                let _ = push_piano_mode(
                    fj,
                    ops.proto_decay[p],
                    ops.proto_bw_v[p] * inv_sqrt_m,
                    ops.proto_bw_h[p] * inv_sqrt_m,
                    ops.proto_rad_l[p] * inv_sqrt_m,
                    ops.proto_rad_r[p] * inv_sqrt_m,
                );
            }
        }

        let core_modes = if include_core_rad { SB_MODES } else { 0 };
        let mut core_rad_f32 = Vec::with_capacity(core_modes * 4);
        if include_core_rad {
            for i in 0..SB_MODES {
                core_rad_f32.push(ops.core_rad_lv[i] as f32);
                core_rad_f32.push(ops.core_rad_ld[i] as f32);
                core_rad_f32.push(ops.core_rad_rv[i] as f32);
                core_rad_f32.push(ops.core_rad_rd[i] as f32);
            }
        }

        let fdn_lens = snap_distinct_odd_primes(&ops.fdn_lens[..FDN_CHANNELS], sample_rate_hz, SR_HOST);
        let dry = room_mix <= 1e-12;
        let mut fdn_params_f32 = Vec::with_capacity(FDN_CHANNELS * 5);
        for (c, &slot_active) in fdn_slot_active.iter().enumerate() {
            let len_48k = ops.fdn_lens[c].max(1);
            let len_live = fdn_lens[c];
            let tau_48k = f64::from(len_48k) / SR_HOST;
            let tau_live = f64::from(len_live) / sample_rate_hz;
            let g_48k = ops.fdn_gain[c].clamp(1e-6, 0.999_999);
            let g_live = if is_ref_sr {
                g_48k
            } else {
                g_48k.powf(tau_live / tau_48k).clamp(1e-6, 0.999_999)
            };
            let (fcos, fsin) = if !dry && slot_active {
                let phi_48k = ops.fdn_sin[c].atan2(ops.fdn_cos[c]);
                let phi_live =
                    (phi_48k * room_mix * sr_angle_scale).clamp(-FRAC_PI_4 + 1e-6, FRAC_PI_4 - 1e-6);
                let (s, cs) = phi_live.sin_cos();
                (cs, s)
            } else {
                (1.0, 0.0)
            };
            let rl = if dry { 0.0 } else { ops.fdn_rad_l[c] * room_mix };
            let rr = if dry { 0.0 } else { ops.fdn_rad_r[c] * room_mix };
            fdn_params_f32.push(fcos as f32);
            fdn_params_f32.push(fsin as f32);
            fdn_params_f32.push(g_live as f32);
            fdn_params_f32.push(rl as f32);
            fdn_params_f32.push(rr as f32);
        }

        let export = Self {
            sample_rate_hz,
            discretization: ModalDiscretization::PrewarpedCayley,
            upper_modes: UPPER_GPU_MODES,
            core_modes,
            n_drive_ports: 2,
            fdn_channels: FDN_CHANNELS,
            fdn_mixer: FdnMixerKind::Fwht64,
            upper_params_f32,
            upper_dm1_f32,
            upper_bw_l_f32: Vec::new(),
            core_rad_f32,
            fdn_lens,
            fdn_params_f32,
            fdn_lp_alpha: 1.0_f32,
        };
        export.validate()?;
        Ok(export)
    }

    /// Adapts a legacy [`ChordophoneGpuBodyTables`] into canonical **PostMixer**
    /// [`ModalBodyTableExport`].
    ///
    /// - Converts `PreMixer` FDN radiation taps (`UnitaryFdnBank` order) once into canonical
    ///   **PostMixer** order via `apply_unitary_mixer(tbl.mixer_kind, ...)`.
    /// - Sets `fdn_lp_alpha = 1.0` because [`ChordophoneGpuBodyTables::from_modal_and_fdn`]
    ///   already folded `|H_lp(e^{j w_k dt})|` into `fgain`; forwarding raw `tbl.fdn_lp_alpha`
    ///   into an in-kernel 1-pole LP would erroneously apply `|H_lp|^2` twice.
    pub fn from_chordophone_tables(
        tbl: &ChordophoneGpuBodyTables,
        sample_rate_hz: f64,
        discretization: ModalDiscretization,
    ) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        if discretization == ModalDiscretization::ExactZoh {
            return Err("ExactZoh is not supported by the symmetric Cayley GPU kernel");
        }
        if tbl.upper_params_f32.len() != tbl.upper_modes * 7
            || tbl.fdn_lens.len() != tbl.fdn_channels
            || tbl.fdn_params_f32.len() != tbl.fdn_channels * 5
        {
            return Err("ChordophoneGpuBodyTables slice lengths mismatch declared counts");
        }
        let mut upper_dm1_f32 = Vec::with_capacity(tbl.upper_modes);
        for m in 0..tbl.upper_modes {
            let cs = f64::from(tbl.upper_params_f32[m * 7]);
            let sn = f64::from(tbl.upper_params_f32[m * 7 + 1]);
            let dm1 = if 1.0 + cs > 1e-12 {
                let a = sn / (1.0 + cs);
                let a2 = a * a;
                -2.0 * a2 / (1.0 + a2)
            } else {
                let r = cs.hypot(sn).max(1e-15);
                cs / r - 1.0
            };
            upper_dm1_f32.push(dm1 as f32);
        }

        let fc = tbl.fdn_channels;
        let mut fdn_params_f32 = tbl.fdn_params_f32.clone();
        if fc > 0 {
            if fc != tbl.mixer_kind.channels() {
                return Err("ChordophoneGpuBodyTables fdn_channels mismatches mixer_kind");
            }
            let mut rl = Vec::with_capacity(fc);
            let mut rr = Vec::with_capacity(fc);
            for ch in 0..fc {
                rl.push(f64::from(fdn_params_f32[ch * 5 + 3]));
                rr.push(f64::from(fdn_params_f32[ch * 5 + 4]));
            }
            apply_unitary_mixer(tbl.mixer_kind, &mut rl);
            apply_unitary_mixer(tbl.mixer_kind, &mut rr);
            for ch in 0..fc {
                fdn_params_f32[ch * 5 + 3] = rl[ch] as f32;
                fdn_params_f32[ch * 5 + 4] = rr[ch] as f32;
            }
        }

        let export = Self {
            sample_rate_hz,
            discretization,
            upper_modes: tbl.upper_modes,
            core_modes: 0,
            n_drive_ports: 2,
            fdn_channels: fc,
            fdn_mixer: tbl.mixer_kind,
            upper_params_f32: tbl.upper_params_f32.clone(),
            upper_dm1_f32,
            upper_bw_l_f32: Vec::new(),
            core_rad_f32: Vec::new(),
            fdn_lens: tbl.fdn_lens.clone(),
            fdn_params_f32,
            // Legacy ChordophoneGpuBodyTables already folded |H_lp| into fgain; keep LP bypassed.
            fdn_lp_alpha: 1.0_f32,
        };
        export.validate()?;
        Ok(export)
    }

    /// Attaches an optional 3rd longitudinal bridge-traction drive port (`bw_l`, `[upper_modes]`),
    /// upgrading `n_drive_ports` from `2` to `3`.
    pub fn with_longitudinal_drive(mut self, bw_l: &[f32]) -> Result<Self, &'static str> {
        if bw_l.len() != self.upper_modes {
            return Err("longitudinal drive slice length must equal upper_modes");
        }
        if !bw_l.iter().all(|v| v.is_finite()) {
            return Err("longitudinal drive slice contains non-finite values");
        }
        self.n_drive_ports = 3;
        self.upper_bw_l_f32 = bw_l.to_vec();
        Ok(self)
    }

    /// Returns the minimum power-of-two per-channel FDN delay stride required to hold all
    /// live-SR `fdn_lens` without overflowing GPU delay rings (`0` when `fdn_channels == 0`).
    pub fn required_fdn_stride(&self) -> u32 {
        if self.fdn_channels == 0 {
            return 0;
        }
        let default_stride = match self.fdn_mixer {
            FdnMixerKind::Fwht64 => 4096,
            FdnMixerKind::Fwht16 | FdnMixerKind::GivensDiffGfdn8 { .. } => 2048,
        };
        let max_len = self.fdn_lens.iter().copied().max().unwrap_or(1).max(1);
        max_len.next_power_of_two().max(default_stride)
    }

    /// Validates dimensions, finiteness, unit-circle rotations, and strict passivity invariants.
    pub fn validate(&self) -> Result<(), &'static str> {
        validate_sr(self.sample_rate_hz)?;
        if self.discretization == ModalDiscretization::ExactZoh {
            return Err("ModalBodyTableExport does not support ExactZoh");
        }
        if self.upper_modes == 0 {
            return Err("ModalBodyTableExport requires upper_modes > 0");
        }
        if self.n_drive_ports != 2 && self.n_drive_ports != 3 {
            return Err("ModalBodyTableExport n_drive_ports must be 2 or 3");
        }
        if self.upper_params_f32.len() != self.upper_modes * 7 {
            return Err("upper_params_f32 length must equal upper_modes * 7");
        }
        if self.upper_dm1_f32.len() != self.upper_modes {
            return Err("upper_dm1_f32 length must equal upper_modes");
        }
        let expected_bw_l = if self.n_drive_ports == 3 {
            self.upper_modes
        } else {
            0
        };
        if self.upper_bw_l_f32.len() != expected_bw_l {
            return Err("upper_bw_l_f32 length mismatches n_drive_ports");
        }
        if self.core_rad_f32.len() != self.core_modes * 4 {
            return Err("core_rad_f32 length must equal core_modes * 4");
        }
        if self.fdn_channels > 0 {
            if self.fdn_channels != self.fdn_mixer.channels() {
                return Err("fdn_channels must match fdn_mixer channel count");
            }
            if self.fdn_channels > self.upper_modes {
                return Err("fdn_channels cannot exceed upper_modes");
            }
        }
        if self.fdn_lens.len() != self.fdn_channels || self.fdn_params_f32.len() != self.fdn_channels * 5
        {
            return Err("FDN slice lengths must match fdn_channels");
        }
        if !self.fdn_lp_alpha.is_finite()
            || self.fdn_lp_alpha <= 0.0
            || self.fdn_lp_alpha > 1.0 + 1e-6
        {
            return Err("FDN scalar lp_alpha must be finite and in (0, 1]");
        }
        if !self
            .upper_params_f32
            .iter()
            .chain(&self.upper_dm1_f32)
            .chain(&self.upper_bw_l_f32)
            .chain(&self.core_rad_f32)
            .chain(&self.fdn_params_f32)
            .all(|v| v.is_finite())
        {
            return Err("ModalBodyTableExport contains non-finite values");
        }
        for m in 0..self.upper_modes {
            let base = m * 7;
            let cs = f64::from(self.upper_params_f32[base]);
            let sn = f64::from(self.upper_params_f32[base + 1]);
            let dc = f64::from(self.upper_params_f32[base + 2]);
            let dm1 = f64::from(self.upper_dm1_f32[m]);
            if (cs * cs + sn * sn - 1.0).abs() > 1e-4 {
                return Err("upper modal rotation (cs, sn) violates unit circle");
            }
            if ((1.0 + dm1) - cs).abs() > 1e-4 {
                return Err("upper_dm1_f32 inconsistent with cs");
            }
            if !(0.0..=1.0 + 1e-5).contains(&dc) {
                return Err("upper modal decay exceeds passive [0, 1] bound");
            }
        }
        for ch in 0..self.fdn_channels {
            if self.fdn_lens[ch] == 0 {
                return Err("FDN delay length must be >= 1");
            }
            let base = ch * 5;
            let fc = f64::from(self.fdn_params_f32[base]);
            let fs = f64::from(self.fdn_params_f32[base + 1]);
            let fg = f64::from(self.fdn_params_f32[base + 2]);
            if (fc * fc + fs * fs - 1.0).abs() > 1e-4 {
                return Err("FDN Givens port rotation violates unit circle");
            }
            if !(0.0..=1.0 + 1e-5).contains(&fg) {
                return Err("FDN passive feedback gain exceeds [0, 1] bound");
            }
        }
        Ok(())
    }
}

struct UpperTableBuilder {
    upper_params_f32: Vec<f32>,
    upper_dm1_f32: Vec<f32>,
    upper_bw_l_f32: Vec<f32>,
    has_long: bool,
    discretization: ModalDiscretization,
    dt: f64,
    nyquist_cap: f64,
}

impl UpperTableBuilder {
    fn new(
        upper_modes: usize,
        has_long: bool,
        discretization: ModalDiscretization,
        dt: f64,
        nyquist_cap: f64,
    ) -> Self {
        Self {
            upper_params_f32: Vec::with_capacity(upper_modes * 7),
            upper_dm1_f32: Vec::with_capacity(upper_modes),
            upper_bw_l_f32: Vec::with_capacity(if has_long { upper_modes } else { 0 }),
            has_long,
            discretization,
            dt,
            nyquist_cap,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_active(
        &mut self,
        f_hz: f64,
        sig: f64,
        bv: f64,
        bh: f64,
        bl: Option<f64>,
        rl: f64,
        rr: f64,
    ) {
        let f_clamped = f_hz.clamp(1.0, self.nyquist_cap);
        let (dm1, cs, sn, dc) =
            discretize_cayley_coeffs(self.discretization, f_clamped, sig, self.dt);
        self.upper_params_f32.push(cs as f32);
        self.upper_params_f32.push(sn as f32);
        self.upper_params_f32.push(dc as f32);
        self.upper_params_f32.push(bv as f32);
        self.upper_params_f32.push(bh as f32);
        self.upper_params_f32.push(rl as f32);
        self.upper_params_f32.push(rr as f32);
        self.upper_dm1_f32.push(dm1 as f32);
        if self.has_long {
            self.upper_bw_l_f32.push(bl.unwrap_or(0.0) as f32);
        }
    }

    fn push_silent(&mut self) {
        self.upper_params_f32
            .extend_from_slice(&[1.0, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0]);
        self.upper_dm1_f32.push(0.0);
        if self.has_long {
            self.upper_bw_l_f32.push(0.0);
        }
    }
}

#[inline]
fn validate_sr(sr: f64) -> Result<(), &'static str> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    Ok(())
}

#[inline]
fn validate_room_mix(room_mix: f64) -> Result<(), &'static str> {
    if !room_mix.is_finite() || !(0.0..=1.0).contains(&room_mix) {
        return Err("room_mix must be finite and inside [0.0, 1.0]");
    }
    Ok(())
}

/// Computes exact cancellation-free Cayley `(dm1, cs, sn, dc)` matching `ModalBank::discretize_mode`.
#[inline]
fn discretize_cayley_coeffs(
    discretization: ModalDiscretization,
    freq_hz: f64,
    sigma_s_inv: f64,
    dt: f64,
) -> (f64, f64, f64, f64) {
    let w0 = TAU * freq_hz;
    let sig = sigma_s_inv.max(0.0);
    let dc = (-sig * dt).exp().clamp(1e-6, 0.999_999);
    let a = match discretization {
        ModalDiscretization::PrewarpedCayley => (0.5 * w0 * dt).tan(),
        ModalDiscretization::RationalCayley | ModalDiscretization::ExactZoh => 0.5 * w0 * dt,
    };
    let a2 = a * a;
    let inv = 1.0 / (1.0 + a2);
    let dm1 = -2.0 * a2 * inv;
    (dm1, 1.0 + dm1, 2.0 * a * inv, dc)
}

/// Rescales reference FDN delay lengths to `sample_rate_hz`, preserving exact lengths at
/// `ref_sr` and snapping to nearest distinct odd primes (`gcd == 1` pairwise) at other SRs.
fn snap_distinct_odd_primes(raw_lens: &[u32], sample_rate_hz: f64, ref_sr: f64) -> Vec<u32> {
    if (sample_rate_hz - ref_sr).abs() <= 1e-6 {
        return raw_lens.iter().map(|&l| l.max(2)).collect();
    }
    let mut used = BTreeSet::new();
    let mut out = Vec::with_capacity(raw_lens.len());
    for &raw in raw_lens {
        let target = ((f64::from(raw.max(1)) / ref_sr) * sample_rate_hz)
            .round()
            .max(3.0) as u32;
        let mut chosen = 3_u32;
        for delta in 0_u32..100_000 {
            let hi = target.saturating_add(delta);
            if hi >= 3 && hi % 2 == 1 && is_prime_u32(hi) && used.insert(hi) {
                chosen = hi;
                break;
            }
            if delta > 0 && target >= delta + 3 {
                let lo = target - delta;
                if lo % 2 == 1 && is_prime_u32(lo) && used.insert(lo) {
                    chosen = lo;
                    break;
                }
            }
        }
        out.push(chosen);
    }
    out
}

#[inline]
#[allow(clippy::manual_is_multiple_of)]
fn is_prime_u32(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut d = 5_u32;
    while u64::from(d) * u64::from(d) <= u64::from(n) {
        if n % d == 0 || n % (d + 2) == 0 {
            return false;
        }
        d += 6;
    }
    true
}
