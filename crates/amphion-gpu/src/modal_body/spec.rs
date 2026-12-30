//! Configuration and coalesced SoA parameter tables for [`super::kernel`].
//!
//! # Design & Information Hiding
//! - **Hides**: Cancellation-free Cayley `dm1 = -2*a^2/(1+a^2) = -(sn^2)/(1+cs)` table
//!   representation (preserving full 24-bit mantissa down to sub-20 Hz in `f32` AND full
//!   53-bit precision in native `f64`), coalesced SoA planes, mixer channel defaults,
//!   and passivity validation (`dc <= 1`, `fgain <= 1`).
//! - **Contract**: Tables are stored in `f64` authority and materialized once into
//!   persistent `f32` or `f64` device tensors matching [`ModalBodyConfig::precision`].
//! - **Failure**: Validation returns `Err(&'static str)` before any GPU allocation.

use crate::GpuPrecision;
pub use amphion_core::phs::FdnMixerKind;
use amphion_core::instruments::ModalBodyTableExport;

/// Fixed GPU workgroup thread count (8 NVIDIA warps / 4 AMD wavefronts).
pub const MODAL_WORKGROUP_THREADS: u32 = 256;

/// Returns the compile-time `amphion_modal_body_fdn_kernel` discriminant for `kind`.
#[inline]
pub const fn fdn_mixer_kernel_id(kind: FdnMixerKind) -> u32 {
    match kind {
        FdnMixerKind::Fwht64 => 0,
        FdnMixerKind::Fwht16 => 1,
        FdnMixerKind::GivensDiffGfdn8 { .. } => 2,
    }
}

/// Returns the default power-of-two delay-line stride per FDN channel for `kind`.
#[inline]
pub const fn fdn_mixer_default_stride(kind: FdnMixerKind) -> u32 {
    match kind {
        FdnMixerKind::Fwht64 => 4096,
        FdnMixerKind::Fwht16 | FdnMixerKind::GivensDiffGfdn8 { .. } => 2048,
    }
}

/// Reconstructs an [`FdnMixerKind`] tag from its kernel discriminant `0..=2`.
///
/// Actual per-instance `GivensDiffGfdn8` coupling angles reside in `ModalBodyTables::fdn_params_soa`.
#[inline]
pub(crate) const fn fdn_mixer_from_kernel_id(id: u32) -> FdnMixerKind {
    match id {
        0 => FdnMixerKind::Fwht64,
        1 => FdnMixerKind::Fwht16,
        _ => FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 1.0,
            couple_sin: 0.0,
        },
    }
}

/// Compile-time and dispatch geometry configuration for `amphion_modal_body_fdn_kernel`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalBodyConfig {
    /// Number of persistent GPU-stepped upper/body modes (`0..=65536`).
    pub upper_modes: u32,
    /// Optional CPU-coupled core modes (`0` in primary `<= 3 KiB` port-only PCIe mode;
    /// `560` optional for legacy `233b249` GPU-side core radiation verification).
    pub core_modes: u32,
    /// Number of coupled FDN channels (`0`, `8`, `16`, or `64`).
    pub fdn_channels: u32,
    /// Delay-line stride per FDN channel (`4096` for 64-ch Piano, `2048` for 8/16-ch, `1` if off).
    pub fdn_stride: u32,
    /// Orthogonal FDN mixing matrix family.
    pub mixer_kind: FdnMixerKind,
    /// Audio frames stepped per kernel dispatch (`128` for RT VST3, `512` for offline render).
    pub frames: u32,
    /// Concurrent instrument instances (`1` standard, `14` = 57,344-mode stress).
    pub instances: u32,
    /// Lossless Hamiltonian audit flag (unit decay/FDN gain and muted external bridge drive).
    pub lossless: bool,
    /// Kernel floating-point precision (`F32` RT default, or native `F64` on CUDA / Vulkan SPIR-V).
    pub precision: GpuPrecision,
}

impl ModalBodyConfig {
    /// Port-only ConcertPiano config (`3,536 upper + 64-ch FWHT`, **`<= 3 KiB` PCIe/block!**).
    ///
    /// CPU sums the 560-mode Rayleigh core in `< 1 µs` and feeds it via `drive[f*4 + 2..4]`,
    /// cutting per-block PCIe traffic from `578 KiB` down to **`3 KiB`** (~190× reduction).
    #[inline]
    pub const fn concert_piano_port_only(frames: u32, instances: u32, lossless: bool) -> Self {
        Self {
            upper_modes: 3_536,
            core_modes: 0,
            fdn_channels: 64,
            fdn_stride: 4096,
            mixer_kind: FdnMixerKind::Fwht64,
            frames,
            instances,
            lossless,
            precision: GpuPrecision::F32,
        }
    }

    /// Full `233b249` ConcertPiano config (`3,536 upper + 560 core + 64-ch FWHT`) for bit-check.
    #[inline]
    pub const fn concert_piano(frames: u32, instances: u32, lossless: bool) -> Self {
        Self {
            upper_modes: 3_536,
            core_modes: 560,
            fdn_channels: 64,
            fdn_stride: 4096,
            mixer_kind: FdnMixerKind::Fwht64,
            frames,
            instances,
            lossless,
            precision: GpuPrecision::F32,
        }
    }

    /// General instrument body config (`256..4,096` modes + `8/16/64-ch` unitary FDN, port-only).
    #[inline]
    pub const fn general_body(
        upper_modes: u32,
        mixer_kind: FdnMixerKind,
        frames: u32,
        lossless: bool,
    ) -> Self {
        Self {
            upper_modes,
            core_modes: 0,
            fdn_channels: mixer_kind.channels() as u32,
            fdn_stride: fdn_mixer_default_stride(mixer_kind),
            mixer_kind,
            frames,
            instances: 1,
            lossless,
            precision: GpuPrecision::F32,
        }
    }

    /// Constructs a single-instance [`ModalBodyConfig`] directly from an authoritative
    /// live-SR PostMixer [`ModalBodyTableExport`], dynamically sizing `fdn_stride` for
    /// arbitrary sample rates (`44.1 / 48 / 96 / 192 kHz`).
    pub fn from_export(
        export: &ModalBodyTableExport,
        frames: u32,
        lossless: bool,
    ) -> Result<Self, &'static str> {
        export.validate()?;
        let mixer_kind = export.fdn_mixer;
        let fdn_channels = export.fdn_channels as u32;
        let fdn_stride = if fdn_channels > 0 {
            export.required_fdn_stride()
        } else {
            1
        };
        let cfg = Self {
            upper_modes: export.upper_modes as u32,
            core_modes: export.core_modes as u32,
            fdn_channels,
            fdn_stride,
            mixer_kind,
            frames,
            instances: 1,
            lossless,
            precision: GpuPrecision::F32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Computes the smallest power-of-two delay-line stride `>= max(fdn_lens)` and
    /// `>= fdn_mixer_default_stride(mixer)`, supporting 96/192 kHz Piano (`5,722`/`11,444`) and
    /// 48 kHz Snare/Timpani (`3,077`) without failing validation.
    #[inline]
    pub fn required_fdn_stride(mixer: FdnMixerKind, fdn_lens: &[u32]) -> u32 {
        let max_len = fdn_lens.iter().copied().max().unwrap_or(1).max(1);
        max_len
            .checked_next_power_of_two()
            .unwrap_or(max_len)
            .max(fdn_mixer_default_stride(mixer))
    }

    /// Returns a copy of this configuration with an explicit `fdn_stride`.
    #[inline]
    pub const fn with_fdn_stride(mut self, fdn_stride: u32) -> Self {
        self.fdn_stride = fdn_stride;
        self
    }

    /// Returns a copy of this configuration sized dynamically for `fdn_lens`.
    #[inline]
    pub fn with_fdn_lens(mut self, fdn_lens: &[u32]) -> Self {
        if self.fdn_channels > 0 {
            self.fdn_stride = Self::required_fdn_stride(self.mixer_kind, fdn_lens);
        }
        self
    }

    /// Returns a copy of this configuration targeting `precision` (`F32` or native `F64`).
    #[inline]
    pub const fn with_precision(mut self, precision: GpuPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Returns a copy of this configuration with `instances` concurrent slots.
    #[inline]
    pub const fn with_instances(mut self, instances: u32) -> Self {
        self.instances = instances;
        self
    }

    /// Returns a single-instance copy (`instances = 1`) of this configuration.
    #[inline]
    pub const fn single_instance(mut self) -> Self {
        self.instances = 1;
        self
    }

    /// Number of 256-thread GPU workgroups allocated per instrument instance.
    #[inline]
    pub const fn workgroups_per_instance(&self) -> u32 {
        (self.upper_modes + self.core_modes).div_ceil(MODAL_WORKGROUP_THREADS)
    }

    /// Total GPU workgroups across all instances.
    #[inline]
    pub const fn total_workgroups(&self) -> u32 {
        self.workgroups_per_instance() * self.instances
    }

    /// Validates configuration invariants before GPU buffer allocation or launch.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.upper_modes + self.core_modes == 0 {
            return Err("modal body requires at least one upper or core mode");
        }
        if self.frames == 0 || self.instances == 0 {
            return Err("frames and instances must be non-zero");
        }
        if self.fdn_channels > 0 {
            if self.fdn_channels != self.mixer_kind.channels() as u32 {
                return Err("fdn_channels must match mixer_kind channel count");
            }
            if self.fdn_channels > self.upper_modes {
                return Err("fdn_channels cannot exceed upper_modes");
            }
            if self.fdn_stride == 0 {
                return Err("fdn_stride must be non-zero when FDN is enabled");
            }
        }
        Ok(())
    }
}

/// Coalesced Structure-of-Arrays parameter tables (`f64` authority) for `amphion_modal_body_fdn_kernel`.
///
/// Plane 0 of `upper_params_soa` stores **cancellation-free `dm1 = cs - 1.0 = -2*a^2/(1+a^2)`**
/// so `q_rot = q0 + (dm1 * q0 + sn * p0)` retains full 24-bit `f32` precision even at 20 Hz!
///
/// Optional extensions remain 100% backward-compatible with existing 2-port tables:
/// - **3rd longitudinal drive port**: supply 8 contiguous planes `[dm1, sn, dc, bw_v, bw_h, rad_l,
///   rad_r, bw_l]` (`len == upper_modes * 8`) via [`Self::with_port3_weights`].
/// - **In-kernel passive 1-pole FDN LP filter**: append scalar `lp_alpha in (0, 1]` at index
///   `5 * fdn_channels + 2` (`len == fdn_channels * 5 + 3`) via [`Self::with_fdn_lp_alpha`].
#[derive(Clone, Debug)]
pub struct ModalBodyTables {
    /// 7 contiguous SoA planes `[7][upper_modes]`: `[dm1, sn, dc, bw_v, bw_h, rad_l, rad_r]`,
    /// or 8 planes `[8][upper_modes]` appending optional longitudinal port `bw_l`.
    pub upper_params_soa: Vec<f64>,
    /// 4 contiguous SoA planes `[4][core_modes]`: `[rad_lv, rad_ld, rad_rv, rad_rd]`.
    pub core_rad_soa: Vec<f64>,
    /// Prime delay-line lengths `[fdn_channels]`, each in `1..=fdn_stride`.
    pub fdn_lens: Vec<u32>,
    /// 5 contiguous SoA planes `[5][fdn_channels]` (`fcos, fsin, fgain, frad_l, frad_r`)
    /// plus 2 trailing scalars `[couple_cos, couple_sin]` for [`FdnMixerKind::GivensDiffGfdn8`],
    /// and optional 3rd trailing scalar `lp_alpha in (0, 1]` (`1.0` bypasses 1-pole FDN LP).
    pub fdn_params_soa: Vec<f64>,
}

impl ModalBodyTables {
    /// Upper SoA plane count for standard 2-port (`[fv, fh, core_l, core_r]`) bodies.
    pub const UPPER_PLANES_2PORT: usize = 7;
    /// Upper SoA plane count when the optional 3rd longitudinal drive port (`bw_l`) is active.
    pub const UPPER_PLANES_3PORT: usize = 8;
    /// Drive floats per frame in standard 2-port mode (`[fv, fh, core_l, core_r]`).
    pub const DRIVE_STRIDE_2PORT: usize = 4;
    /// Drive floats per frame when optional 3rd longitudinal port is enabled (`[fv, fh, core_l, core_r, fl]`).
    pub const DRIVE_STRIDE_3PORT: usize = 5;

    /// Computes exact cancellation-free `dm1 = -2a^2/(1+a^2)` and `sn = 2a/(1+a^2)` from `a`.
    #[inline]
    pub fn cayley_dm1_sin(a: f64) -> (f64, f64) {
        let a2 = a * a;
        let inv = 1.0 / (1.0 + a2);
        (-2.0 * a2 * inv, 2.0 * a * inv)
    }

    /// Returns true if these tables include the optional 3rd longitudinal drive port (`bw_l`).
    #[inline]
    pub fn has_port3(&self, upper_modes: usize) -> bool {
        upper_modes > 0 && self.upper_params_soa.len() == upper_modes * Self::UPPER_PLANES_3PORT
    }

    /// Returns per-frame drive stride (`4` for 2-port `[fv, fh, core_l, core_r]`, `5` for 3-port `[..., fl]`).
    #[inline]
    pub fn drive_stride(&self, upper_modes: usize) -> usize {
        if self.has_port3(upper_modes) {
            Self::DRIVE_STRIDE_3PORT
        } else {
            Self::DRIVE_STRIDE_2PORT
        }
    }

    /// Returns the passive 1-pole FDN LP coefficient `lp_alpha in (0, 1]` (`1.0` = LP bypassed).
    #[inline]
    pub fn fdn_lp_alpha(&self, fdn_channels: usize) -> f64 {
        if self.fdn_params_soa.len() == fdn_channels * 5 + 3 {
            self.fdn_params_soa[fdn_channels * 5 + 2]
        } else {
            1.0
        }
    }

    /// Appends or replaces the optional 3rd longitudinal bridge drive port plane `bw_l` (`len == upper_modes`).
    pub fn with_port3_weights(
        mut self,
        upper_modes: usize,
        bw_l: &[f64],
    ) -> Result<Self, &'static str> {
        if upper_modes == 0 || bw_l.len() != upper_modes {
            return Err("port-3 longitudinal weight slice length must equal upper_modes");
        }
        if !bw_l.iter().all(|v| v.is_finite()) {
            return Err("port-3 longitudinal weights contain non-finite values");
        }
        if self.upper_params_soa.len() == upper_modes * Self::UPPER_PLANES_2PORT {
            self.upper_params_soa.extend_from_slice(bw_l);
            Ok(self)
        } else if self.upper_params_soa.len() == upper_modes * Self::UPPER_PLANES_3PORT {
            let start = upper_modes * Self::UPPER_PLANES_2PORT;
            self.upper_params_soa[start..].copy_from_slice(bw_l);
            Ok(self)
        } else {
            Err("upper_params_soa length does not match 7 or 8 planes for upper_modes")
        }
    }

    /// Sets the passive 1-pole FDN HF absorption coefficient `lp_alpha in (0, 1]` (`1.0` bypasses LP).
    pub fn with_fdn_lp_alpha(
        mut self,
        fdn_channels: usize,
        lp_alpha: f64,
    ) -> Result<Self, &'static str> {
        if !lp_alpha.is_finite() || lp_alpha <= 0.0 || lp_alpha > 1.0 + 1e-6 {
            return Err("fdn_lp_alpha must be finite and within (0, 1]");
        }
        let clamped = lp_alpha.min(1.0);
        if self.fdn_params_soa.len() == fdn_channels * 5 + 2 {
            self.fdn_params_soa.push(clamped);
            Ok(self)
        } else if self.fdn_params_soa.len() == fdn_channels * 5 + 3 {
            self.fdn_params_soa[fdn_channels * 5 + 2] = clamped;
            Ok(self)
        } else {
            Err("fdn_params_soa length does not match fdn_channels * 5 + {2|3}")
        }
    }

    /// Constructs silent, strictly passive neutral tables matching `cfg` (used for empty bucket slots).
    pub fn neutral_for_config(cfg: &ModalBodyConfig, has_port3: bool) -> Result<Self, &'static str> {
        cfg.validate()?;
        let (um, cm, fc) = (
            cfg.upper_modes as usize,
            cfg.core_modes as usize,
            cfg.fdn_channels as usize,
        );
        let planes = if has_port3 && um > 0 {
            Self::UPPER_PLANES_3PORT
        } else {
            Self::UPPER_PLANES_2PORT
        };
        let mut upper_params_soa = vec![0.0_f64; um * planes];
        for m in 0..um {
            upper_params_soa[2 * um + m] = 0.99;
        }
        let core_rad_soa = vec![0.0_f64; cm * 4];
        let fdn_lens = vec![1_u32; fc];
        let mut fdn_params_soa = vec![0.0_f64; fc * 5 + 3];
        for ch in 0..fc {
            fdn_params_soa[ch] = 1.0; // cos(0) = 1
            fdn_params_soa[2 * fc + ch] = 0.99; // passive gain
        }
        fdn_params_soa[5 * fc] = 1.0; // couple_cos
        fdn_params_soa[5 * fc + 1] = 0.0; // couple_sin
        fdn_params_soa[5 * fc + 2] = 1.0; // lp_alpha bypass
        Ok(Self {
            upper_params_soa,
            core_rad_soa,
            fdn_lens,
            fdn_params_soa,
        })
    }

    /// Authoritative constructor converting a live-SR canonical **PostMixer**
    /// [`ModalBodyTableExport`] into coalesced cancellation-free GPU SoA [`ModalBodyTables`]
    /// and its matching [`ModalBodyConfig`].
    ///
    /// - Preserves full 24-bit low-frequency precision from `export.upper_dm1_f32` while
    ///   projecting `(dm1, sn)` onto exact `f64` SO(2) (`(1 + dm1)^2 + sn^2 == 1` to `~2e-16`
    ///   for native `f64` lossless audits).
    /// - Preserves optional 3rd longitudinal drive port (`upper_bw_l_f32`), optional `core_rad_f32`,
    ///   canonical **PostMixer** FDN radiation taps (zero redundant transform), dynamic
    ///   `fdn_stride`, `GivensDiffGfdn8` Householder parameters, and scalar `fdn_lp_alpha`.
    pub fn from_export(
        export: &ModalBodyTableExport,
        frames: u32,
        lossless: bool,
    ) -> Result<(ModalBodyConfig, Self), &'static str> {
        let cfg = ModalBodyConfig::from_export(export, frames, lossless)?;
        let (um, cm, fc) = (export.upper_modes, export.core_modes, export.fdn_channels);
        let has_port3 = export.n_drive_ports == 3;
        let planes = if has_port3 {
            Self::UPPER_PLANES_3PORT
        } else {
            Self::UPPER_PLANES_2PORT
        };

        let mut upper_params_soa = vec![0.0_f64; um * planes];
        for m in 0..um {
            let base = m * 7;
            let dm1_exp = f64::from(export.upper_dm1_f32[m]);
            let sn = f64::from(export.upper_params_f32[base + 1]);
            // Cancellation-free half-angle tangent `a = sn / (2 + dm1)` preserves full mantissa
            // at sub-20 Hz while guaranteeing exact f64 SO(2) unitarity (`<= 1 ULP` in f32).
            let two_plus_dm1 = 2.0 + dm1_exp;
            let (dm1, sn_exact) = if two_plus_dm1 > 1e-12 {
                Self::cayley_dm1_sin(sn / two_plus_dm1)
            } else {
                let cs = 1.0 + dm1_exp;
                let r = cs.hypot(sn).max(1e-15);
                (cs / r - 1.0, sn / r)
            };
            upper_params_soa[m] = dm1;
            upper_params_soa[um + m] = sn_exact;
            for plane in 2..7 {
                upper_params_soa[plane * um + m] = f64::from(export.upper_params_f32[base + plane]);
            }
            if has_port3 {
                upper_params_soa[7 * um + m] = f64::from(export.upper_bw_l_f32[m]);
            }
        }

        let mut core_rad_soa = vec![0.0_f64; cm * 4];
        for c in 0..cm {
            for plane in 0..4 {
                core_rad_soa[plane * cm + c] = f64::from(export.core_rad_f32[c * 4 + plane]);
            }
        }

        let (couple_cos, couple_sin) = match export.fdn_mixer {
            FdnMixerKind::Fwht64 | FdnMixerKind::Fwht16 => (1.0, 0.0),
            FdnMixerKind::GivensDiffGfdn8 {
                couple_cos,
                couple_sin,
            } => (couple_cos, couple_sin),
        };
        let mut fdn_params_soa = vec![0.0_f64; fc * 5 + 3];
        for ch in 0..fc {
            let base = ch * 5;
            let fcos = f64::from(export.fdn_params_f32[base]);
            let fsin = f64::from(export.fdn_params_f32[base + 1]);
            let inv_r = 1.0 / fcos.hypot(fsin).max(1e-15);
            fdn_params_soa[ch] = fcos * inv_r;
            fdn_params_soa[fc + ch] = fsin * inv_r;
            for plane in 2..5 {
                fdn_params_soa[plane * fc + ch] = f64::from(export.fdn_params_f32[base + plane]);
            }
        }
        fdn_params_soa[5 * fc] = couple_cos;
        fdn_params_soa[5 * fc + 1] = couple_sin;
        fdn_params_soa[5 * fc + 2] = f64::from(export.fdn_lp_alpha).clamp(1e-4, 1.0);

        let tables = Self {
            upper_params_soa,
            core_rad_soa,
            fdn_lens: export.fdn_lens.clone(),
            fdn_params_soa,
        };
        tables.validate(&cfg)?;
        Ok((cfg, tables))
    }

    /// Validates table dimensions, finiteness, and passivity bounds against `cfg`.
    pub fn validate(&self, cfg: &ModalBodyConfig) -> Result<(), &'static str> {
        cfg.validate()?;
        let (um, cm, fc) = (
            cfg.upper_modes as usize,
            cfg.core_modes as usize,
            cfg.fdn_channels as usize,
        );
        let upper_len_ok = self.upper_params_soa.len() == um * Self::UPPER_PLANES_2PORT
            || (um > 0 && self.upper_params_soa.len() == um * Self::UPPER_PLANES_3PORT);
        let fdn_len_ok = self.fdn_params_soa.len() == fc * 5 + 2
            || self.fdn_params_soa.len() == fc * 5 + 3;
        if !upper_len_ok
            || self.core_rad_soa.len() != cm * 4
            || self.fdn_lens.len() != fc
            || !fdn_len_ok
        {
            return Err("modal body table slice lengths mismatch config");
        }
        if !self
            .upper_params_soa
            .iter()
            .chain(&self.core_rad_soa)
            .chain(&self.fdn_params_soa)
            .all(|v| v.is_finite())
        {
            return Err("modal body tables contain non-finite values");
        }
        for m in 0..um {
            if !(0.0..=1.0 + 1e-6).contains(&self.upper_params_soa[2 * um + m]) {
                return Err("upper modal decay exceeds passive [0, 1] bound");
            }
        }
        for ch in 0..fc {
            if self.fdn_lens[ch] == 0 || self.fdn_lens[ch] > cfg.fdn_stride {
                return Err("fdn delay length out of [1, fdn_stride] range");
            }
            if !(0.0..=1.0 + 1e-6).contains(&self.fdn_params_soa[2 * fc + ch]) {
                return Err("fdn feedback gain exceeds passive [0, 1] bound");
            }
        }
        if self.fdn_params_soa.len() == fc * 5 + 3 {
            let lp_alpha = self.fdn_params_soa[5 * fc + 2];
            if lp_alpha <= 0.0 || lp_alpha > 1.0 + 1e-6 {
                return Err("fdn_lp_alpha out of passive (0, 1] bound");
            }
        }
        Ok(())
    }
}

/// Applies the symmetric orthogonal involution `U = U^T = U^{-1}` corresponding to `kind`
/// in place on `v` (`Fwht64`, `Fwht16`, or `GivensDiffGfdn8` 2-group Hadamard-Givens).
pub fn apply_unitary_mixer_f64(
    v: &mut [f64],
    kind: FdnMixerKind,
    couple_cos: f64,
    couple_sin: f64,
) {
    match kind {
        FdnMixerKind::Fwht64 | FdnMixerKind::Fwht16 => {
            let n = v.len();
            let mut h = 1usize;
            while h < n {
                let mut i = 0usize;
                while i < n {
                    for j in i..(i + h) {
                        let (a, b) = (v[j], v[j + h]);
                        v[j] = a + b;
                        v[j + h] = a - b;
                    }
                    i += h * 2;
                }
                h *= 2;
            }
            let scale = 1.0 / (n as f64).sqrt();
            for x in v.iter_mut() {
                *x *= scale;
            }
        }
        FdnMixerKind::GivensDiffGfdn8 { .. } => {
            let norm = couple_cos.hypot(couple_sin).max(1e-15);
            let ca = couple_cos / norm;
            let sa = couple_sin / norm;
            // Two full 4x4 normalized Hadamard blocks (H_4 / 2) coupled by symmetric
            // inter-group orthogonal reflection [[ca*I_4, sa*I_4], [sa*I_4, -ca*I_4]]
            // (Das, Schlecht & Välimäki, IEEE TASLP 2021). Matches phs::cavity_fdn exactly.
            let mut g0 = [v[0], v[1], v[2], v[3]];
            let mut g1 = [v[4], v[5], v[6], v[7]];
            for g in [&mut g0, &mut g1] {
                let (a0, a1, a2, a3) = (g[0], g[1], g[2], g[3]);
                let (b0, b1) = (a0 + a1, a0 - a1);
                let (b2, b3) = (a2 + a3, a2 - a3);
                g[0] = 0.5 * (b0 + b2);
                g[1] = 0.5 * (b1 + b3);
                g[2] = 0.5 * (b0 - b2);
                g[3] = 0.5 * (b1 - b3);
            }
            for i in 0..4 {
                v[i] = ca * g0[i] + sa * g1[i];
                v[4 + i] = sa * g0[i] - ca * g1[i];
            }
        }
    }
}
