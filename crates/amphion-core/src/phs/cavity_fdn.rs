//! Unitary orthogonal Feedback Delay Networks (`Fwht64`, `Fwht16`, `GivensDiffGfdn8`),
//! deep orthogonal modal-subspace FDN wave-port coupler ([`SubspaceFdnCoupler`]),
//! and lumped compressible Helmholtz soundhole/cavity ports.

use crate::math::simd;
use crate::phs::{
    DiracJunction, ModalBank, ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters,
};
use core::ops::Range;
use std::f64::consts::{FRAC_PI_4, TAU};

/// Maximum FDN channel count supported in stack scratch registers.
pub const MAX_FDN_CHANNELS: usize = 64;

/// Maximum number of distinct [`ModalBank`] instances coupled simultaneously by one
/// [`SubspaceFdnCoupler`] (stack-resident, zero allocation).
pub const MAX_SUBSPACE_BANKS: usize = 8;

type ModalPortCoupling<'a> = (
    &'a mut [f64],
    &'a [usize],
    Option<&'a [f64]>,
    Option<&'a [f64]>,
);

const IDENTITY_CHANNELS: [usize; MAX_FDN_CHANNELS] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
];

/// Unitary orthogonal mixer family for FDN cavity and room diffusion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FdnMixerKind {
    /// 64-channel Fast Walsh-Hadamard Transform (`||H_64||_2 == 1`).
    Fwht64,
    /// 16-channel Fast Walsh-Hadamard Transform (`||H_16||_2 == 1`).
    Fwht16,
    /// 8-channel 2-group Hadamard-Givens symmetric orthogonal involution
    /// (Das, Schlecht & Välimäki, *IEEE TASLP* 2021).
    GivensDiffGfdn8 {
        /// Cosine of planar inter-group coupling angle `alpha`.
        couple_cos: f64,
        /// Sine of planar inter-group coupling angle `alpha`.
        couple_sin: f64,
    },
}

impl FdnMixerKind {
    /// Returns the exact channel count for this unitary mixer.
    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            Self::Fwht64 => 64,
            Self::Fwht16 => 16,
            Self::GivensDiffGfdn8 { .. } => 8,
        }
    }
}

/// Pre-allocated unitary FDN supporting 2-way Givens wave-port coupling with a [`crate::phs::ModalBank`].
#[derive(Clone, Debug)]
pub struct UnitaryFdnBank {
    /// Number of delay channels (`8`, `16`, or `64`).
    pub channels: usize,
    /// Unitary orthogonal feedback mixer.
    pub mixer: FdnMixerKind,
    /// Contiguous delay line storage across all channels.
    pub buf: Box<[f64]>,
    /// Start offset of each channel inside `buf`.
    pub offsets: Box<[usize]>,
    /// Active delay length (samples) per channel.
    pub lens: Box<[usize]>,
    /// Circular read/write cursor per channel.
    pub ptrs: Box<[usize]>,
    /// 2-way Givens coupling `cos(phi_c)` per channel.
    pub cos_port: Box<[f64]>,
    /// 2-way Givens coupling `sin(phi_c)` per channel.
    pub sin_port: Box<[f64]>,
    /// Per-channel passive feedback gain in `(0, 1]` (`1.0` in `lossless_audit`).
    pub gain: Box<[f64]>,
    /// Optional 1-pole HF absorption state per channel.
    pub lp_state: Box<[f64]>,
    /// 1-pole LP coefficient in `(0, 1]` (`1.0` bypasses LP filter).
    pub lp_alpha: f64,
    /// Left stereo radiation tap weights.
    pub rad_l: Box<[f64]>,
    /// Right stereo radiation tap weights.
    pub rad_r: Box<[f64]>,
    /// Lossless Hamiltonian audit flag (forces `gain = 1.0`, bypasses LP absorption).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 primitive-path verification.
    pub steps_executed: u64,
    // Continuous specifications for sample-rate re-discretization in `prepare(sr)`.
    delay_seconds: Box<[f64]>,
    rt60_seconds: Box<[f64]>,
    lp_cutoff_hz: f64,
    capacity_per_ch: Box<[usize]>,
}

impl UnitaryFdnBank {
    /// Constructs a pre-allocated unitary FDN from continuous delay and RT60 times.
    ///
    /// Allocates delay lines sized for up to `max_sample_rate_hz` so later
    /// `prepare(sr)` calls remain strictly allocation-free.
    pub fn new(
        mixer: FdnMixerKind,
        delay_seconds: &[f64],
        rt60_seconds: &[f64],
        lp_cutoff_hz: f64,
        sample_rate_hz: f64,
        max_sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let channels = mixer.channels();
        if delay_seconds.len() != channels || rt60_seconds.len() != channels {
            return Err("FDN delay/RT60 arrays must match mixer channel count");
        }
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || !max_sample_rate_hz.is_finite()
            || max_sample_rate_hz < sample_rate_hz
        {
            return Err("invalid FDN sample rate bounds");
        }
        let mut offsets = vec![0_usize; channels];
        let mut capacity_per_ch = vec![0_usize; channels];
        let mut total = 0_usize;
        for ch in 0..channels {
            if !delay_seconds[ch].is_finite()
                || delay_seconds[ch] <= 0.0
                || !rt60_seconds[ch].is_finite()
                || rt60_seconds[ch] <= 0.0
            {
                return Err("FDN delays and RT60s must be finite and positive");
            }
            let cap = ((delay_seconds[ch] * max_sample_rate_hz).ceil() as usize).max(4);
            offsets[ch] = total;
            capacity_per_ch[ch] = cap;
            total += cap;
        }
        let mut rad_l = vec![0.0_f64; channels];
        let mut rad_r = vec![0.0_f64; channels];
        let norm = 1.0 / (channels as f64).sqrt();
        for ch in 0..channels {
            let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
            if ch % 2 == 0 {
                rad_l[ch] = norm * sign;
            } else {
                rad_r[ch] = norm * sign;
            }
        }
        let mut bank = Self {
            channels,
            mixer,
            buf: vec![0.0_f64; total].into_boxed_slice(),
            offsets: offsets.into_boxed_slice(),
            lens: vec![4_usize; channels].into_boxed_slice(),
            ptrs: vec![0_usize; channels].into_boxed_slice(),
            cos_port: vec![1.0_f64; channels].into_boxed_slice(),
            sin_port: vec![0.0_f64; channels].into_boxed_slice(),
            gain: vec![0.9_f64; channels].into_boxed_slice(),
            lp_state: vec![0.0_f64; channels].into_boxed_slice(),
            lp_alpha: 1.0,
            rad_l: rad_l.into_boxed_slice(),
            rad_r: rad_r.into_boxed_slice(),
            lossless_audit: false,
            steps_executed: 0,
            delay_seconds: delay_seconds.to_vec().into_boxed_slice(),
            rt60_seconds: rt60_seconds.to_vec().into_boxed_slice(),
            lp_cutoff_hz,
            capacity_per_ch: capacity_per_ch.into_boxed_slice(),
        };
        bank.prepare(sample_rate_hz)?;
        Ok(bank)
    }

    /// Configures 2-way Givens wave-port rotation angle `phi_rad` for channel `ch`.
    #[inline]
    pub fn set_port_angle(&mut self, ch: usize, phi_rad: f64) {
        if ch < self.channels {
            let (s, c) = phi_rad.sin_cos();
            self.cos_port[ch] = c;
            self.sin_port[ch] = s;
        }
    }

    /// Updates channel `ch` continuous `rt60_s` and recomputes passive feedback gain so
    /// subsequent `prepare(sr)` calls preserve the calibrated decay time.
    #[inline]
    pub fn set_rt60_seconds(&mut self, ch: usize, rt60_s: f64, sample_rate_hz: f64) {
        if ch < self.channels && rt60_s.is_finite() && rt60_s > 0.0 && sample_rate_hz > 0.0 {
            self.rt60_seconds[ch] = rt60_s;
            let tau = self.lens[ch] as f64 / sample_rate_hz;
            self.gain[ch] = (-6.907_755_278_982_137 * tau / rt60_s)
                .exp()
                .clamp(1e-6, 0.999_999_999);
        }
    }

    /// Updates all channels' continuous `rt60_s` uniformly and recomputes passive feedback gains.
    pub fn set_uniform_rt60_seconds(&mut self, rt60_s: f64, sample_rate_hz: f64) {
        if rt60_s.is_finite() && rt60_s > 0.0 && sample_rate_hz > 0.0 {
            for ch in 0..self.channels {
                self.set_rt60_seconds(ch, rt60_s, sample_rate_hz);
            }
        }
    }

    /// Updates continuous passive 1-pole HF absorption cutoff `lp_cutoff_hz` (`<= 0` bypasses LP)
    /// and recomputes `lp_alpha` so subsequent `prepare(sr)` calls preserve the cutoff.
    pub fn set_lp_cutoff_hz(&mut self, lp_cutoff_hz: f64, sample_rate_hz: f64) {
        if !lp_cutoff_hz.is_finite() || !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return;
        }
        self.lp_cutoff_hz = lp_cutoff_hz.max(0.0);
        self.lp_alpha = if self.lp_cutoff_hz <= 0.0 || self.lp_cutoff_hz >= 0.48 * sample_rate_hz {
            1.0
        } else {
            (1.0 - (-TAU * self.lp_cutoff_hz / sample_rate_hz).exp()).clamp(1e-4, 1.0)
        };
    }

    /// Returns Gate G9 runtime usage counters for this unitary FDN bank.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            fdn_steps: self.steps_executed,
            ..PrimitiveUsageCounters::default()
        }
    }

    /// Advances one free (unforced) unitary FDN sample and returns `(out_l, out_r)`.
    #[inline]
    pub fn step_free(&mut self) -> (f64, f64) {
        self.step_inner(None, None).0
    }

    /// Advances one free unitary FDN sample and returns `((out_l, out_r), dissipated_j)`.
    #[inline]
    pub fn step_free_with_dissipation(&mut self) -> ((f64, f64), f64) {
        self.step_inner(None, None)
    }

    /// Advances one sample with additive per-channel external drive `drive_in` (`len >= channels`).
    #[inline]
    pub fn step_with_drive(&mut self, drive_in: &[f64]) -> (f64, f64) {
        self.step_inner(Some(drive_in), None).0
    }

    /// Advances one driven sample and returns `((out_l, out_r), dissipated_j)`.
    #[inline]
    pub fn step_with_drive_and_dissipation(&mut self, drive_in: &[f64]) -> ((f64, f64), f64) {
        self.step_inner(Some(drive_in), None)
    }

    /// Advances one sample with exact 2-way Givens wave-port exchange against `modal_p`.
    ///
    /// For each channel `ch < coupled_modes.len()`, exchanges energy orthogonally between
    /// `modal_p[coupled_modes[ch]]` and FDN channel `ch` preserving `E_modal + E_fdn`.
    #[inline]
    pub fn step_coupled_modal(
        &mut self,
        modal_p: &mut [f64],
        coupled_modes: &[usize],
    ) -> (f64, f64) {
        self.step_inner(None, Some((modal_p, coupled_modes, None, None)))
            .0
    }

    /// Advances one coupled sample returning `((out_l, out_r), dissipated_j)` with exact
    /// Theorem-1 passive LP + attenuation gain dissipation accounting (never back-solved).
    #[inline]
    pub fn step_coupled_modal_with_dissipation(
        &mut self,
        modal_p: &mut [f64],
        coupled_modes: &[usize],
    ) -> ((f64, f64), f64) {
        self.step_inner(None, Some((modal_p, coupled_modes, None, None)))
    }

    /// Advances one coupled sample directly against a [`ModalBank`], automatically skipping
    /// Nyquist-culled modes (`omega_prewarped[m] <= 0.0`) and applying exact mass normalization
    /// for [`ModalDiscretization::ExactZoh`], returning `((out_l, out_r), dissipated_j)`.
    #[inline]
    pub fn step_coupled_modal_bank(
        &mut self,
        bank: &mut ModalBank,
        coupled_modes: &[usize],
    ) -> ((f64, f64), f64) {
        let zoh_inv_mass = (bank.discretization == ModalDiscretization::ExactZoh)
            .then_some(bank.inv_mass.as_ref());
        self.step_inner(
            None,
            Some((
                &mut bank.p,
                coupled_modes,
                Some(&bank.omega_prewarped),
                zoh_inv_mass,
            )),
        )
    }

    /// Advances one coupled sample exchanging directly with external normalized wave-port
    /// momenta `ports[0..n]` (`n <= channels`) via 2-way Givens rotations, returning
    /// `((out_l, out_r), dissipated_j)`.
    #[inline]
    pub fn step_wave_ports(&mut self, ports: &mut [f64]) -> ((f64, f64), f64) {
        let count = ports.len().min(self.channels);
        self.step_inner(
            None,
            Some((
                &mut ports[..count],
                &IDENTITY_CHANNELS[..count],
                None,
                None,
            )),
        )
    }

    fn step_inner(
        &mut self,
        drive_in: Option<&[f64]>,
        modal_coupling: Option<ModalPortCoupling<'_>>,
    ) -> ((f64, f64), f64) {
        const SUBNORMAL_FLUSH_THRESH: f64 = 1.0e-30;
        self.steps_executed += 1;
        let mut y = [0.0_f64; MAX_FDN_CHANNELS];
        let mut out_l = 0.0_f64;
        let mut out_r = 0.0_f64;
        let mut dissipated_j = 0.0_f64;
        let use_lp = !self.lossless_audit && self.lp_alpha >= 1e-12 && self.lp_alpha < 0.999_999;
        let lp_e_weight = if use_lp {
            0.5 * (1.0 - self.lp_alpha) / self.lp_alpha
        } else {
            0.0
        };
        for ch in 0..self.channels {
            let idx = self.offsets[ch] + self.ptrs[ch];
            let mut sample = self.buf[idx];
            if use_lp {
                let diff = sample - self.lp_state[ch];
                // Exact passive 1-pole scattering dissipation: 0.5 * (1 - alpha) * (x - y_prev)^2 >= 0.
                dissipated_j += 0.5 * (1.0 - self.lp_alpha) * diff * diff;
                let mut lp_next = self.lp_state[ch] + self.lp_alpha * diff;
                if lp_next != 0.0 && lp_next.abs() < SUBNORMAL_FLUSH_THRESH {
                    // Exact passive subnormal flush accounting stored 1-pole state energy.
                    dissipated_j += lp_e_weight * lp_next * lp_next;
                    lp_next = 0.0;
                }
                self.lp_state[ch] = lp_next;
                sample = lp_next;
            }
            y[ch] = sample;
            out_l += self.rad_l[ch] * sample;
            out_r += self.rad_r[ch] * sample;
        }
        apply_unitary_mixer(self.mixer, &mut y[..self.channels]);
        if let Some((modal_p, modes, active_omega, zoh_inv_mass)) = modal_coupling {
            let count = modes.len().min(self.channels);
            for (ch, &m) in modes[..count].iter().enumerate() {
                let active = m < modal_p.len()
                    && active_omega.is_none_or(|om| m < om.len() && om[m] > 0.0);
                if active {
                    if let Some(im) = zoh_inv_mass {
                        let s_inv = im[m].sqrt();
                        let (v_next, w_next) = DiracJunction::givens_2way(
                            self.cos_port[ch],
                            self.sin_port[ch],
                            modal_p[m] / s_inv,
                            y[ch],
                        );
                        modal_p[m] = v_next * s_inv;
                        y[ch] = w_next;
                    } else {
                        let (v_next, w_next) = DiracJunction::givens_2way(
                            self.cos_port[ch],
                            self.sin_port[ch],
                            modal_p[m],
                            y[ch],
                        );
                        modal_p[m] = v_next;
                        y[ch] = w_next;
                    }
                }
            }
        }
        for ch in 0..self.channels {
            let g = if self.lossless_audit {
                1.0
            } else {
                self.gain[ch]
            };
            if !self.lossless_audit {
                // Exact passive attenuation dissipation: 0.5 * (1 - g^2) * y^2 = 0.5*(1-g)*(1+g)*y^2 >= 0.
                dissipated_j += 0.5 * (1.0 - g) * (1.0 + g) * y[ch] * y[ch];
            }
            let ext = drive_in.map_or(0.0, |d| d.get(ch).copied().unwrap_or(0.0));
            let mut next_s = g * y[ch] + ext;
            if !self.lossless_audit
                && ext == 0.0
                && next_s != 0.0
                && next_s.abs() < SUBNORMAL_FLUSH_THRESH
            {
                // Exact passive subnormal flush avoiding x86-64 idle-track microcode stalls.
                dissipated_j += 0.5 * next_s * next_s;
                next_s = 0.0;
            }
            let idx = self.offsets[ch] + self.ptrs[ch];
            self.buf[idx] = next_s;
            self.ptrs[ch] = (self.ptrs[ch] + 1) % self.lens[ch];
        }
        ((out_l, out_r), dissipated_j)
    }
}

impl PassiveSubsystem for UnitaryFdnBank {
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        for ch in 0..self.channels {
            let len = ((self.delay_seconds[ch] * sample_rate_hz).round() as usize)
                .clamp(2, self.capacity_per_ch[ch]);
            self.lens[ch] = len;
            self.ptrs[ch] %= len;
            let tau = len as f64 / sample_rate_hz;
            self.gain[ch] = (-6.907_755_278_982_137 * tau / self.rt60_seconds[ch])
                .exp()
                .clamp(1e-6, 0.999_999_999);
        }
        self.lp_alpha = if self.lp_cutoff_hz <= 0.0 || self.lp_cutoff_hz >= 0.48 * sample_rate_hz {
            1.0
        } else {
            (1.0 - (-TAU * self.lp_cutoff_hz / sample_rate_hz).exp()).clamp(1e-4, 1.0)
        };
        Ok(())
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.ptrs.fill(0);
        self.lp_state.fill(0.0);
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
    }

    fn hamiltonian_energy_j(&self) -> f64 {
        let mut energy = 0.0_f64;
        for ch in 0..self.channels {
            let start = self.offsets[ch];
            let end = start + self.lens[ch];
            for &sample in &self.buf[start..end] {
                energy += 0.5 * sample * sample;
            }
        }
        if !self.lossless_audit && self.lp_alpha >= 1e-12 && self.lp_alpha < 0.999_999 {
            let lp_w = 0.5 * (1.0 - self.lp_alpha) / self.lp_alpha;
            for &lp in self.lp_state.iter() {
                energy += lp_w * lp * lp;
            }
        }
        energy
    }
}

/// Deep orthogonal modal-subspace FDN wave-port coupler with automatic Nyquist-cull
/// protection, per-channel impedance/radiation control, and true dry `room_mix == 0.0` decoupling.
///
/// # Information Hiding & Invariants
/// - **Hides**: Zero-mean projection over active mode support, per-bank 2-pass Modified Gram-Schmidt
///   orthonormalization (`||u_c||_2 == 1`, `u_c . u_{c'} == 0` for same-bank channels), automatic
///   allocation-free re-orthonormalization whenever any coupled [`ModalBank`]'s culled-mode mask
///   changes (`prepare(sr)` or `set_pitch_ratio`), sample-rate scaling of Givens port angles, and
///   exact per-step passive LP + attenuation gain dissipation accounting.
/// - **Contract**:
///   - Supports single-bank ([`Self::step_modal_bank`]) and multi-bank ([`Self::step_modal_banks`])
///     exchange with zero heap allocations during stepping.
///   - Supports per-channel base Givens angles (`set_channel_port_angle`, `set_port_angles`) and
///     per-channel radiation weights (`set_channel_radiation`, `set_radiation_weights`) so
///     multi-bank subsystems with disparate modal masses (e.g., heavy membranes + lightweight wire
///     coils) radiate balanced broadband energy into the FDN while remaining strictly unitary.
///   - At `room_mix == 0.0`, every channel's effective port coupling angle AND wet stereo output
///     vanish identically (`sin_port == 0`, `(wet_l, wet_r) == (0.0, 0.0)`), guaranteeing zero
///     FDN echo leakage back into coupled [`ModalBank`]s while passively decaying any residual
///     FDN energy with exact `dissipated_j` accounting.
/// - **Failure**: Constructors return `Err(&'static str)` on mismatched channel/bank counts,
///   non-finite parameters, or invalid sample rates; stepping methods are infallible and
///   allocation-free.
#[derive(Clone, Debug)]
pub struct SubspaceFdnCoupler {
    fdn: UnitaryFdnBank,
    channels: usize,
    max_modes: usize,
    num_banks: usize,
    channel_bank: [usize; MAX_FDN_CHANNELS],
    raw_basis: Box<[f64]>,
    active_basis: Box<[f64]>,
    // Pre-allocated contiguous packed CSR non-zero modal support (`0..sparse_offsets[channels]`),
    // avoiding 4 KiB/8 KiB power-of-two L1d cache-set aliasing across channels and repacking
    // allocation-free whenever any bank's Nyquist-cull mask changes.
    sparse_idx: Box<[u32]>,
    sparse_val: Box<[f64]>,
    sparse_offsets: [usize; MAX_FDN_CHANNELS + 1],
    // Contiguous SIMD active span `[start, end)` when `nnz * 2 >= end - start`, enabling
    // full-width AVX2/NEON `dot_f64` + `axpy_f64` on block-partitioned subspaces.
    dense_start: [usize; MAX_FDN_CHANNELS],
    dense_end: [usize; MAX_FDN_CHANNELS],
    channel_dense: [bool; MAX_FDN_CHANNELS],
    channel_active: [bool; MAX_FDN_CHANNELS],
    cached_mask_hashes: [u64; MAX_SUBSPACE_BANKS],
    cached_num_banks: usize,
    base_port_angles_rad: Box<[f64]>,
    room_mix: f64,
    wet_rad_scale: f64,
    sample_rate_hz: f64,
    enforce_zero_mean: bool,
}

impl SubspaceFdnCoupler {
    /// Builds a single-bank orthogonal modal-subspace FDN coupler from raw per-channel basis vectors.
    pub fn from_basis(
        fdn: UnitaryFdnBank,
        raw_basis: &[Vec<f64>],
        base_port_angle_rad: f64,
        wet_rad_scale: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let ch = fdn.channels;
        let banks = vec![0_usize; ch];
        let angles = vec![base_port_angle_rad; ch];
        Self::from_multi_bank_basis(fdn, &banks, raw_basis, &angles, wet_rad_scale, sample_rate_hz)
    }

    /// Builds a multi-bank orthogonal modal-subspace FDN coupler with per-channel bank tags
    /// and per-channel base Givens port angles `base_port_angles_rad` (`rad` at 48 kHz, `room_mix = 1`).
    pub fn from_multi_bank_basis(
        fdn: UnitaryFdnBank,
        channel_banks: &[usize],
        raw_basis: &[Vec<f64>],
        base_port_angles_rad: &[f64],
        wet_rad_scale: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let channels = fdn.channels;
        if channel_banks.len() != channels
            || raw_basis.len() != channels
            || base_port_angles_rad.len() != channels
        {
            return Err("SubspaceFdnCoupler channel_banks, raw_basis, and angles must match FDN channels");
        }
        if !wet_rad_scale.is_finite()
            || wet_rad_scale < 0.0
            || !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
        {
            return Err("SubspaceFdnCoupler requires finite non-negative wet_rad_scale and positive sr");
        }
        let mut max_bank = 0_usize;
        let mut ch_bank_arr = [0_usize; MAX_FDN_CHANNELS];
        for (c, &b) in channel_banks.iter().enumerate() {
            if b >= MAX_SUBSPACE_BANKS {
                return Err("SubspaceFdnCoupler bank index exceeds MAX_SUBSPACE_BANKS");
            }
            ch_bank_arr[c] = b;
            max_bank = max_bank.max(b);
        }
        let max_modes = raw_basis.iter().map(Vec::len).max().unwrap_or(0);
        if max_modes == 0 || max_modes > u32::MAX as usize {
            return Err("SubspaceFdnCoupler requires 1..=u32::MAX modal dimensions");
        }
        let mut flat_raw = vec![0.0_f64; channels * max_modes].into_boxed_slice();
        for (c, vec_c) in raw_basis.iter().enumerate() {
            for (k, &v) in vec_c.iter().enumerate() {
                if !v.is_finite() {
                    return Err("SubspaceFdnCoupler basis contains non-finite value");
                }
                flat_raw[c * max_modes + k] = v;
            }
        }
        let mut angles = vec![0.0_f64; channels].into_boxed_slice();
        for (c, &a) in base_port_angles_rad.iter().enumerate() {
            if !a.is_finite() || a < 0.0 {
                return Err("SubspaceFdnCoupler port angles must be finite and >= 0");
            }
            angles[c] = a.clamp(0.0, FRAC_PI_4);
        }
        let mut coupler = Self {
            fdn,
            channels,
            max_modes,
            num_banks: max_bank + 1,
            channel_bank: ch_bank_arr,
            raw_basis: flat_raw,
            active_basis: vec![0.0_f64; channels * max_modes].into_boxed_slice(),
            sparse_idx: vec![0_u32; channels * max_modes].into_boxed_slice(),
            sparse_val: vec![0.0_f64; channels * max_modes].into_boxed_slice(),
            sparse_offsets: [0_usize; MAX_FDN_CHANNELS + 1],
            dense_start: [0_usize; MAX_FDN_CHANNELS],
            dense_end: [0_usize; MAX_FDN_CHANNELS],
            channel_dense: [false; MAX_FDN_CHANNELS],
            channel_active: [false; MAX_FDN_CHANNELS],
            cached_mask_hashes: [u64::MAX; MAX_SUBSPACE_BANKS],
            cached_num_banks: 0,
            base_port_angles_rad: angles,
            room_mix: 1.0,
            wet_rad_scale,
            sample_rate_hz,
            enforce_zero_mean: true,
        };
        // Initialize active basis assuming all modes active across every bank until first bank sync.
        let all_active = vec![1.0_f64; max_modes];
        let init_slices = [&all_active[..]; MAX_SUBSPACE_BANKS];
        coupler.reorthonormalize_with_slices(&init_slices[..coupler.num_banks]);
        Ok(coupler)
    }

    /// Constructs a broadband strided zero-mean orthonormal partition across `mode_range`
    /// (`k % channels == ch` with alternating signs), ensuring every FDN channel spans the
    /// full spectrum and stays active under high-frequency Nyquist culling.
    pub fn partitioned_zero_mean(
        fdn: UnitaryFdnBank,
        mode_range: Range<usize>,
        padded_len: usize,
        base_port_angle_rad: f64,
        wet_rad_scale: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let channels = fdn.channels;
        let len = padded_len.max(mode_range.end);
        if len == 0 {
            return Err("SubspaceFdnCoupler partitioned_zero_mean requires non-empty padded_len");
        }
        let mut basis = vec![vec![0.0_f64; len]; channels];
        let mut counts = vec![0_usize; channels];
        for (offset, k) in mode_range.enumerate() {
            if k < len {
                let ch = offset % channels;
                let sgn = if counts[ch] % 2 == 0 { 1.0 } else { -1.0 };
                basis[ch][k] = sgn;
                counts[ch] += 1;
            }
        }
        Self::from_basis(fdn, &basis, base_port_angle_rad, wet_rad_scale, sample_rate_hz)
    }

    /// Sets live room mix (`0.0` = true dry decoupling with zero port angle and zero wet output).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        if room_mix.is_finite() {
            let clamped = room_mix.clamp(0.0, 2.0);
            if clamped <= 1e-6 && self.room_mix > 1e-6 {
                self.fdn.reset();
            }
            self.room_mix = clamped;
            self.apply_effective_port_angles();
        }
    }

    /// Returns current `room_mix`.
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.room_mix
    }

    /// Updates uniform base Givens port coupling angle (`rad` at 48 kHz, `room_mix = 1.0`).
    pub fn set_uniform_port_angle(&mut self, angle_rad: f64) {
        if angle_rad.is_finite() && angle_rad >= 0.0 {
            let clamped = angle_rad.clamp(0.0, FRAC_PI_4);
            self.base_port_angles_rad.fill(clamped);
            self.apply_effective_port_angles();
        }
    }

    /// Updates channel `ch` base Givens port coupling angle (`rad` at 48 kHz, `room_mix = 1.0`).
    #[inline]
    pub fn set_channel_port_angle(&mut self, ch: usize, angle_rad: f64) {
        if ch < self.channels && angle_rad.is_finite() && angle_rad >= 0.0 {
            self.base_port_angles_rad[ch] = angle_rad.clamp(0.0, FRAC_PI_4);
            self.apply_effective_port_angles();
        }
    }

    /// Updates all channels' base Givens port coupling angles (`len >= channels`).
    pub fn set_port_angles(&mut self, angles_rad: &[f64]) {
        for (ch, &a) in angles_rad.iter().take(self.channels).enumerate() {
            if a.is_finite() && a >= 0.0 {
                self.base_port_angles_rad[ch] = a.clamp(0.0, FRAC_PI_4);
            }
        }
        self.apply_effective_port_angles();
    }

    /// Sets per-channel impedance-matched stereo radiation tap weights `(rad_l, rad_r)`.
    #[inline]
    pub fn set_channel_radiation(&mut self, ch: usize, rad_l: f64, rad_r: f64) {
        if ch < self.channels && rad_l.is_finite() && rad_r.is_finite() {
            self.fdn.rad_l[ch] = rad_l;
            self.fdn.rad_r[ch] = rad_r;
        }
    }

    /// Sets all channels' stereo radiation tap weights (`len >= channels`).
    pub fn set_radiation_weights(&mut self, rad_l: &[f64], rad_r: &[f64]) {
        let n = self.channels.min(rad_l.len()).min(rad_r.len());
        for ch in 0..n {
            if rad_l[ch].is_finite() && rad_r[ch].is_finite() {
                self.fdn.rad_l[ch] = rad_l[ch];
                self.fdn.rad_r[ch] = rad_r[ch];
            }
        }
    }

    /// Sets overall wet acoustic radiation scaling factor (`>= 0`).
    #[inline]
    pub fn set_wet_rad_scale(&mut self, wet_rad_scale: f64) {
        if wet_rad_scale.is_finite() && wet_rad_scale >= 0.0 {
            self.wet_rad_scale = wet_rad_scale;
        }
    }

    /// Updates uniform continuous RT60 decay time (seconds) across all FDN channels.
    pub fn set_rt60_seconds(&mut self, rt60_s: f64) {
        self.fdn.set_uniform_rt60_seconds(rt60_s, self.sample_rate_hz);
    }

    /// Updates channel `ch` continuous RT60 decay time (seconds).
    #[inline]
    pub fn set_channel_rt60_seconds(&mut self, ch: usize, rt60_s: f64) {
        self.fdn.set_rt60_seconds(ch, rt60_s, self.sample_rate_hz);
    }

    /// Updates passive 1-pole HF absorption cutoff frequency (Hz; `<= 0` bypasses LP).
    pub fn set_lp_cutoff_hz(&mut self, lp_cutoff_hz: f64) {
        self.fdn.set_lp_cutoff_hz(lp_cutoff_hz, self.sample_rate_hz);
    }

    /// Borrows the underlying [`UnitaryFdnBank`] (e.g. for GPU table export or inspection).
    #[inline]
    pub fn fdn(&self) -> &UnitaryFdnBank {
        &self.fdn
    }

    /// Returns the live active orthonormal basis vector `u_c` for channel `ch`.
    #[inline]
    pub fn channel_basis(&self, ch: usize) -> &[f64] {
        let base = ch.min(self.channels.saturating_sub(1)) * self.max_modes;
        &self.active_basis[base..base + self.max_modes]
    }

    /// Returns `true` iff channel `ch` currently has a non-degenerate unit-norm active subspace.
    #[inline]
    pub fn is_channel_active(&self, ch: usize) -> bool {
        ch < self.channels && self.channel_active[ch]
    }

    /// Returns number of currently active (non-culled) FDN subspace channels.
    pub fn active_channel_count(&self) -> usize {
        self.channel_active[..self.channels]
            .iter()
            .filter(|&&a| a)
            .count()
    }

    /// Returns Gate G9 runtime usage counters for the owned FDN.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.fdn.usage_counters()
    }

    /// Pre-synchronizes orthonormal active subspaces and packed CSR tables against `banks`
    /// on the cold path (`prepare`, parameter/pitch updates) so steady-state `step_modal_banks`
    /// never triggers MGS on the audio thread. Allocation-free.
    pub fn sync_banks(&mut self, banks: &[&ModalBank]) {
        let nb = banks.len().min(MAX_SUBSPACE_BANKS);
        let mut needs_sync = nb != self.cached_num_banks;
        if !needs_sync {
            for b in 0..nb {
                if banks[b].active_mask_hash() != self.cached_mask_hashes[b] {
                    needs_sync = true;
                    break;
                }
            }
        }
        if !needs_sync {
            return;
        }
        let mut omega_slices: [&[f64]; MAX_SUBSPACE_BANKS] = [&[]; MAX_SUBSPACE_BANKS];
        for b in 0..nb {
            omega_slices[b] = &banks[b].omega_prewarped;
            self.cached_mask_hashes[b] = banks[b].active_mask_hash();
        }
        for slot in self.cached_mask_hashes.iter_mut().skip(nb) {
            *slot = u64::MAX;
        }
        self.cached_num_banks = nb;
        self.reorthonormalize_with_slices(&omega_slices[..nb]);
    }

    /// Advances one single-bank subspace-coupled FDN sample and returns `((wet_l, wet_r), dissipated_j)`.
    ///
    /// Automatically re-masks and re-orthonormalizes against `bank.omega_prewarped` whenever
    /// Nyquist culling changes, with zero heap allocation.
    #[inline]
    pub fn step_modal_bank(&mut self, bank: &mut ModalBank) -> ((f64, f64), f64) {
        self.step_modal_banks(&mut [bank])
    }

    /// Advances one multi-bank subspace-coupled FDN sample and returns `((wet_l, wet_r), dissipated_j)`.
    pub fn step_modal_banks(&mut self, banks: &mut [&mut ModalBank]) -> ((f64, f64), f64) {
        let nb = banks.len().min(MAX_SUBSPACE_BANKS);
        let mut needs_sync = nb != self.cached_num_banks;
        if !needs_sync {
            for b in 0..nb {
                if banks[b].active_mask_hash() != self.cached_mask_hashes[b] {
                    needs_sync = true;
                    break;
                }
            }
        }
        if needs_sync {
            let mut omega_slices: [&[f64]; MAX_SUBSPACE_BANKS] = [&[]; MAX_SUBSPACE_BANKS];
            for b in 0..nb {
                omega_slices[b] = &banks[b].omega_prewarped;
                self.cached_mask_hashes[b] = banks[b].active_mask_hash();
            }
            for slot in self.cached_mask_hashes.iter_mut().skip(nb) {
                *slot = u64::MAX;
            }
            self.cached_num_banks = nb;
            self.reorthonormalize_with_slices(&omega_slices[..nb]);
        }

        // True dry decoupling: zero port exchange, zero wet output, skipped FDN compute.
        if self.room_mix <= 1e-6 {
            return ((0.0, 0.0), 0.0);
        }

        let mut port_p = [0.0_f64; MAX_FDN_CHANNELS];
        for ch in 0..self.channels {
            if !self.channel_active[ch] {
                continue;
            }
            let b = self.channel_bank[ch];
            if b >= nb {
                continue;
            }
            let sp0 = self.sparse_offsets[ch];
            let sp1 = self.sparse_offsets[ch + 1];
            if sp0 >= sp1 {
                continue;
            }
            let n = self.max_modes.min(banks[b].padded_len);
            if banks[b].discretization == ModalDiscretization::ExactZoh {
                let p = &banks[b].p;
                let inv_m = &banks[b].inv_mass;
                let p_lim = p.len().min(inv_m.len());
                let idxs = &self.sparse_idx[sp0..sp1];
                let vals = &self.sparse_val[sp0..sp1];
                let mut acc = 0.0_f64;
                for (&idx, &uk) in idxs.iter().zip(vals.iter()) {
                    let k = idx as usize;
                    if k < p_lim {
                        acc += uk * (p[k] / inv_m[k].sqrt());
                    }
                }
                port_p[ch] = acc;
            } else if self.channel_dense[ch] {
                let base = ch * self.max_modes;
                let s0 = self.dense_start[ch].min(n);
                let s1 = self.dense_end[ch].min(n);
                let u_c = &self.active_basis[base + s0..base + s1];
                port_p[ch] = simd::dot_f64(banks[b].simd_level(), u_c, &banks[b].p[s0..s1]);
            } else {
                let p = &banks[b].p;
                let idxs = &self.sparse_idx[sp0..sp1];
                let vals = &self.sparse_val[sp0..sp1];
                let mut acc = 0.0_f64;
                for (&idx, &uk) in idxs.iter().zip(vals.iter()) {
                    let k = idx as usize;
                    if k < p.len() {
                        acc += uk * p[k];
                    }
                }
                port_p[ch] = acc;
            }
        }
        let port_p_old = port_p;

        let ((raw_l, raw_r), diss) = self.fdn.step_wave_ports(&mut port_p[..self.channels]);

        for ch in 0..self.channels {
            if !self.channel_active[ch] {
                continue;
            }
            let b = self.channel_bank[ch];
            if b >= nb {
                continue;
            }
            let dv = port_p[ch] - port_p_old[ch];
            if dv == 0.0 {
                continue;
            }
            let sp0 = self.sparse_offsets[ch];
            let sp1 = self.sparse_offsets[ch + 1];
            if sp0 >= sp1 {
                continue;
            }
            let n = self.max_modes.min(banks[b].padded_len);
            if banks[b].discretization == ModalDiscretization::ExactZoh {
                let p_lim = banks[b].p.len().min(banks[b].inv_mass.len());
                let idxs = &self.sparse_idx[sp0..sp1];
                let vals = &self.sparse_val[sp0..sp1];
                for (&idx, &uk) in idxs.iter().zip(vals.iter()) {
                    let k = idx as usize;
                    if k < p_lim {
                        banks[b].p[k] += dv * uk * banks[b].inv_mass[k].sqrt();
                    }
                }
            } else if self.channel_dense[ch] {
                let base = ch * self.max_modes;
                let level = banks[b].simd_level();
                let s0 = self.dense_start[ch].min(n);
                let s1 = self.dense_end[ch].min(n);
                let u_c = &self.active_basis[base + s0..base + s1];
                simd::axpy_f64(level, dv, u_c, &mut banks[b].p[s0..s1]);
            } else {
                let p = &mut banks[b].p;
                let idxs = &self.sparse_idx[sp0..sp1];
                let vals = &self.sparse_val[sp0..sp1];
                for (&idx, &uk) in idxs.iter().zip(vals.iter()) {
                    let k = idx as usize;
                    if k < p.len() {
                        p[k] += dv * uk;
                    }
                }
            }
        }

        let wet_scale = self.wet_rad_scale * self.room_mix;
        ((raw_l * wet_scale, raw_r * wet_scale), diss)
    }

    fn reorthonormalize_with_slices(&mut self, omega_by_bank: &[&[f64]]) {
        let m_stride = self.max_modes;
        let mut cursor = 0_usize;
        self.sparse_offsets.fill(0);
        for ch in 0..self.channels {
            self.sparse_offsets[ch] = cursor;
            let b = self.channel_bank[ch];
            let base = ch * m_stride;
            self.active_basis[base..base + m_stride].fill(0.0);
            self.dense_start[ch] = 0;
            self.dense_end[ch] = 0;
            self.channel_dense[ch] = false;
            if b >= omega_by_bank.len() {
                self.channel_active[ch] = false;
                continue;
            }
            let omega = omega_by_bank[b];
            let n = m_stride.min(omega.len());
            let mut support_cnt = 0_usize;
            let mut sum_val = 0.0_f64;
            let mut raw_norm2 = 0.0_f64;
            let mut cur_lo = usize::MAX;
            let mut cur_hi = 0_usize;
            for k in 0..n {
                if omega[k] > 0.0 {
                    let v = self.raw_basis[base + k];
                    if v != 0.0 {
                        self.active_basis[base + k] = v;
                        support_cnt += 1;
                        sum_val += v;
                        raw_norm2 += v * v;
                        if cur_lo == usize::MAX {
                            cur_lo = k;
                        }
                        cur_hi = k + 1;
                    }
                }
            }
            if support_cnt == 0 || raw_norm2 <= 1e-300 {
                self.channel_active[ch] = false;
                continue;
            }
            let mut pre_norm2 = raw_norm2;
            if self.enforce_zero_mean && support_cnt >= 2 {
                let mean = sum_val / support_cnt as f64;
                let mut resid_norm2 = 0.0_f64;
                for k in cur_lo..cur_hi {
                    if omega[k] > 0.0 && self.raw_basis[base + k] != 0.0 {
                        let d = self.active_basis[base + k] - mean;
                        resid_norm2 += d * d;
                    }
                }
                if resid_norm2 > 1e-20 * raw_norm2 {
                    for k in cur_lo..cur_hi {
                        if omega[k] > 0.0 && self.raw_basis[base + k] != 0.0 {
                            self.active_basis[base + k] -= mean;
                        }
                    }
                    pre_norm2 = resid_norm2;
                }
            }
            // Pre-normalize to unit length so MGS rank rejection is strictly scale-invariant.
            let inv_pre = 1.0 / pre_norm2.sqrt();
            for k in cur_lo..cur_hi {
                self.active_basis[base + k] *= inv_pre;
            }
            // Support-bounded 2-pass Modified Gram-Schmidt against overlapping earlier active
            // channels on the same bank (disjoint partitions skip MGS in O(1)).
            for _ in 0..2 {
                for prev in 0..ch {
                    if self.channel_bank[prev] != b || !self.channel_active[prev] {
                        continue;
                    }
                    let p_lo = self.dense_start[prev];
                    let p_hi = self.dense_end[prev];
                    let ov_lo = cur_lo.max(p_lo);
                    let ov_hi = cur_hi.min(p_hi);
                    if ov_lo >= ov_hi {
                        continue;
                    }
                    let pbase = prev * m_stride;
                    let mut dot = 0.0_f64;
                    for k in ov_lo..ov_hi {
                        dot += self.active_basis[pbase + k] * self.active_basis[base + k];
                    }
                    if dot != 0.0 {
                        for k in p_lo..p_hi {
                            self.active_basis[base + k] -= dot * self.active_basis[pbase + k];
                        }
                        cur_lo = cur_lo.min(p_lo);
                        cur_hi = cur_hi.max(p_hi);
                    }
                }
            }
            let mut norm2 = 0.0_f64;
            for k in cur_lo..cur_hi {
                let v = self.active_basis[base + k];
                norm2 += v * v;
            }
            // Reject linearly dependent vectors whose relative orthogonal residual is <= 1e-6.
            if norm2 > 1e-12 {
                let inv_n = 1.0 / norm2.sqrt();
                let sp_start = cursor;
                let mut min_k = usize::MAX;
                let mut max_k = 0_usize;
                for k in cur_lo..cur_hi {
                    let v = self.active_basis[base + k] * inv_n;
                    self.active_basis[base + k] = v;
                    if v != 0.0 {
                        self.sparse_idx[cursor] = k as u32;
                        self.sparse_val[cursor] = v;
                        cursor += 1;
                        if min_k == usize::MAX {
                            min_k = k;
                        }
                        max_k = k;
                    }
                }
                let nnz = cursor - sp_start;
                if nnz > 0 {
                    let span = max_k + 1 - min_k;
                    self.dense_start[ch] = min_k;
                    self.dense_end[ch] = max_k + 1;
                    self.channel_dense[ch] = nnz * 2 >= span;
                    self.channel_active[ch] = true;
                } else {
                    self.dense_start[ch] = 0;
                    self.dense_end[ch] = 0;
                    self.channel_dense[ch] = false;
                    self.channel_active[ch] = false;
                }
            } else {
                self.active_basis[base + cur_lo..base + cur_hi].fill(0.0);
                self.dense_start[ch] = 0;
                self.dense_end[ch] = 0;
                self.channel_dense[ch] = false;
                self.channel_active[ch] = false;
            }
        }
        self.sparse_offsets[self.channels] = cursor;
        self.apply_effective_port_angles();
    }

    fn apply_effective_port_angles(&mut self) {
        let sr_scale = (48_000.0 / self.sample_rate_hz).sqrt();
        let dry = self.room_mix <= 1e-6;
        let mix_scale = self.room_mix.clamp(0.0, 1.5);
        for ch in 0..self.channels {
            let phi = if dry || !self.channel_active[ch] {
                0.0
            } else {
                (self.base_port_angles_rad[ch] * mix_scale * sr_scale).clamp(0.0, FRAC_PI_4)
            };
            self.fdn.set_port_angle(ch, phi);
        }
    }
}

impl PassiveSubsystem for SubspaceFdnCoupler {
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.fdn.prepare(sample_rate_hz)?;
        self.cached_mask_hashes.fill(u64::MAX);
        self.cached_num_banks = 0;
        self.apply_effective_port_angles();
        Ok(())
    }

    fn reset(&mut self) {
        self.fdn.reset();
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.fdn.set_lossless_audit(enabled);
    }

    fn hamiltonian_energy_j(&self) -> f64 {
        self.fdn.hamiltonian_energy_j()
    }
}

/// Applies the exact orthogonal mixer in place (`||M y||_2 == ||y||_2`).
pub fn apply_unitary_mixer(mixer: FdnMixerKind, y: &mut [f64]) {
    match mixer {
        FdnMixerKind::Fwht64 => fwht_ortho(y, 64, 0.125),
        FdnMixerKind::Fwht16 => fwht_ortho(y, 16, 0.25),
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos,
            couple_sin,
        } => {
            let norm = couple_cos.hypot(couple_sin).max(1e-15);
            let ca = couple_cos / norm;
            let sa = couple_sin / norm;
            // Two full 4x4 normalized Hadamard blocks (H_4 / 2) coupled by symmetric
            // inter-group orthogonal reflection [[ca*I_4, sa*I_4], [sa*I_4, -ca*I_4]]
            // (Das, Schlecht & Välimäki, IEEE TASLP 2021). Eliminates the unmixed 6D
            // subspace of the former rank-1 Householder reflector while preserving
            // exact symmetric involution M = M^T = M^-1 (||M^T M - I|| < 1e-14).
            let mut g0 = [y[0], y[1], y[2], y[3]];
            let mut g1 = [y[4], y[5], y[6], y[7]];
            fwht_ortho(&mut g0, 4, 0.5);
            fwht_ortho(&mut g1, 4, 0.5);
            for i in 0..4 {
                y[i] = ca * g0[i] + sa * g1[i];
                y[4 + i] = sa * g0[i] - ca * g1[i];
            }
        }
    }
}

#[inline]
fn fwht_ortho(v: &mut [f64], n: usize, scale: f64) {
    let mut h = 1_usize;
    while h < n {
        let mut i = 0_usize;
        while i < n {
            for j in i..(i + h) {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    for x in &mut v[..n] {
        *x *= scale;
    }
}

/// Exact rank-1 pneumatic Helmholtz soundhole/cavity oscillator (Christensen-Vistisen / Brauchler).
///
/// Couples to top/back plate modal banks via [`DiracJunction::step_pneumatic_cavity_port`],
/// storing kinetic energy `p_h^2 / (2 * mass_h)` and coupled pneumatic compression energy
/// `0.5 * k_air * (q_h - plate_volume_disp)^2`.
#[derive(Clone, Copy, Debug)]
pub struct HelmholtzCavityPort {
    /// Soundhole air volume displacement `q_h` (`m^3`).
    pub q_h: f64,
    /// Soundhole acoustic momentum `p_h = mass_h * u_h` (`Pa * s`).
    pub p_h: f64,
    /// Effective acoustic neck mass `M_H = rho_0 * L_eff / A_H` (`kg / m^4`).
    pub mass_h: f64,
    /// Viscous + radiation neck resistance `R_H >= 0` (`Pa * s / m^3`).
    pub r_h: f64,
    /// Bulk air cavity stiffness `K_air = rho_0 * c_0^2 / V_0` (`Pa / m^3`).
    pub k_air: f64,
    /// Lossless audit flag (zeros `r_h` while keeping pneumatic coupling exact).
    pub lossless_audit: bool,
    /// Step execution counter for Gate G9 primitive-path verification.
    pub steps_executed: u64,
}

impl HelmholtzCavityPort {
    /// Creates a Helmholtz port from physical cavity volume `vol_m3`, port area `area_m2`,
    /// effective neck length `l_eff_m`, and viscous/radiation resistance `r_h`.
    pub fn from_geometry(vol_m3: f64, area_m2: f64, l_eff_m: f64, r_h: f64) -> Self {
        const RHO_AIR: f64 = 1.204;
        const C_AIR: f64 = 343.2;
        let mass_h = RHO_AIR * l_eff_m / area_m2.max(1e-9);
        let k_air = RHO_AIR * C_AIR * C_AIR / vol_m3.max(1e-9);
        Self {
            q_h: 0.0,
            p_h: 0.0,
            mass_h,
            r_h: r_h.max(0.0),
            k_air,
            lossless_audit: false,
            steps_executed: 0,
        }
    }

    /// Returns Gate G9 runtime usage counters for this Helmholtz cavity port.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            helmholtz_steps: self.steps_executed,
            dirac_junction_solves: self.steps_executed,
            ..PrimitiveUsageCounters::default()
        }
    }

    /// Acoustic kinetic energy stored in the soundhole air plug (J).
    #[inline]
    pub fn kinetic_energy_j(&self) -> f64 {
        0.5 * self.p_h * self.p_h / self.mass_h
    }

    /// Pneumatic potential energy stored in the compressible cavity given net plate volume displacement (J).
    #[inline]
    pub fn coupled_potential_energy_j(&self, plate_volume_disp_m3: f64) -> f64 {
        let net = self.q_h - plate_volume_disp_m3;
        0.5 * self.k_air * net * net
    }

    /// Exact physical viscous + radiation neck dissipation over `dt` for midpoint volume velocity `u_h_mid` (J >= 0).
    #[inline]
    pub fn neck_dissipation_j(&self, u_h_mid: f64, dt: f64) -> f64 {
        if self.lossless_audit {
            0.0
        } else {
            dt * self.r_h * u_h_mid * u_h_mid
        }
    }
}

impl PassiveSubsystem for HelmholtzCavityPort {
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.q_h = 0.0;
        self.p_h = 0.0;
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
    }

    fn hamiltonian_energy_j(&self) -> f64 {
        self.kinetic_energy_j() + self.coupled_potential_energy_j(0.0)
    }
}
