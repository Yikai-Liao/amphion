//! Unitary orthogonal Feedback Delay Networks (`Fwht64`, `Fwht16`, `GivensDiffGfdn8`)
//! and lumped compressible Helmholtz soundhole/cavity ports.

use crate::phs::{DiracJunction, PassiveSubsystem, PrimitiveUsageCounters};
use std::f64::consts::TAU;

/// Maximum FDN channel count supported in stack scratch registers.
pub const MAX_FDN_CHANNELS: usize = 64;

/// Unitary orthogonal mixer family for FDN cavity and room diffusion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FdnMixerKind {
    /// 64-channel Fast Walsh-Hadamard Transform (`||H_64||_2 == 1`).
    Fwht64,
    /// 16-channel Fast Walsh-Hadamard Transform (`||H_16||_2 == 1`).
    Fwht16,
    /// 8-channel 2-group Givens-Householder reflector (Das et al. IEEE TASLP 2026).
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
        self.step_inner(None, None)
    }

    /// Advances one sample with additive per-channel external drive `drive_in` (`len >= channels`).
    #[inline]
    pub fn step_with_drive(&mut self, drive_in: &[f64]) -> (f64, f64) {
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
        self.step_inner(None, Some((modal_p, coupled_modes)))
    }

    fn step_inner(
        &mut self,
        drive_in: Option<&[f64]>,
        modal_coupling: Option<(&mut [f64], &[usize])>,
    ) -> (f64, f64) {
        self.steps_executed += 1;
        let mut y = [0.0_f64; MAX_FDN_CHANNELS];
        let mut out_l = 0.0_f64;
        let mut out_r = 0.0_f64;
        let use_lp = !self.lossless_audit && self.lp_alpha < 0.999_999;
        for ch in 0..self.channels {
            let idx = self.offsets[ch] + self.ptrs[ch];
            let mut sample = self.buf[idx];
            if use_lp {
                self.lp_state[ch] += self.lp_alpha * (sample - self.lp_state[ch]);
                sample = self.lp_state[ch];
            }
            y[ch] = sample;
            out_l += self.rad_l[ch] * sample;
            out_r += self.rad_r[ch] * sample;
        }
        apply_unitary_mixer(self.mixer, &mut y[..self.channels]);
        if let Some((modal_p, modes)) = modal_coupling {
            let count = modes.len().min(self.channels);
            for (ch, &m) in modes[..count].iter().enumerate() {
                if m < modal_p.len() {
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
        for ch in 0..self.channels {
            let g = if self.lossless_audit {
                1.0
            } else {
                self.gain[ch]
            };
            let ext = drive_in.map_or(0.0, |d| d.get(ch).copied().unwrap_or(0.0));
            let idx = self.offsets[ch] + self.ptrs[ch];
            self.buf[idx] = g * y[ch] + ext;
            self.ptrs[ch] = (self.ptrs[ch] + 1) % self.lens[ch];
        }
        (out_l, out_r)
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
        energy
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
            let s0 = 0.5 * (y[0] + y[1] + y[2] + y[3]);
            let s1 = 0.5 * (y[4] + y[5] + y[6] + y[7]);
            let proj = ca * s0 + sa * s1;
            let d0 = -ca * proj;
            let d1 = -sa * proj;
            for v in &mut y[0..4] {
                *v += d0;
            }
            for v in &mut y[4..8] {
                *v += d1;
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
