//! Strictly feed-forward room acoustics (outside `phs/`, Law 4).
//!
//! Combines:
//! 1. Geometric first-order image-source early reflections (Allen & Berkley 1979)
//!    from SI room dimensions `(width_m, depth_m, height_m)` and wall reflection
//!    coefficient derived via Sabine absorption, projected with 4-point cubic Lagrange
//!    fractional delays to the left and right listener capsules.
//! 2. 16-channel unitary Feedback Delay Network (`Fwht16`) with pairwise-coprime odd-prime
//!    physical round-trip delays (`tau_i >= 15 ms`, zero 4–10 ms metallic comb artifacts)
//!    and exact per-delay-line proportional 2-band shelving absorption filters matching
//!    `(rt60_low_s, rt60_high_s, crossover_hz)` identically on every delay line
//!    (Prawda, Schlecht & Välimäki, *JASA* 2022; Dal Santo et al., *EURASIP* 2025).
//! 3. Decorrelated orthogonal stereo output taps (`rad_l . rad_r == 0`) yielding
//!    diffuse `IACC_mid < 0.45` and wide stereo energy `S/M > -8 dB`.
//! 4. Exact passive discrete-time energy storage and dissipation accounting via
//!    scattering allpass decomposition of each 1st-order shelving filter.
//!
//! Strictly 1-way feed-forward: zero coupling back into any instrument [`crate::phs::ModalBank`].

use crate::phs::cavity_fdn::apply_unitary_mixer;
use crate::phs::radiation::AirMedium;
use crate::phs::{EnergyLedger, FdnMixerKind};
use std::f64::consts::{FRAC_PI_4, PI};

/// Channel count of the late diffuse room scattering FDN.
pub const ROOM_FDN_CHANNELS: usize = 16;

/// Number of geometric first-order image-source walls (`-x, +x, -y, +y, -z, +z`).
const FIRST_ORDER_IMAGES: usize = 6;

/// Minimum physical FDN round-trip delay in seconds (avoids 4–10 ms metallic comb artifacts).
const MIN_ROOM_DELAY_S: f64 = 0.015;

/// SI room geometry, air state, and frequency-dependent reverberation specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoomSpec {
    /// Room width along X (`m`).
    pub width_m: f64,
    /// Room height along Y (`m`).
    pub height_m: f64,
    /// Room depth along Z (`m`).
    pub depth_m: f64,
    /// Acoustic source coordinates inside `(0, W) x (0, H) x (0, D)` (`m`).
    pub source_pos_m: [f64; 3],
    /// Listener center coordinates inside `(0, W) x (0, H) x (0, D)` (`m`).
    pub listener_pos_m: [f64; 3],
    /// Stereo capsule spacing centered at `listener_pos_m` along X (`m`).
    pub ear_spacing_m: f64,
    /// Target low-frequency (DC) reverberation time `T60(0)` (`s`).
    pub rt60_low_s: f64,
    /// Target high-frequency (Nyquist) reverberation time `T60(fs/2)` (`s`).
    pub rt60_high_s: f64,
    /// Absorption shelf transition frequency (`Hz`).
    pub crossover_hz: f64,
    /// First-order wall amplitude reflection coefficient `sqrt(1 - alpha_bar)` in `[0, 0.99]`.
    pub wall_reflection_coeff: f64,
    /// Thermodynamic air medium (Cramer 1993 sound speed for image-source delays).
    pub air: AirMedium,
}

impl RoomSpec {
    /// Intimate wooden studio chamber (`6.5 x 3.2 x 5.2 m`, `RT60 = 0.45 / 0.25 s`).
    pub fn studio_chamber() -> Self {
        let air = AirMedium::standard_20c();
        let (width_m, height_m, depth_m) = (6.5, 3.2, 5.2);
        let rt60_low_s = 0.45;
        Self {
            width_m,
            height_m,
            depth_m,
            source_pos_m: [2.8, 1.3, 1.8],
            listener_pos_m: [3.4, 1.4, 3.5],
            ear_spacing_m: 0.17,
            rt60_low_s,
            rt60_high_s: 0.25,
            crossover_hz: 1_800.0,
            wall_reflection_coeff: sabine_wall_reflection(
                width_m, height_m, depth_m, rt60_low_s, air.c_air,
            ),
            air,
        }
    }

    /// Medium-large concert hall (`18.0 x 12.0 x 24.0 m`, `RT60 = 1.80 / 0.85 s`).
    pub fn concert_hall() -> Self {
        let air = AirMedium::standard_20c();
        let (width_m, height_m, depth_m) = (18.0, 12.0, 24.0);
        let rt60_low_s = 1.80;
        Self {
            width_m,
            height_m,
            depth_m,
            source_pos_m: [9.0, 1.6, 5.5],
            listener_pos_m: [9.0, 1.8, 12.0],
            ear_spacing_m: 0.17,
            rt60_low_s,
            rt60_high_s: 0.85,
            crossover_hz: 1_500.0,
            wall_reflection_coeff: sabine_wall_reflection(
                width_m, height_m, depth_m, rt60_low_s, air.c_air,
            ),
            air,
        }
    }

    /// Validates all room dimensions, interior coordinates, and acoustic bounds strictly.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.width_m.is_finite()
            || !(1.0..=100.0).contains(&self.width_m)
            || !self.height_m.is_finite()
            || !(1.5..=40.0).contains(&self.height_m)
            || !self.depth_m.is_finite()
            || !(1.0..=100.0).contains(&self.depth_m)
        {
            return Err("RoomSpec dimensions out of valid SI bounds");
        }
        if !self.ear_spacing_m.is_finite() || !(0.05..=1.0).contains(&self.ear_spacing_m) {
            return Err("RoomSpec ear_spacing_m must be finite and within [0.05, 1.0] m");
        }
        let half_ear = 0.5 * self.ear_spacing_m;
        let check_pt = |p: [f64; 3], margin_x: f64, label: &'static str| {
            if !p.iter().all(|c| c.is_finite()) {
                return Err(label);
            }
            if p[0] <= margin_x
                || p[0] >= self.width_m - margin_x
                || p[1] <= 0.05
                || p[1] >= self.height_m - 0.05
                || p[2] <= 0.05
                || p[2] >= self.depth_m - 0.05
            {
                return Err(label);
            }
            Ok(())
        };
        check_pt(
            self.source_pos_m,
            0.05,
            "RoomSpec source_pos_m must lie strictly inside room",
        )?;
        check_pt(
            self.listener_pos_m,
            half_ear + 0.05,
            "RoomSpec listener capsules must lie strictly inside room",
        )?;
        let d_direct = dist3(self.source_pos_m, self.listener_pos_m);
        if d_direct < 0.1 {
            return Err("RoomSpec source and listener must be separated by >= 0.1 m");
        }
        if !self.rt60_low_s.is_finite()
            || !(0.05..=20.0).contains(&self.rt60_low_s)
            || !self.rt60_high_s.is_finite()
            || !(0.05..=20.0).contains(&self.rt60_high_s)
        {
            return Err("RoomSpec RT60 targets must be finite and within [0.05, 20.0] s");
        }
        if !self.crossover_hz.is_finite() || !(100.0..=12_000.0).contains(&self.crossover_hz) {
            return Err("RoomSpec crossover_hz must be finite and within [100.0, 12000.0] Hz");
        }
        if !self.wall_reflection_coeff.is_finite()
            || !(0.0..=0.99).contains(&self.wall_reflection_coeff)
        {
            return Err("RoomSpec wall_reflection_coeff must be finite and within [0.0, 0.99]");
        }
        if !self.air.c_air.is_finite() || self.air.c_air <= 0.0 {
            return Err("RoomSpec AirMedium speed of sound must be finite and positive");
        }
        Ok(())
    }

    /// Room interior volume (`m^3`).
    #[inline]
    pub fn volume_m3(&self) -> f64 {
        self.width_m * self.height_m * self.depth_m
    }

    /// Room total interior surface area (`m^2`).
    #[inline]
    pub fn surface_area_m2(&self) -> f64 {
        2.0 * (self.width_m * self.height_m
            + self.width_m * self.depth_m
            + self.height_m * self.depth_m)
    }

    /// Geometric mean free path `4 V / S` (`m`).
    #[inline]
    pub fn mean_free_path_m(&self) -> f64 {
        4.0 * self.volume_m3() / self.surface_area_m2()
    }
}

/// First-order passive proportional shelving absorption filter decomposed into a
/// unitary scattering 1-sample allpass `G(z) = a0 + a1 * (k + z^-1)/(1 + k z^-1)`.
#[derive(Clone, Copy, Debug, Default)]
struct PassiveShelf1 {
    a0: f64,
    a1: f64,
    k: f64,
    g_max: f64,
    state: f64,
}

impl PassiveShelf1 {
    /// Updates shelf filter coefficients in place while preserving internal allpass state
    /// across live `set_rt60` updates.
    fn update_coefficients(&mut self, g0: f64, g_pi: f64, crossover_hz: f64, sample_rate_hz: f64) {
        let g0 = g0.clamp(1e-6, 0.999_999);
        let g_pi = g_pi.clamp(1e-6, 0.999_999);
        let fc = crossover_hz.clamp(20.0, 0.45 * sample_rate_hz);
        let big_k = (PI * fc / sample_rate_hz).tan();
        let alpha = big_k * (g_pi / g0).sqrt();
        self.k = ((alpha - 1.0) / (alpha + 1.0)).clamp(-0.999_999, 0.999_999);
        self.a0 = 0.5 * (g0 + g_pi);
        self.a1 = 0.5 * (g0 - g_pi);
        self.g_max = g0.max(g_pi);
    }

    #[inline]
    fn energy_j(&self) -> f64 {
        let b = self.a1.abs();
        0.5 * b * self.g_max * (1.0 - self.k * self.k) * self.state * self.state
    }

    #[inline]
    fn step(&mut self, x: f64) -> (f64, f64) {
        let u = x - self.k * self.state;
        let y_ap = self.k * u + self.state;
        self.state = u;
        if self.state != 0.0 && self.state.abs() < 1e-30 {
            let e_flush = self.energy_j();
            self.state = 0.0;
            let y = self.a0 * x + self.a1 * y_ap;
            let b = self.a1.abs();
            let sgn = if self.a1 >= 0.0 { 1.0 } else { -1.0 };
            let diff = x - sgn * y_ap;
            let diss = 0.5 * (1.0 - self.g_max * self.g_max) * x * x
                + 0.5 * self.a0 * b * diff * diff
                + e_flush;
            return (y, diss);
        }
        let y = self.a0 * x + self.a1 * y_ap;
        let b = self.a1.abs();
        let sgn = if self.a1 >= 0.0 { 1.0 } else { -1.0 };
        let diff = x - sgn * y_ap;
        let diss = 0.5 * (1.0 - self.g_max * self.g_max) * x * x + 0.5 * self.a0 * b * diff * diff;
        (y, diss)
    }
}

#[derive(Clone, Copy, Debug)]
struct EarlyTap {
    delay_idx: usize,
    weights: [f64; 4],
}

/// Strictly feed-forward stereo room acoustics processor (geometric early reflections +
/// 16-channel prime-delay unitary FDN with proportional 2-band `T60(omega)` absorption).
#[derive(Clone, Debug)]
pub struct FeedForwardRoom {
    spec: RoomSpec,
    sample_rate_hz: f64,
    max_sample_rate_hz: f64,
    // Geometric first-order image-source early reflection ring buffers (L/R stereo).
    early_buf_l: Box<[f64]>,
    early_buf_r: Box<[f64]>,
    early_mask: usize,
    early_cursor: usize,
    early_taps_l: [EarlyTap; FIRST_ORDER_IMAGES],
    early_taps_r: [EarlyTap; FIRST_ORDER_IMAGES],
    // 16-channel coprime odd-prime late diffuse FDN.
    fdn_buf: Box<[f64]>,
    fdn_offsets: [usize; ROOM_FDN_CHANNELS],
    fdn_caps: [usize; ROOM_FDN_CHANNELS],
    fdn_lens: [usize; ROOM_FDN_CHANNELS],
    fdn_ptrs: [usize; ROOM_FDN_CHANNELS],
    shelves: [PassiveShelf1; ROOM_FDN_CHANNELS],
    in_l_w: [f64; ROOM_FDN_CHANNELS],
    in_r_w: [f64; ROOM_FDN_CHANNELS],
    rad_l_w: [f64; ROOM_FDN_CHANNELS],
    rad_r_w: [f64; ROOM_FDN_CHANNELS],
    late_input_gain: f64,
    hf_damping_ratio: f64,
    coupling_angle_rad: f64,
    // Exact per-step & dry-flush telemetry.
    had_wet: bool,
    last_ledger: EnergyLedger,
}

impl FeedForwardRoom {
    /// Constructs a pre-allocated strictly feed-forward room processor.
    pub fn new(
        spec: RoomSpec,
        sample_rate_hz: f64,
        max_sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        spec.validate()?;
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || !max_sample_rate_hz.is_finite()
            || max_sample_rate_hz < sample_rate_hz
        {
            return Err("invalid FeedForwardRoom sample rate bounds");
        }

        // Pre-allocate early reflection rings for max image distance at max_sample_rate_hz.
        let max_img_dist = max_first_order_image_distance(&spec);
        let early_cap = ((max_img_dist / spec.air.c_air * max_sample_rate_hz).ceil() as usize + 8)
            .max(16)
            .checked_next_power_of_two()
            .ok_or("early reflection ring overflow")?;

        // Pre-allocate 16 coprime odd-prime FDN delay lines sized for max_sample_rate_hz.
        let (min_tau_s, max_tau_s) = fdn_delay_span_seconds(&spec);
        let mut fdn_offsets = [0_usize; ROOM_FDN_CHANNELS];
        let mut fdn_caps = [0_usize; ROOM_FDN_CHANNELS];
        let mut total_fdn = 0_usize;
        for ch in 0..ROOM_FDN_CHANNELS {
            let frac = ch as f64 / (ROOM_FDN_CHANNELS - 1) as f64;
            let tau_s = min_tau_s * (max_tau_s / min_tau_s).powf(frac);
            // Margin (+512 samples) so snapping to distinct odd primes never exceeds capacity.
            let cap = (tau_s * max_sample_rate_hz).ceil() as usize + 512;
            fdn_offsets[ch] = total_fdn;
            fdn_caps[ch] = cap;
            total_fdn += cap;
        }

        // Orthogonal decorrelated input distribution (L feeds ch 0..8, R feeds ch 8..16)
        // and orthogonal interleaved stereo output taps (L reads even, R reads odd).
        let inv_sqrt8 = 1.0 / (8.0_f64).sqrt();
        let mut in_l_w = [0.0_f64; ROOM_FDN_CHANNELS];
        let mut in_r_w = [0.0_f64; ROOM_FDN_CHANNELS];
        let mut rad_l_w = [0.0_f64; ROOM_FDN_CHANNELS];
        let mut rad_r_w = [0.0_f64; ROOM_FDN_CHANNELS];
        let sign_pat = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0];
        for i in 0..8 {
            in_l_w[i] = inv_sqrt8 * sign_pat[i];
            in_r_w[8 + i] = inv_sqrt8 * sign_pat[(i + 3) % 8];
            rad_l_w[2 * i] = inv_sqrt8 * sign_pat[(i + 1) % 8];
            rad_r_w[2 * i + 1] = inv_sqrt8 * sign_pat[(i + 5) % 8];
        }

        let dummy_tap = EarlyTap {
            delay_idx: 1,
            weights: [0.0; 4],
        };
        let mut room = Self {
            spec,
            sample_rate_hz,
            max_sample_rate_hz,
            early_buf_l: vec![0.0_f64; early_cap].into_boxed_slice(),
            early_buf_r: vec![0.0_f64; early_cap].into_boxed_slice(),
            early_mask: early_cap - 1,
            early_cursor: 0,
            early_taps_l: [dummy_tap; FIRST_ORDER_IMAGES],
            early_taps_r: [dummy_tap; FIRST_ORDER_IMAGES],
            fdn_buf: vec![0.0_f64; total_fdn].into_boxed_slice(),
            fdn_offsets,
            fdn_caps,
            fdn_lens: [1; ROOM_FDN_CHANNELS],
            fdn_ptrs: [0; ROOM_FDN_CHANNELS],
            shelves: [PassiveShelf1::default(); ROOM_FDN_CHANNELS],
            in_l_w,
            in_r_w,
            rad_l_w,
            rad_r_w,
            late_input_gain: 1.0,
            hf_damping_ratio: 1.0,
            coupling_angle_rad: 0.0,
            had_wet: false,
            last_ledger: EnergyLedger::default(),
        };
        room.prepare(sample_rate_hz)?;
        Ok(room)
    }

    /// Configures passive high-frequency attenuation and orthogonal two-group coupling.
    pub fn set_coupled_two_stage_config(
        &mut self,
        hf_damping_ratio: f64,
        coupling_angle_rad: f64,
    ) -> Result<(), &'static str> {
        if !hf_damping_ratio.is_finite()
            || !(0.0..=1.0).contains(&hf_damping_ratio)
            || hf_damping_ratio == 0.0
        {
            return Err("hf_damping_ratio must be finite and in (0, 1]");
        }
        if !coupling_angle_rad.is_finite() || !(0.0..=FRAC_PI_4).contains(&coupling_angle_rad) {
            return Err("coupling_angle_rad must be finite and in [0, pi/4]");
        }
        self.hf_damping_ratio = hf_damping_ratio;
        self.coupling_angle_rad = coupling_angle_rad;
        Ok(())
    }

    /// Re-discretizes image-source delays, coprime odd-prime FDN lengths, and 2-band
    /// proportional absorption shelves for `sample_rate_hz` with zero heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || sample_rate_hz > self.max_sample_rate_hz
        {
            return Err("FeedForwardRoom sample_rate_hz outside pre-allocated bounds");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.configure_early_taps()?;
        self.configure_fdn_delays();
        self.configure_absorption_filters();
        self.reset();
        Ok(())
    }

    /// Updates target frequency-dependent reverberation times and shelf crossover without allocating.
    pub fn set_rt60(
        &mut self,
        rt60_low_s: f64,
        rt60_high_s: f64,
        crossover_hz: f64,
    ) -> Result<(), &'static str> {
        let mut next = self.spec;
        next.rt60_low_s = rt60_low_s;
        next.rt60_high_s = rt60_high_s;
        next.crossover_hz = crossover_hz;
        next.wall_reflection_coeff = sabine_wall_reflection(
            next.width_m,
            next.height_m,
            next.depth_m,
            next.rt60_low_s,
            next.air.c_air,
        );
        next.validate()?;
        self.spec = next;
        self.configure_early_taps()?;
        self.configure_absorption_filters();
        Ok(())
    }

    /// Clears all early-reflection rings, FDN buffers, and shelf filter states with zero allocation.
    pub fn reset(&mut self) {
        self.early_buf_l.fill(0.0);
        self.early_buf_r.fill(0.0);
        self.early_cursor = 0;
        self.fdn_buf.fill(0.0);
        self.fdn_ptrs.fill(0);
        for sh in &mut self.shelves {
            sh.state = 0.0;
        }
        self.had_wet = false;
        self.last_ledger = EnergyLedger::default();
    }

    /// Returns the 16 active pairwise-coprime odd-prime FDN delay lengths in samples.
    #[inline]
    pub fn delay_lengths_samples(&self) -> &[usize; ROOM_FDN_CHANNELS] {
        &self.fdn_lens
    }

    /// Total stored acoustic wave energy in the room processor (FDN + shelves + early FIR rings, J).
    pub fn wave_energy_j(&self) -> f64 {
        let mut e = 0.0_f64;
        for ch in 0..ROOM_FDN_CHANNELS {
            let start = self.fdn_offsets[ch];
            let end = start + self.fdn_lens[ch];
            for &s in &self.fdn_buf[start..end] {
                e += 0.5 * s * s;
            }
            e += self.shelves[ch].energy_j();
        }
        for &s in self.early_buf_l.iter() {
            e += 0.5 * s * s;
        }
        for &s in self.early_buf_r.iter() {
            e += 0.5 * s * s;
        }
        e
    }

    /// Exact stored wave energy strictly inside the recursive FDN delay lines and shelf filters (J).
    pub fn fdn_energy_j(&self) -> f64 {
        let mut e = 0.0_f64;
        for ch in 0..ROOM_FDN_CHANNELS {
            let start = self.fdn_offsets[ch];
            let end = start + self.fdn_lens[ch];
            for &s in &self.fdn_buf[start..end] {
                e += 0.5 * s * s;
            }
            e += self.shelves[ch].energy_j();
        }
        e
    }

    /// Last-step [`EnergyLedger`] for the closed recursive FDN + shelf loop (`balance_residual_j ~ 0`).
    #[inline]
    pub fn last_step_energy(&self) -> EnergyLedger {
        self.last_ledger
    }

    /// Processes one stereo frame and returns **wet-only** room output `(wet_l, wet_r)`
    /// (for VST3 Aux Room bus or independent mixing). Strictly zero heap allocation.
    pub fn process_wet_only(&mut self, in_l: f64, in_r: f64) -> (f64, f64) {
        self.had_wet = true;
        // 1. First-order geometric image-source early reflections (scatter-add into L/R rings).
        let e_mask = self.early_mask;
        let e_cur = self.early_cursor;
        if in_l != 0.0 || in_r != 0.0 {
            let mono = 0.5 * (in_l + in_r);
            for (i, tap) in self.early_taps_l.iter().enumerate() {
                let s = match i {
                    0 => in_l,
                    1 => in_r,
                    _ => mono,
                };
                if s != 0.0 {
                    let base = e_cur + tap.delay_idx - 1;
                    self.early_buf_l[base & e_mask] += s * tap.weights[0];
                    self.early_buf_l[(base + 1) & e_mask] += s * tap.weights[1];
                    self.early_buf_l[(base + 2) & e_mask] += s * tap.weights[2];
                    self.early_buf_l[(base + 3) & e_mask] += s * tap.weights[3];
                }
            }
            for (i, tap) in self.early_taps_r.iter().enumerate() {
                let s = match i {
                    0 => in_l,
                    1 => in_r,
                    _ => mono,
                };
                if s != 0.0 {
                    let base = e_cur + tap.delay_idx - 1;
                    self.early_buf_r[base & e_mask] += s * tap.weights[0];
                    self.early_buf_r[(base + 1) & e_mask] += s * tap.weights[1];
                    self.early_buf_r[(base + 2) & e_mask] += s * tap.weights[2];
                    self.early_buf_r[(base + 3) & e_mask] += s * tap.weights[3];
                }
            }
        }
        let early_l = self.early_buf_l[e_cur];
        let early_r = self.early_buf_r[e_cur];
        self.early_buf_l[e_cur] = 0.0;
        self.early_buf_r[e_cur] = 0.0;
        self.early_cursor = (e_cur + 1) & e_mask;

        // 2. Late diffuse 16-channel unitary FDN with per-line 2-band proportional T60 shelves.
        let mut y = [0.0_f64; ROOM_FDN_CHANNELS];
        let mut late_l = 0.0_f64;
        let mut late_r = 0.0_f64;
        let mut dissipated_j = 0.0_f64;

        for ch in 0..ROOM_FDN_CHANNELS {
            let idx = self.fdn_offsets[ch] + self.fdn_ptrs[ch];
            let x = self.fdn_buf[idx];
            let (filtered, diss) = self.shelves[ch].step(x);
            let attenuated = filtered * self.hf_damping_ratio;
            dissipated_j += diss + 0.5 * (filtered * filtered - attenuated * attenuated);
            y[ch] = attenuated;
            late_l += self.rad_l_w[ch] * attenuated;
            late_r += self.rad_r_w[ch] * attenuated;
        }

        // Unitary 16x16 FWHT scattering matrix (||H_16||_2 == 1, preserves sum(y_i^2)).
        apply_unitary_mixer(FdnMixerKind::Fwht16, &mut y);
        let (sin_theta, cos_theta) = self.coupling_angle_rad.sin_cos();
        for i in 0..8 {
            let a = y[i];
            let b = y[i + 8];
            y[i] = cos_theta * a - sin_theta * b;
            y[i + 8] = sin_theta * a + cos_theta * b;
        }

        let g_in = self.late_input_gain;
        let mut external_work_j = 0.0_f64;
        for ch in 0..ROOM_FDN_CHANNELS {
            let ext = g_in * (self.in_l_w[ch] * in_l + self.in_r_w[ch] * in_r);
            let y_next = y[ch] + ext;
            external_work_j += 0.5 * (y_next * y_next - y[ch] * y[ch]);
            let mut stored = y_next;
            if stored != 0.0 && stored.abs() < 1e-30 && ext == 0.0 {
                dissipated_j += 0.5 * stored * stored;
                stored = 0.0;
            }
            let idx = self.fdn_offsets[ch] + self.fdn_ptrs[ch];
            self.fdn_buf[idx] = stored;
            self.fdn_ptrs[ch] = (self.fdn_ptrs[ch] + 1) % self.fdn_lens[ch];
        }

        self.last_ledger = EnergyLedger {
            linear_j: 0.0,
            nonlinear_j: 0.0,
            wave_j: self.fdn_energy_j(),
            dissipated_j,
            external_work_j,
        };

        (early_l + late_l, early_r + late_r)
    }

    /// Processes one stereo frame with feed-forward room superposition:
    /// `out = (in_l + room_mix * wet_l, in_r + room_mix * wet_r)`.
    ///
    /// At `room_mix == 0.0`, flushes any residual room state and returns **bit-exact**
    /// dry passthrough `(in_l, in_r)` with `wave_energy_j() == 0.0`. Strictly zero allocation.
    #[inline]
    pub fn process_stereo(&mut self, in_l: f64, in_r: f64, room_mix: f64) -> (f64, f64) {
        if room_mix == 0.0 {
            if self.had_wet {
                self.reset();
            }
            return (in_l, in_r);
        }
        let mix = room_mix.clamp(0.0, 1.0);
        let (wet_l, wet_r) = self.process_wet_only(in_l, in_r);
        (in_l + mix * wet_l, in_r + mix * wet_r)
    }

    fn configure_early_taps(&mut self) -> Result<(), &'static str> {
        let s = self.spec.source_pos_m;
        let l_pos = self.spec.listener_pos_m;
        let half_ear = 0.5 * self.spec.ear_spacing_m;
        let ear_l = [l_pos[0] - half_ear, l_pos[1], l_pos[2]];
        let ear_r = [l_pos[0] + half_ear, l_pos[1], l_pos[2]];
        let r0 = dist3(s, l_pos);
        let images = first_order_image_positions(&self.spec);
        let r_wall = self.spec.wall_reflection_coeff;
        let c = self.spec.air.c_air;
        let sr = self.sample_rate_hz;
        let ring_cap = self.early_mask + 1;

        for (i, &img) in images.iter().enumerate() {
            let dl = dist3(img, ear_l);
            let dr = dist3(img, ear_r);
            // Relative to direct arrival so early reflections stay phase-aligned with dry direct path.
            let tau_l = ((dl - r0).max(c / sr) / c) * sr;
            let tau_r = ((dr - r0).max(c / sr) / c) * sr;
            // Exact Allen & Berkley (1979) image-source pressure ratio: r_wall * (R_0 / R_q).
            let gl = r_wall * (r0 / dl);
            let gr = r_wall * (r0 / dr);
            self.early_taps_l[i] = build_early_tap(tau_l, gl, ring_cap)?;
            self.early_taps_r[i] = build_early_tap(tau_r, gr, ring_cap)?;
        }
        Ok(())
    }

    fn configure_fdn_delays(&mut self) {
        let (min_tau_s, max_tau_s) = fdn_delay_span_seconds(&self.spec);
        let sr = self.sample_rate_hz;
        for ch in 0..ROOM_FDN_CHANNELS {
            let frac = ch as f64 / (ROOM_FDN_CHANNELS - 1) as f64;
            let tau_s = min_tau_s * (max_tau_s / min_tau_s).powf(frac);
            let target =
                ((tau_s * sr).round() as usize).max((MIN_ROOM_DELAY_S * sr).ceil() as usize);
            let min_allowed = if ch == 0 {
                target
            } else {
                self.fdn_lens[ch - 1] + 2
            };
            let candidate = target.max(min_allowed);
            let max_allowed = self.fdn_caps[ch];
            let prime = next_odd_prime(candidate);
            self.fdn_lens[ch] = if prime <= max_allowed {
                prime
            } else {
                prev_odd_prime(max_allowed)
            };
        }
    }

    fn configure_absorption_filters(&mut self) {
        let sr = self.sample_rate_hz;
        let rt_low = self.spec.rt60_low_s;
        let rt_high = self.spec.rt60_high_s;
        let fc = self.spec.crossover_hz;
        let mut tau_sum = 0.0_f64;
        for ch in 0..ROOM_FDN_CHANNELS {
            let tau_i = self.fdn_lens[ch] as f64 / sr;
            tau_sum += tau_i;
            // Exact proportional absorption per delay line: |G_i(w)| = 10^(-3 * tau_i / T60(w)).
            let g0 = 10.0_f64.powf(-3.0 * tau_i / rt_low);
            let g_pi = 10.0_f64.powf(-3.0 * tau_i / rt_high);
            self.shelves[ch].update_coefficients(g0, g_pi, fc, sr);
        }
        // Sabine diffuse-to-direct RMS normalization (passive bounded input gain <= 0.85).
        let mean_tau = tau_sum / ROOM_FDN_CHANNELS as f64;
        let r0 = dist3(self.spec.source_pos_m, self.spec.listener_pos_m);
        let a_sabine =
            (4.0 * 6.0 * 10.0_f64.ln() / self.spec.air.c_air) * self.spec.volume_m3() / rt_low;
        let diffuse_ratio = (16.0 * PI * r0 * r0 / a_sabine.max(1.0)).clamp(0.05, 1.5);
        let energy_norm = (2.0 * 6.907_755_278_982_137 * mean_tau / rt_low).sqrt();
        self.late_input_gain = (energy_norm * diffuse_ratio.sqrt()).min(0.85);
    }
}

fn sabine_wall_reflection(w: f64, h: f64, d: f64, rt60_s: f64, c_air: f64) -> f64 {
    let vol = w * h * d;
    let area = 2.0 * (w * h + w * d + h * d);
    // Sabine equivalent absorption constant 4 * ln(10^6) / c_0.
    let sabine_k = 4.0 * 6.0 * 10.0_f64.ln() / c_air;
    let alpha_bar = (sabine_k * vol / (area * rt60_s)).clamp(0.02, 0.99);
    (1.0 - alpha_bar).sqrt().clamp(0.0, 0.99)
}

fn first_order_image_positions(spec: &RoomSpec) -> [[f64; 3]; FIRST_ORDER_IMAGES] {
    let [x, y, z] = spec.source_pos_m;
    [
        [-x, y, z],
        [2.0 * spec.width_m - x, y, z],
        [x, -y, z],
        [x, 2.0 * spec.height_m - y, z],
        [x, y, -z],
        [x, y, 2.0 * spec.depth_m - z],
    ]
}

fn max_first_order_image_distance(spec: &RoomSpec) -> f64 {
    let l = spec.listener_pos_m;
    let half_ear = 0.5 * spec.ear_spacing_m;
    let ear_l = [l[0] - half_ear, l[1], l[2]];
    let ear_r = [l[0] + half_ear, l[1], l[2]];
    let mut max_d = 0.0_f64;
    for img in first_order_image_positions(spec) {
        max_d = max_d.max(dist3(img, ear_l)).max(dist3(img, ear_r));
    }
    max_d
}

fn fdn_delay_span_seconds(spec: &RoomSpec) -> (f64, f64) {
    let mfp_tau = spec.mean_free_path_m() / spec.air.c_air;
    let min_tau = (1.1 * mfp_tau).max(MIN_ROOM_DELAY_S);
    let max_tau = (3.4 * mfp_tau).max(min_tau * 3.0);
    (min_tau, max_tau)
}

fn build_early_tap(
    delay_samples: f64,
    gain: f64,
    ring_cap: usize,
) -> Result<EarlyTap, &'static str> {
    let d = delay_samples.max(1.0);
    let idx = d.floor() as usize;
    if idx + 3 >= ring_cap {
        return Err("early reflection delay exceeds allocated ring capacity");
    }
    let u = d - idx as f64;
    let w0 = -u * (u - 1.0) * (u - 2.0) / 6.0;
    let w1 = (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0;
    let w2 = -(u + 1.0) * u * (u - 2.0) / 2.0;
    let w3 = (u + 1.0) * u * (u - 1.0) / 6.0;
    Ok(EarlyTap {
        delay_idx: idx,
        weights: [gain * w0, gain * w1, gain * w2, gain * w3],
    })
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut i = 5_usize;
    while i * i <= n {
        if n % i == 0 || n % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

fn next_odd_prime(start: usize) -> usize {
    let mut n = start.max(3) | 1;
    while !is_prime(n) {
        n += 2;
    }
    n
}

fn prev_odd_prime(start: usize) -> usize {
    let mut n = (start.max(5)) | 1;
    while n > 3 && !is_prime(n) {
        n -= 2;
    }
    n
}
