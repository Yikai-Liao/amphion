//! Shared real-time multiphysics engine ([`PluckedEngine`]) uniting plucked strings,
//! conservative multi-zone Schur bridge coupling, [`PluckedResonator`], 3D retarded
//! `ModalRayleighArray` stereo radiation, and strictly feed-forward `FeedForwardRoom` for
//! thin concrete chordophones (e.g., [`super::super::Guzheng`], [`super::super::Pipa`]).
//!
//! # Information Hiding & Contract
//! - **Hides**: Frame-stepping orchestration, saddle polarization exchange, multi-zone
//!   Schur bridge slicing, macro normalization, analytical energy ledger bookkeeping,
//!   bit-exact dry room clearing, and zero-alloc `prepare`/`reset`/`process_block`.
//! - **Zero instrument branches**: Instrument-specific fingering, fretting, and picking
//!   techniques (left-hand pitch pressing and tremolo for Guzheng, 24-fret fingering and five-finger
//!   tremolo for Pipa) stay
//!   exclusively inside each concrete instrument module.

use super::body::{PluckedBodyProfile, PluckedBodyTuning, PluckedResonator};
use super::schur::PluckedSchurBridge;
use super::string::{PluckedString, PluckedStringParams, PluckedStringSpec};
use crate::MacroParams;
use crate::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};
use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Target upper modal coverage frequency (`Hz`) for plucked strings.
const STRING_F_MAX_HZ: f64 = 16_000.0;

/// Computes the SIMD-aligned symmetric per-string mode count (`n_horiz == n_vert`)
/// covering `min(0.44 * sample_rate_hz, 16_000.0)` Hz, clamped to `[24, 192]`.
#[inline]
pub fn recommended_string_modes(open_freq_hz: f64, sample_rate_hz: f64) -> usize {
    let f_max = (0.44 * sample_rate_hz.max(8_000.0)).min(STRING_F_MAX_HZ);
    let needed = (f_max / open_freq_hz.max(20.0)).ceil() as usize;
    needed.next_multiple_of(8).clamp(24, 192)
}

const MAX_POL_MODES: usize = 192;

#[inline]
fn couple_mode_paired_cached(
    level: Level,
    st: &mut PluckedString,
    sn_tbl: &[f64; MAX_POL_MODES],
    cs_tbl: &[f64; MAX_POL_MODES],
) {
    let n_pair = st.n_vert.min(st.n_horiz).min(MAX_POL_MODES);
    dispatch!(level, simd => couple_mode_paired_simd(simd, st, sn_tbl, cs_tbl, n_pair));
}

#[simd]
fn couple_mode_paired_simd<S: Simd>(
    simd: S,
    st: &mut PluckedString,
    sn_tbl: &[f64; MAX_POL_MODES],
    cs_tbl: &[f64; MAX_POL_MODES],
    n_pair: usize,
) {
    // Culled modes maintain p[k] == 0.0 in both banks, so branchless rotation is exact.
    let lanes = S::f64s::LEN;
    let vec_end = (n_pair / lanes) * lanes;
    let mut k = 0;
    while k < vec_end {
        let sn = S::f64s::from_slice(simd, &sn_tbl[k..k + lanes]);
        let cs = S::f64s::from_slice(simd, &cs_tbl[k..k + lanes]);
        let pv = S::f64s::from_slice(simd, &st.vert_bank.p[k..k + lanes]);
        let ph = S::f64s::from_slice(simd, &st.horiz_bank.p[k..k + lanes]);
        (cs * pv + sn * ph).store_slice(&mut st.vert_bank.p[k..k + lanes]);
        (cs * ph - sn * pv).store_slice(&mut st.horiz_bank.p[k..k + lanes]);
        k += lanes;
    }
    while k < n_pair {
        let sn = sn_tbl[k];
        let cs = cs_tbl[k];
        let pv = st.vert_bank.p[k];
        let ph = st.horiz_bank.p[k];
        st.vert_bank.p[k] = cs * pv + sn * ph;
        st.horiz_bank.p[k] = cs * ph - sn * pv;
        k += 1;
    }
}

/// Normalized macro modifiers computed from [`MacroParams`].
#[derive(Clone, Copy, Debug)]
pub struct PluckedMacroMods {
    /// Exciter stiffness/edge hardness multiplier (`0.65..1.35`).
    pub hardness: f64,
    /// Centered normalized exciter position offset (`m.exciter_position - 0.5`).
    pub exciter_pos_delta: f64,
    /// String bending inharmonicity multiplier (`0.50..1.50`).
    pub inharm: f64,
    /// String damping rate multiplier (`1 / (0.60 + 0.80 * decay_time)`).
    pub decay: f64,
    /// Bridge coupling multiplier (`0.50..1.50`).
    pub bridge: f64,
    /// Soundbox geometric scale multiplier (`0.85..1.15`).
    pub size: f64,
    /// Normalized studio room wet mix (`0.0` = bit-exact dry, `1.0` = full room mix).
    pub mic_wet: f64,
}

/// Computes shared normalized macro modifiers for any plucked chordophone.
#[inline]
pub fn plucked_macro_mods(m: &MacroParams) -> PluckedMacroMods {
    PluckedMacroMods {
        hardness: 0.65 + 0.70 * m.exciter_hardness,
        exciter_pos_delta: m.exciter_position - 0.5,
        inharm: 0.50 + 1.00 * m.resonator_inharmonicity,
        decay: 1.0 / (0.60 + 0.80 * m.resonator_decay_time),
        bridge: 0.50 + 1.00 * m.body_coupling,
        size: 0.85 + 0.30 * m.body_size,
        mic_wet: m.room_mix.clamp(0.0, 1.0),
    }
}

/// Bridge and saddle coupling constants for one plucked chordophone frame step.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBridgeCoupling {
    /// Clamped vertical bridge-slope coupling range `(min, max)`.
    pub v_clamp: (f64, f64),
    /// Horizontal-to-vertical bridge coupling ratio.
    pub h_ratio: f64,
    /// Saddle vertical-to-horizontal polarization exchange ratio.
    pub pol_ratio: f64,
}

/// Construction configuration for [`PluckedEngine`].
#[derive(Clone, Copy, Debug)]
pub struct PluckedEngineConfig<'a> {
    /// Static open-string specifications (length must be divisible by `body_profile.bridge_zones`).
    pub string_specs: &'a [PluckedStringSpec],
    /// Initial pure-SI string parameters.
    pub string_params: &'a PluckedStringParams,
    /// Declarative soundbox profile.
    pub body_profile: &'static PluckedBodyProfile,
    /// Initial soundbox tuning.
    pub body_tuning: &'a PluckedBodyTuning,
    /// Bridge and saddle coupling ratios.
    pub bridge_coupling: PluckedBridgeCoupling,
    /// Default fallback string index for isolated pitch bend after reset.
    pub default_last_string: usize,
    /// Nominal close-mic output gain scaling (converting physical Pascals to digital FS).
    pub output_gain: f64,
    /// Passively wake unplucked open strings via reciprocal Schur bridge velocity (`|v| > 1e-6 m/s`).
    pub sympathetic_bridge_coupling: bool,
}

/// Complete real-time Port-Hamiltonian engine for multi-string plucked chordophones.
#[derive(Clone, Debug)]
pub struct PluckedEngine {
    sample_rate_hz: f64,
    dt: f64,
    strings: Box<[PluckedString]>,
    body: PluckedResonator,
    bridge: PluckedSchurBridge,
    bridge_coupling: PluckedBridgeCoupling,
    c_bridge_v_base: f64,
    default_last_string: usize,
    output_gain: f64,
    sample_counter: u64,
    pluck_seq: u64,
    last_plucked_string: usize,
    last_channel_string: [Option<usize>; 16],
    pedal: f64,
    pitch_bend_semi: f64,
    channel_bend_semi: [f64; 16],
    expression: f64,
    macros: MacroParams,
    lossless_audit: bool,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    pending_external_work_j: f64,
    last_bridge_drive: (f64, f64),
    last_cavity_rad: f64,
    pol_cached_k_dt: f64,
    pol_sn: [f64; MAX_POL_MODES],
    pol_cs: [f64; MAX_POL_MODES],
    simd_level: Level,
}

impl PluckedEngine {
    /// Constructs a [`PluckedEngine`] from `cfg` at `sample_rate_hz`.
    pub fn new(cfg: PluckedEngineConfig<'_>, sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::construct(cfg, sample_rate_hz, None)
    }

    /// Constructs a plucked engine with an additional coupled orthotropic back plate.
    pub fn with_coupled_back_plate(
        cfg: PluckedEngineConfig<'_>,
        sample_rate_hz: f64,
        back_plate: super::body::PluckedCoupledBackPlateConfig,
    ) -> Result<Self, &'static str> {
        Self::construct(cfg, sample_rate_hz, Some(back_plate))
    }

    fn construct(
        cfg: PluckedEngineConfig<'_>,
        sample_rate_hz: f64,
        back_plate: Option<super::body::PluckedCoupledBackPlateConfig>,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("plucked engine sample rate must be finite and positive");
        }
        let n_str = cfg.string_specs.len();
        if n_str == 0 || n_str % cfg.body_profile.bridge_zones != 0 {
            return Err("plucked string count must be positive and divisible by bridge_zones");
        }
        let mut strings_vec = Vec::with_capacity(n_str);
        for &spec in cfg.string_specs {
            let n_modes = recommended_string_modes(spec.open_freq_hz, sample_rate_hz);
            strings_vec.push(PluckedString::new(
                spec,
                cfg.string_params,
                n_modes,
                n_modes,
                sample_rate_hz,
            )?);
        }
        let body = if let Some(back_plate) = back_plate {
            PluckedResonator::with_coupled_back_plate(
                cfg.body_profile,
                cfg.body_tuning,
                sample_rate_hz,
                back_plate,
            )?
        } else {
            PluckedResonator::new(cfg.body_profile, cfg.body_tuning, sample_rate_hz)?
        };
        let default_last = cfg.default_last_string.min(n_str - 1);
        Ok(Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            strings: strings_vec.into_boxed_slice(),
            body,
            bridge: PluckedSchurBridge::new()
                .with_sympathetic_coupling(cfg.sympathetic_bridge_coupling),
            bridge_coupling: cfg.bridge_coupling,
            c_bridge_v_base: 1.0,
            default_last_string: default_last,
            output_gain: cfg.output_gain,
            sample_counter: 0,
            pluck_seq: 0,
            last_plucked_string: default_last,
            last_channel_string: [None; 16],
            pedal: 0.0,
            pitch_bend_semi: 0.0,
            channel_bend_semi: [0.0; 16],
            expression: 1.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            pending_external_work_j: 0.0,
            last_bridge_drive: (0.0, 0.0),
            last_cavity_rad: 0.0,
            pol_cached_k_dt: -1.0,
            pol_sn: [0.0; MAX_POL_MODES],
            pol_cs: [1.0; MAX_POL_MODES],
            simd_level: Level::new(),
        })
    }

    /// Active sample rate (`Hz`).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }

    /// Active sample period (`s`).
    #[inline]
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// Monotonic frame counter.
    #[inline]
    pub fn sample_counter(&self) -> u64 {
        self.sample_counter
    }

    /// Current pluck sequence counter.
    #[inline]
    pub fn pluck_sequence(&self) -> u64 {
        self.pluck_seq
    }

    /// Advances and returns the monotonic pluck sequence counter.
    #[inline]
    pub fn next_pluck_seq(&mut self) -> u64 {
        self.pluck_seq += 1;
        self.pluck_seq
    }

    /// Books exact external mechanical work (`J`) performed outside `step_frame_f64`
    /// (e.g., left-hand tension-press / pitch-bend work on ringing strings).
    #[inline]
    pub fn record_external_work_j(&mut self, work_j: f64) {
        if work_j.is_finite() {
            self.pending_external_work_j += work_j;
        }
    }

    /// Sets the most recently plucked string index (fallback for isolated pitch bend).
    #[inline]
    pub fn set_last_plucked_string(&mut self, idx: usize) {
        self.last_plucked_string = idx.min(self.strings.len() - 1);
    }

    /// Records the most recently plucked string index for MIDI `channel` (`0..16`).
    #[inline]
    pub fn set_last_plucked_string_for_channel(&mut self, channel: u8, idx: usize) {
        let clamped = idx.min(self.strings.len() - 1);
        self.last_plucked_string = clamped;
        self.last_channel_string[(channel & 0x0F) as usize] = Some(clamped);
    }

    /// Active expression multiplier (`[0, 1]`).
    #[inline]
    pub fn expression(&self) -> f64 {
        self.expression
    }

    /// Active live pitch bend in semitones (`[-12, 12]`).
    #[inline]
    pub fn pitch_bend_semi(&self) -> f64 {
        self.pitch_bend_semi
    }

    /// Active per-channel MPE pitch bend in semitones (`[-12, 12]`).
    #[inline]
    pub fn channel_pitch_bend_semi(&self, channel: u8) -> f64 {
        self.channel_bend_semi[(channel & 0x0F) as usize]
    }

    /// Whether Gate G2 lossless Hamiltonian audit mode is active.
    #[inline]
    pub fn lossless_audit(&self) -> bool {
        self.lossless_audit
    }

    /// Borrows all physical strings.
    #[inline]
    pub fn strings(&self) -> &[PluckedString] {
        &self.strings
    }

    /// Borrows the coupled soundboard resonator.
    #[inline]
    pub fn body(&self) -> &PluckedResonator {
        &self.body
    }

    /// Mutably borrows the shared soundboard resonator for instrument-specific tuning.
    #[inline]
    pub fn body_mut(&mut self) -> &mut PluckedResonator {
        &mut self.body
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`
    /// summed across active conservative Schur bridge zones.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.last_bridge_drive
    }

    /// Returns the most recent per-frame Helmholtz soundhole monopole volume-velocity contribution
    /// (`0.0` for sealed shells).
    #[inline]
    pub fn last_cavity_rad(&self) -> f64 {
        self.last_cavity_rad
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.body.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled soundbox.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        self.body.apply_body_bptt_preset(preset)
    }

    /// Clears any active Stage-2 [`PassiveBodyBpttPreset`] overlay and restores Stage-1 SI
    /// operators with zero heap allocations.
    pub fn clear_body_bptt_preset(&mut self) {
        self.body.clear_body_bptt_preset();
    }

    /// Steps one frame returning `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h))`.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        let lr = self.step_frame_f64();
        (lr, self.last_bridge_drive)
    }

    /// Mutably borrows all physical strings.
    #[inline]
    pub fn strings_mut(&mut self) -> &mut [PluckedString] {
        &mut self.strings
    }

    /// Updates base vertical bridge-slope lever coupling ratio.
    #[inline]
    pub fn set_bridge_lever_ratio(&mut self, lever: f64) {
        self.c_bridge_v_base = lever;
    }

    /// Reconfigures soundbox tuning in place (strictly zero heap allocation, RT-safe).
    pub fn apply_body_tuning(&mut self, tuning: &PluckedBodyTuning) {
        self.body.apply_tuning(tuning);
    }

    /// Rebuilds the 3D retarded `ModalRayleighArray` geometry off the RT audio thread.
    pub fn rebuild_body_radiation(
        &mut self,
        mic_distance_m: f64,
        size_scale: f64,
    ) -> Result<(), &'static str> {
        self.body
            .rebuild_radiation_array(mic_distance_m, size_scale)
    }

    /// Computes normalized macro modifiers from the active [`MacroParams`].
    #[inline]
    pub fn macro_modifiers(&self) -> PluckedMacroMods {
        plucked_macro_mods(&self.macros)
    }

    /// Steps one frame in `f64` precision across all strings, `1..=3` Schur bridge zones,
    /// soundboard + optional Helmholtz cavity, 3D retarded `ModalRayleighArray`, and
    /// strictly feed-forward `FeedForwardRoom`.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let mods = self.macro_modifiers();
        let bridge_mod = mods.bridge;
        let bc = self.bridge_coupling;
        let c_bridge_v = (self.c_bridge_v_base * bridge_mod).clamp(bc.v_clamp.0, bc.v_clamp.1);
        let c_bridge_h = bc.h_ratio * c_bridge_v;
        let kappa_vh = bc.pol_ratio * c_bridge_v;

        let mut step_diss_j = 0.0_f64;
        let mut step_ext_work_j = 0.0_f64;
        let n_zones = self.body.bridge_zones();
        let zone_size = self.strings.len() / n_zones;

        for st in self.strings.iter_mut() {
            let (d, w) = st.step_local(dt, self.lossless_audit);
            step_diss_j += d;
            step_ext_work_j += w;
        }
        let k_dt = kappa_vh * dt;
        if k_dt != self.pol_cached_k_dt {
            self.pol_cached_k_dt = k_dt;
            for k in 0..MAX_POL_MODES {
                let theta = (k_dt / ((k + 1) as f64).sqrt()).clamp(-0.05, 0.05);
                let (sn, cs) = theta.sin_cos();
                self.pol_sn[k] = sn;
                self.pol_cs[k] = cs;
            }
        }
        if k_dt != 0.0 {
            let level = self.simd_level;
            for st in self.strings.iter_mut() {
                if self.lossless_audit || st.is_active() {
                    couple_mode_paired_cached(level, st, &self.pol_sn, &self.pol_cs);
                }
            }
        }
        let mut drive_v_imp = 0.0_f64;
        let mut drive_h_imp = 0.0_f64;
        for z in 0..n_zones {
            let lo = z * zone_size;
            let slice = &mut self.strings[lo..lo + zone_size];
            drive_v_imp += self.bridge.couple_vertical_slice(
                slice,
                &mut self.body.top_bank,
                &self.body.bridge_v_acc[z],
                c_bridge_v,
                dt,
                self.lossless_audit,
            );
            drive_h_imp += self.bridge.couple_horizontal_slice(
                slice,
                &mut self.body.top_bank,
                &self.body.bridge_h_acc[z],
                c_bridge_h,
                dt,
                self.lossless_audit,
            );
        }
        self.last_bridge_drive = (drive_v_imp, drive_h_imp);

        let (u_h_mid, bc_diss) = self.body.step_with_diss(dt);
        self.last_cavity_rad = -self.body.cav_rad_scale() * u_h_mid;
        if !self.lossless_audit {
            step_diss_j += bc_diss;
        }
        let ((p_l, p_r), room_diss, room_ext) =
            self.body
                .step_and_radiate_stereo(u_h_mid, mods.mic_wet, self.lossless_audit);
        if !self.lossless_audit {
            step_diss_j += room_diss;
            step_ext_work_j += room_ext;
        }

        self.sample_counter += 1;
        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j +=
            core::mem::take(&mut self.pending_external_work_j) + step_ext_work_j;

        let gain = self.output_gain * (0.70 + 0.60 * self.macros.resonator_brightness);
        (p_l * gain, p_r * gain)
    }

    /// Re-discretizes all strings, soundbox, 3D radiation rings, and room for `sample_rate_hz`.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("plucked engine sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.body.prepare(sample_rate_hz)
    }

    /// Resets dynamic state across all strings, soundbox, 3D radiation, room, and controls.
    pub fn reset(
        &mut self,
        string_params: &PluckedStringParams,
        mut beta_for: impl FnMut(&PluckedString) -> f64,
        idle_mute_s_inv: Option<f64>,
    ) {
        for st in self.strings.iter_mut() {
            let beta = beta_for(st);
            st.reset(string_params, beta);
            if let Some(rate) = idle_mute_s_inv
                && !self.lossless_audit
            {
                st.apply_release_damping(rate);
            }
        }
        self.body.reset();
        self.sample_counter = 0;
        self.pluck_seq = 0;
        self.last_plucked_string = self.default_last_string;
        self.last_channel_string = [None; 16];
        self.pedal = 0.0;
        self.pitch_bend_semi = 0.0;
        self.channel_bend_semi = [0.0; 16];
        self.expression = 1.0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.pending_external_work_j = 0.0;
        self.last_bridge_drive = (0.0, 0.0);
        self.last_cavity_rad = 0.0;
    }

    /// Releases held string(s) matching `note`, applying per-string passive damping rate.
    pub fn note_off(&mut self, note: u8, mut damp_rate_for: impl FnMut(&PluckedString) -> f64) {
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    let rate = damp_rate_for(st);
                    st.apply_release_damping(rate);
                }
            }
        }
    }

    /// Releases held string(s) matching `(channel, note)`, applying per-string passive damping rate.
    pub fn note_off_channel(
        &mut self,
        channel: u8,
        note: u8,
        mut damp_rate_for: impl FnMut(&PluckedString) -> f64,
    ) {
        let ch = channel & 0x0F;
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_channel == ch && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    let rate = damp_rate_for(st);
                    st.apply_release_damping(rate);
                }
            }
        }
    }

    /// Updates sustain pedal state in `[0, 1]`.
    #[inline]
    pub fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
        }
    }

    /// Applies a global pitch bend to every string, for instruments whose controller contract
    /// bends an entire chord rather than one active melody string.
    pub fn set_global_pitch_bend(&mut self, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        let bend = semitones.clamp(-12.0, 12.0);
        self.pitch_bend_semi = bend;
        self.channel_bend_semi[0] = bend;
        let mut work_j = 0.0;
        for st in &mut self.strings {
            work_j += st.update_tension_bend(st.base_press_semi, bend);
        }
        self.pending_external_work_j += work_j;
    }

    /// Applies live left-hand pitch bend exclusively to the single highest currently held
    /// melody string (falling back to the most recently plucked string), keeping bass drones
    /// and companion chord strings strictly unbent as on a real concert Guzheng or Pipa.
    pub fn set_pitch_bend(&mut self, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
        self.channel_bend_semi[0] = self.pitch_bend_semi;
        self.apply_bend_to_channel_target(0, self.pitch_bend_semi, true);
    }

    /// Applies per-channel MPE pitch bend exclusively to the highest currently held string
    /// owned by `channel` (falling back to the most recently plucked string on `channel`),
    /// leaving strings on all other MIDI channels strictly unperturbed.
    pub fn set_channel_pitch_bend(&mut self, channel: u8, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        let ch = channel & 0x0F;
        let clamped = semitones.clamp(-12.0, 12.0);
        self.channel_bend_semi[ch as usize] = clamped;
        if ch == 0 {
            self.pitch_bend_semi = clamped;
        }
        self.apply_bend_to_channel_target(ch, clamped, ch == 0);
    }

    fn apply_bend_to_channel_target(&mut self, ch: u8, semi: f64, fallback_global: bool) {
        let target_idx = self
            .strings
            .iter()
            .enumerate()
            .rev()
            .find(|(_, st)| st.key_down && st.active_channel == ch)
            .map(|(i, _)| i)
            .or_else(|| {
                self.last_channel_string[ch as usize].filter(|&idx| {
                    idx < self.strings.len() && self.strings[idx].active_channel == ch
                })
            })
            .or_else(|| {
                fallback_global.then_some(self.last_plucked_string.min(self.strings.len() - 1))
            });
        let mut work_j = 0.0_f64;
        for (i, st) in self.strings.iter_mut().enumerate() {
            if Some(i) == target_idx {
                work_j += st.update_tension_bend(st.base_press_semi, semi);
            } else if st.active_channel == ch && st.live_bend_semi != 0.0 {
                work_j += st.update_tension_bend(st.base_press_semi, 0.0);
            }
        }
        self.pending_external_work_j += work_j;
    }

    /// Updates expression multiplier in `[0, 1]`.
    #[inline]
    pub fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    /// Validates and updates [`MacroParams`], clearing feed-forward room memory on dry/wet transitions.
    /// Returns `true` when the caller should refresh instrument parameter caches.
    pub fn set_macros(&mut self, params: &MacroParams) -> bool {
        if !params.is_valid() {
            return false;
        }
        let was_dry = self.macros.room_mix <= 1e-6;
        let now_dry = params.room_mix <= 1e-6;
        self.macros = *params;
        if was_dry != now_dry || now_dry {
            self.body.room.reset();
        }
        true
    }

    /// Renders a stereo block in `f32`, resetting per-block dissipation and work ledgers.
    pub fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = core::mem::take(&mut self.pending_external_work_j);
        self.last_bridge_drive = (0.0, 0.0);
        self.last_cavity_rad = 0.0;
        let frames = out_left.len().min(out_right.len());
        for f in 0..frames {
            let (l, r) = self.step_frame_f64();
            out_left[f] = l as f32;
            out_right[f] = r as f32;
        }
    }

    /// Enables or disables Gate G2 lossless Hamiltonian audit mode across all primitives.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for st in self.strings.iter_mut() {
            st.set_lossless_audit(enabled);
        }
        self.body.set_lossless_audit(enabled);
    }

    /// Returns the instantaneous Port-Hamiltonian energy ledger.
    pub fn energy_ledger(&self) -> EnergyLedger {
        let mut linear_j = self.body.plate_and_cavity_energy_j();
        let mut nonlinear_j = 0.0_f64;
        for st in self.strings.iter() {
            let (sl, snl) = st.energies_j();
            linear_j += sl;
            nonlinear_j += snl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: self.body.fdn_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j + self.pending_external_work_j,
        }
    }

    /// Returns aggregated Gate G9 narrow-waist primitive execution counters.
    pub fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.bridge.usage_counters();
        total.merge(self.body.usage_counters());
        for st in self.strings.iter() {
            total.merge(st.usage_counters());
        }
        total
    }
}
