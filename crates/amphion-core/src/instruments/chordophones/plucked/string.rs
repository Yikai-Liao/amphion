//! Pure-SI 2-polarization stiff plucked string built strictly on [`ModalBank`],
//! Risse-Hélie-Bilbao (DAFx25) drift-regulated [`ModalNonlinearity::QuarticStretching`] SAV,
//! live real-time viscoelastic [`PluckExciter`], and optional unilateral
//! [`UnilateralBarrierBedSav`] fret/bridge contact barrier.

use super::spatial_nail_asperity;
use crate::phs::{
    ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization, ModalNonlinearity,
    PassiveSubsystem, PluckExciter, PrimitiveUsageCounters, UnilateralBarrierBedSav,
};
use std::f64::consts::PI;

/// Maximum live compliant pick/nail draw duration (`s`) before guaranteed release.
const MAX_LIVE_DRAW_SECONDS: f64 = 0.011;
/// Energy threshold below which an unplucked idle string sleeps in `O(1)` when not in lossless audit.
const IDLE_SLEEP_ENERGY_J: f64 = 1.0e-22;
/// Fast/slow decay constants (`s`) for the causal 2-stage alpha-pulse axial slip-release
/// soundboard shockwave (`f_shock = shock_slow_n - shock_fast_n`, peaking around `1.9 ms`).
const RELEASE_SHOCK_TAU_FAST_S: f64 = 0.0011;
const RELEASE_SHOCK_TAU_SLOW_S: f64 = 0.0036;
/// Minimum active release-shock threshold (`N`) before silencing in `O(1)`.
const RELEASE_SHOCK_EPS_N: f64 = 1.0e-9;

/// Static SI geometry & material properties of one open plucked string.
#[derive(Clone, Copy, Debug)]
pub struct PluckedStringSpec {
    /// Open MIDI pitch of the string.
    pub open_midi: u8,
    /// Open fundamental frequency (`Hz`).
    pub open_freq_hz: f64,
    /// Open speaking length between nut/`岳山` and bridge (`m`).
    pub open_length_m: f64,
    /// Linear mass density `mu` (`kg / m`).
    pub linear_mass_kg_m: f64,
    /// Nominal static tension `T_0` (`N`).
    pub tension_n: f64,
    /// Open-string bending stiffness inharmonicity coefficient `B`.
    pub inharm_b: f64,
    /// Effective axial stiffness `E * A` (`N`) for Kirchhoff-Carrier quartic SAV stretching.
    pub axial_ea_n: f64,
    /// True for helically wound bass strings (affects pick/nail micro-asperity wavelength).
    pub is_wound: bool,
}

/// Pure-SI physical runtime parameters governing string damping, SAV, fret barrier, and release.
#[derive(Clone, Copy, Debug)]
pub struct PluckedStringParams {
    /// Frequency-independent air/nut damping rate `sigma_0` (`s^-1`).
    pub sigma0_s_inv: f64,
    /// Linear frequency-proportional loss `sigma_1` (`s^-1 / kHz`).
    pub sigma1_s_inv_khz: f64,
    /// Quadratic viscoelastic internal polymer/wire loss `sigma_2` (`s^-1 / kHz^2`).
    pub hf_loss_s_inv_khz2: f64,
    /// Passive release/mute damping rate applied on `note_off` (`s^-1`).
    pub release_damp_s_inv: f64,
    /// Horizontal-to-vertical polarization detuning ratio `df / f`.
    pub pol_detune_ratio: f64,
    /// Effective axial stiffness ratio scaling `spec.axial_ea_n` (`0.05..1.5`).
    pub axial_ea_ratio: f64,
    /// Horizontal-to-vertical damping ratio (`0.45..0.95`, vertical drains faster into top plate).
    pub horiz_damp_ratio: f64,
    /// Optional fret/bridge unilateral barrier `(clearance_m, stiffness_n_m, x_fret_ratio)`.
    pub fret_barrier: Option<(f64, f64, f64)>,
}

/// Pure-SI per-note live pluck trigger parameters.
#[derive(Clone, Copy, Debug)]
pub struct PluckTriggerParams {
    /// Pluck velocity in `[0.05, 1.0]`.
    pub velocity: f64,
    /// Normalized pluck position `beta = x_pluck / L_active` in `[0.06, 0.485]`.
    pub beta: f64,
    /// Primary pick/flesh contact width (`m`).
    pub primary_width_m: f64,
    /// Crisp nail/pick-tip edge width (`m`, `<= primary_width_m`).
    pub edge_width_m: f64,
    /// Fraction of contact carried by crisp edge (`0.0..0.90`).
    pub edge_share: f64,
    /// Minimum slip release force (`N`) at pianissimo.
    pub force_min_n: f64,
    /// Maximum slip release force (`N`) at fortissimo.
    pub force_max_n: f64,
    /// Pick/nail viscoelastic contact stiffness (`N / m`).
    pub stiffness_n_m: f64,
    /// Pick/nail viscoelastic contact damping (`N*s / m`).
    pub damping_ns_m: f64,
    /// Nominal draw duration (`s`) before slip release.
    pub release_time_s: f64,
    /// Pluck polarization angle (`rad`, `0` = pure vertical into soundboard, `pi/2` = pure horizontal).
    pub angle_rad: f64,
    /// Brief passive pre-pluck contact damping duration (`s`) when re-plucking a vibrating string.
    pub plant_duration_s: f64,
    /// Passive modal damping rate (`s^-1`) during `plant_duration_s` (gentle for tremolo/yaozhi).
    pub plant_damp_s_inv: f64,
    /// Bending inharmonicity multiplier from macro (`1.0` default).
    pub inharm_mod: f64,
    /// Spatial winding/nail micro-asperity modulation depth (`0.0..0.28`).
    pub asperity_depth: f64,
}

/// One coupled 2-polarization pure-SI plucked string with live `PluckExciter` and fret barrier.
#[derive(Clone, Debug)]
pub struct PluckedString {
    /// Static open-string SI specification.
    pub spec: PluckedStringSpec,
    /// Number of vertical-polarization modes (SIMD-aligned multiple of 8).
    pub n_vert: usize,
    /// Number of horizontal-polarization modes carrying SAV (SIMD-aligned multiple of 8).
    pub n_horiz: usize,
    /// Currently active speaking length (`m`).
    pub active_length_m: f64,
    /// Currently assigned MIDI note.
    pub active_midi: u8,
    /// Current stopped fret offset (`0` for open string; `>0` for fretted Pipa/Guitar).
    pub active_fret: u8,
    /// Static tension-press semitone offset for Guzheng left-hand `按音` (`0.0` for open string).
    pub base_press_semi: f64,
    /// Live continuous pitch bend applied to this string (`semitones`).
    pub live_bend_semi: f64,
    /// Whether the note is currently held.
    pub key_down: bool,
    /// Monotonic allocation timestamp incremented on each pluck.
    pub last_pluck_seq: u64,
    /// Sample counter at the most recent pluck (for detecting rapid `摇指` / `轮指` re-plucks).
    pub last_pluck_sample: u64,
    /// Vertical-polarization (soundboard-normal) `ModalBank`.
    pub vert_bank: ModalBank,
    /// Horizontal-polarization (soundboard-parallel) `ModalBank` with DAFx25 SAV.
    pub horiz_bank: ModalBank,
    /// Live viscoelastic `PluckExciter`.
    pub pluck: PluckExciter,
    pluck_base_k: f64,
    pluck_slide_m: f64,
    pluck_grain_phase: f64,
    pluck_asperity_depth: f64,
    last_pluck_force_n: f64,
    shock_slow_n: f64,
    shock_fast_n: f64,
    pending_axial_bridge_force_n: f64,
    plant_steps_remaining: u16,
    plant_damp_s_inv: f64,
    pending_pluck: Option<(f64, f64, f64)>,
    draw_steps_remaining: u16,
    /// Optional passive unilateral fret-buzz barrier (`n_points = 1`).
    pub fret_bed: UnilateralBarrierBedSav,
    fret_enabled: bool,
    fret_x_ratio: f64,
    fret_disp_bound: f64,
    /// Pre-allocated distributed vertical pluck access.
    pub pluck_v_acc: ModalAccess,
    /// Pre-allocated distributed horizontal pluck access.
    pub pluck_h_acc: ModalAccess,
    /// Pre-allocated 1-point fret barrier access into `vert_bank`.
    pub fret_acc: [ModalAccess; 1],
    /// Exact continuum vertical bridge-slope force weights `(-1)^k sqrt(2T/L)/sqrt(1+Bk^2)`.
    pub bridge_v_beta: Box<[f64]>,
    /// Exact continuum horizontal bridge-slope force weights.
    pub bridge_h_beta: Box<[f64]>,
    pluck_v_raw: Box<[f64]>,
    pluck_h_raw: Box<[f64]>,
    fret_raw: Box<[f64]>,
    bridge_v_beta_raw: Box<[f64]>,
    bridge_h_beta_raw: Box<[f64]>,
    pol_v_raw: Box<[f64]>,
    pol_h_raw: Box<[f64]>,
    /// Cached unscaled vertical bridge-slope admittance `sum bridge_v_beta[k]^2`.
    pub bridge_v_y: f64,
    /// Cached unscaled horizontal bridge-slope admittance `sum bridge_h_beta[k]^2`.
    pub bridge_h_y: f64,
    /// Saddle vertical polarization cross-coupling access.
    pub pol_v_acc: ModalAccess,
    /// Saddle horizontal polarization cross-coupling access.
    pub pol_h_acc: ModalAccess,
    base_sigma_v: Box<[f64]>,
    base_sigma_h: Box<[f64]>,
    sample_rate_hz: f64,
    /// Active wake flag enabling `O(1)` skip for completely silent idle strings.
    awake: bool,
}

impl PluckedString {
    /// Constructs a pure-SI 2-polarization plucked string at `sample_rate_hz`.
    pub fn new(
        spec: PluckedStringSpec,
        params: &PluckedStringParams,
        n_vert: usize,
        n_horiz: usize,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let nv = n_vert.max(8);
        let nh = n_horiz.max(8).min(nv);
        let vert_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![spec.open_freq_hz; nv],
                sigma_s_inv: vec![1.0; nv],
                inv_mass: vec![1.0; nv],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let gamma: Vec<f64> = (0..nh)
            .map(|k| {
                let n = (k + 1) as f64;
                0.5 * (n * PI / spec.open_length_m).powi(2)
            })
            .collect();
        let alpha_kc =
            (params.axial_ea_ratio * spec.axial_ea_n / (2.0 * spec.open_length_m)).clamp(1.0, 4.0e6);
        let horiz_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![spec.open_freq_hz; nh],
                sigma_s_inv: vec![1.0; nh],
                inv_mass: vec![1.0; nh],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: Some(ModalNonlinearity::QuarticStretching {
                    alpha: alpha_kc,
                    shift_c0: 1.0e-9,
                    drift_lambda: 30.0,
                    gamma: gamma.into_boxed_slice(),
                    g_scratch: vec![0.0; nh].into_boxed_slice(),
                    r_sav: 0.0,
                }),
            },
            sample_rate_hz,
        )?;

        let zv = vec![0.0; nv];
        let zh = vec![0.0; nh];
        let (fret_enabled, fret_clear, fret_k, fret_x) = match params.fret_barrier {
            Some((c, k, x)) => (true, c.clamp(3.0e-4, 0.020), k.clamp(1.0e4, 4.0e7), x.clamp(0.02, 0.25)),
            None => (false, 0.015, 1.0e6, 0.06),
        };
        let mut fret_bed = UnilateralBarrierBedSav::new(1, fret_k, 1.8, 0.25);
        fret_bed.clearance_m[0] = fret_clear;

        let mut st = Self {
            spec,
            n_vert: nv,
            n_horiz: nh,
            active_length_m: spec.open_length_m,
            active_midi: spec.open_midi,
            active_fret: 0,
            base_press_semi: 0.0,
            live_bend_semi: 0.0,
            key_down: false,
            last_pluck_seq: 0,
            last_pluck_sample: 0,
            vert_bank,
            horiz_bank,
            pluck: PluckExciter::new(1_800.0, 0.08, 4.5, 0.55),
            pluck_base_k: 1_800.0,
            pluck_slide_m: 0.0,
            pluck_grain_phase: 0.0,
            pluck_asperity_depth: 0.14,
            last_pluck_force_n: 0.0,
            shock_slow_n: 0.0,
            shock_fast_n: 0.0,
            pending_axial_bridge_force_n: 0.0,
            plant_steps_remaining: 0,
            plant_damp_s_inv: 1_400.0,
            pending_pluck: None,
            draw_steps_remaining: 0,
            fret_bed,
            fret_enabled,
            fret_x_ratio: fret_x,
            fret_disp_bound: 0.0,
            pluck_v_acc: ModalAccess::from_normalized(&zv, nv.next_multiple_of(8)),
            pluck_h_acc: ModalAccess::from_normalized(&zh, nh.next_multiple_of(8)),
            fret_acc: [ModalAccess::from_normalized(&zv, nv.next_multiple_of(8))],
            bridge_v_beta: vec![0.0; nv].into_boxed_slice(),
            bridge_h_beta: vec![0.0; nh].into_boxed_slice(),
            pluck_v_raw: vec![0.0; nv].into_boxed_slice(),
            pluck_h_raw: vec![0.0; nh].into_boxed_slice(),
            fret_raw: vec![0.0; nv].into_boxed_slice(),
            bridge_v_beta_raw: vec![0.0; nv].into_boxed_slice(),
            bridge_h_beta_raw: vec![0.0; nh].into_boxed_slice(),
            pol_v_raw: vec![0.0; nv].into_boxed_slice(),
            pol_h_raw: vec![0.0; nh].into_boxed_slice(),
            bridge_v_y: 0.0,
            bridge_h_y: 0.0,
            pol_v_acc: ModalAccess::from_normalized(&zv, nv.next_multiple_of(8)),
            pol_h_acc: ModalAccess::from_normalized(&zh, nh.next_multiple_of(8)),
            base_sigma_v: vec![1.0; nv].into_boxed_slice(),
            base_sigma_h: vec![1.0; nh].into_boxed_slice(),
            sample_rate_hz,
            awake: false,
        };
        st.tune_fretted(spec.open_midi, params, 1.0, 1.0, 0.20, 0.003, 0.0012, 0.45);
        Ok(st)
    }

    /// Re-discretizes string modal banks for `sample_rate_hz` without heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.vert_bank.prepare(sample_rate_hz)?;
        self.horiz_bank.prepare(sample_rate_hz)?;
        self.sample_rate_hz = sample_rate_hz;
        self.sync_active_caches();
        Ok(())
    }

    /// Clears dynamic string, pluck, SAV, and barrier state without allocating.
    pub fn reset(&mut self, params: &PluckedStringParams, default_beta: f64) {
        self.key_down = false;
        self.last_pluck_seq = 0;
        self.last_pluck_sample = 0;
        self.base_press_semi = 0.0;
        self.live_bend_semi = 0.0;
        self.vert_bank.pitch_ratio = 1.0;
        self.horiz_bank.pitch_ratio = 1.0;
        self.vert_bank.reset();
        self.horiz_bank.reset();
        self.pluck.reset();
        self.pluck_slide_m = 0.0;
        self.pluck_grain_phase = 0.0;
        self.last_pluck_force_n = 0.0;
        self.shock_slow_n = 0.0;
        self.shock_fast_n = 0.0;
        self.pending_axial_bridge_force_n = 0.0;
        self.plant_steps_remaining = 0;
        self.pending_pluck = None;
        self.draw_steps_remaining = 0;
        self.fret_bed.reset();
        self.awake = false;
        self.tune_fretted(
            self.spec.open_midi,
            params,
            1.0,
            1.0,
            default_beta,
            0.003,
            0.0012,
            0.45,
        );
    }

    /// Returns `true` if this string has live pluck activity or non-negligible stored energy.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.awake
            || self.plant_steps_remaining > 0
            || self.pluck.engaged
            || self.shock_slow_n.abs() > RELEASE_SHOCK_EPS_N
            || self.shock_fast_n.abs() > RELEASE_SHOCK_EPS_N
    }

    /// Consumes the causal axial nail-scrape / slip-release bridge force (`N`) emitted by the
    /// most recent [`Self::step_local`] call (strictly `0.0` in lossless audit mode).
    #[inline]
    pub fn take_axial_bridge_force_n(&mut self) -> f64 {
        core::mem::take(&mut self.pending_axial_bridge_force_n)
    }

    /// Marks the string awake (used when coupled energy transfers sympathetically via the bridge).
    #[inline]
    pub fn wake(&mut self) {
        self.awake = true;
    }

    /// Returns `true` while right-hand preparation or live compliant draw is active.
    #[inline]
    pub fn is_pluck_active(&self) -> bool {
        self.plant_steps_remaining > 0 || self.pluck.engaged
    }

    /// Updates tension-press pitch ratio (`2^((base_press + live_bend)/12)`) strictly in place.
    #[inline]
    pub fn update_tension_bend(&mut self, base_press_semi: f64, live_bend_semi: f64) {
        self.base_press_semi = base_press_semi.clamp(-4.0, 7.0);
        self.live_bend_semi = live_bend_semi.clamp(-12.0, 12.0);
        let ratio = 2.0_f64.powf((self.base_press_semi + self.live_bend_semi) / 12.0);
        let prev_v = self.vert_bank.pitch_ratio;
        let prev_h = self.horiz_bank.pitch_ratio;
        self.vert_bank.set_pitch_ratio(ratio);
        self.horiz_bank.set_pitch_ratio(ratio);
        if self.vert_bank.pitch_ratio != prev_v || self.horiz_bank.pitch_ratio != prev_h {
            self.sync_active_caches();
        }
    }

    /// Retunes this string for a fretted MIDI note (`fret = midi - open_midi`) or open string
    /// (`fret == 0`) strictly in place.
    #[allow(clippy::too_many_arguments)]
    pub fn tune_fretted(
        &mut self,
        midi_note: u8,
        params: &PluckedStringParams,
        inharm_mod: f64,
        decay_mod: f64,
        beta: f64,
        primary_width_m: f64,
        edge_width_m: f64,
        edge_share: f64,
    ) {
        let clamped_midi = midi_note.max(self.spec.open_midi);
        let fret = clamped_midi - self.spec.open_midi;
        self.active_midi = clamped_midi;
        self.active_fret = fret;

        let f0 = self.spec.open_freq_hz * 2.0_f64.powf(f64::from(fret) / 12.0);
        let len_ratio = 2.0_f64.powf(-f64::from(fret) / 12.0);
        self.active_length_m = (self.spec.open_length_m * len_ratio).clamp(0.10, 1.35);
        let b_eff = (self.spec.inharm_b * inharm_mod) / (len_ratio * len_ratio).max(0.02);
        let stopped_damp = if fret > 0 { 1.15 } else { 1.0 };
        let detune = 1.0 + params.pol_detune_ratio.clamp(0.0, 0.005);
        let h_ratio = params.horiz_damp_ratio.clamp(0.35, 1.0);

        if let Some((c, k, x)) = params.fret_barrier {
            self.fret_enabled = true;
            self.fret_bed.clearance_m[0] = c.clamp(3.0e-4, 0.020);
            self.fret_bed.stiffness_k[0] = k.clamp(1.0e4, 4.0e7);
            self.fret_x_ratio = x.clamp(0.02, 0.25);
        } else {
            self.fret_enabled = false;
        }

        for k in 0..self.n_vert {
            let n = (k + 1) as f64;
            let hz = f0 * n * ((1.0 + b_eff * n * n) / (1.0 + b_eff)).sqrt();
            let f_khz = hz * 1.0e-3;
            let sig_base = params.sigma0_s_inv
                + params.sigma1_s_inv_khz * f_khz
                + params.hf_loss_s_inv_khz2 * f_khz * f_khz;
            let sig_v = (sig_base * decay_mod * stopped_damp).clamp(0.10, 900.0);
            self.vert_bank.freq_hz[k] = hz;
            self.vert_bank.sigma_s_inv[k] = sig_v;
            self.base_sigma_v[k] = sig_v;
            if k < self.n_horiz {
                self.horiz_bank.freq_hz[k] = hz * detune;
                let sig_h = (sig_v * h_ratio).clamp(0.08, 800.0);
                self.horiz_bank.sigma_s_inv[k] = sig_h;
                self.base_sigma_h[k] = sig_h;
            }
        }
        if let Some(ModalNonlinearity::QuarticStretching { alpha, gamma, .. }) =
            &mut self.horiz_bank.nonlinear
        {
            let inv_l = PI / self.active_length_m;
            for (k, slot) in gamma.iter_mut().take(self.n_horiz).enumerate() {
                let kn = (k + 1) as f64 * inv_l;
                *slot = 0.5 * kn * kn;
            }
            *alpha = (params.axial_ea_ratio * self.spec.axial_ea_n
                / (2.0 * self.active_length_m))
                .clamp(1.0, 4.0e6);
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
        self.rebuild_accesses(beta, b_eff, primary_width_m, edge_width_m, edge_share);
    }

    /// Rebuilds un-culled geometric pluck, fret, bridge-slope, and polarization vectors
    /// and synchronizes active Nyquist-masked caches strictly in place.
    pub fn rebuild_accesses(
        &mut self,
        beta: f64,
        b_eff: f64,
        primary_width_m: f64,
        edge_width_m: f64,
        edge_share: f64,
    ) {
        let len = self.active_length_m;
        let norm = (2.0 / (self.spec.linear_mass_kg_m * len)).sqrt();
        let beta = beta.clamp(0.05, 0.485);
        let w_prim = primary_width_m.clamp(0.0006, 0.030);
        let w_edge = edge_width_m.clamp(0.0004, w_prim);
        let a_edge = edge_share.clamp(0.0, 0.90);
        let a_prim = 1.0 - a_edge;
        let bridge_scale = (2.0 * self.spec.tension_n / len).sqrt();
        let x_fret = self.fret_x_ratio;

        self.fret_raw.fill(0.0);
        for k in 0..self.n_vert {
            let n = (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let kw_p = n * PI * w_prim / len;
            let kw_e = n * PI * w_edge / len;
            let w_patch =
                a_prim * (-0.5 * kw_p * kw_p).exp() + a_edge * (-0.5 * kw_e * kw_e).exp();
            self.pluck_v_raw[k] = norm * (PI * n * beta).sin() * w_patch;
            if self.fret_enabled {
                self.fret_raw[k] = norm * (PI * n * x_fret).sin();
            }
            let stiff_corr = (1.0 + b_eff * n * n).sqrt();
            self.bridge_v_beta_raw[k] = sign * bridge_scale / stiff_corr;
            self.pol_v_raw[k] = sign * (0.20 / n.powf(0.25));
        }
        for k in 0..self.n_horiz {
            let n = (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let kw_p = n * PI * w_prim / len;
            let kw_e = n * PI * w_edge / len;
            let w_patch =
                a_prim * (-0.5 * kw_p * kw_p).exp() + a_edge * (-0.5 * kw_e * kw_e).exp();
            self.pluck_h_raw[k] = norm * (PI * n * beta).sin() * w_patch;
            let stiff_corr = (1.0 + b_eff * n * n).sqrt();
            self.bridge_h_beta_raw[k] = sign * bridge_scale / stiff_corr;
            self.pol_h_raw[k] = sign * (0.20 / n.powf(0.25));
        }
        self.sync_active_caches();
    }

    /// Masks un-culled geometric coupling vectors against live `omega_prewarped[k] > 0.0`
    /// and recomputes bridge admittances, access norms, and fret displacement bounds with
    /// zero heap allocation.
    pub fn sync_active_caches(&mut self) {
        let (mut ev_p, mut eh_p, mut ef, mut ev_pol, mut eh_pol) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut y_bv, mut y_bh, mut fret_bound_sq) = (0.0, 0.0, 0.0);
        let v_pad = self.vert_bank.padded_len;
        let h_pad = self.horiz_bank.padded_len;

        for k in 0..self.n_vert {
            let w = self.vert_bank.omega_prewarped[k];
            if w > 0.0 {
                let sp = self.pluck_v_raw[k];
                let bv = self.bridge_v_beta_raw[k];
                let spol = self.pol_v_raw[k];
                self.pluck_v_acc.phi[k] = sp;
                self.bridge_v_beta[k] = bv;
                self.pol_v_acc.phi[k] = spol;
                ev_p += sp * sp;
                y_bv += bv * bv;
                ev_pol += spol * spol;
                if self.fret_enabled {
                    let sf = self.fret_raw[k];
                    self.fret_acc[0].phi[k] = sf;
                    ef += sf * sf;
                    let disp_w = sf / w;
                    fret_bound_sq += disp_w * disp_w;
                } else {
                    self.fret_acc[0].phi[k] = 0.0;
                }
            } else {
                self.pluck_v_acc.phi[k] = 0.0;
                self.bridge_v_beta[k] = 0.0;
                self.pol_v_acc.phi[k] = 0.0;
                self.fret_acc[0].phi[k] = 0.0;
            }
        }
        self.pluck_v_acc.phi[self.n_vert..v_pad].fill(0.0);
        self.fret_acc[0].phi[self.n_vert..v_pad].fill(0.0);
        self.pol_v_acc.phi[self.n_vert..v_pad].fill(0.0);

        for k in 0..self.n_horiz {
            if self.horiz_bank.omega_prewarped[k] > 0.0 {
                let sp = self.pluck_h_raw[k];
                let bh = self.bridge_h_beta_raw[k];
                let spol = self.pol_h_raw[k];
                self.pluck_h_acc.phi[k] = sp;
                self.bridge_h_beta[k] = bh;
                self.pol_h_acc.phi[k] = spol;
                eh_p += sp * sp;
                y_bh += bh * bh;
                eh_pol += spol * spol;
            } else {
                self.pluck_h_acc.phi[k] = 0.0;
                self.bridge_h_beta[k] = 0.0;
                self.pol_h_acc.phi[k] = 0.0;
            }
        }
        self.pluck_h_acc.phi[self.n_horiz..h_pad].fill(0.0);
        self.pol_h_acc.phi[self.n_horiz..h_pad].fill(0.0);

        self.bridge_v_y = y_bv;
        self.bridge_h_y = y_bh;
        self.fret_disp_bound = fret_bound_sq.sqrt();
        self.pluck_v_acc.eff_inv_mass = ev_p;
        self.pluck_h_acc.eff_inv_mass = eh_p;
        self.fret_acc[0].eff_inv_mass = ef;
        self.pol_v_acc.eff_inv_mass = ev_pol;
        self.pol_h_acc.eff_inv_mass = eh_pol;
        self.pluck_v_acc.window = 0..v_pad;
        self.pluck_h_acc.window = 0..h_pad;
        self.fret_acc[0].window = 0..v_pad;
        self.pol_v_acc.window = 0..v_pad;
        self.pol_h_acc.window = 0..h_pad;
    }

    /// Applies passive release damping on `note_off` (strictly increasing `sigma_s_inv`).
    pub fn apply_release_damping(&mut self, mute_rate_s_inv: f64) {
        let rate = mute_rate_s_inv.max(0.0);
        if rate <= 1e-6 {
            return;
        }
        for k in 0..self.n_vert {
            let hf_boost = 1.0 + 0.035 * (k as f64);
            self.vert_bank.sigma_s_inv[k] =
                (self.base_sigma_v[k] + rate * hf_boost).min(850.0);
            if k < self.n_horiz {
                self.horiz_bank.sigma_s_inv[k] =
                    (self.base_sigma_h[k] + 0.85 * rate * hf_boost).min(780.0);
            }
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    /// Restores active ringing damping rates (`base_sigma_v/h`) on fresh `note_on`.
    pub fn restore_open_damping(&mut self) {
        for k in 0..self.n_vert {
            self.vert_bank.sigma_s_inv[k] = self.base_sigma_v[k];
            if k < self.n_horiz {
                self.horiz_bank.sigma_s_inv[k] = self.base_sigma_h[k];
            }
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    /// Arms a live real-time viscoelastic pick/nail pluck executed inside [`Self::step_local`].
    pub fn trigger_pluck(&mut self, cfg: &PluckTriggerParams, lossless_audit: bool) {
        let vel = cfg.velocity.clamp(0.05, 1.0);
        let f_min = cfg.force_min_n.max(0.02);
        let f_max = cfg.force_max_n.max(f_min * 1.5);
        let f_slip_n = f_min * (f_max / f_min).powf(vel);

        let len = self.active_length_m;
        let len_ratio = (len / self.spec.open_length_m).max(0.15);
        let b_eff = (self.spec.inharm_b * cfg.inharm_mod) / (len_ratio * len_ratio);
        self.restore_open_damping();
        self.rebuild_accesses(
            cfg.beta,
            b_eff,
            cfg.primary_width_m,
            cfg.edge_width_m,
            cfg.edge_share,
        );

        let dt = 1.0 / self.sample_rate_hz;
        let y_eff = self
            .vert_bank
            .port_mobility(&self.pluck_v_acc, &self.pluck_v_acc)
            .max(
                self.horiz_bank
                    .port_mobility(&self.pluck_h_acc, &self.pluck_h_acc),
            )
            .max(1e-6);
        let c_stable_max = 0.55 / (0.5 * dt * y_eff);
        let k_stable_max = 0.35 / (0.25 * dt * dt * y_eff);
        let k_pluck = (cfg.stiffness_n_m * (0.82 + 0.36 * vel))
            .clamp(300.0, k_stable_max.min(12_000.0));
        let c_pluck = (cfg.damping_ns_m * (1.12 - 0.25 * vel))
            .clamp(0.01, c_stable_max.min(0.45));
        self.pluck.stiffness_k = k_pluck;
        self.pluck.damping_c = c_pluck;
        self.pluck_base_k = k_pluck;
        self.pluck_slide_m = 0.0;
        self.pluck_grain_phase += 1.618_033_988_75;
        self.pluck_asperity_depth = cfg.asperity_depth.clamp(0.0, 0.28);
        self.last_pluck_force_n = 0.0;
        self.pending_axial_bridge_force_n = 0.0;

        let beta = cfg.beta.clamp(0.05, 0.485);
        let k_string = self.spec.tension_n / (len * beta * (1.0 - beta)).max(1e-3);
        let k_eff = (k_pluck * k_string) / (k_pluck + k_string).max(1.0);
        let f0 = self.vert_bank.freq_hz[0].max(55.0);
        let draw_t = (cfg.release_time_s * (1.08 - 0.18 * vel))
            .max(0.38 / f0)
            .clamp(0.0007, 0.0075);
        let pull_vel = (f_slip_n / (k_eff * draw_t)).clamp(0.015, 9.0);
        self.draw_steps_remaining = (MAX_LIVE_DRAW_SECONDS * self.sample_rate_hz).round() as u16;
        self.fret_bed.reset();
        self.key_down = true;
        self.awake = true;

        if !lossless_audit
            && cfg.plant_duration_s > 0.0
            && cfg.plant_damp_s_inv > 1.0
            && self.total_energy_j() > 1e-8
        {
            self.pluck.engaged = false;
            self.plant_steps_remaining =
                ((cfg.plant_duration_s * self.sample_rate_hz).round() as u16).max(1);
            self.plant_damp_s_inv = cfg.plant_damp_s_inv;
            self.pending_pluck = Some((pull_vel, cfg.angle_rad, f_slip_n));
            self.set_plant_modal_damping(true);
        } else {
            self.plant_steps_remaining = 0;
            self.pending_pluck = None;
            self.arm_live_pluck(pull_vel, cfg.angle_rad, f_slip_n);
        }
    }

    fn set_plant_modal_damping(&mut self, active: bool) {
        if active {
            let add = self.plant_damp_s_inv;
            for k in 0..self.n_vert {
                self.vert_bank.sigma_s_inv[k] = (self.base_sigma_v[k] + add).min(6_000.0);
                if k < self.n_horiz {
                    self.horiz_bank.sigma_s_inv[k] = (self.base_sigma_h[k] + add).min(6_000.0);
                }
            }
        } else {
            self.restore_open_damping();
            return;
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    fn arm_live_pluck(&mut self, pull_vel: f64, angle: f64, f_slip_n: f64) {
        let (sin_a, cos_a) = angle.sin_cos();
        let w_v0 = self.vert_bank.current_port_displacement(&self.pluck_v_acc);
        let w_h0 = self.horiz_bank.current_port_displacement(&self.pluck_h_acc);
        self.last_pluck_force_n = 0.0;
        self.shock_slow_n = 0.0;
        self.shock_fast_n = 0.0;
        self.pluck.trigger(pull_vel, angle, f_slip_n);
        self.pluck.finger_pos_m = cos_a * w_v0 + sin_a * w_h0;
    }

    /// Advances vertical and horizontal string banks for one frame, returning exact analytical
    /// `(dissipated_j, external_work_j)`.
    pub fn step_local(&mut self, dt: f64, lossless_audit: bool) -> (f64, f64) {
        self.pending_axial_bridge_force_n = 0.0;
        if !lossless_audit && !self.is_active() {
            return (0.0, 0.0);
        }
        // 1. Live passive pre-pluck pick/nail contact damping.
        if self.plant_steps_remaining > 0 {
            let diss_v = self.vert_bank.step_exact_simd_with_dissipation(None);
            let diss_h = self.horiz_bank.step_nonlinear_sav_simd(dt);
            self.plant_steps_remaining -= 1;
            if self.plant_steps_remaining == 0 {
                self.set_plant_modal_damping(false);
                if let Some((pull_vel, angle, f_slip_n)) = self.pending_pluck.take() {
                    self.arm_live_pluck(pull_vel, angle, f_slip_n);
                }
            }
            return (if lossless_audit { 0.0 } else { diss_v + diss_h }, 0.0);
        }

        // 2. Live real-time viscoelastic pick/nail draw & slip release.
        if self.pluck.engaged {
            let mut asp = 0.0_f64;
            if !lossless_audit && self.pluck_asperity_depth > 0.0 {
                self.pluck_slide_m += self.pluck.finger_vel_m_s.abs() * dt;
                let lambda_m = if self.spec.is_wound { 0.000_24 } else { 0.000_16 };
                let ramp = (self.pluck_slide_m / 0.000_12).min(1.0);
                asp = spatial_nail_asperity(
                    self.pluck_slide_m / lambda_m + self.pluck_grain_phase * 7.13,
                );
                self.pluck.stiffness_k =
                    (self.pluck_base_k * (1.0 + self.pluck_asperity_depth * ramp * asp))
                        .clamp(0.45 * self.pluck_base_k, 1.50 * self.pluck_base_k);
            } else {
                self.pluck.stiffness_k = self.pluck_base_k;
            }
            let (fv, fh) = self.pluck.step_dual_pol(
                &mut self.vert_bank,
                &self.pluck_v_acc,
                &mut self.horiz_bank,
                &self.pluck_h_acc,
                dt,
            );
            let f_mag = fv.abs() + fh.abs();
            if self.pluck.engaged {
                self.last_pluck_force_n = self.last_pluck_force_n.max(f_mag);
                if !lossless_audit {
                    let mu_scrape = if self.spec.is_wound { 0.070 } else { 0.035 };
                    self.pending_axial_bridge_force_n = mu_scrape * f_mag * asp;
                }
            }
            let vv_mid = self.vert_bank.gather_port_velocity(&self.pluck_v_acc);
            let vh_mid = self.horiz_bank.gather_port_velocity(&self.pluck_h_acc);
            let mut ext_work_j = dt * (fv * vv_mid + fh * vh_mid);
            let diss_modal = if lossless_audit {
                0.0
            } else {
                self.vert_bank.midpoint_dissipation_j(dt)
                    + self.horiz_bank.midpoint_dissipation_j(dt)
            };
            self.draw_steps_remaining = self.draw_steps_remaining.saturating_sub(1);
            if self.draw_steps_remaining == 0 {
                self.pluck.engaged = false;
            }
            if !self.pluck.engaged {
                let sav_before = self.horiz_bank.sav_energy_j();
                self.horiz_bank.sync_sav_from_state();
                let sav_after = self.horiz_bank.sav_energy_j();
                ext_work_j += sav_after - sav_before;
                if !lossless_audit && self.last_pluck_force_n > 0.0 {
                    let amp = 0.032 * self.last_pluck_force_n;
                    self.shock_slow_n += amp;
                    self.shock_fast_n += amp;
                    self.shock_slow_n *= (-dt / RELEASE_SHOCK_TAU_SLOW_S).exp();
                    self.shock_fast_n *= (-dt / RELEASE_SHOCK_TAU_FAST_S).exp();
                } else {
                    self.shock_slow_n = 0.0;
                    self.shock_fast_n = 0.0;
                }
                self.last_pluck_force_n = 0.0;
            }
            return (diss_modal, ext_work_j);
        }

        // 3. Strictly unforced passive free decay (optional fret buzz + DAFx25 SAV).
        if !lossless_audit
            && (self.shock_slow_n.abs() > RELEASE_SHOCK_EPS_N
                || self.shock_fast_n.abs() > RELEASE_SHOCK_EPS_N)
        {
            self.pending_axial_bridge_force_n = self.shock_slow_n - self.shock_fast_n;
            self.shock_slow_n *= (-dt / RELEASE_SHOCK_TAU_SLOW_S).exp();
            self.shock_fast_n *= (-dt / RELEASE_SHOCK_TAU_FAST_S).exp();
        } else {
            self.shock_slow_n = 0.0;
            self.shock_fast_n = 0.0;
        }
        let diss_v = if !self.fret_enabled {
            self.vert_bank.step_exact_simd_with_dissipation(None)
        } else {
            let fret_clear = self.fret_bed.clearance_m[0];
            let r_rest = (2.0 * self.fret_bed.shift_c0).sqrt();
            let provably_clear = !lossless_audit
                && self.fret_bed.steps_executed > 0
                && (self.fret_bed.r_sav - r_rest).abs() <= 1e-12
                && {
                    let e_v = self.vert_bank.hamiltonian_energy_j();
                    self.fret_disp_bound * (2.0 * e_v).sqrt() < 0.75 * fret_clear
                };
            if provably_clear {
                self.vert_bank.step_exact_simd_with_dissipation(None)
            } else {
                let (w_n, v_b0) = if !lossless_audit {
                    let wn = self.vert_bank.current_port_displacement(&self.fret_acc[0]);
                    if -wn > 0.5 * fret_clear {
                        self.vert_bank.predict_midpoint_simd(dt);
                        (wn, self.vert_bank.gather_port_velocity(&self.fret_acc[0]))
                    } else {
                        (wn, 0.0)
                    }
                } else {
                    (0.0, 0.0)
                };
                let contact_f = self
                    .fret_bed
                    .step_bed_modal(&mut self.vert_bank, &self.fret_acc, dt);
                let diss_v_modal = self.vert_bank.midpoint_dissipation_j(dt);
                let diss_fret_hc = if !lossless_audit && contact_f > 0.0 {
                    let delta_pred = -(w_n + 0.5 * dt * v_b0) - fret_clear;
                    if delta_pred > 0.0 {
                        let r_hc = self.fret_bed.damping_eta[0]
                            * self.fret_bed.stiffness_k[0]
                            * delta_pred.powf(self.fret_bed.exponent_p[0]);
                        let v_mid = self.vert_bank.gather_port_velocity(&self.fret_acc[0]);
                        dt * r_hc * v_mid * v_mid
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                diss_v_modal + diss_fret_hc
            }
        };

        let diss_h = self.horiz_bank.step_nonlinear_sav_simd(dt);
        if !lossless_audit && !self.key_down && self.total_energy_j() < IDLE_SLEEP_ENERGY_J {
            self.vert_bank.reset();
            self.horiz_bank.reset();
            self.awake = false;
        }
        (if lossless_audit { 0.0 } else { diss_v + diss_h }, 0.0)
    }

    /// Enables or disables lossless Hamiltonian audit mode across all string primitives.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.vert_bank.set_lossless_audit(enabled);
        self.horiz_bank.set_lossless_audit(enabled);
        self.pluck.lossless_audit = enabled;
        self.fret_bed.lossless_audit = enabled;
        if enabled {
            self.last_pluck_force_n = 0.0;
            self.shock_slow_n = 0.0;
            self.shock_fast_n = 0.0;
            self.pending_axial_bridge_force_n = 0.0;
        }
    }

    /// Returns `(linear_j, sav_and_fret_nonlinear_j)` stored in this string.
    #[inline]
    pub fn energies_j(&self) -> (f64, f64) {
        let h_sav = self.horiz_bank.sav_energy_j();
        let h_lin = (self.horiz_bank.hamiltonian_energy_j() - h_sav).max(0.0);
        let linear = self.vert_bank.hamiltonian_energy_j() + h_lin;
        let nonlinear = h_sav + self.fret_bed.hamiltonian_energy_j();
        (linear, nonlinear)
    }

    /// Total stored acoustic energy in this string (`J`).
    #[inline]
    pub fn total_energy_j(&self) -> f64 {
        let (l, nl) = self.energies_j();
        l + nl
    }

    /// Returns Gate G9 narrow-waist primitive execution counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.vert_bank.usage_counters();
        c.merge(self.horiz_bank.usage_counters());
        c.exciter_steps += self.pluck.steps_executed + self.fret_bed.steps_executed;
        c
    }
}
