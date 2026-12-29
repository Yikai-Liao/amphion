//! 2-polarization classical nylon/wound guitar string built on [`ModalBank`],
//! Risse-Hélie-Bilbao (DAFx25) drift-regulated [`ModalNonlinearity::QuarticStretching`] SAV,
//! live real-time distributed flesh+nail viscoelastic [`PluckExciter`] (with passive
//! right-hand preparation planting before draw), exact continuum bridge-slope force vectors
//! (`F_bridge = -T dy/dx`), and passive unilateral [`UnilateralBarrierBedSav`] fret-buzz
//! barriers with analytical per-step dissipation and external port work.

use super::params::{GuitarPhysicalParams, GuitarStringSpec};
use crate::phs::{
    ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization, ModalNonlinearity,
    PassiveSubsystem, PluckExciter, PrimitiveUsageCounters, UnilateralBarrierBedSav,
};
use std::f64::consts::PI;

/// Vertical-polarization modes per classical guitar string (multiple of `SIMD_PAD = 8`).
pub const GUITAR_VERT_MODES: usize = 56;
/// Horizontal-polarization modes carrying DAFx25 drift-regulated SAV (multiple of `SIMD_PAD = 8`).
pub const GUITAR_HORIZ_MODES: usize = 24;
/// Maximum live compliant draw frames (`~12 ms` at 48 kHz) before guaranteed release.
const MAX_LIVE_DRAW_SECONDS: f64 = 0.012;
/// Brief right-hand fingertip flesh preparation planting duration (`s`) when re-plucking
/// an already-vibrating string (smooth passive viscoelastic modal contact damping, zero click).
const PLANT_PREP_SECONDS: f64 = 0.0016;
/// Passive fingertip-flesh contact modal damping rate (`s^-1`) applied smoothly during
/// `PLANT_PREP_SECONDS` to arrest residual string motion cleanly before live draw begins.
const PLANT_MODAL_SIGMA_S_INV: f64 = 2_600.0;

/// One coupled 2-polarization classical nylon guitar string with live pluck & fret-buzz exciters.
#[derive(Clone, Debug)]
pub struct GuitarString {
    /// Static SI string geometry and material parameters.
    pub spec: GuitarStringSpec,
    /// Currently active vibrating length (`m`).
    pub active_length_m: f64,
    /// Currently stopped MIDI note (`spec.open_midi` when open).
    pub active_midi: u8,
    /// Current stopped fret number (`0` = open string).
    pub active_fret: u8,
    /// Whether the note is currently held by MIDI note-on.
    pub key_down: bool,
    /// Monotonic age stamp incremented on each pluck for guitarist string allocation.
    pub last_pluck_seq: u64,
    /// Vertical-polarization (top-plate normal) `ModalBank`.
    pub vert_bank: ModalBank,
    /// Horizontal-polarization (top-plate parallel) `ModalBank` with DAFx25 SAV stretching.
    pub horiz_bank: ModalBank,
    /// Live real-time viscoelastic fingertip+nail tirando/apoyando pluck exciter.
    pub pluck: PluckExciter,
    /// Base fingertip+nail contact stiffness (`N / m`) for spatial winding/nylon asperity modulation.
    pluck_base_k: f64,
    /// Cumulative finger-on-string micro-slide distance (`m`) during active live draw.
    pluck_slide_m: f64,
    /// Monotonic deterministic pluck grain phase seed incremented per note-on.
    pluck_grain_phase: f64,
    /// Remaining live right-hand flesh preparation frames before draw begins.
    plant_steps_remaining: u16,
    /// Armed `(pull_vel, angle, slip_threshold_n)` waiting on preparation completion.
    pending_pluck: Option<(f64, f64, f64)>,
    /// Remaining live draw frame budget guaranteeing finite release duration.
    draw_steps_remaining: u16,
    /// Primary downstream unilateral fret-buzz barrier (`n_points = 1` for exact G3 passivity).
    pub fret_bed: UnilateralBarrierBedSav,
    /// Pre-allocated vertical distributed flesh+nail pluck access vector.
    pub pluck_v_acc: ModalAccess,
    /// Pre-allocated horizontal distributed flesh+nail pluck access vector.
    pub pluck_h_acc: ModalAccess,
    /// Pre-allocated 1-point downstream fret barrier access into `vert_bank`.
    pub fret_acc: [ModalAccess; 1],
    /// Exact continuum vertical bridge-slope force weights `(-1)^k sqrt(2 T / L) / sqrt(1 + B k^2)` (`N / sqrt(J)`).
    pub bridge_v_beta: Box<[f64]>,
    /// Exact continuum horizontal bridge-slope force weights (`N / sqrt(J)`).
    pub bridge_h_beta: Box<[f64]>,
    /// Cached unscaled vertical bridge-slope port admittance `sum_{active} bridge_v_beta[k]^2`.
    pub bridge_v_y: f64,
    /// Cached unscaled horizontal bridge-slope port admittance `sum_{active} bridge_h_beta[k]^2`.
    pub bridge_h_y: f64,
    /// Exact Cauchy-Schwarz displacement bound `sqrt(sum (phi_fret[k] / omega[k])^2)` (`m / sqrt(J)`)
    /// proving zero unilateral fret contact whenever `fret_disp_bound * sqrt(2 E_vert) < 0.75 * clearance`.
    fret_disp_bound: f64,
    /// Pre-allocated vertical velocity cross-coupling access at saddle (for `v <-> h` polarization coupling).
    pub pol_v_acc: ModalAccess,
    /// Pre-allocated horizontal velocity cross-coupling access at saddle.
    pub pol_h_acc: ModalAccess,
    /// Cached base vertical damping rates before release-mute damping (`s^-1`).
    base_sigma_v: Box<[f64]>,
    /// Cached base horizontal damping rates before release-mute damping (`s^-1`).
    base_sigma_h: Box<[f64]>,
    /// Current sample rate (`Hz`).
    sample_rate_hz: f64,
}

impl GuitarString {
    /// Constructs a classical guitar string from verified SI parameters at `sample_rate_hz`.
    pub fn new(
        spec: GuitarStringSpec,
        params: &GuitarPhysicalParams,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let vert_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![spec.open_freq_hz; GUITAR_VERT_MODES],
                sigma_s_inv: vec![1.0; GUITAR_VERT_MODES],
                inv_mass: vec![1.0; GUITAR_VERT_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;

        let gamma: Vec<f64> = (0..GUITAR_HORIZ_MODES)
            .map(|k| {
                let n = (k + 1) as f64;
                0.5 * (n * PI / spec.open_length_m).powi(2)
            })
            .collect();
        let alpha_kc =
            params.string_sav_alpha_scale * spec.axial_ea_n / (2.0 * spec.open_length_m);
        let horiz_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![spec.open_freq_hz; GUITAR_HORIZ_MODES],
                sigma_s_inv: vec![1.0; GUITAR_HORIZ_MODES],
                inv_mass: vec![1.0; GUITAR_HORIZ_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: Some(ModalNonlinearity::QuarticStretching {
                    alpha: alpha_kc.clamp(1.0, 2.0e6),
                    shift_c0: 1.0e-9,
                    drift_lambda: 30.0,
                    gamma: gamma.into_boxed_slice(),
                    g_scratch: vec![0.0; GUITAR_HORIZ_MODES].into_boxed_slice(),
                    r_sav: 0.0,
                }),
            },
            sample_rate_hz,
        )?;

        let zv = vec![0.0; GUITAR_VERT_MODES];
        let zh = vec![0.0; GUITAR_HORIZ_MODES];
        let pluck_v_acc = ModalAccess::from_normalized(&zv, vert_bank.padded_len);
        let pluck_h_acc = ModalAccess::from_normalized(&zh, horiz_bank.padded_len);
        let fret_acc = [ModalAccess::from_normalized(&zv, vert_bank.padded_len)];
        let pol_v_acc = ModalAccess::from_normalized(&zv, vert_bank.padded_len);
        let pol_h_acc = ModalAccess::from_normalized(&zh, horiz_bank.padded_len);

        let angle = if spec.is_wound_bass {
            params.pluck_angle_apoyando
        } else {
            params.pluck_angle_tirando
        };
        let pluck = PluckExciter::new(
            params.pluck_stiffness_k,
            params.pluck_damping_c,
            params.pluck_force_max_n,
            angle,
        );
        let mut fret_bed = UnilateralBarrierBedSav::new(1, params.fret_stiffness_k, 1.8, 0.25);
        fret_bed.clearance_m[0] = params.fret_clearance_mm * 1.0e-3;

        let mut st = Self {
            spec,
            active_length_m: spec.open_length_m,
            active_midi: spec.open_midi,
            active_fret: 0,
            key_down: false,
            last_pluck_seq: 0,
            vert_bank,
            horiz_bank,
            pluck,
            pluck_base_k: params.pluck_stiffness_k,
            pluck_slide_m: 0.0,
            pluck_grain_phase: 0.0,
            plant_steps_remaining: 0,
            pending_pluck: None,
            draw_steps_remaining: 0,
            fret_bed,
            pluck_v_acc,
            pluck_h_acc,
            fret_acc,
            bridge_v_beta: vec![0.0; GUITAR_VERT_MODES].into_boxed_slice(),
            bridge_h_beta: vec![0.0; GUITAR_HORIZ_MODES].into_boxed_slice(),
            bridge_v_y: 0.0,
            bridge_h_y: 0.0,
            fret_disp_bound: 0.0,
            pol_v_acc,
            pol_h_acc,
            base_sigma_v: vec![1.0; GUITAR_VERT_MODES].into_boxed_slice(),
            base_sigma_h: vec![1.0; GUITAR_HORIZ_MODES].into_boxed_slice(),
            sample_rate_hz,
        };
        st.apply_params(params, 1.0, 1.0, 0.0);
        st.tune_to_midi(spec.open_midi, params, 1.0, 1.0, 0.0);
        Ok(st)
    }

    /// Re-discretizes string modal banks for `sample_rate_hz` without heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.vert_bank.prepare(sample_rate_hz)?;
        self.horiz_bank.prepare(sample_rate_hz)?;
        Ok(())
    }

    /// Resets dynamic string, pluck, SAV, and fret barrier state without allocating.
    pub fn reset(&mut self, params: &GuitarPhysicalParams) {
        self.key_down = false;
        self.last_pluck_seq = 0;
        self.vert_bank.pitch_ratio = 1.0;
        self.horiz_bank.pitch_ratio = 1.0;
        self.vert_bank.reset();
        self.horiz_bank.reset();
        self.pluck.reset();
        self.pluck_slide_m = 0.0;
        self.pluck_grain_phase = 0.0;
        self.plant_steps_remaining = 0;
        self.pending_pluck = None;
        self.draw_steps_remaining = 0;
        self.fret_bed.reset();
        self.tune_to_midi(self.spec.open_midi, params, 1.0, 1.0, 0.0);
    }

    /// Updates pluck, fret-buzz, and SAV stiffness parameters strictly in place.
    pub fn apply_params(
        &mut self,
        params: &GuitarPhysicalParams,
        inharm_mod: f64,
        decay_mod: f64,
        dist_offset_m: f64,
    ) {
        self.pluck.stiffness_k = params.pluck_stiffness_k;
        self.pluck.damping_c = params.pluck_damping_c;
        self.fret_bed.clearance_m[0] = params.fret_clearance_mm * 1.0e-3;
        self.fret_bed.stiffness_k[0] = params.fret_stiffness_k;
        if let Some(ModalNonlinearity::QuarticStretching { alpha, .. }) =
            &mut self.horiz_bank.nonlinear
        {
            let raw = params.string_sav_alpha_scale
                * self.spec.axial_ea_n
                / (2.0 * self.active_length_m.max(0.15));
            *alpha = raw.clamp(1.0, 2.0e6);
        }
        let midi = self.active_midi;
        self.tune_to_midi(midi, params, inharm_mod, decay_mod, dist_offset_m);
    }

    /// Stops this string to `midi_note` and rebuilds stiff nylon modal tables, bridge-slope
    /// vectors, and spatial accesses strictly in place.
    pub fn tune_to_midi(
        &mut self,
        midi_note: u8,
        params: &GuitarPhysicalParams,
        inharm_mod: f64,
        decay_mod: f64,
        dist_offset_m: f64,
    ) {
        let clamped_midi = midi_note.max(self.spec.open_midi);
        let fret = clamped_midi - self.spec.open_midi;
        self.active_midi = clamped_midi;
        self.active_fret = fret;

        let f0 = 440.0 * 2.0_f64.powf((f64::from(clamped_midi) - 69.0) / 12.0);
        let len_ratio = 2.0_f64.powf(-(f64::from(fret)) / 12.0);
        self.active_length_m = (self.spec.open_length_m * len_ratio).clamp(0.14, 0.72);
        let b_eff = (self.spec.inharm_b * inharm_mod) / (len_ratio * len_ratio);
        let stopped_damp = if fret > 0 { 1.18 } else { 1.0 };
        let detune = 1.0 + params.string_pol_detune;
        // Woodhouse (2004) / Chaigne nylon viscoelastic loss physics:
        // authentic singing concert nylon sustain (T60 ~ 4-7 s on fundamentals at scale ~ 1.5)
        // with natural linear + quadratic internal polymer loss (singing H2-H8 harmonic bloom).
        let base_visco = if self.spec.is_wound_bass {
            1.15e-7
        } else {
            1.90e-7
        };
        let (base_s0, base_s1) = if self.spec.is_wound_bass {
            (0.42, 1.05e-3)
        } else {
            (0.38, 0.95e-3)
        };

        for k in 0..GUITAR_VERT_MODES {
            let n = (k + 1) as f64;
            let hz = f0 * n * (1.0 + b_eff * n * n).sqrt();
            let sig_base = base_s0
                + base_s1 * hz
                + base_visco * hz * hz * params.string_hf_loss_scale;
            let sig_v = (sig_base * params.string_damping_scale * decay_mod * stopped_damp)
                .clamp(0.25, 620.0);
            self.vert_bank.freq_hz[k] = hz;
            self.vert_bank.sigma_s_inv[k] = sig_v;
            self.base_sigma_v[k] = sig_v;
            if k < GUITAR_HORIZ_MODES {
                self.horiz_bank.freq_hz[k] = hz * detune;
                // Horizontal polarization couples less strongly into the top plate -> warm aftersound.
                let sig_h = (sig_v * 0.58).clamp(0.18, 520.0);
                self.horiz_bank.sigma_s_inv[k] = sig_h;
                self.base_sigma_h[k] = sig_h;
            }
        }
        // Update SAV modal strain weights gamma_k = 0.5 * (n * pi / L_active)^2 and alpha_kc.
        if let Some(ModalNonlinearity::QuarticStretching { alpha, gamma, .. }) =
            &mut self.horiz_bank.nonlinear
        {
            let inv_l = PI / self.active_length_m;
            for (k, slot) in gamma.iter_mut().take(GUITAR_HORIZ_MODES).enumerate() {
                let kn = (k + 1) as f64 * inv_l;
                *slot = 0.5 * kn * kn;
            }
            *alpha = (params.string_sav_alpha_scale * self.spec.axial_ea_n
                / (2.0 * self.active_length_m))
                .clamp(1.0, 2.0e6);
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
        self.rebuild_accesses(
            params,
            dist_offset_m,
            b_eff,
            params.pluck_flesh_width_m,
            params.pluck_nail_width_m,
            0.22,
        );
    }

    /// Applies passive finger-lift / right-hand touch damping on `note_off` (strictly
    /// increasing `sigma_s_inv`, zero clicks, exact analytical dissipation).
    ///
    /// Fretted notes damp smoothly on left-hand finger lift while open strings preserve
    /// natural *campanella* / *let vibrare* sustain until re-plucked or planted.
    pub fn apply_release_damping(&mut self, mute_rate_s_inv: f64) {
        let rate = mute_rate_s_inv.max(0.0);
        // Fretted notes experience natural left-hand finger-lift flesh contact behind the fret;
        // open strings receive gentle right-hand touch damping on explicit note_off while still
        // preserving smooth ~350 ms *campanella* ring.
        let eff_add = if self.active_fret == 0 {
            0.48 * rate
        } else {
            1.00 * rate
        };
        for k in 0..GUITAR_VERT_MODES {
            let hf_boost = 1.0 + 0.04 * (k as f64);
            self.vert_bank.sigma_s_inv[k] =
                (self.base_sigma_v[k] + eff_add * hf_boost).min(750.0);
            if k < GUITAR_HORIZ_MODES {
                self.horiz_bank.sigma_s_inv[k] =
                    (self.base_sigma_h[k] + 0.85 * eff_add * hf_boost).min(680.0);
            }
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    /// Computes normalized pluck position `beta = x_pluck_m / L_active` from physical SI
    /// saddle distance (`m`), naturally moving *sul tasto* toward midpoint on fretted notes.
    #[inline]
    fn pluck_beta(&self, params: &GuitarPhysicalParams, dist_offset_m: f64) -> f64 {
        let x_m = (params.pluck_distance_m + dist_offset_m).clamp(0.055, 0.30);
        (x_m / self.active_length_m).clamp(0.08, 0.485)
    }

    /// Rebuilds distributed dual-contact flesh+nail pluck accesses, fret barrier access,
    /// exact continuum bridge-slope vectors `bridge_v_beta` / `bridge_h_beta`, and saddle cross-accesses.
    ///
    /// Models authentic classical guitar right-hand anatomy (Pavlidou & Richardson 1995; Woodhouse 2004):
    /// simultaneous wide fingertip flesh pad (`flesh_width_m`) carrying warm low/mid deflection and
    /// crisp keratin fingernail edge (`nail_width_m`) carrying `nail_share` of upper presence/air.
    pub fn rebuild_accesses(
        &mut self,
        params: &GuitarPhysicalParams,
        dist_offset_m: f64,
        b_eff: f64,
        flesh_width_m: f64,
        nail_width_m: f64,
        nail_share: f64,
    ) {
        let len = self.active_length_m;
        let norm = (2.0 / (self.spec.linear_mass_kg_m * len)).sqrt();
        let beta = self.pluck_beta(params, dist_offset_m);
        let w_flesh = flesh_width_m.clamp(0.0015, 0.030);
        let w_nail = nail_width_m.clamp(0.0005, w_flesh);
        let a_nail = nail_share.clamp(0.0, 0.55);
        let a_flesh = 1.0 - a_nail;
        // Exact continuum bridge transverse force per unit modal energy coordinate q_k:
        // F_bridge = -T dy/dx|_{x=L} = -sum (-1)^k * sqrt(2 T / L) / sqrt(1 + B k^2) * q_k.
        let bridge_scale = (2.0 * self.spec.tension_n / len).sqrt();

        self.pluck_v_acc.phi.fill(0.0);
        self.pluck_h_acc.phi.fill(0.0);
        self.fret_acc[0].phi.fill(0.0);
        self.pol_v_acc.phi.fill(0.0);
        self.pol_h_acc.phi.fill(0.0);
        self.bridge_v_beta.fill(0.0);
        self.bridge_h_beta.fill(0.0);

        let (mut ev_p, mut eh_p, mut ef, mut ev_pol, mut eh_pol) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut y_bv, mut y_bh, mut fret_bound_sq) = (0.0, 0.0, 0.0);
        // Downstream buzz fret sits ~1 semitone (5.6%) past the stopped fret.
        let x_fret = 0.056_f64;

        for k in 0..GUITAR_VERT_MODES {
            let w = self.vert_bank.omega_prewarped[k];
            if w <= 0.0 {
                continue;
            }
            let n = (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let kw_f = n * PI * w_flesh / len;
            let kw_n = n * PI * w_nail / len;
            let w_patch = a_flesh * (-0.5 * kw_f * kw_f).exp() + a_nail * (-0.5 * kw_n * kw_n).exp();
            let sp = norm * (PI * n * beta).sin() * w_patch;
            self.pluck_v_acc.phi[k] = sp;
            ev_p += sp * sp;

            let sf = norm * (PI * n * x_fret).sin();
            self.fret_acc[0].phi[k] = sf;
            ef += sf * sf;
            let disp_w = sf / w;
            fret_bound_sq += disp_w * disp_w;

            let stiff_corr = (1.0 + b_eff * n * n).sqrt();
            let bv = sign * bridge_scale / stiff_corr;
            self.bridge_v_beta[k] = bv;
            y_bv += bv * bv;

            let spol = sign * (0.22 / n.powf(0.25));
            self.pol_v_acc.phi[k] = spol;
            ev_pol += spol * spol;
        }
        for k in 0..GUITAR_HORIZ_MODES {
            if self.horiz_bank.omega_prewarped[k] <= 0.0 {
                continue;
            }
            let n = (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let kw_f = n * PI * w_flesh / len;
            let kw_n = n * PI * w_nail / len;
            let w_patch = a_flesh * (-0.5 * kw_f * kw_f).exp() + a_nail * (-0.5 * kw_n * kw_n).exp();
            let sp = norm * (PI * n * beta).sin() * w_patch;
            self.pluck_h_acc.phi[k] = sp;
            eh_p += sp * sp;

            let stiff_corr = (1.0 + b_eff * n * n).sqrt();
            let bh = sign * bridge_scale / stiff_corr;
            self.bridge_h_beta[k] = bh;
            y_bh += bh * bh;

            let spol = sign * (0.22 / n.powf(0.25));
            self.pol_h_acc.phi[k] = spol;
            eh_pol += spol * spol;
        }
        self.bridge_v_y = y_bv;
        self.bridge_h_y = y_bh;
        self.fret_disp_bound = fret_bound_sq.sqrt();
        self.pluck_v_acc.eff_inv_mass = ev_p;
        self.pluck_h_acc.eff_inv_mass = eh_p;
        self.fret_acc[0].eff_inv_mass = ef;
        self.pol_v_acc.eff_inv_mass = ev_pol;
        self.pol_h_acc.eff_inv_mass = eh_pol;
        self.pluck_v_acc.window = 0..self.vert_bank.padded_len;
        self.pluck_h_acc.window = 0..self.horiz_bank.padded_len;
        self.fret_acc[0].window = 0..self.vert_bank.padded_len;
        self.pol_v_acc.window = 0..self.vert_bank.padded_len;
        self.pol_h_acc.window = 0..self.horiz_bank.padded_len;
    }

    /// Arms a **live real-time** classical guitar pluck (Pavlidou & Richardson 1995; Woodhouse 2004)
    /// executed inside [`Self::step_local`] while coupled live to the bridge saddle and spruce
    /// soundboard:
    /// 1. When re-plucking a currently vibrating string, a brief passive viscoelastic fingertip-flesh
    ///    preparation contact (`~1.8 ms`) smoothly damps residual velocity without clicks.
    /// 2. Live [`PluckExciter::step_dual_pol`] draws the string over `pluck.release_time_s` with
    ///    velocity-coupled flesh-to-nail contact width and releases naturally at `f_slip_n`.
    pub fn trigger_pluck(
        &mut self,
        velocity: f64,
        params: &GuitarPhysicalParams,
        hardness_mod: f64,
        dist_offset_m: f64,
        inharm_mod: f64,
        lossless_audit: bool,
    ) {
        let vel = velocity.clamp(0.05, 1.0);
        // Weber-Fechner SI pluck force span [force_min_n, force_max_n] (Newtons, zero curve hacks).
        let f_min = params.pluck_force_min_n.max(0.02);
        let f_max = params.pluck_force_max_n.max(f_min * 1.5);
        let f_slip_n = f_min * (f_max / f_min).powf(vel);

        // Right-hand shifts slightly closer to the saddle on fortissimo accents (SI meters),
        // and stronger plucks engage firmer fingernail core vs wider fingertip flesh pad.
        let vel_dist_shift_m = -params.pluck_vel_shift_m * (vel - 0.50);
        let len = self.active_length_m;
        let len_ratio = len / self.spec.open_length_m;
        let b_eff = (self.spec.inharm_b * inharm_mod) / (len_ratio * len_ratio).max(0.04);
        // Thumb (`p`) on wound bass strings presents a wider fleshy pad (~1.35x) than treble
        // fingers (`i, m`) on thin nylon trebles, while firmer velocities engage slightly more
        // keratin fingernail edge (`nail_share ~ 0.14..0.34`).
        let digit_scale = if self.spec.is_wound_bass { 1.35 } else { 1.0 };
        let flesh_w = params.pluck_flesh_width_m * digit_scale;
        let nail_w = (params.pluck_nail_width_m * digit_scale).min(flesh_w);
        let nail_share =
            ((0.35 + 0.33 * vel) * hardness_mod.clamp(0.5, 2.0)).clamp(0.18, 0.70);
        self.rebuild_accesses(
            params,
            dist_offset_m + vel_dist_shift_m,
            b_eff,
            flesh_w,
            nail_w,
            nail_share,
        );

        let angle = if self.spec.is_wound_bass {
            params.pluck_angle_apoyando
        } else {
            params.pluck_angle_tirando
        };
        let dt = 1.0 / self.sample_rate_hz;
        let y_eff = self.vert_bank.port_mobility(&self.pluck_v_acc, &self.pluck_v_acc)
            .max(self.horiz_bank.port_mobility(&self.pluck_h_acc, &self.pluck_h_acc))
            .max(1e-6);
        // Explicit midpoint contact stability guard across 44.1 / 48 / 96 kHz and all frets.
        let c_stable_max = 0.55 / (0.5 * dt * y_eff);
        let k_stable_max = 0.35 / (0.25 * dt * dt * y_eff);
        let k_pluck = (params.pluck_stiffness_k * hardness_mod * (0.80 + 0.40 * vel))
            .clamp(300.0, k_stable_max.min(8_000.0));
        let c_pluck = (params.pluck_damping_c * (1.15 - 0.30 * vel))
            .clamp(0.015, c_stable_max.min(0.45));
        self.pluck.stiffness_k = k_pluck;
        self.pluck.damping_c = c_pluck;
        self.pluck_base_k = k_pluck;
        self.pluck_slide_m = 0.0;
        self.pluck_grain_phase += 1.618_033_988_75;

        let beta = self.pluck_beta(params, dist_offset_m + vel_dist_shift_m);
        let k_string = self.spec.tension_n / (len * beta * (1.0 - beta)).max(1e-3);
        let k_eff = (k_pluck * k_string) / (k_pluck + k_string).max(1.0);
        // Respect string fundamental inertial half-period (`~0.42 / f0`) so heavy bass strings
        // draw smoothly to their physical target deflection without premature inertial slip-off.
        let f0 = self.vert_bank.freq_hz[0].max(60.0);
        let draw_t = (params.pluck_release_time_s * (1.10 - 0.20 * vel))
            .max(0.42 / f0)
            .clamp(0.0012, 0.0085);
        let pull_vel = (f_slip_n / (k_eff * draw_t)).clamp(0.015, 7.5);
        self.draw_steps_remaining = (MAX_LIVE_DRAW_SECONDS * self.sample_rate_hz).round() as u16;
        self.fret_bed.reset();
        self.key_down = true;

        if !lossless_audit && self.total_energy_j() > 1e-8 {
            // Brief live passive right-hand flesh preparation damps residual vibration smoothly
            // across all string modes (`exp(-2600 * 0.0016) ~ -36 dB`, zero click, exact G3 passivity).
            self.pluck.engaged = false;
            self.plant_steps_remaining =
                ((PLANT_PREP_SECONDS * self.sample_rate_hz).round() as u16).max(1);
            self.pending_pluck = Some((pull_vel, angle, f_slip_n));
            self.set_plant_modal_damping(true);
        } else {
            self.plant_steps_remaining = 0;
            self.pending_pluck = None;
            self.arm_live_pluck(pull_vel, angle, f_slip_n);
        }
    }

    /// Temporarily engages or restores passive distributed fingertip-pad modal damping during
    /// pre-pluck preparation (exact analytical modal dissipation, zero heap allocation).
    fn set_plant_modal_damping(&mut self, active: bool) {
        if active {
            for k in 0..GUITAR_VERT_MODES {
                self.vert_bank.sigma_s_inv[k] =
                    (self.base_sigma_v[k] + PLANT_MODAL_SIGMA_S_INV).min(6_000.0);
                if k < GUITAR_HORIZ_MODES {
                    self.horiz_bank.sigma_s_inv[k] =
                        (self.base_sigma_h[k] + PLANT_MODAL_SIGMA_S_INV).min(6_000.0);
                }
            }
        } else {
            for k in 0..GUITAR_VERT_MODES {
                self.vert_bank.sigma_s_inv[k] = self.base_sigma_v[k];
                if k < GUITAR_HORIZ_MODES {
                    self.horiz_bank.sigma_s_inv[k] = self.base_sigma_h[k];
                }
            }
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    /// Engages [`Self::pluck`] at the string's exact current displacement so live draw begins
    /// with zero single-sample step jump.
    fn arm_live_pluck(&mut self, pull_vel: f64, angle: f64, f_slip_n: f64) {
        let (sin_a, cos_a) = angle.sin_cos();
        let w_v0 = self.vert_bank.current_port_displacement(&self.pluck_v_acc);
        let w_h0 = self.horiz_bank.current_port_displacement(&self.pluck_h_acc);
        self.pluck.trigger(pull_vel, angle, f_slip_n);
        self.pluck.finger_pos_m = cos_a * w_v0 + sin_a * w_h0;
    }

    /// Returns `true` while right-hand preparation planting or live compliant pluck draw is active.
    #[inline]
    pub fn is_pluck_active(&self) -> bool {
        self.plant_steps_remaining > 0 || self.pluck.engaged
    }

    /// Advances vertical and horizontal string banks for one live frame:
    /// - Passive implicit-midpoint right-hand flesh planting (`plant_steps_remaining > 0`),
    /// - Live viscoelastic [`PluckExciter::step_dual_pol`] draw & natural slip release, or
    /// - Passive free decay with unilateral fret-buzz barrier + DAFx25 drift-regulated SAV.
    ///
    /// Returns `(dissipated_j, external_work_j)` computed strictly analytically (zero back-solving).
    pub fn step_local(&mut self, dt: f64, lossless_audit: bool) -> (f64, f64) {
        // 1. Live passive right-hand flesh preparation planting (smooth distributed modal flesh
        //    damping with exact analytical dissipation, zero external work, zero click).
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

        // 2. Live real-time viscoelastic fingertip+nail draw & slip release coupled to bridge/body.
        if self.pluck.engaged {
            // Spatial keratin-nail on silver-winding / nylon-polymer micro-asperity contact
            // (Pavlidou & Richardson 1995; Woodhouse 2004): deterministic C^1 spatial texture
            // driven by cumulative slide `pluck_slide_m` at physical winding/polymer wavelengths
            // (`0.30 / 0.15 / 0.075 mm`). Strictly passive & zero after slip release.
            if !lossless_audit {
                self.pluck_slide_m += self.pluck.finger_vel_m_s.abs() * dt;
                let lambda_m = if self.spec.is_wound_bass {
                    0.000_26
                } else {
                    0.000_18
                };
                let depth = if self.spec.is_wound_bass { 0.18 } else { 0.11 };
                let ramp = (self.pluck_slide_m / 0.000_15).min(1.0);
                let asp = spatial_nail_asperity(
                    self.pluck_slide_m / lambda_m + self.pluck_grain_phase * 7.13,
                );
                self.pluck.stiffness_k = (self.pluck_base_k * (1.0 + depth * ramp * asp))
                    .clamp(0.45 * self.pluck_base_k, 1.45 * self.pluck_base_k);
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
                // Synchronize DAFx25 quartic axial-stretching SAV with the drawn string strain;
                // account for exact closed-form elastic axial stretching work stored during draw.
                let sav_before = self.horiz_bank.sav_energy_j();
                self.horiz_bank.sync_sav_from_state();
                let sav_after = self.horiz_bank.sav_energy_j();
                ext_work_j += sav_after - sav_before;
            }
            return (diss_modal, ext_work_j);
        }

        // 3. Strictly unforced passive free decay (unilateral fret buzz + DAFx25 SAV).
        let fret_clear = self.fret_bed.clearance_m[0];
        let r_rest = (2.0 * self.fret_bed.shift_c0).sqrt();
        let provably_clear = !lossless_audit
            && self.fret_bed.steps_executed > 0
            && (self.fret_bed.r_sav - r_rest).abs() <= 1e-12
            && {
                let e_v = self.vert_bank.hamiltonian_energy_j();
                self.fret_disp_bound * (2.0 * e_v).sqrt() < 0.75 * fret_clear
            };

        let diss_v = if provably_clear {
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
        };

        let diss_h = self.horiz_bank.step_nonlinear_sav_simd(dt);
        (if lossless_audit { 0.0 } else { diss_v + diss_h }, 0.0)
    }

    /// Enables or disables lossless Hamiltonian audit mode on all string primitives.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.vert_bank.set_lossless_audit(enabled);
        self.horiz_bank.set_lossless_audit(enabled);
        self.pluck.lossless_audit = enabled;
        self.fret_bed.lossless_audit = enabled;
    }

    /// Returns `(linear_j, sav_and_fret_nonlinear_j)` stored in this string.
    pub fn energies_j(&self) -> (f64, f64) {
        let h_sav = self.horiz_bank.sav_energy_j();
        let h_lin = (self.horiz_bank.hamiltonian_energy_j() - h_sav).max(0.0);
        let linear = self.vert_bank.hamiltonian_energy_j() + h_lin;
        let nonlinear = h_sav + self.fret_bed.hamiltonian_energy_j();
        (linear, nonlinear)
    }

    /// Current instantaneous vertical and horizontal bridge-slope forces (`N`) exerted by this string.
    #[inline]
    pub fn current_bridge_forces(&self) -> (f64, f64) {
        let sc_v = self.vert_bank.pitch_ratio.sqrt();
        let sc_h = self.horiz_bank.pitch_ratio.sqrt();
        let mut fv = 0.0_f64;
        for k in 0..GUITAR_VERT_MODES {
            fv += self.bridge_v_beta[k] * self.vert_bank.q[k];
        }
        let mut fh = 0.0_f64;
        for k in 0..GUITAR_HORIZ_MODES {
            fh += self.bridge_h_beta[k] * self.horiz_bank.q[k];
        }
        (sc_v * fv, sc_h * fh)
    }

    /// Total stored acoustic energy in this string (J), used by the guitarist allocator.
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

/// Deterministic 3-octave `C^1` cubic-Hermite spatial micro-asperity profile in `[-1, 1]`
/// modeling keratin nail contact across silver-copper bass windings and extruded nylon fiber.
#[inline]
fn spatial_nail_asperity(u: f64) -> f64 {
    fn hash_signed(i: i64) -> f64 {
        let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x >> 11) as f64) * (2.0 / ((1_u64 << 53) as f64)) - 1.0
    }
    fn oct(x: f64, seed: i64) -> f64 {
        let i0 = x.floor() as i64;
        let t = x - (i0 as f64);
        let s = t * t * (3.0 - 2.0 * t);
        let a = hash_signed(i0.wrapping_add(seed));
        let b = hash_signed(i0.wrapping_add(1).wrapping_add(seed));
        a + (b - a) * s
    }
    0.55 * oct(u, 17) + 0.30 * oct(2.03 * u, 9_137) + 0.15 * oct(4.11 * u, 41_893)
}
