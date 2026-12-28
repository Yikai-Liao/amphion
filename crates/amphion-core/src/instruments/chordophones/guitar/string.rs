//! 2-polarization classical nylon/wound guitar string built on [`ModalBank`],
//! Risse-Hélie-Bilbao (DAFx25) drift-regulated [`ModalNonlinearity::QuarticStretching`] SAV,
//! quasi-static distributed flesh+nail viscoelastic [`PluckExciter`], exact continuum
//! bridge-slope force vectors (`F_bridge = -T dy/dx`), and passive unilateral
//! [`UnilateralBarrierBedSav`] fret-buzz barriers with analytical per-step dissipation.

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
/// Maximum compliant nail-slip release substeps inside `note_on`.
const MAX_RELEASE_SUBSTEPS: usize = 160;

/// One coupled 2-polarization classical nylon guitar string with pluck & fret-buzz exciters.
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
    /// Viscoelastic fingertip+nail tirando/apoyando pluck exciter.
    pub pluck: PluckExciter,
    /// Primary downstream unilateral fret-buzz barrier (`n_points = 1` for exact G3 passivity).
    pub fret_bed: UnilateralBarrierBedSav,
    /// Pre-allocated vertical nail-ramp pluck access vector (with finite nail spatial width).
    pub pluck_v_acc: ModalAccess,
    /// Pre-allocated horizontal nail-ramp pluck access vector (with finite nail spatial width).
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
        // modest low-frequency air/support loss (singing fundamental sustain) paired with
        // authentic linear + quadratic internal polymer damping (crisp nail harmonics bloom
        // and decay warmly in ~60-200 ms without metallic steel-string buzz).
        let base_visco = if self.spec.is_wound_bass {
            1.60e-7
        } else {
            2.90e-7
        };
        let (base_s0, base_s1) = if self.spec.is_wound_bass {
            // Silver-wound nylon bass strings carry inter-winding friction + moderate low loss.
            (0.68, 1.45e-3)
        } else {
            (0.60, 1.30e-3)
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
        self.rebuild_accesses(params, dist_offset_m, b_eff);
    }

    /// Applies passive finger-lift / right-hand touch damping on `note_off` (strictly
    /// increasing `sigma_s_inv`, zero clicks, exact analytical dissipation).
    ///
    /// Fretted notes damp promptly upon left-hand finger lift off the fret, while open
    /// strings (*campanella* / *let vibrare*) sustain smoothly with only light right-hand
    /// preparation damping so arpeggiated open pedals never chop off artificially.
    pub fn apply_release_damping(&mut self, mute_rate_s_inv: f64) {
        let rate = mute_rate_s_inv.max(0.0);
        let eff_add = if self.active_fret == 0 {
            0.55 * rate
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

    /// Rebuilds nail-ramp pluck accesses, fret barrier access, exact continuum bridge-slope
    /// vectors `bridge_v_beta` / `bridge_h_beta`, and saddle polarization cross-accesses.
    pub fn rebuild_accesses(
        &mut self,
        params: &GuitarPhysicalParams,
        dist_offset_m: f64,
        b_eff: f64,
    ) {
        let len = self.active_length_m;
        let norm = (2.0 / (self.spec.linear_mass_kg_m * len)).sqrt();
        let beta = self.pluck_beta(params, dist_offset_m);
        let nail_w = params.pluck_nail_width_m.clamp(0.0005, 0.015);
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
            let kw_nail = n * PI * nail_w / len;
            let w_nail = (-0.5 * kw_nail * kw_nail).exp();
            let sp = norm * (PI * n * beta).sin() * w_nail;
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
            let kw_nail = n * PI * nail_w / len;
            let w_nail = (-0.5 * kw_nail * kw_nail).exp();
            let sp = norm * (PI * n * beta).sin() * w_nail;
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

    /// Executes the physical 2-stage classical guitar pluck (Pavlidou & Richardson 1995;
    /// Woodhouse 2004):
    /// 1. Quasi-static elastic deflection under distributed fingertip flesh contact patch
    ///    `W_flesh(k) = exp(-0.5 * (k * pi * w_flesh_m / L)^2)` (exact `-12 dB/oct` modal
    ///    displacement spectrum, zero harpsichord velocity-impulse distortion).
    /// 2. Compliant viscoelastic fingernail slip-off ramp via [`PluckExciter::step_dual_pol`]
    ///    over `pluck.release_time_s`, injecting authentic velocity-coupled nail articulation
    ///    purely through the string and saddle before entering strictly passive free decay.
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

        // Right-hand shifts slightly closer to the saddle on fortissimo accents (SI meters).
        let vel_dist_shift_m = -params.pluck_vel_shift_m * (vel - 0.50);
        let len_ratio = self.active_length_m / self.spec.open_length_m;
        let b_eff = (self.spec.inharm_b * inharm_mod) / (len_ratio * len_ratio).max(0.04);
        self.rebuild_accesses(params, dist_offset_m + vel_dist_shift_m, b_eff);

        let angle = if self.spec.is_wound_bass {
            params.pluck_angle_apoyando
        } else {
            params.pluck_angle_tirando
        };
        let (sin_a, cos_a) = angle.sin_cos();

        // 1. Quasi-static elastic equilibrium under distributed fingertip flesh pad.
        //    Right-hand finger planting damps prior vibration on the same string cleanly during draw.
        //    Anatomically, the fingertip flesh contact sits ~4 mm toward the soundhole ahead of the
        //    fingernail release edge (`beta_flesh` vs `beta_nail`), smoothing extreme point-pluck
        //    zeros while preserving authentic sul-tasto / rosette harmonic balance.
        let plant_carry = if lossless_audit { 0.0 } else { 0.06 };
        let len = self.active_length_m;
        let norm = (2.0 / (self.spec.linear_mass_kg_m * len)).sqrt();
        let beta_nail = self.pluck_beta(params, dist_offset_m + vel_dist_shift_m);
        let beta_flesh = self.pluck_beta(params, dist_offset_m + vel_dist_shift_m + 0.004);
        // Stronger plucks engage firmer fingertip/nail core -> slightly narrower flesh pad.
        let flesh_w = (params.pluck_flesh_width_m / hardness_mod.clamp(0.5, 2.0)
            * (1.18 - 0.36 * vel))
            .clamp(0.0020, 0.030);
        // Fraction of total pluck force held quasi-statically by the flesh pad vs final nail-ramp slip.
        let nail_ramp_frac = (0.12 + 0.22 * vel * hardness_mod.clamp(0.5, 2.0)).clamp(0.08, 0.36);
        let f_static = f_slip_n * (1.0 - nail_ramp_frac);

        for k in 0..GUITAR_VERT_MODES {
            let w = self.vert_bank.omega_prewarped[k];
            if w > 0.0 {
                let n = (k + 1) as f64;
                let kw = n * PI * flesh_w / len;
                let w_flesh = (-0.5 * kw * kw).exp();
                let phi_k = norm * (PI * n * beta_flesh).sin() * w_flesh;
                let q_eq = (f_static * cos_a * phi_k) / w;
                self.vert_bank.q[k] = plant_carry * self.vert_bank.q[k] + q_eq;
                self.vert_bank.p[k] *= plant_carry;
            } else {
                self.vert_bank.q[k] = 0.0;
                self.vert_bank.p[k] = 0.0;
            }
        }
        for k in 0..GUITAR_HORIZ_MODES {
            let w = self.horiz_bank.omega_prewarped[k];
            if w > 0.0 {
                let n = (k + 1) as f64;
                let kw = n * PI * flesh_w / len;
                let w_flesh = (-0.5 * kw * kw).exp();
                let phi_k = norm * (PI * n * beta_flesh).sin() * w_flesh;
                let q_eq = (f_static * sin_a * phi_k) / w;
                self.horiz_bank.q[k] = plant_carry * self.horiz_bank.q[k] + q_eq;
                self.horiz_bank.p[k] *= plant_carry;
            } else {
                self.horiz_bank.q[k] = 0.0;
                self.horiz_bank.p[k] = 0.0;
            }
        }

        // 2. Final compliant fingernail slip-off ramp via narrow-waist PluckExciter::step_dual_pol.
        //    Start finger preloaded at exact equilibrium contact force `f_static` and ramp smoothly
        //    to `f_slip_n` over `release_time_s` so dynamics scale linearly without damping saturation!
        let k_pluck = (params.pluck_stiffness_k * hardness_mod * (0.75 + 0.50 * vel)).clamp(300.0, 20_000.0);
        let c_pluck = (params.pluck_damping_c * (1.20 - 0.45 * vel)).clamp(0.002, 0.25);
        self.pluck.stiffness_k = k_pluck;
        self.pluck.damping_c = c_pluck;

        let w_v0 = self.vert_bank.current_port_displacement(&self.pluck_v_acc);
        let w_h0 = self.horiz_bank.current_port_displacement(&self.pluck_h_acc);
        let w_proj0 = cos_a * w_v0 + sin_a * w_h0;
        let f_delta = (f_slip_n - f_static).max(0.02 * f_slip_n);
        let rel_t = (params.pluck_release_time_s * (1.25 - 0.50 * vel)).clamp(0.000_18, 0.0030);
        // Series finger-spring + string transverse stiffness `K_eff = (k_pluck * K_str) / (k_pluck + K_str)`
        // ensures the compliant nail ramp genuinely reaches `f_slip_n` in ~`rel_t` instead of stalling.
        let k_string = self.spec.tension_n / (len * beta_nail * (1.0 - beta_nail)).max(1e-3);
        let k_eff = (k_pluck * k_string) / (k_pluck + k_string).max(1.0);
        let pull_vel = (f_delta / (k_eff * rel_t)).clamp(0.02, 8.0);
        // Ensure viscous force alone never exceeds slip threshold on step 1.
        let c_margin = if lossless_audit { 0.0 } else { c_pluck * pull_vel };
        let f_start = (f_static - c_margin).clamp(0.0, 0.90 * f_slip_n);

        self.pluck.trigger(pull_vel, angle, f_slip_n);
        self.pluck.finger_pos_m = w_proj0 + f_start / k_pluck;
        let dt = 1.0 / self.sample_rate_hz;
        for _ in 0..MAX_RELEASE_SUBSTEPS {
            self.pluck.step_dual_pol(
                &mut self.vert_bank,
                &self.pluck_v_acc,
                &mut self.horiz_bank,
                &self.pluck_h_acc,
                dt,
            );
            if !self.pluck.engaged {
                break;
            }
        }
        self.pluck.engaged = false;
        self.horiz_bank.sync_sav_from_state();
        self.fret_bed.reset();
        self.key_down = true;
    }

    /// Advances vertical (with unilateral fret-buzz barrier) and horizontal (with DAFx25 SAV) banks.
    ///
    /// Returns exact analytical passive dissipation over this step (`J >= 0`, zero back-solving).
    pub fn step_local(&mut self, dt: f64, lossless_audit: bool) -> f64 {
        let fret_clear = self.fret_bed.clearance_m[0];
        // Provable non-contact fast path via Cauchy-Schwarz (`|w_fret| <= fret_disp_bound * sqrt(2 E_v)`):
        // when the barrier is strictly resting and maximum possible displacement cannot approach
        // the downstream fret, single-pass exact SIMD evolution matches the unforced midpoint step
        // with exact analytical dissipation.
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
            // Capture pre-step fret gap prediction so Hunt-Crossley fret contact dissipation is
            // computed analytically (matching `UnilateralBarrierBedSav::eval_bed_gradients` exactly).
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
        if lossless_audit {
            0.0
        } else {
            diss_v + diss_h
        }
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
