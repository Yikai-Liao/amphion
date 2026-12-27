//! 2-polarization classical nylon/wound guitar string built on [`ModalBank`],
//! Risse-Hélie-Bilbao (DAFx25) drift-regulated [`ModalNonlinearity::QuarticStretching`] SAV,
//! viscoelastic fingertip+nail [`PluckExciter`], and unilateral [`UnilateralBarrierBedSav`] fret buzz.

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
/// Maximum pre-release viscoelastic pluck draw sub-steps inside `note_on`.
const MAX_PLUCK_SUBSTEPS: usize = 360;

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
    /// Primary downstream unilateral fret-buzz barrier (`n_points = 1` for exact G3 monotonicity).
    pub fret_bed: UnilateralBarrierBedSav,
    /// Pre-allocated vertical pluck access vector.
    pub pluck_v_acc: ModalAccess,
    /// Pre-allocated horizontal pluck access vector.
    pub pluck_h_acc: ModalAccess,
    /// Pre-allocated 1-point downstream fret barrier access into `vert_bank`.
    pub fret_acc: [ModalAccess; 1],
    /// Pre-allocated saddle vertical bridge port access into `vert_bank`.
    pub bridge_v_acc: ModalAccess,
    /// Pre-allocated saddle horizontal bridge port access into `horiz_bank`.
    pub bridge_h_acc: ModalAccess,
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
        let bridge_v_acc = ModalAccess::from_normalized(&zv, vert_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zh, horiz_bank.padded_len);

        let angle = if spec.is_wound_bass {
            params.pluck_angle_apoyando
        } else {
            params.pluck_angle_tirando
        };
        let pluck = PluckExciter::new(
            params.pluck_stiffness_k,
            params.pluck_damping_c,
            params.pluck_slip_max_n,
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
            bridge_v_acc,
            bridge_h_acc,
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
        beta_offset: f64,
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
        self.tune_to_midi(midi, params, inharm_mod, decay_mod, beta_offset);
    }

    /// Stops this string to `midi_note` and rebuilds stiff nylon modal tables & accesses in place.
    pub fn tune_to_midi(
        &mut self,
        midi_note: u8,
        params: &GuitarPhysicalParams,
        inharm_mod: f64,
        decay_mod: f64,
        beta_offset: f64,
    ) {
        let clamped_midi = midi_note.max(self.spec.open_midi);
        let fret = clamped_midi - self.spec.open_midi;
        self.active_midi = clamped_midi;
        self.active_fret = fret;

        let f0 = 440.0 * 2.0_f64.powf((f64::from(clamped_midi) - 69.0) / 12.0);
        let len_ratio = 2.0_f64.powf(-(f64::from(fret)) / 12.0);
        self.active_length_m = (self.spec.open_length_m * len_ratio).clamp(0.14, 0.72);
        let b_eff = (self.spec.inharm_b * inharm_mod) / (len_ratio * len_ratio);
        let stopped_damp = if fret > 0 { 1.24 } else { 1.0 };
        let detune = 1.0 + params.string_pol_detune;
        let base_visco = if self.spec.is_wound_bass {
            0.85e-7
        } else {
            1.65e-7
        };
        let (base_s0, base_s1) = if self.spec.is_wound_bass {
            (0.55, 7.0e-4)
        } else {
            (0.58, 8.2e-4)
        };

        for k in 0..GUITAR_VERT_MODES {
            let n = (k + 1) as f64;
            let hz = f0 * n * (1.0 + b_eff * n * n).sqrt();
            // Realistic concert silver-wound bass (longer sustain) vs plain nylon treble decay.
            let sig_base = base_s0
                + base_s1 * hz
                + base_visco * hz * hz * params.string_hf_loss_scale;
            let sig_v =
                (sig_base * params.string_damping_scale * decay_mod * stopped_damp).clamp(0.25, 480.0);
            self.vert_bank.freq_hz[k] = hz;
            self.vert_bank.sigma_s_inv[k] = sig_v;
            if k < GUITAR_HORIZ_MODES {
                self.horiz_bank.freq_hz[k] = hz * detune;
                // Horizontal polarization couples less strongly into the top plate -> warm aftersound.
                self.horiz_bank.sigma_s_inv[k] = (sig_v * 0.78).clamp(0.20, 420.0);
            }
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
        self.rebuild_accesses(params, beta_offset);
    }

    /// Applies left-hand lift release damping on fretted strings + gentle touch damping on open strings.
    pub fn apply_release_damping(&mut self, mute_scale: f64) {
        let scale = if self.active_fret == 0 {
            1.45
        } else {
            mute_scale.max(1.0)
        };
        for k in 0..GUITAR_VERT_MODES {
            self.vert_bank.sigma_s_inv[k] = (self.vert_bank.sigma_s_inv[k] * scale).min(480.0);
            if k < GUITAR_HORIZ_MODES {
                self.horiz_bank.sigma_s_inv[k] =
                    (self.horiz_bank.sigma_s_inv[k] * scale).min(450.0);
            }
        }
        let _ = self.vert_bank.prepare(self.sample_rate_hz);
        let _ = self.horiz_bank.prepare(self.sample_rate_hz);
    }

    /// Rebuilds pluck, fret-buzz, and saddle bridge accesses strictly in place.
    pub fn rebuild_accesses(&mut self, params: &GuitarPhysicalParams, beta_offset: f64) {
        let len = self.active_length_m;
        let norm = (2.0 / (self.spec.linear_mass_kg_m * len)).sqrt();
        // Bass thumb plucks slightly closer to soundhole; treble fingers closer to bridge.
        let bass_bias = if self.spec.is_wound_bass { 0.032 } else { -0.022 };
        let beta = (params.pluck_position_beta + bass_bias + beta_offset).clamp(0.075, 0.36);

        self.pluck_v_acc.phi.fill(0.0);
        self.pluck_h_acc.phi.fill(0.0);
        self.fret_acc[0].phi.fill(0.0);
        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);

        let (mut ev_p, mut eh_p, mut ef, mut ev_b, mut eh_b) = (0.0, 0.0, 0.0, 0.0, 0.0);
        // Primary downstream buzz fret sits ~1 semitone (5.6%) past the stopped fret.
        let x_fret = 0.056_f64;

        for k in 0..GUITAR_VERT_MODES {
            if self.vert_bank.omega_prewarped[k] <= 0.0 {
                continue;
            }
            let n = (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let sp = norm * (PI * n * beta).sin();
            self.pluck_v_acc.phi[k] = sp;
            ev_p += sp * sp;

            let sf = norm * (PI * n * x_fret).sin();
            self.fret_acc[0].phi[k] = sf;
            ef += sf * sf;

            let sb = sign * (0.30 / n.powf(0.14));
            self.bridge_v_acc.phi[k] = sb;
            ev_b += sb * sb;
        }
        for k in 0..GUITAR_HORIZ_MODES {
            if self.horiz_bank.omega_prewarped[k] <= 0.0 {
                continue;
            }
            let n = (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let sp = norm * (PI * n * beta).sin();
            self.pluck_h_acc.phi[k] = sp;
            eh_p += sp * sp;

            let sb = sign * (0.18 / n.powf(0.20));
            self.bridge_h_acc.phi[k] = sb;
            eh_b += sb * sb;
        }
        self.pluck_v_acc.eff_inv_mass = ev_p;
        self.pluck_h_acc.eff_inv_mass = eh_p;
        self.fret_acc[0].eff_inv_mass = ef;
        self.bridge_v_acc.eff_inv_mass = ev_b;
        self.bridge_h_acc.eff_inv_mass = eh_b;
        self.pluck_v_acc.window = 0..self.vert_bank.padded_len;
        self.pluck_h_acc.window = 0..self.horiz_bank.padded_len;
        self.fret_acc[0].window = 0..self.vert_bank.padded_len;
        self.bridge_v_acc.window = 0..self.vert_bank.padded_len;
        self.bridge_h_acc.window = 0..self.horiz_bank.padded_len;
    }

    /// Executes the physical viscoelastic fingertip/nail draw-to-slip release on `note_on`.
    ///
    /// Advances [`PluckExciter::step_dual_pol`] through the pre-release contact draw up to the
    /// exact slip-release threshold so the audio timeline starts cleanly at the acoustic release
    /// instant with zero onset latency and strictly passive free decay thereafter.
    pub fn trigger_pluck(
        &mut self,
        velocity: f64,
        params: &GuitarPhysicalParams,
        hardness_mod: f64,
        beta_offset: f64,
        lossless_audit: bool,
    ) {
        let vel = velocity.clamp(0.05, 1.0);
        let dyn_lvl = vel.powf(params.pluck_vel_gamma);
        // Expressive classical-guitar velocity-to-position & timbre shift: soft plucks glide
        // warmer toward the soundhole (sul tasto), forte accents strike crisply closer to bridge.
        let vel_beta = beta_offset - 0.048 * (vel - 0.55);
        self.rebuild_accesses(params, vel_beta);

        // Damp residual string motion like a real right-hand finger planting before release.
        let plant_damp = if lossless_audit { 0.0 } else { 0.12 };
        for k in 0..self.vert_bank.padded_len {
            self.vert_bank.q[k] *= plant_damp;
            self.vert_bank.p[k] *= plant_damp;
        }
        for k in 0..self.horiz_bank.padded_len {
            self.horiz_bank.q[k] *= plant_damp;
            self.horiz_bank.p[k] *= plant_damp;
        }

        let angle = if self.spec.is_wound_bass {
            params.pluck_angle_apoyando
        } else {
            params.pluck_angle_tirando
        };
        // Natural classical-guitar string balance: match Torres spruce plate radiation curve
        // across B2..E4 so A3/B3/C4 melody sings cleanly without B2/E3 sub-bass dominance.
        let z0_str = (self.spec.tension_n * self.spec.linear_mass_kg_m).sqrt();
        let impedance_balance = (0.21 / z0_str).powf(0.48).clamp(0.55, 1.28);
        let slip_n = params.pluck_slip_max_n * impedance_balance * (0.04 + 0.96 * dyn_lvl);
        // Velocity-coupled flesh-vs-nail hardness: soft plucks stay velvety, forte accents sparkle!
        self.pluck.stiffness_k = params.pluck_stiffness_k * hardness_mod * (0.55 + 1.10 * vel);
        self.pluck.damping_c =
            (params.pluck_damping_c * 0.45 * (1.45 - 0.90 * vel)).clamp(0.004, 0.24);
        let draw_time_s = (0.000_72 - 0.000_36 * vel).clamp(0.000_25, 0.001_00);
        let pull_vel = (slip_n / (self.pluck.stiffness_k * draw_time_s)).clamp(0.05, 14.0);

        self.pluck.trigger(pull_vel, angle, slip_n);
        let dt = 1.0 / self.sample_rate_hz;
        for _ in 0..MAX_PLUCK_SUBSTEPS {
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
    /// Returns total exact passive dissipation over this step (`J >= 0`).
    pub fn step_local(&mut self, dt: f64, lossless_audit: bool) -> f64 {
        let e_v_before =
            self.vert_bank.hamiltonian_energy_j() + self.fret_bed.hamiltonian_energy_j();
        self.fret_bed
            .step_bed_modal(&mut self.vert_bank, &self.fret_acc, dt);
        let e_v_after =
            self.vert_bank.hamiltonian_energy_j() + self.fret_bed.hamiltonian_energy_j();

        let diss_h = self.horiz_bank.step_nonlinear_sav_simd(dt);
        if lossless_audit {
            0.0
        } else {
            (e_v_before - e_v_after).max(0.0) + diss_h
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

    /// Returns Gate G9 narrow-waist primitive execution counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.vert_bank.usage_counters();
        c.merge(self.horiz_bank.usage_counters());
        c.exciter_steps += self.pluck.steps_executed + self.fret_bed.steps_executed;
        c
    }
}
