//! Multiphysics **Classical Guitar** (`ClassicalGuitar`) built strictly on the 4-primitive
//! Port-Hamiltonian narrow waist and shared [`super::plucked`] string/bridge/radiation
//! substrate: 6 coupled 2-polarization nylon/wound strings with Risse-Hélie-Bilbao (DAFx25)
//! drift-regulated `QuarticStretching` SAV, live real-time distributed flesh+nail
//! viscoelastic `PluckExciter`, passive unilateral `UnilateralBarrierBedSav` fret-buzz
//! barriers, simultaneous 7-port conservative `DiracJunction::solve_schur_ports` bridge-slope
//! saddle coupling (`F = -T dy/dx`), orthotropic fan-braced spruce top plate + rosewood back
//! plate + rank-1 pneumatic `HelmholtzCavityPort` (`A_0 ~ 98 Hz`, `T(1,1) ~ 210 Hz`,
//! `B(1,1) ~ 256 Hz`), causal finite-distance 3D Rayleigh radiation, close-mic studio
//! `SubspaceFdnCoupler` with true dry `room_mix == 0.0`, and zero-alloc Stage-2
//! `PassiveBodyBpttPreset` support.

/// Coupled spruce top plate, rosewood back plate, Helmholtz soundhole cavity, and studio FDN.
pub mod body;
/// Physical SI parameters, passive bounds, and 6-string nylon/wound specs.
pub mod params;

pub use body::GuitarBody;
pub use params::{
    GUITAR_PARAM_BOUNDS, GUITAR_PARAM_COUNT, GUITAR_STRING_SPECS, GuitarPhysicalParams,
    GuitarStringSpec, NUM_GUITAR_STRINGS,
};
/// Alias to the shared 2-polarization stiff plucked string powering [`ClassicalGuitar`].
pub type GuitarString = PluckedString;

use super::gpu_tables::ChordophoneGpuBodyTables;
use super::plucked::engine::couple_mode_paired_polarization;
use super::plucked::{
    PluckTriggerParams, PluckedMacroMods, PluckedSchurBridge, PluckedString, PluckedStringParams,
    PluckedStringSpec, RayleighNearfieldFilter, hertz_contact_stiffness, plucked_macro_mods,
    recommended_string_modes,
};
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset,
    PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

/// Nominal concert output level scaling (headroom-preserving close-mic VST3 output ~ -18 LUFS).
const OUTPUT_GAIN: f64 = 18.0;

fn to_plucked_spec(s: GuitarStringSpec) -> PluckedStringSpec {
    PluckedStringSpec {
        open_midi: s.open_midi,
        open_freq_hz: s.open_freq_hz,
        open_length_m: s.open_length_m,
        linear_mass_kg_m: s.linear_mass_kg_m,
        tension_n: s.tension_n,
        inharm_b: s.inharm_b,
        axial_ea_n: s.axial_ea_n,
        is_wound: s.is_wound_bass,
    }
}

fn guitar_string_params(p: &GuitarPhysicalParams, is_wound: bool) -> PluckedStringParams {
    // Woodhouse (2004) / Chaigne nylon viscoelastic loss constants converted from Hz to kHz units.
    let (base_s0, base_s1_khz, base_visco_khz2) = if is_wound {
        (0.42, 1.05, 0.115)
    } else {
        (0.38, 0.95, 0.190)
    };
    PluckedStringParams {
        sigma0_s_inv: base_s0 * p.string_damping_scale,
        sigma1_s_inv_khz: base_s1_khz * p.string_damping_scale,
        hf_loss_s_inv_khz2: base_visco_khz2 * p.string_hf_loss_scale * p.string_damping_scale,
        release_damp_s_inv: p.string_release_mute_s_inv,
        pol_detune_ratio: p.string_pol_detune,
        axial_ea_ratio: p.string_sav_alpha_scale,
        horiz_damp_ratio: 0.58,
        // Downstream buzz fret sits ~1 semitone (5.6%) past the stopped fret.
        fret_barrier: Some((p.fret_clearance_mm * 1.0e-3, p.fret_stiffness_k, 0.056)),
    }
}

#[inline]
fn pluck_beta(p: &GuitarPhysicalParams, dist_offset_m: f64, active_len_m: f64) -> f64 {
    let x_m = (p.pluck_distance_m + dist_offset_m).clamp(0.055, 0.30);
    (x_m / active_len_m).clamp(0.08, 0.485)
}

/// Multiphysics 6-string Classical Nylon Guitar implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct ClassicalGuitar {
    sample_rate_hz: f64,
    dt: f64,
    params: GuitarPhysicalParams,
    strings: Box<[PluckedString]>,
    body: GuitarBody,
    bridge: PluckedSchurBridge,
    rayleigh: RayleighNearfieldFilter,
    pluck_seq: u64,
    pedal: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    lossless_audit: bool,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    pending_external_work_j: f64,
    last_bridge_drive: (f64, f64),
}

impl ClassicalGuitar {
    /// Constructs a new [`ClassicalGuitar`] with verified SI parameters at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, GuitarPhysicalParams::default())
    }

    /// Constructs a [`ClassicalGuitar`] from a deserialized [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        let params = GuitarPhysicalParams::from_preset(preset)?;
        Self::with_params(sample_rate_hz, params)
    }

    /// Constructs a [`ClassicalGuitar`] from a Stage-1 SI preset and optional Stage-2 passive
    /// [`PassiveBodyBpttPreset`].
    pub fn from_presets(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<Self, &'static str> {
        let mut g = Self::from_preset(sample_rate_hz, preset)?;
        if let Some(bp) = bptt_preset {
            g.apply_body_bptt_preset(bp)?;
        }
        Ok(g)
    }

    /// Constructs a [`ClassicalGuitar`] from explicit [`GuitarPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: GuitarPhysicalParams,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let mut strings_vec = Vec::with_capacity(NUM_GUITAR_STRINGS);
        for &spec in &GUITAR_STRING_SPECS {
            let pspec = to_plucked_spec(spec);
            let sparams = guitar_string_params(&params, pspec.is_wound);
            let n_modes = recommended_string_modes(pspec.open_freq_hz, sample_rate_hz);
            let mut st = PluckedString::new(
                pspec,
                &sparams,
                n_modes,
                n_modes,
                sample_rate_hz,
            )?;
            let beta = pluck_beta(&params, 0.0, pspec.open_length_m);
            let nail_w = params.pluck_nail_width_m.clamp(0.75 * params.pluck_flesh_width_m, params.pluck_flesh_width_m);
            st.tune_fretted(
                pspec.open_midi,
                &sparams,
                1.0,
                1.0,
                beta,
                params.pluck_flesh_width_m,
                nail_w,
                0.22,
            );
            // Idle unplucked strings rest gently under guitarist thumb/palm damping until plucked.
            st.apply_release_damping(params.string_release_mute_s_inv);
            strings_vec.push(st);
        }
        let body = GuitarBody::new(&params, sample_rate_hz)?;
        let rayleigh = RayleighNearfieldFilter::new(
            params.body_plate_radius_m,
            params.body_mic_distance_m,
            42.0,
            sample_rate_hz,
        );
        Ok(Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            strings: strings_vec.into_boxed_slice(),
            body,
            bridge: PluckedSchurBridge::new(),
            rayleigh,
            pluck_seq: 0,
            pedal: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            pending_external_work_j: 0.0,
            last_bridge_drive: (0.0, 0.0),
        })
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &GuitarPhysicalParams {
        &self.params
    }

    /// Borrows the coupled classical guitar body.
    pub fn body(&self) -> &GuitarBody {
        &self.body
    }

    /// Exports 512-mode GPU spruce top + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.body.gpu_body_tables()
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.last_bridge_drive
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.body.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled body.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        if preset.instrument != "classical_guitar" {
            return Err("BPTT preset instrument slug mismatch");
        }
        let m = self.macro_modifiers();
        self.body
            .apply_bptt_preset(&self.params, m.size, m.mic_wet, preset)
    }

    /// Clears any active Stage-2 BPTT overlay and restores pure Stage-1 SI operators.
    pub fn clear_body_bptt_preset(&mut self) {
        let m = self.macro_modifiers();
        self.body
            .clear_bptt_preset(&self.params, m.size, m.mic_wet);
    }

    /// Returns `true` if any string is currently executing live finger planting or pluck draw.
    #[inline]
    pub fn any_pluck_engaged(&self) -> bool {
        self.strings.iter().any(PluckedString::is_pluck_active)
    }

    /// Steps one frame returning `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h))`.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        let lr = self.step_frame_f64();
        (lr, self.last_bridge_drive)
    }

    /// Classical-guitarist ergonomic 6-string fingering allocator.
    fn allocate_string_for_note(&self, midi: u8) -> usize {
        for (idx, st) in self.strings.iter().enumerate() {
            if st.spec.open_midi == midi {
                return idx;
            }
        }
        let mut best_idx = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (idx, st) in self.strings.iter().enumerate() {
            if midi < st.spec.open_midi {
                continue;
            }
            let fret = midi - st.spec.open_midi;
            if fret > 19 {
                continue;
            }
            let same_note_bonus = if st.active_midi == midi && st.last_pluck_seq > 0 {
                -4.0
            } else {
                0.0
            };
            let busy_penalty = if st.key_down && st.active_midi != midi {
                if st.active_fret == 0 { 4.2 } else { 3.0 }
            } else {
                0.0
            };
            let e = st.total_energy_j();
            let ring_penalty = if st.active_midi != midi {
                let weight = if st.active_fret == 0 { 2.0 } else { 1.4 };
                weight * (e / (e + 1.0e-5))
            } else {
                0.0
            };
            let recent_open_penalty = if st.active_fret == 0
                && st.last_pluck_seq > 0
                && self.pluck_seq.saturating_sub(st.last_pluck_seq) <= 1
                && fret > 0
            {
                5.5
            } else {
                0.0
            };
            let fret_f = f64::from(fret);
            let fret_cost = if fret <= 7 {
                fret_f * 0.90
            } else {
                7.0 * 0.90 + (fret_f - 7.0) * 1.85
            };
            let recency_tie = (st.last_pluck_seq as f64) * 1.0e-6;
            let cost = fret_cost
                + busy_penalty
                + ring_penalty
                + recent_open_penalty
                + same_note_bonus
                + recency_tie;
            if cost < best_cost {
                best_cost = cost;
                best_idx = idx;
            }
        }
        if best_cost.is_finite() {
            best_idx
        } else if midi < GUITAR_STRING_SPECS[0].open_midi {
            0
        } else {
            NUM_GUITAR_STRINGS - 1
        }
    }

    fn macro_modifiers(&self) -> PluckedMacroMods {
        plucked_macro_mods(&self.macros)
    }

    /// Steps one frame in `f64` precision across all 6 strings, bridge Schur junctions,
    /// spruce/back plates, Helmholtz soundhole cavity, and studio `SubspaceFdnCoupler`.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let bridge_mod = self.macro_modifiers().bridge;
        let c_bridge_v = (self.params.bridge_lever_ratio * bridge_mod).clamp(0.02, 3.0);
        let c_bridge_h = 0.24 * c_bridge_v;
        let kappa_vh = 1.8 * c_bridge_v;

        let mut step_diss_j = 0.0_f64;
        let mut step_ext_work_j = 0.0_f64;

        for st in self.strings.iter_mut() {
            let (d, w) = st.step_local(dt, self.lossless_audit);
            step_diss_j += d;
            step_ext_work_j += w;
        }
        for st in self.strings.iter_mut() {
            if self.lossless_audit || st.is_active() {
                couple_mode_paired_polarization(st, kappa_vh, dt);
            }
        }
        let imp_v = self.bridge.couple_vertical_slice(
            &mut self.strings,
            &mut self.body.top_bank,
            &self.body.bridge_v_acc,
            c_bridge_v,
            dt,
            self.lossless_audit,
        );
        let imp_h = self.bridge.couple_horizontal_slice(
            &mut self.strings,
            &mut self.body.top_bank,
            &self.body.bridge_h_acc,
            c_bridge_h,
            dt,
            self.lossless_audit,
        );
        self.last_bridge_drive = (imp_v, imp_h);

        let (u_h_mid, bc_diss) = self.body.step_plates_and_cavity_with_diss(dt);
        if !self.lossless_audit {
            step_diss_j += bc_diss;
        }
        let (fdn_lr, fdn_diss) = self.body.step_fdn_with_diss();
        if !self.lossless_audit {
            step_diss_j += fdn_diss;
        }

        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j +=
            core::mem::take(&mut self.pending_external_work_j) + step_ext_work_j;

        let (rad_l, rad_r) = self.body.radiate_stereo(u_h_mid, fdn_lr, &self.params);
        let (p_l, p_r) = self.rayleigh.process_stereo(rad_l, rad_r);
        let gain = OUTPUT_GAIN * (0.70 + 0.60 * self.macros.resonator_brightness);
        (p_l * gain, p_r * gain)
    }

    fn apply_all_params_internal(&mut self) {
        let m = self.macro_modifiers();
        let dist_off_m = m.exciter_pos_delta * 0.08;
        let mut work_j = 0.0_f64;
        for st in self.strings.iter_mut() {
            let sparams = guitar_string_params(&self.params, st.spec.is_wound);
            let beta = pluck_beta(&self.params, dist_off_m, st.active_length_m);
            let nail_w = self
                .params
                .pluck_nail_width_m
                .clamp(0.75 * self.params.pluck_flesh_width_m, self.params.pluck_flesh_width_m);
            work_j += st.tune_fretted(
                st.active_midi,
                &sparams,
                m.inharm,
                m.decay,
                beta,
                self.params.pluck_flesh_width_m,
                nail_w,
                0.22,
            );
            if !st.key_down && !self.lossless_audit {
                st.apply_release_damping(self.params.string_release_mute_s_inv);
            }
        }
        self.pending_external_work_j += work_j;
        self.body.apply_params(&self.params, m.size, m.mic_wet);
        self.rayleigh.configure(
            self.params.body_plate_radius_m * m.size,
            self.params.body_mic_distance_m,
            self.sample_rate_hz,
        );
    }
}

impl Instrument for ClassicalGuitar {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        let size = self.macro_modifiers().size;
        self.rayleigh.configure(
            self.params.body_plate_radius_m * size,
            self.params.body_mic_distance_m,
            sample_rate_hz,
        );
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.body.prepare(sample_rate_hz)?;
        Ok(())
    }

    fn reset(&mut self) {
        for st in self.strings.iter_mut() {
            let sparams = guitar_string_params(&self.params, st.spec.is_wound);
            let beta = pluck_beta(&self.params, 0.0, st.spec.open_length_m);
            st.reset(&sparams, beta);
            if !self.lossless_audit {
                st.apply_release_damping(self.params.string_release_mute_s_inv);
            }
        }
        self.body.reset();
        self.rayleigh.reset();
        self.pluck_seq = 0;
        self.pedal = 0.0;
        self.pitch_bend_semi = 0.0;
        self.expression = 1.0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.pending_external_work_j = 0.0;
        self.last_bridge_drive = (0.0, 0.0);
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let s_idx = self.allocate_string_for_note(note);
        let m = self.macro_modifiers();
        let dist_off_m = m.exciter_pos_delta * 0.08;
        self.pluck_seq += 1;
        let vel_eff = (velocity * self.expression).clamp(0.0, 1.0);
        if vel_eff <= 0.0 {
            return;
        }
        let vel_dist_shift_m = -self.params.pluck_vel_shift_m * (vel_eff - 0.50);
        let st = &mut self.strings[s_idx];
        let sparams = guitar_string_params(&self.params, st.spec.is_wound);
        st.last_pluck_seq = self.pluck_seq;
        let fret_len = st.spec.open_length_m
            * 2.0_f64.powf(-f64::from(note.saturating_sub(st.spec.open_midi)) / 12.0);
        let beta = pluck_beta(&self.params, dist_off_m + vel_dist_shift_m, fret_len.clamp(0.14, 0.72));
        let digit_scale = if st.spec.is_wound { 1.35 } else { 1.0 };
        let flesh_w = self.params.pluck_flesh_width_m * digit_scale;
        let nail_w = (self.params.pluck_nail_width_m * digit_scale).clamp(0.75 * flesh_w, flesh_w);
        let nail_share = ((0.14 + 0.10 * vel_eff) * m.hardness.clamp(0.5, 1.8)).clamp(0.08, 0.25);
        let mut work_j = st.tune_fretted(
            note,
            &sparams,
            m.inharm,
            m.decay,
            beta,
            flesh_w,
            nail_w,
            nail_share,
        );
        work_j += st.update_tension_bend(0.0, self.pitch_bend_semi);
        let angle = if st.spec.is_wound {
            self.params.pluck_angle_apoyando
        } else {
            self.params.pluck_angle_tirando
        };
        let rho_str = if st.spec.is_wound { 5_800.0 } else { 1_140.0 };
        let string_radius_m = (st.spec.linear_mass_kg_m / (std::f64::consts::PI * rho_str))
            .sqrt()
            .clamp(8.0e-5, 2.0e-3);
        let tip_radius_m = self.params.pluck_tip_radius_m;
        let mu_k = self.params.pluck_friction_mu_kinetic;
        let mu_s = mu_k + self.params.pluck_friction_delta_mu;
        let contact_stiffness_hertz = hertz_contact_stiffness(
            self.params.pluck_youngs_modulus_pa,
            tip_radius_m,
            string_radius_m,
        );
        let trigger = PluckTriggerParams {
            velocity: vel_eff,
            beta,
            primary_width_m: flesh_w,
            edge_width_m: nail_w,
            edge_share: nail_share,
            force_min_n: self.params.pluck_force_min_n,
            force_max_n: self.params.pluck_force_max_n,
            stiffness_n_m: self.params.pluck_stiffness_k * m.hardness,
            damping_ns_m: self.params.pluck_damping_c,
            release_time_s: self.params.pluck_release_time_s,
            angle_rad: angle,
            plant_duration_s: 0.0016,
            plant_damp_s_inv: 2_600.0,
            inharm_mod: m.inharm,
            slip_width_m: tip_radius_m,
            tip_mass_kg: self.params.pluck_tip_mass_kg,
            friction_mu_static: mu_s,
            friction_mu_kinetic: mu_k,
            contact_stiffness_hertz,
            string_radius_m,
            bevel_angle_rad: self.params.pluck_bevel_angle_rad,
        };
        st.trigger_pluck(&trigger, self.lossless_audit);
        self.pending_external_work_j += work_j;
    }

    fn note_off(&mut self, note: u8) {
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    let mult = if st.active_fret == 0 { 0.48 } else { 1.0 };
                    st.apply_release_damping(self.params.string_release_mute_s_inv * mult);
                }
            }
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
        }
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            let mut work_j = 0.0_f64;
            for st in self.strings.iter_mut() {
                work_j += st.update_tension_bend(0.0, self.pitch_bend_semi);
            }
            self.pending_external_work_j += work_j;
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if params.is_valid() {
            self.macros = *params;
            self.apply_all_params_internal();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = core::mem::take(&mut self.pending_external_work_j);
        let frames = out_left.len().min(out_right.len());
        for f in 0..frames {
            let (l, r) = self.step_frame_f64();
            out_left[f] = l as f32;
            out_right[f] = r as f32;
        }
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for st in self.strings.iter_mut() {
            st.set_lossless_audit(enabled);
        }
        self.body.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let mut linear_j = self.body.plates_and_cavity_energy_j();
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

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.bridge.usage_counters();
        total.merge(self.body.usage_counters());
        for st in self.strings.iter() {
            total.merge(st.usage_counters());
        }
        total
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        match preset {
            Some(p) => Self::apply_body_bptt_preset(self, p),
            None => {
                self.clear_body_bptt_preset();
                Ok(())
            }
        }
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &GUITAR_PARAM_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = GuitarPhysicalParams::from_slice(theta)?;
        self.apply_all_params_internal();
        Ok(())
    }
}
