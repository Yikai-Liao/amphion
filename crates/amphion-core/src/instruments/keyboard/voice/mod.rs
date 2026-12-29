//! Per-key dynamic keyboard voices sharing common string-choir bridge/SAV/damper ports
//! (`choir`) while keeping struck piano [`KeyVoice`] and plucked [`PluckedKeyVoice`] strictly
//! distinct with zero cross-instrument dead fields.

pub(crate) mod choir;
mod contact;
mod ports;

use super::piano_spec::{LONG_MODES, PianoPhysicalSpec};
use super::string_scale::KeyScale;
use crate::phs::exciter::CROWN_QUAD_PTS;
use crate::phs::{
    HammerAction2Dof, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem, PortExciter,
    PrimitiveUsageCounters,
};
pub(crate) use choir::{PluckedKeyVoice, couple_choir_bridge_axis};
use std::f64::consts::PI;

/// Macro-driven physical scale multipliers shared across keyboard instruments
/// (all equal to `1.0` at default `0.5` macros).
#[derive(Clone, Copy, Debug)]
pub struct KeyboardMacroMods {
    /// Hammer felt stiffness or plectrum tip stiffness scale.
    pub felt_stiff_scale: f64,
    /// Hammer C2 felt transition depth scale.
    pub felt_c2_scale: f64,
    /// Felt hysteresis / plectrum damping scale.
    pub hyst_scale: f64,
    /// Keybed wood action or jack-fall mechanical knock scale.
    pub action_wood_scale: f64,
    /// Kirchhoff-Carrier SAV axial stretching scale.
    pub sav_scale: f64,
    /// Bridge-to-upper-spruce coupling scale.
    pub bridge_upper_scale: f64,
    /// Upper spruce radiation brightness scale.
    pub upper_rad_scale: f64,
    /// Stereo M/S width multiplier.
    pub stereo_width: f64,
    /// Direct soundboard dry radiation scale.
    pub direct_dry_scale: f64,
    /// Sympathetic harp coupling scale.
    pub symp_scale: f64,
}

impl Default for KeyboardMacroMods {
    fn default() -> Self {
        Self {
            felt_stiff_scale: 1.0,
            felt_c2_scale: 1.0,
            hyst_scale: 1.0,
            action_wood_scale: 1.0,
            sav_scale: 1.0,
            bridge_upper_scale: 1.0,
            upper_rad_scale: 1.0,
            stereo_width: 1.0,
            direct_dry_scale: 1.0,
            symp_scale: 1.0,
        }
    }
}

/// Backward-compatible alias for [`KeyboardMacroMods`].
pub(crate) type PianoMacroMods = KeyboardMacroMods;

/// Complete dynamic state for one struck piano key (1-3 unison string [`ModalBank`]s,
/// 2-DOF C2 wool-crown [`PortExciter`], optional longitudinal [`ModalBank`], SAV, pin, damper).
#[derive(Clone, Debug)]
pub(crate) struct KeyVoice {
    pub active: bool,
    pub key_down: bool,
    pub sostenuto_held: bool,
    pub damper_gap_m: f64,
    pub in_contact: bool,
    pub contact_age: usize,
    pub action_age: usize,
    pub action_amp_n: f64,
    pub active_partials: usize,
    pub strike_mask: [f64; 3],
    pub strike_uc: f64,
    pub felt_r_fast: [[f64; CROWN_QUAD_PTS]; 3],
    pub felt_r_slow: [[f64; CROWN_QUAD_PTS]; 3],
    pub pin_bristle: f64,
    pub psi_sav: f64,
    pub psi_damper: [f64; 3],
    pub slots: Vec<ModalBank>,
    pub hammer: PortExciter,
    pub long_bank: Option<ModalBank>,
}

impl KeyVoice {
    pub(crate) fn new(
        ki: usize,
        sc: &KeyScale,
        spec: &PianoPhysicalSpec,
        sr: f64,
    ) -> Result<Self, &'static str> {
        let slots = build_string_slots(sc, sr)?;
        let long_bank = build_longitudinal_bank(ki, sc, spec, sr)?;
        let hammer = build_hammer_exciter(ki, sc, spec);
        let init_gap = if sc.has_damper {
            -sc.damper_preload_m
        } else {
            spec.dampers.open_gap_m
        };
        Ok(Self {
            active: false,
            key_down: false,
            sostenuto_held: false,
            damper_gap_m: init_gap,
            in_contact: false,
            contact_age: 0,
            action_age: usize::MAX,
            action_amp_n: 0.0,
            active_partials: 0,
            strike_mask: sc.base_strike_profile,
            strike_uc: 0.0,
            felt_r_fast: [[0.0; CROWN_QUAD_PTS]; 3],
            felt_r_slow: [[0.0; CROWN_QUAD_PTS]; 3],
            pin_bristle: 0.0,
            psi_sav: 0.0,
            psi_damper: [0.0; 3],
            slots,
            hammer,
            long_bank,
        })
    }

    pub(crate) fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        for slot in &mut self.slots {
            slot.prepare(sr)?;
        }
        if let Some(ref mut lb) = self.long_bank {
            lb.prepare(sr)?;
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, sc: &KeyScale, spec: &PianoPhysicalSpec) {
        self.active = false;
        self.key_down = false;
        self.sostenuto_held = false;
        self.damper_gap_m = if sc.has_damper {
            -sc.damper_preload_m
        } else {
            spec.dampers.open_gap_m
        };
        self.in_contact = false;
        self.contact_age = 0;
        self.action_age = usize::MAX;
        self.action_amp_n = 0.0;
        self.active_partials = 0;
        self.strike_mask = sc.base_strike_profile;
        self.strike_uc = 0.0;
        self.felt_r_fast = [[0.0; CROWN_QUAD_PTS]; 3];
        self.felt_r_slow = [[0.0; CROWN_QUAD_PTS]; 3];
        self.pin_bristle = 0.0;
        self.psi_sav = 0.0;
        self.psi_damper = [0.0; 3];
        for slot in &mut self.slots {
            slot.reset();
        }
        self.hammer.reset();
        if let Some(ref mut lb) = self.long_bank {
            lb.reset();
        }
    }

    pub(crate) fn set_lossless_audit(&mut self, enabled: bool) {
        for slot in &mut self.slots {
            slot.set_lossless_audit(enabled);
        }
        self.hammer.set_lossless_audit(enabled);
        if let Some(ref mut lb) = self.long_bank {
            lb.set_lossless_audit(enabled);
        }
    }

    pub(crate) fn set_pitch_ratio(&mut self, ratio: f64) {
        for slot in &mut self.slots {
            slot.set_pitch_ratio(ratio);
        }
    }

    pub(crate) fn apply_decay_scale(&mut self, sc: &KeyScale, decay_scale: f64, sr: f64) {
        for slot in &mut self.slots {
            for k in 0..sc.n_partials {
                slot.sigma_s_inv[k] = sc.part_sigma[k] * decay_scale;
            }
            let _ = slot.prepare(sr);
        }
    }

    pub(crate) fn hammer_mut(&mut self) -> &mut HammerAction2Dof {
        match &mut self.hammer {
            PortExciter::PianoHammerItohAbe(h) => h,
            _ => unreachable!("piano voice always owns PianoHammerItohAbe"),
        }
    }

    pub(crate) fn hammer_ref(&self) -> &HammerAction2Dof {
        match &self.hammer {
            PortExciter::PianoHammerItohAbe(h) => h,
            _ => unreachable!("piano voice always owns PianoHammerItohAbe"),
        }
    }

    pub(crate) fn note_on(
        &mut self,
        ki: usize,
        sc: &KeyScale,
        spec: &PianoPhysicalSpec,
        vel_norm: f64,
        una_corda: f64,
        mods: &KeyboardMacroMods,
    ) {
        if !self.active {
            for slot in &mut self.slots {
                slot.reset();
            }
            self.pin_bristle = 0.0;
            self.psi_sav = 0.0;
            self.psi_damper = [0.0; 3];
            if let Some(ref mut lb) = self.long_bank {
                lb.reset();
            }
        }
        self.strike_uc = una_corda;
        let b = sc.base_strike_profile;
        self.strike_mask = match sc.n_physical_strings {
            1 => [b[0], b[1], 0.0],
            2 => [b[0] * (1.0 - 0.85 * una_corda).max(0.0), b[1], b[2]],
            _ => [b[0] * (1.0 - una_corda).max(0.0).powf(1.85), b[1], b[2]],
        };
        let vn = vel_norm.clamp(0.015, 1.0);
        let v_h =
            spec.hammer.vel_min_m_s + spec.hammer.vel_span_m_s * vn.powf(spec.hammer.vel_curve_exp);
        self.active = true;
        self.key_down = true;
        self.damper_gap_m = spec.dampers.open_gap_m;
        self.in_contact = true;
        self.contact_age = 0;
        self.action_age = 0;
        self.action_amp_n =
            sc.action_wood_gain * mods.action_wood_scale * (1.0 - 0.30 * una_corda) * vn.powf(1.25);
        self.active_partials = sc.n_partials;
        self.felt_r_fast = [[0.0; CROWN_QUAD_PTS]; 3];
        self.felt_r_slow = [[0.0; CROWN_QUAD_PTS]; 3];
        self.configure_hammer_strike(ki, sc, spec, v_h, una_corda, mods);
    }

    fn configure_hammer_strike(
        &mut self,
        ki: usize,
        sc: &KeyScale,
        spec: &PianoPhysicalSpec,
        v_h: f64,
        una_corda: f64,
        mods: &KeyboardMacroMods,
    ) {
        let kt = ki as f64 / 87.0;
        let d_c2 = (spec.hammer.felt_c2_transition_bass_m * (1.0 - kt)
            + spec.hammer.felt_c2_transition_treble_m * kt)
            * mods.felt_c2_scale;
        let h = self.hammer_mut();
        h.felt_f_ref_n = sc.felt_f_ref_n * (1.0 - 0.44 * una_corda) * mods.felt_stiff_scale;
        h.felt_p = (sc.felt_p - 0.34 * una_corda).max(1.85);
        h.felt_c2_transition_m = d_c2;
        h.hyst_fast = spec.hammer.felt_hyst_fast * (1.0 - 0.60 * una_corda) * mods.hyst_scale;
        h.hyst_slow = spec.hammer.felt_hyst_slow * (1.0 - 0.40 * una_corda) * mods.hyst_scale;
        h.tau_fast_s = spec.hammer.felt_tau_fast_s * (1.0 - 0.32 * una_corda);
        h.tau_slow_s = spec.hammer.felt_tau_slow_s;
        h.launch(v_h);
        h.head_u = 1.0e-6;
        h.shank_u = 1.0e-6;
        let felt_e = self.compute_unison_felt_energy(sc);
        self.hammer_mut().last_felt_energy_j = felt_e;
    }

    pub(crate) fn couple_bridge_ports(
        &mut self,
        sc: &KeyScale,
        core_board: &mut ModalBank,
        n_act: usize,
        dt: f64,
        counters: &mut PrimitiveUsageCounters,
    ) -> (f64, f64) {
        let n_sb = sc.sb_coupling.len().min(core_board.padded_len);
        // Core piano FEM modes are strictly sorted ascending in frequency.
        let board_all_active = n_sb > 0 && core_board.omega_prewarped[n_sb - 1] > 0.0;
        let fv = couple_choir_bridge_axis(
            &mut self.slots[..sc.n_slots],
            &sc.pol_gamma,
            &sc.bridge_phi_norm,
            &sc.sb_coupling,
            sc.bridge_sb_inv_mass,
            board_all_active,
            core_board,
            n_act,
            dt,
            counters,
        );
        if !sc.has_horiz_pol {
            return (fv, 0.0);
        }
        let fh = couple_choir_bridge_axis(
            &mut self.slots[..sc.n_slots],
            &sc.pol_horiz,
            &sc.bridge_phi_norm,
            &sc.sb_coupling_h,
            sc.bridge_sb_horiz_inv_mass,
            board_all_active,
            core_board,
            n_act,
            dt,
            counters,
        );
        (fv, fh)
    }

    pub(crate) fn sync_sav_from_state(&mut self, sc: &KeyScale, sav_scale: f64) {
        if !self.active || self.in_contact {
            return;
        }
        let inv_sqrt_m = 1.0 / sc.sqrt_m_single;
        let mut strain = 0.0_f64;
        for k in 0..self.active_partials {
            let mut q_proj = 0.0_f64;
            for m in 0..sc.n_slots {
                q_proj += sc.pol_gamma[m] * self.slots[m].q[k];
            }
            let sl = sc.slope_k[k] * (q_proj * inv_sqrt_m / sc.part_omega0[k]);
            strain += 0.25 * sl * sl;
        }
        self.psi_sav = sc.sav_sqrt_eal * sav_scale * strain;
    }

    pub(crate) fn energies(&self) -> (f64, f64) {
        let mut lin: f64 = self
            .slots
            .iter()
            .map(PassiveSubsystem::hamiltonian_energy_j)
            .sum();
        if let Some(ref lb) = self.long_bank {
            lin += lb.hamiltonian_energy_j();
        }
        let h = self.hammer_ref();
        let h_tot = h.hamiltonian_energy_j();
        lin += h_tot - h.last_felt_energy_j;
        let damper_e = 0.5
            * (self.psi_damper[0] * self.psi_damper[0]
                + self.psi_damper[1] * self.psi_damper[1]
                + self.psi_damper[2] * self.psi_damper[2]);
        let nl = h.last_felt_energy_j
            + 0.5 * self.psi_sav * self.psi_sav
            + 0.5 * self.pin_bristle * self.pin_bristle
            + damper_e;
        (lin, nl)
    }

    pub(crate) fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.hammer.usage_counters();
        for slot in &self.slots {
            c.merge(slot.usage_counters());
        }
        if let Some(ref lb) = self.long_bank {
            c.merge(lb.usage_counters());
        }
        c
    }
}

fn build_string_slots(sc: &KeyScale, sr: f64) -> Result<Vec<ModalBank>, &'static str> {
    let mut slots = Vec::with_capacity(sc.n_slots);
    for m in 0..sc.n_slots {
        let freqs: Vec<f64> = sc.part_freqs_hz[..sc.n_partials]
            .iter()
            .map(|&f| f * sc.det_mult[m])
            .collect();
        let sigmas = sc.part_sigma[..sc.n_partials].to_vec();
        let inv_m = vec![1.0 / sc.m_single_kg; sc.n_partials];
        slots.push(ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: inv_m,
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )?);
    }
    Ok(slots)
}

fn build_longitudinal_bank(
    ki: usize,
    sc: &KeyScale,
    spec: &PianoPhysicalSpec,
    sr: f64,
) -> Result<Option<ModalBank>, &'static str> {
    if ki > spec.strings.long_precursor_top_key {
        return Ok(None);
    }
    let freqs: Vec<f64> = (0..LONG_MODES)
        .map(|m| sc.long_f1_hz * (m + 1) as f64)
        .collect();
    let sigmas: Vec<f64> = freqs
        .iter()
        .map(|&f| (2.0 * PI * f) / (2.0 * spec.strings.long_modal_q))
        .collect();
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; LONG_MODES],
            discretization: ModalDiscretization::ExactZoh,
            nonlinear: None,
        },
        sr,
    )?;
    Ok(Some(bank))
}

fn build_hammer_exciter(ki: usize, sc: &KeyScale, spec: &PianoPhysicalSpec) -> PortExciter {
    let kt = ki as f64 / 87.0;
    let c2_depth = spec.hammer.felt_c2_transition_bass_m * (1.0 - kt)
        + spec.hammer.felt_c2_transition_treble_m * kt;
    PortExciter::PianoHammerItohAbe(Box::new(HammerAction2Dof {
        head_mass_kg: sc.hammer_head_kg,
        shank_mass_kg: sc.hammer_shank_kg,
        shank_k_n_m: sc.shank_k_n_m,
        shank_c_ns_m: sc.shank_c_ns_m,
        crown_profile_m: sc.crown_profile_m,
        crown_weights: sc.crown_weights,
        felt_f_ref_n: sc.felt_f_ref_n,
        felt_u_ref_m: sc.felt_u_ref_m,
        felt_p: sc.felt_p,
        felt_c2_transition_m: c2_depth,
        hyst_fast: spec.hammer.felt_hyst_fast,
        hyst_slow: spec.hammer.felt_hyst_slow,
        tau_fast_s: spec.hammer.felt_tau_fast_s,
        tau_slow_s: spec.hammer.felt_tau_slow_s,
        ..HammerAction2Dof::default()
    }))
}
